"""ONNX export of the proprio actor (official ``runners/exporter.py``).

Only actors trained with ``actor_obs_mode="proprio"`` can be exported: the
``rep_state`` actor consumes privileged simulator state (root height and
base-frame linear velocity), which is not observable from the IMU and joint
encoders alone.  The official runner enforces the same rule
(``supermimic_runner.py:709-718``).

Graph contract (matches the official motion policy)::

    inputs:  obs        (1, H * (3J + 6))   term-major sensor history
             time_step  (1, 1)              int64 index into the baked clip
    outputs: actions    (1, A)
             joint_pos (1, J)  joint_vel (1, J)
             body_pos_w (1, B, 3)  body_quat_w (1, B, 4)
             body_lin_vel_w (1, B, 3)  body_ang_vel_w (1, B, 3)

``obs`` is term-major, the layout mjlab's deployment adapter assembles:
``[term_0(t0..t_{H-1}), term_1(t0..t_{H-1}), ...]``.  The graph converts it to
the frame-major window the decoder consumes.  Observation/goal normalizers and
the encoder's ``tanh`` are baked in; the reference clip is baked as buffers and
indexed by ``time_step`` (clamped to the last frame), exactly like the official
``_MotionDeployWrapper``.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from supermimic.algo.networks import ActorCritic

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.mdp.motion_library import MotionLibrary

#: Proprio term widths for ``J`` joints and ``A`` actions, in layout order.
PROPRIO_TERM_NAMES = ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "action")


def proprio_term_widths(num_joints: int) -> list[int]:
  return [3, 3, num_joints, num_joints, num_joints]


def term_major_to_temporal(
  history: torch.Tensor, term_widths: list[int], history_length: int
) -> torch.Tensor:
  """``[term_major]`` → ``[frame_0, ..., frame_{H-1}]``.

  Mirrors the official ``term_major_to_temporal`` (``representations.py``): the
  deployment side stacks each sensor term across the history, while the actor
  was trained on frame-major windows.
  """
  chunks = torch.split(history, [w * history_length for w in term_widths], dim=-1)
  per_term = [chunk.reshape(chunk.shape[0], history_length, -1) for chunk in chunks]
  return torch.cat(per_term, dim=-1)  # (B, H, frame_dim)


@dataclass(frozen=True)
class ExportSpec:
  """Shapes and layout metadata written into the sidecar."""

  obs_dim: int
  history: int
  goal_dim: int
  action_dim: int
  num_joints: int
  term_widths: list[int]

  @property
  def input_dim(self) -> int:
    return self.history * self.obs_dim + self.goal_dim


class _ActorSliceOnnx(nn.Module):
  """Single-task slice: ``cat([term-major history, goal]) → action``."""

  def __init__(self, actor: ActorCritic, spec: ExportSpec) -> None:
    super().__init__()
    self.obs_norm = actor.obs_norm
    self.goal_norm = actor.goal_norm
    self.encoder = actor.encoder
    self.decoder = actor.decoder
    self.spec = spec
    self.hist_size = spec.history * spec.obs_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    history = term_major_to_temporal(
      x[..., : self.hist_size], self.spec.term_widths, self.spec.history
    )
    goal = x[..., self.hist_size :]
    z = torch.tanh(self.encoder(self.goal_norm(goal)))
    frames = self.obs_norm(history).reshape(history.shape[0], -1)
    return self.decoder(torch.cat([z, frames], dim=-1))


class _MotionDeployWrapper(nn.Module):
  """Actor slice + the reference clip baked as lookup tables."""

  def __init__(
    self, actor: ActorCritic, library: "MotionLibrary", spec: ExportSpec
  ) -> None:
    super().__init__()
    self.policy = _ActorSliceOnnx(actor, spec)
    self.obs_input_size = spec.input_dim
    self.register_buffer("_joint_pos", library.joint_pos.detach().cpu().float())
    self.register_buffer("_joint_vel", library.joint_vel.detach().cpu().float())
    self.register_buffer("_body_pos", library.body_pos.detach().cpu().float())
    self.register_buffer("_body_quat", library.body_quat.detach().cpu().float())
    self.register_buffer("_body_lin_vel", library.body_lin_vel.detach().cpu().float())
    self.register_buffer("_body_ang_vel", library.body_ang_vel.detach().cpu().float())
    self.frames = int(self._joint_pos.shape[0])

  def forward(self, obs: torch.Tensor, time_step: torch.Tensor):
    t = torch.clamp(time_step.long().reshape(-1), max=self.frames - 1)
    return (
      self.policy(obs),
      self._joint_pos[t],
      self._joint_vel[t],
      self._body_pos[t],
      self._body_quat[t],
      self._body_lin_vel[t],
      self._body_ang_vel[t],
    )


def export_actor_as_onnx(
  actor: ActorCritic,
  env: "ManagerBasedRlEnv",
  library: "MotionLibrary",
  path: str | Path,
  *,
  run_name: str,
  actor_obs_mode: str,
  history: int,
  obs_dim: int,
  goal_dim: int,
  action_dim: int,
  num_joints: int,
  filename: str = "policy.onnx",
  opset: int = 18,
  verify: bool = False,
  action_scale: torch.Tensor | None = None,
  action_offset: torch.Tensor | None = None,
) -> Path:
  """Write ``policy.onnx`` + ``policy.json``; proprio actors only."""
  if actor_obs_mode != "proprio":
    raise ValueError(
      "ONNX export is only available for actor_obs_mode='proprio': the "
      "rep_state actor consumes privileged simulator state (root height and "
      "base-frame linear velocity). Retrain with --sm.actor-obs-mode proprio."
    )
  out_dir = Path(path)
  out_dir.mkdir(parents=True, exist_ok=True)
  spec = ExportSpec(
    obs_dim=obs_dim,
    history=history,
    goal_dim=goal_dim,
    action_dim=action_dim,
    num_joints=num_joints,
    term_widths=proprio_term_widths(num_joints),
  )
  wrapper = _MotionDeployWrapper(copy.deepcopy(actor).cpu().eval(), library, spec)
  sample = (
    torch.zeros(1, spec.input_dim),
    torch.zeros(1, 1, dtype=torch.long),
  )
  onnx_path = out_dir / filename
  torch.onnx.export(
    wrapper,
    sample,
    str(onnx_path),
    export_params=True,
    opset_version=opset,
    input_names=["obs", "time_step"],
    output_names=[
      "actions",
      "joint_pos",
      "joint_vel",
      "body_pos_w",
      "body_quat_w",
      "body_lin_vel_w",
      "body_ang_vel_w",
    ],
    dynamic_axes={},
    dynamo=False,
  )

  metadata = _base_metadata(env, run_name)
  observation_names = list(metadata.get("observation_names", []))
  goal_names = ["goal"]
  metadata["observation_names"] = observation_names + goal_names
  metadata["observation_history_lengths"] = [history] * len(observation_names) + [1] * len(
    goal_names
  )
  metadata["actor_obs_mode"] = actor_obs_mode
  metadata["history_length"] = history
  metadata["obs_layout"] = {
    name: width for name, width in zip(PROPRIO_TERM_NAMES, spec.term_widths)
  }
  _attach_metadata(onnx_path, metadata)

  scale = action_scale.detach().cpu().tolist() if action_scale is not None else None
  offset = action_offset.detach().cpu().tolist() if action_offset is not None else None
  sidecar = {
    "onnx": onnx_path.name,
    "input": {
      "obs": {
        "dim": spec.input_dim - spec.goal_dim,
        "layout": "term-major",
        "terms": dict(zip(PROPRIO_TERM_NAMES, spec.term_widths)),
        "history": history,
        "frame_dim": spec.obs_dim,
      },
      "goal": {"dim": spec.goal_dim, "frames": 10, "stride": 5},
      "time_step": {"dim": 1, "clamp": "time_step_total - 1"},
    },
    "output": {
      "actions": spec.action_dim,
      "reference_frames": "joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w",
    },
    "action": {"scale": scale, "offset": offset},
    "deploy": "requires_base_state_estimate: false (proprio observation)",
    "metadata": metadata,
  }
  (out_dir / "policy.json").write_text(json.dumps(sidecar, indent=2))

  if verify:
    verify_onnx(onnx_path, wrapper, spec)
  return onnx_path


def _base_metadata(env: "ManagerBasedRlEnv", run_name: str) -> dict:
  """mjlab deployment metadata plus the tracking anchor/body names.

  Export must work without a live env (offline CLI tests), so every lookup is
  best-effort.
  """
  metadata: dict = {"run_path": run_name}
  try:
    from mjlab.rl.exporter_utils import get_base_metadata

    metadata = get_base_metadata(env, run_name)
  except Exception:  # pragma: no cover - mjlab without the RL extras
    pass
  try:
    command = env.command_manager.get_term("motion")
    metadata["anchor_body_name"] = command.cfg.anchor_body_name
    metadata["body_names"] = list(command.cfg.body_names)
  except Exception:  # pragma: no cover - non-tracking envs
    pass
  return metadata


def _attach_metadata(path: Path, metadata: dict) -> None:
  try:
    from mjlab.rl.exporter_utils import attach_metadata_to_onnx
  except ImportError:  # pragma: no cover
    return
  attach_metadata_to_onnx(str(path), metadata)


def verify_onnx(
  onnx_path: Path,
  wrapper: nn.Module,
  spec: ExportSpec,
  *,
  samples: int = 8,
  tol: float = 1e-4,
) -> float:
  """Compare the exported graph against the torch wrapper with onnxruntime.

  The graph is traced with a static batch of one (official ``dynamic_axes={}``),
  so each sample is checked separately.
  """
  import onnxruntime as ort

  session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  torch.manual_seed(0)
  worst = 0.0
  for _ in range(samples):
    obs = torch.randn(1, spec.input_dim)
    time_step = torch.randint(0, 10_000, (1, 1))
    with torch.no_grad():
      expected = wrapper(obs, time_step)
    outputs = session.run(None, {"obs": obs.numpy(), "time_step": time_step.numpy()})
    for ref, out in zip(expected, outputs):
      worst = max(worst, float(torch.max(torch.abs(ref - torch.from_numpy(out)))))
    if worst > tol:
      raise RuntimeError(f"ONNX mismatch: max|Δ|={worst:.3e} > {tol:.1e}")
  return worst


def export_dir(path: str | Path) -> Path:
  return Path(os.fspath(path))
