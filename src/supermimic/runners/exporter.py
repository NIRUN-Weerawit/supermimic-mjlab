"""ONNX export of the proprio actor (official ``runners/exporter.py``).

Only actors trained with ``actor_obs_mode="proprio"`` can be exported: the
``rep_state`` actor consumes privileged simulator state (root height and
base-frame linear velocity), which is not observable from the IMU and joint
encoders alone.  The official runner enforces the same rule
(``supermimic_runner.py:709-718``).

Graph contract (pure policy, no baked motion)::

    input:  policy_input  (1, H * (3J + 6) + goal_dim)
            = [term-major sensor history | goal]
    output: actions       (1, A)

The observation part is **frame-major**, the same window the actor was trained
on: ``[f_0(93), f_1(93), ..., f_{H-1}(93)]`` with
``f = [g_b(3), omega_b(3), q-q0(J), dq(J), a_{t-1}(J)]``.  No reordering happens
inside the graph, so the deployment adapter has to stack frames in time order.
Observation/goal normalizers and the encoder's ``tanh`` are baked in.  Reference trajectories are
*not* embedded: export them separately with ``supermimic-export-motion`` and let
the deploy compute ``obs``/``goal`` from the clip.  (The official bakes the clip
into the motion graph and therefore skips export above 15k frames.)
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
    # Frame-major history: [frame_0(93), frame_1(93), ..., frame_{H-1}(93)].
    frames = x[..., : self.hist_size].reshape(-1, self.spec.history, self.spec.obs_dim)
    goal = x[..., self.hist_size :]
    z = torch.tanh(self.encoder(self.goal_norm(goal)))
    flat = self.obs_norm(frames).reshape(frames.shape[0], -1)
    return self.decoder(torch.cat([z, flat], dim=-1))


def export_actor_as_onnx(
  actor: ActorCritic,
  env: "ManagerBasedRlEnv | None",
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
  """Write the pure ``policy.onnx`` + ``policy.json`` (proprio actors only)."""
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
  module = _ActorSliceOnnx(copy.deepcopy(actor).cpu().eval(), spec)
  onnx_path = out_dir / filename
  torch.onnx.export(
    module,
    (torch.zeros(1, spec.input_dim),),
    str(onnx_path),
    export_params=True,
    opset_version=opset,
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={},
    dynamo=False,
  )

  metadata = _base_metadata(env, run_name, history)
  observation_names = list(metadata.get("observation_names", []))
  history_lengths = list(metadata.get("observation_history_lengths", []))
  goal_names = ["goal"]
  metadata["observation_names"] = observation_names + goal_names
  # Per-term history: the five proprio terms roll H frames, the reference
  # goal terms (command, anchor orientation) are single-frame.
  metadata["observation_history_lengths"] = history_lengths + [1] * len(goal_names)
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
        "dim": spec.input_dim,
        "history": {
          "dim": history * obs_dim,
          "layout": "frame-major",
          "frames": history,
          "frame_dim": obs_dim,
          "frame_terms": dict(zip(PROPRIO_TERM_NAMES, spec.term_widths)),
        },
        "goal": {"dim": goal_dim, "frames": 10, "stride": 5},
      }
    },
    "output": {"actions": action_dim},
    "action": {"scale": scale, "offset": offset},
    "reference": "export clips with supermimic-export-motion; the deploy computes obs/goal from them",
    "metadata": metadata,
  }
  (out_dir / "policy.json").write_text(json.dumps(sidecar, indent=2))

  if verify:
    verify_onnx(onnx_path, module, spec)
  return onnx_path


def _base_metadata(
  env: "ManagerBasedRlEnv | None", run_name: str, history: int
) -> dict:
  """Official-style deployment metadata.

  ``mjlab.rl.exporter_utils.get_base_metadata`` keys off an observation group
  named ``"actor"``; this port registers ``"proprio"``/``"goal"`` groups, so the
  same fields are assembled here instead.  Every lookup is best-effort so the
  exporter also works without a live env (offline CLI tests).
  """
  metadata: dict = {
    "run_path": run_name,
    "observation_names": [
      "projected_gravity",
      "base_ang_vel",
      "joint_pos",
      "joint_vel",
      "actions",
      "command",
      "motion_anchor_ori_b",
    ],
    "observation_history_lengths": [history] * 5 + [1, 1],
  }
  if env is None:
    return metadata
  try:
    robot = env.scene["robot"]
    joint_action = env.action_manager.get_term("joint_pos")
    metadata["joint_names"] = list(robot.joint_names)
    metadata["default_joint_pos"] = (
      robot.data.default_joint_pos[0].detach().cpu().tolist()
    )
    scale = joint_action._scale
    metadata["action_scale"] = (
      scale[0].detach().cpu().tolist() if isinstance(scale, torch.Tensor) else scale
    )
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
    with torch.no_grad():
      expected = wrapper(obs)
    outputs = session.run(None, {"obs": obs.numpy()})
    worst = max(worst, float(torch.max(torch.abs(expected - torch.from_numpy(outputs[0])))))
    if worst > tol:
      raise RuntimeError(f"ONNX mismatch: max|Δ|={worst:.3e} > {tol:.1e}")
  return worst


def export_dir(path: str | Path) -> Path:
  return Path(os.fspath(path))
