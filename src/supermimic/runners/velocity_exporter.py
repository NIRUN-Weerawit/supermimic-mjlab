"""ONNX export of a velocity-command actor plus its deployment contract.

Graph (normalizers and the goal encoder's ``tanh`` baked in)::

    input:  obs      (B, obs_dim + 3)  = [observation | command]
    output: actions  (B, 29)

``policy.json`` next to the graph documents everything a controller outside
this repo needs: the observation layout and how to compute each term from raw
robot state, joint order, default pose, action scale, PD gains and timing.

Observation modes
-----------------
``rep_state`` (68 dims) — **privileged**.  It needs the root height and the
base-frame linear velocity, which the real robot does not measure directly.
Usable as is in another simulator (sim2sim) or behind a state estimator that
provides both; not deployable on the bare IMU + encoders.

``proprio`` (93 dims) — IMU + joint encoders + previous action; deployable.

Command: ``[vx, vy, ωz]``.  ``vx, vy`` are the root velocity in the *heading*
(yaw-only) frame in m/s, ``ωz`` the world yaw rate in rad/s.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from supermimic.algo.networks import ActorCritic

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

COMMAND_TERMS = ("lin_vel_x", "lin_vel_y", "ang_vel_z")

#: ``(name, width, how to compute it)``; ``J`` = number of joints.
REP_STATE_TERMS = (
  ("root_height", 1, "root (pelvis) link z in the world frame, m; ground plane at z=0"),
  (
    "projected_gravity",
    3,
    "world down (0,0,-1) rotated into the root frame: R_root^T @ [0,0,-1]",
  ),
  (
    "base_lin_vel",
    3,
    ("root linear velocity in the root frame, m/s: R_root^T @ v_world "
    "(MuJoCo free-joint qvel[0:3] is v_world)"),
  ),
  (
    "base_ang_vel",
    3,
    ("root angular velocity in the root frame, rad/s "
    "(MuJoCo free-joint qvel[3:6] is already in the root frame)"),
  ),
  ("joint_pos", "J", "absolute joint angles, rad, in `joint_names` order"),
  ("joint_vel", "J", "joint velocities, rad/s, in `joint_names` order"),
)

PROPRIO_TERMS = (
  ("projected_gravity", 3, "R_imu^T @ [0,0,-1] (root/pelvis IMU)"),
  ("base_ang_vel", 3, "root angular velocity in the root frame, rad/s (gyro)"),
  ("joint_pos_rel", "J", "joint angle minus `default_joint_pos`, rad"),
  ("joint_vel", "J", "joint velocities, rad/s"),
  ("last_action", "J", "the previous raw policy output (zeros after reset)"),
)


class VelocityActorOnnx(nn.Module):
  """``[obs | command] -> action`` with the normalizers baked in."""

  def __init__(self, actor: ActorCritic, obs_dim: int) -> None:
    super().__init__()
    self.obs_norm = actor.obs_norm
    self.goal_norm = actor.goal_norm
    self.encoder = actor.encoder
    self.decoder = actor.decoder
    self.obs_dim = obs_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    obs = x[..., : self.obs_dim]
    command = x[..., self.obs_dim :]
    z = torch.tanh(self.encoder(self.goal_norm(command)))
    return self.decoder(torch.cat([z, self.obs_norm(obs)], dim=-1))


def observation_layout(actor_obs_mode: str, num_joints: int) -> list[dict[str, Any]]:
  terms = REP_STATE_TERMS if actor_obs_mode == "rep_state" else PROPRIO_TERMS
  layout, start = [], 0
  for name, width, how in terms:
    w = num_joints if width == "J" else int(width)
    layout.append({"name": name, "start": start, "dim": w, "definition": how})
    start += w
  return layout


def rep_state_observation(
  root_pos_w: np.ndarray,
  root_quat_w: np.ndarray,
  root_lin_vel_w: np.ndarray,
  root_ang_vel_w: np.ndarray,
  joint_pos: np.ndarray,
  joint_vel: np.ndarray,
) -> np.ndarray:
  """Reference implementation of the 68-dim ``rep_state`` observation.

  Pure numpy, written from ``policy.json`` rather than the trainer, so it can
  be copied into a controller.  Quaternions are ``(w, x, y, z)``; all inputs
  are batched ``(B, ·)``; velocities are in the world frame.
  """
  w, x, y, z = (root_quat_w[:, i] for i in range(4))
  # Rotation matrix R (body -> world); rows of R^T are its columns.
  r = np.stack(
    [
      np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
      np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
      np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ],
    axis=-2,
  )
  to_body = np.swapaxes(r, -1, -2)
  down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), root_lin_vel_w.shape)
  rot = lambda v: np.einsum("bij,bj->bi", to_body, v)
  return np.concatenate(
    [
      root_pos_w[:, 2:3],
      rot(down),
      rot(root_lin_vel_w),
      rot(root_ang_vel_w),
      joint_pos,
      joint_vel,
    ],
    axis=-1,
  ).astype(np.float32)


def deployment_metadata(env: ManagerBasedRlEnv) -> dict[str, Any]:
  """Joint order, default pose, action mapping, PD gains and timing."""
  robot = env.scene["robot"]
  joint_action = env.action_manager.get_term("joint_pos")
  joint_names = list(robot.joint_names)
  scale = joint_action._scale
  scale = scale[0] if isinstance(scale, torch.Tensor) and scale.dim() > 1 else scale
  offset = joint_action._offset
  offset = offset[0] if isinstance(offset, torch.Tensor) and offset.dim() > 1 else offset
  meta: dict[str, Any] = {
    "joint_names": joint_names,
    "default_joint_pos": robot.data.default_joint_pos[0].detach().cpu().tolist(),
    "action_scale": torch.as_tensor(scale).detach().cpu().reshape(-1).tolist(),
    "action_offset": torch.as_tensor(offset).detach().cpu().reshape(-1).tolist(),
    "control_dt": float(env.step_dt),
    "physics_dt": float(env.cfg.sim.mujoco.timestep),
    "decimation": int(env.cfg.decimation),
    "soft_joint_pos_limits": robot.data.soft_joint_pos_limits[0].detach().cpu().tolist(),
  }
  meta["pd_gains"] = _pd_gains(env, joint_names)
  return meta


def _pd_gains(env: ManagerBasedRlEnv, joint_names: list[str]) -> dict[str, Any]:
  """Position-actuator gains read from the compiled MuJoCo model."""
  import mujoco

  model = env.sim.mj_model
  kp, kd, effort = {}, {}, {}
  for a in range(model.nu):
    if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
      continue
    joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])
    if joint is None:
      continue
    kp[joint] = float(model.actuator_gainprm[a, 0])
    kd[joint] = float(-model.actuator_biasprm[a, 2])
    if model.actuator_forcelimited[a]:
      effort[joint] = float(model.actuator_forcerange[a, 1])
  short = {name.split("/")[-1]: name for name in kp}
  ordered = [short.get(n, n) for n in joint_names]
  return {
    "source": "MuJoCo position actuators (gainprm[0], -biasprm[2], forcerange)",
    "stiffness": [kp.get(n) for n in ordered],
    "damping": [kd.get(n) for n in ordered],
    "effort_limit": [effort.get(n) for n in ordered],
  }


def export_velocity_onnx(
  actor: ActorCritic,
  out_dir: str | Path,
  *,
  actor_obs_mode: str,
  obs_dim: int,
  action_dim: int,
  num_joints: int,
  deployment: dict[str, Any] | None = None,
  run: dict[str, Any] | None = None,
  filename: str = "policy.onnx",
  opset: int = 18,
  verify: bool = True,
) -> Path:
  """Write ``policy.onnx`` and ``policy.json`` into ``out_dir``."""
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  module = VelocityActorOnnx(copy.deepcopy(actor).cpu().eval(), obs_dim).eval()
  input_dim = obs_dim + len(COMMAND_TERMS)
  onnx_path = out / filename
  torch.onnx.export(
    module,
    (torch.zeros(1, input_dim),),
    str(onnx_path),
    export_params=True,
    opset_version=opset,
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    dynamo=False,
  )
  privileged = actor_obs_mode == "rep_state"
  sidecar = {
    "onnx": onnx_path.name,
    "task": "velocity",
    "actor_obs_mode": actor_obs_mode,
    "deployable_on_hardware": not privileged,
    "note": (
      "rep_state observation is privileged (root height, base linear velocity): "
      "use in simulation or with a state estimator; retrain with "
      "--sm.actor-obs-mode proprio for the bare IMU + encoders."
      if privileged
      else "proprio observation: IMU + joint encoders + previous action."
    ),
    "input": {
      "name": "obs",
      "dim": input_dim,
      "observation": {
        "dim": obs_dim,
        "terms": observation_layout(actor_obs_mode, num_joints),
      },
      "command": {
        "start": obs_dim,
        "dim": len(COMMAND_TERMS),
        "terms": list(COMMAND_TERMS),
        "definition": "vx, vy: root velocity in the heading (yaw-only) frame, m/s; "
        "wz: world yaw rate, rad/s",
      },
    },
    "output": {
      "name": "actions",
      "dim": action_dim,
      "to_joint_targets": "q_target = action_offset + action_scale * actions "
      "(position targets for the PD controller, joint_names order)",
    },
    "deployment": deployment or {},
    "run": run or {},
  }
  (out / "policy.json").write_text(json.dumps(sidecar, indent=2))
  if verify:
    verify_velocity_onnx(onnx_path, module, input_dim)
  return onnx_path


def onnx_session(onnx_path: str | Path):
  """``f(np.ndarray) -> np.ndarray``: onnxruntime if installed, else ``onnx.reference``."""
  try:
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return lambda x: session.run(None, {"obs": x.astype(np.float32)})[0], "onnxruntime"
  except ImportError:
    from onnx.reference import ReferenceEvaluator

    ref = ReferenceEvaluator(str(onnx_path))
    return lambda x: ref.run(None, {"obs": x.astype(np.float32)})[0], "onnx.reference"


def verify_velocity_onnx(
  onnx_path: Path, module: nn.Module, input_dim: int, *, tol: float = 1e-4
) -> float:
  """Max |torch - onnx| on random batched inputs; raises above ``tol``."""
  run, _ = onnx_session(onnx_path)
  gen = torch.Generator().manual_seed(0)
  x = torch.randn(8, input_dim, generator=gen)
  with torch.no_grad():
    expected = module(x).numpy()
  worst = float(np.max(np.abs(run(x.numpy()) - expected)))
  if worst > tol:
    raise RuntimeError(f"ONNX mismatch: max|Δ|={worst:.3e} > {tol:.1e}")
  return worst
