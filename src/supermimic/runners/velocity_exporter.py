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


#: unitree_rl_mjlab ``Unitree-G1-Flat`` actor layout (deploy.yaml order), used
#: for PPO-style checkpoints so the graph drops into Unitree's controller.
UNITREE_PPO_TERMS = (
  ("base_ang_vel", 3, "pelvis gyro (root angular velocity in the root frame), rad/s"),
  ("projected_gravity", 3, "R_root^T @ [0,0,-1]"),
  ("command", 3, "[vx, vy, wz]: root-frame velocity command, m/s and rad/s"),
  (
    "phase",
    2,
    ("[sin 2πφ, cos 2πφ], φ = (k·control_dt mod 0.6) / 0.6 with k the control "
    "steps since the episode/controller start; both zero while ‖command‖₂ < 0.1"),
  ),
  ("joint_pos_rel", "J", "joint angle minus `default_joint_pos`, rad (no bias)"),
  ("joint_vel", "J", "joint velocities, rad/s"),
  ("last_action", "J", "the previous raw policy output (zeros at start)"),
)


class VelocityPPOActorOnnx(nn.Module):
  """Unitree-layout ``obs (98) -> action`` for a PPO-style velocity actor.

  Reorders ``[ω, g, c, phase, q, q̇, a]`` into the actor's proprio
  ``[g, ω, q, q̇, a]`` and goal ``[c, phase]``; normalizers baked in.
  """

  def __init__(self, actor: ActorCritic, num_joints: int) -> None:
    super().__init__()
    self.obs_norm = actor.obs_norm
    self.goal_norm = actor.goal_norm
    self.encoder = actor.encoder
    self.decoder = actor.decoder
    self.j = num_joints

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    j = self.j
    ang, grav, cmd, phase = x[..., 0:3], x[..., 3:6], x[..., 6:9], x[..., 9:11]
    rest = x[..., 11 : 11 + 3 * j]
    obs = torch.cat([grav, ang, rest], dim=-1)
    goal = torch.cat([cmd, phase], dim=-1)
    z = torch.tanh(self.encoder(self.goal_norm(goal)))
    return self.decoder(torch.cat([z, self.obs_norm(obs)], dim=-1))


def unitree_ppo_observation(
  root_quat_w: np.ndarray,
  root_ang_vel_w: np.ndarray,
  joint_pos: np.ndarray,
  joint_vel: np.ndarray,
  default_joint_pos: np.ndarray,
  last_action: np.ndarray,
  command: np.ndarray,
  steps: np.ndarray,
  control_dt: float = 0.02,
  period: float = 0.6,
) -> np.ndarray:
  """Reference implementation of the 98-dim Unitree-layout input, from
  ``policy.json`` (pure numpy; quaternions ``(w, x, y, z)``, batched)."""
  w, x, y, z = (root_quat_w[:, i] for i in range(4))
  r = np.stack(
    [
      np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
      np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
      np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ],
    axis=-2,
  )
  to_body = np.swapaxes(r, -1, -2)
  down = np.broadcast_to(np.array([0.0, 0.0, -1.0]), root_ang_vel_w.shape)
  rot = lambda v: np.einsum("bij,bj->bi", to_body, v)
  phi = 2 * np.pi * (np.mod(steps * control_dt, period) / period)
  phase = np.stack([np.sin(phi), np.cos(phi)], -1)
  phase = phase * (np.linalg.norm(command, axis=-1) >= 0.1)[:, None]
  return np.concatenate(
    [
      rot(root_ang_vel_w),
      rot(down),
      command,
      phase,
      joint_pos - default_joint_pos,
      joint_vel,
      last_action,
    ],
    axis=-1,
  ).astype(np.float32)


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
  terms = {
    "rep_state": REP_STATE_TERMS,
    "proprio": PROPRIO_TERMS,
    "unitree_ppo": UNITREE_PPO_TERMS,
  }[actor_obs_mode]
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
  from supermimic.mdp.velocity import actuator_pd_gains

  del joint_names  # actuator_pd_gains orders by the robot's joints.
  return {
    "source": "MuJoCo position actuators (gainprm[0], -biasprm[2], forcerange)",
    **actuator_pd_gains(env),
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
  layout: str = "supermimic",
) -> Path:
  """Write ``policy.onnx`` and ``policy.json`` into ``out_dir``.

  ``layout="unitree"`` (PPO-style checkpoints) exports the 98-dim
  unitree_rl_mjlab deploy layout instead of ``[observation | command]``.
  """
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  if layout == "unitree":
    return _export_unitree_layout(
      actor, out, num_joints=num_joints, action_dim=action_dim,
      deployment=deployment, run=run, filename=filename, opset=opset, verify=verify,
    )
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


def _export_unitree_layout(
  actor: ActorCritic,
  out: Path,
  *,
  num_joints: int,
  action_dim: int,
  deployment: dict[str, Any] | None,
  run: dict[str, Any] | None,
  filename: str,
  opset: int,
  verify: bool,
) -> Path:
  module = VelocityPPOActorOnnx(copy.deepcopy(actor).cpu().eval(), num_joints).eval()
  input_dim = 11 + 3 * num_joints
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
  sidecar = {
    "onnx": onnx_path.name,
    "task": "velocity_ppo_style",
    "actor_obs_mode": "proprio",
    "deployable_on_hardware": True,
    "note": (
      "unitree_rl_mjlab Unitree-G1-Flat input layout (deploy.yaml order: "
      "base_ang_vel, projected_gravity, velocity_commands, gait_phase, "
      "joint_pos_rel, joint_vel_rel, last_action), default pose = Unitree HOME."
    ),
    "input": {
      "name": "obs",
      "dim": input_dim,
      "observation": {"dim": input_dim, "terms": observation_layout("unitree_ppo", num_joints)},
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
