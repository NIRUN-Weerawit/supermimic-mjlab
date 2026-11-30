"""Export a velocity policy for deployment (``supermimic-export-velocity``).

Writes ``policy.onnx`` + ``policy.json`` (the observation/command/action
contract, joint order, default pose, action scale, PD gains, timing) into
``<run>/export`` and checks it::

    supermimic-export-velocity --checkpoint logs/supermimic_velocity/g1_velocity/<run>

Checks
------
1. The graph matches the torch actor on random inputs.
2. Closed loop (``--rollout-steps``, default 500): the robot is driven *only*
   by the ONNX graph, with ``rep_state`` observations rebuilt from raw robot
   state by the numpy reference in ``velocity_exporter.rep_state_observation``
   (i.e. from the documented contract, not the trainer).  Reports how far that
   observation is from the trainer's, the action gap, fall rate and tracking.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from supermimic.runners.velocity_exporter import (
  deployment_metadata,
  export_velocity_onnx,
  onnx_session,
  rep_state_observation,
  unitree_ppo_observation,
)
from supermimic.runners.velocity_policy import (
  build_velocity_trainer,
  checkpoint_task,
  command_ranges,
  load_velocity_cfg,
  make_velocity_env_cfg,
  resolve_run_dir,
)


@dataclass
class ExportVelocityArgs:
  checkpoint: str
  """Run directory (or any ``*.pt`` inside it)."""
  output_dir: str | None = None
  """Default: ``<run>/export``."""
  opset: int = 18
  rollout_steps: int = 500
  """Closed-loop ONNX check length at 50 Hz (0 = skip)."""
  rollout_envs: int = 32
  device: str = "cuda:0"


def closed_loop_check(trainer, env, onnx_path: Path, steps: int) -> dict[str, float]:
  run, backend = onnx_session(onnx_path)
  robot = env.scene["robot"]
  origins = env.scene.env_origins
  env.reset()
  n = env.num_envs
  fell = torch.zeros(n, dtype=torch.bool, device=env.device)
  obs_gap = act_gap = 0.0
  lin_sq = yaw_sq = alive_steps = 0.0
  for _ in range(steps):
    d = robot.data
    np_ = lambda t: t.detach().cpu().numpy().astype(np.float64)
    obs = rep_state_observation(
      np_(d.root_link_pos_w - origins),
      np_(d.root_link_quat_w),
      np_(d.root_link_lin_vel_w),
      np_(d.root_link_ang_vel_w),
      np_(d.joint_pos),
      np_(d.joint_vel),
    )
    command = trainer.current_command().clone()
    action = run(np.concatenate([obs, command.cpu().numpy()], axis=-1))
    with torch.no_grad():
      ref_obs = trainer.observation(trainer.extractor.state())
      ref_action = trainer.actor_critic.act(ref_obs, command)
    obs_gap = max(obs_gap, float(np.max(np.abs(obs - ref_obs.cpu().numpy()))))
    act_gap = max(act_gap, float(np.max(np.abs(action - ref_action.cpu().numpy()))))
    alive = (~fell).float().cpu().numpy()
    heading_vel = _heading_velocity(d)
    lin_sq += float(np.sum(alive * np.sum((heading_vel - command[:, :2].cpu().numpy()) ** 2, -1)))
    yaw_sq += float(
      np.sum(alive * (np_(d.root_link_ang_vel_w)[:, 2] - command[:, 2].cpu().numpy()) ** 2)
    )
    alive_steps += float(alive.sum())
    _, _, terminated, _, _ = env.step(torch.as_tensor(action, device=env.device))
    fell |= terminated
  denom = max(alive_steps, 1.0)
  return {
    "backend": backend,
    "steps": steps,
    "envs": n,
    "max_obs_gap_vs_trainer": obs_gap,
    "max_action_gap_vs_torch": act_gap,
    "fall_rate": float(fell.float().mean().item()),
    "lin_vel_rmse": float(np.sqrt(lin_sq / denom)),
    "yaw_rate_rmse": float(np.sqrt(yaw_sq / denom)),
  }


def closed_loop_check_unitree(trainer, env, onnx_path: Path, steps: int) -> dict[str, float]:
  """PPO-style checkpoint: drive the robot with the Unitree-layout ONNX only.

  The 98-dim input is rebuilt from raw robot state by
  :func:`unitree_ppo_observation` (the documented contract) and compared with
  the trainer's own actor path (env proprio + ``policy_goal``).
  """
  run, backend = onnx_session(onnx_path)
  robot = env.scene["robot"]
  env.reset()
  n = env.num_envs
  default = robot.data.default_joint_pos.detach().cpu().numpy().astype(np.float64)
  last = np.zeros((n, trainer.spec.action_dim), dtype=np.float64)
  fell = torch.zeros(n, dtype=torch.bool, device=env.device)
  act_gap = 0.0
  lin_sq = yaw_sq = alive_steps = 0.0
  obs_env, _ = env.reset()
  for _ in range(steps):
    d = robot.data
    np_ = lambda t: t.detach().cpu().numpy().astype(np.float64)
    command = trainer.current_command().clone()
    x = unitree_ppo_observation(
      np_(d.root_link_quat_w),
      np_(d.root_link_ang_vel_w),
      np_(d.joint_pos),
      np_(d.joint_vel),
      default,
      last,
      np_(command),
      np_(env.episode_length_buf),
      control_dt=env.step_dt,
    )
    action = run(x)
    with torch.no_grad():
      ref = trainer.actor_critic.act(obs_env["proprio"], trainer.policy_goal())
    act_gap = max(act_gap, float(np.max(np.abs(action - ref.cpu().numpy()))))
    alive = (~fell).float().cpu().numpy()
    heading_vel = _heading_velocity(d)
    lin_sq += float(np.sum(alive * np.sum((heading_vel - command[:, :2].cpu().numpy()) ** 2, -1)))
    yaw_sq += float(
      np.sum(alive * (np_(d.root_link_ang_vel_w)[:, 2] - command[:, 2].cpu().numpy()) ** 2)
    )
    alive_steps += float(alive.sum())
    obs_env, _, terminated, truncated, _ = env.step(torch.as_tensor(action, device=env.device))
    done = (terminated | truncated).cpu().numpy()
    last = np.where(done[:, None], 0.0, action)
    fell |= terminated
  denom = max(alive_steps, 1.0)
  return {
    "backend": backend,
    "layout": "unitree",
    "steps": steps,
    "envs": n,
    "max_action_gap_vs_torch": act_gap,
    "fall_rate": float(fell.float().mean().item()),
    "lin_vel_rmse": float(np.sqrt(lin_sq / denom)),
    "yaw_rate_rmse": float(np.sqrt(yaw_sq / denom)),
  }


def _heading_velocity(data) -> np.ndarray:
  from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

  v = quat_apply_inverse(yaw_quat(data.root_link_quat_w), data.root_link_lin_vel_w)
  return v[:, :2].detach().cpu().numpy()


def main() -> None:
  args = tyro.cli(ExportVelocityArgs)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.utils.torch import configure_torch_backends

  configure_torch_backends()
  run_dir = resolve_run_dir(args.checkpoint)
  cfg = load_velocity_cfg(run_dir, args.device)
  ranges = command_ranges(cfg)
  task = checkpoint_task(cfg)
  env_cfg = make_velocity_env_cfg(cfg, num_envs=max(1, args.rollout_envs), ranges=ranges)
  env_cfg.episode_length_s = max(1, args.rollout_steps) * env_cfg.decimation * (
    env_cfg.sim.mujoco.timestep
  )
  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  trainer = build_velocity_trainer(env, run_dir, cfg)
  out_dir = Path(args.output_dir) if args.output_dir else run_dir / "export"
  try:
    onnx_path = export_velocity_onnx(
      trainer.actor_critic,
      out_dir,
      actor_obs_mode=trainer.actor_obs_mode,
      obs_dim=trainer.obs_dim,
      action_dim=trainer.spec.action_dim,
      num_joints=trainer.spec.num_joints,
      deployment=deployment_metadata(env),
      run={
        "checkpoint": str(run_dir),
        "iteration": trainer.iteration,
        "command_ranges": ranges,
      },
      opset=args.opset,
      layout="unitree" if task == "velocity_ppo_style" else "supermimic",
    )
    print(f"[INFO] Wrote {onnx_path} and {onnx_path.with_name('policy.json')}")
    if trainer.actor_obs_mode == "rep_state":
      print(
        "[WARN] rep_state policy: needs root height and base linear velocity "
        "(privileged). Fine for sim2sim / with a state estimator, not on bare "
        "IMU + encoders."
      )
    if args.rollout_steps > 0 and task == "velocity_ppo_style":
      report = closed_loop_check_unitree(trainer, env, onnx_path, args.rollout_steps)
      (out_dir / "closed_loop_check.json").write_text(json.dumps(report, indent=2))
      print(json.dumps(report, indent=2))
    elif args.rollout_steps > 0:
      if trainer.actor_obs_mode != "rep_state":
        print("[INFO] Closed-loop contract check implemented for rep_state only; skipped.")
      else:
        report = closed_loop_check(trainer, env, onnx_path, args.rollout_steps)
        (out_dir / "closed_loop_check.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
  finally:
    trainer.close()
    env.close()


if __name__ == "__main__":
  main()
