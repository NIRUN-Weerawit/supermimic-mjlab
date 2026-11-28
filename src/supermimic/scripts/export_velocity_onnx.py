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

from supermimic.config.g1.velocity_env_cfgs import unitree_g1_velocity_env_cfg
from supermimic.runners.velocity_exporter import (
  deployment_metadata,
  export_velocity_onnx,
  onnx_session,
  rep_state_observation,
)
from supermimic.runners.velocity_policy import (
  build_velocity_trainer,
  command_ranges,
  load_velocity_cfg,
  resolve_run_dir,
  reward_cfg_from_checkpoint,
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
  env_cfg = unitree_g1_velocity_env_cfg(
    num_envs=max(1, args.rollout_envs),
    rel_standing_envs=float(cfg.extra.get("rel_standing_envs", 0.1)),
    reward=reward_cfg_from_checkpoint(cfg),
    **ranges,
  )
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
    )
    print(f"[INFO] Wrote {onnx_path} and {onnx_path.with_name('policy.json')}")
    if trainer.actor_obs_mode == "rep_state":
      print(
        "[WARN] rep_state policy: needs root height and base linear velocity "
        "(privileged). Fine for sim2sim / with a state estimator, not on bare "
        "IMU + encoders."
      )
    if args.rollout_steps > 0:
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
