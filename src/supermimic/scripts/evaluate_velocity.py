"""Evaluate a velocity-command policy in the simulator.

Runs the deterministic actor (no action noise) under random commands drawn from
the training ranges (or one fixed ``--command vx vy wz``) and reports tracking
RMSE, fall rate and reward::

    python -m supermimic.scripts.evaluate_velocity \\
        --checkpoint logs/supermimic_velocity/g1_velocity/<run> --num-envs 256
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from mjlab.utils.torch import configure_torch_backends

from supermimic.algo.representation import decompose_full_state
from supermimic.algo.velocity_trainer import (
  SuperMimicVelocityCfg,
  SuperMimicVelocityTrainer,
)
from supermimic.config.g1.velocity_env_cfgs import unitree_g1_velocity_env_cfg


@dataclass
class EvalVelocityArgs:
  checkpoint: str
  """Run directory (``world_model.pt`` + ``actor.pt`` + ``critic.pt``)."""
  num_envs: int = 256
  steps: int = 1000
  """Control steps (50 Hz); 1000 = 20 s."""
  command: tuple[float, float, float] | None = None
  """Fixed ``vx vy wz`` instead of random commands."""
  device: str = "cuda:0"
  output: str | None = None


def load_velocity_cfg(run_dir: Path, device: str) -> SuperMimicVelocityCfg:
  saved = torch.load(run_dir / "world_model.pt", map_location="cpu", weights_only=False)
  cfg = SuperMimicVelocityCfg(**saved["cfg"])
  cfg.device = device
  cfg.use_cuda_graph = False
  cfg.compile = False
  cfg.compile_world_model = False
  return cfg


def main() -> None:
  args = tyro.cli(EvalVelocityArgs)
  configure_torch_backends()
  run_dir = Path(args.checkpoint)
  if run_dir.name == "actor.pt":
    run_dir = run_dir.parent
  cfg = load_velocity_cfg(run_dir, args.device)
  extra = cfg.extra
  ranges = {
    "lin_vel_x": tuple(extra.get("lin_vel_x", (-1.0, 1.5))),
    "lin_vel_y": tuple(extra.get("lin_vel_y", (-0.5, 0.5))),
    "ang_vel_z": tuple(extra.get("ang_vel_z", (-1.0, 1.0))),
  }
  standing = float(extra.get("rel_standing_envs", 0.1))
  if args.command is not None:
    vx, vy, wz = args.command
    ranges = {"lin_vel_x": (vx, vx), "lin_vel_y": (vy, vy), "ang_vel_z": (wz, wz)}
    standing = 0.0
  env_cfg = unitree_g1_velocity_env_cfg(
    num_envs=args.num_envs, rel_standing_envs=standing, **ranges
  )
  env_cfg.episode_length_s = args.steps * env_cfg.decimation * env_cfg.sim.mujoco.timestep
  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  trainer = SuperMimicVelocityTrainer(env, cfg, log_dir="/tmp/supermimic_velocity_eval")
  trainer.load(run_dir)
  actor = trainer.actor_critic
  actor.eval()

  env.reset()
  n = args.num_envs
  lin_sq = torch.zeros(n, device=trainer.device)
  yaw_sq = torch.zeros(n, device=trainer.device)
  alive_steps = torch.zeros(n, device=trainer.device)
  reward_sum = torch.zeros(n, device=trainer.device)
  fell = torch.zeros(n, dtype=torch.bool, device=trainer.device)
  for _ in range(args.steps):
    state = trainer.extractor.state()
    command = trainer.current_command().clone()
    with torch.no_grad():
      action = actor.act(trainer.observation(state), command)
    _, root_quat, _, lin_w, ang_w, _ = decompose_full_state(state, trainer.spec.num_joints)
    lin_h = quat_apply_inverse(yaw_quat(root_quat), lin_w)
    alive = ~fell
    lin_sq += alive * torch.sum((lin_h[:, :2] - command[:, :2]) ** 2, dim=-1)
    yaw_sq += alive * (ang_w[:, 2] - command[:, 2]) ** 2
    alive_steps += alive
    _, reward, terminated, _, _ = env.step(action)
    reward_sum += alive * reward
    fell |= terminated

  steps = alive_steps.clamp_min(1.0)
  summary = {
    "checkpoint": str(run_dir),
    "iteration": trainer.iteration,
    "num_envs": n,
    "steps": args.steps,
    "command": list(args.command) if args.command is not None else ranges,
    "fall_rate": float(fell.float().mean().item()),
    "lin_vel_rmse": float((lin_sq / steps).mean().sqrt().item()),
    "yaw_rate_rmse": float((yaw_sq / steps).mean().sqrt().item()),
    "mean_reward_per_step": float((reward_sum / steps).mean().item()),
    "max_reward_per_step": trainer.reward_cfg.max_step_reward,
  }
  print(json.dumps(summary, indent=2))
  if args.output is not None:
    Path(args.output).write_text(json.dumps(summary, indent=2))
  env.close()


if __name__ == "__main__":
  main()
