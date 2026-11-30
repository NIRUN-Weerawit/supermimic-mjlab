"""Train a reference-free velocity-command policy through the world model.

No motion data is used: the goal is ``[vx, vy, ωz]`` and the reward is paper
Table A.6 plus joint-posture, foot-slip and energy shaping terms
(``--reward.posture-weight`` etc.; ``0`` turns a term off).  Example::

    python -m supermimic.scripts.train_velocity --num-envs 4096
    python -m supermimic.scripts.train_velocity --num-envs 64 \\
        --sm.num-iterations 200 --sm.wm-batch-size 256 --sm.policy-batch-size 256 \\
        --sm.policy-chunk-size 256      # smoke run
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

from supermimic.algo.velocity import VelocityRewardCfg
from supermimic.algo.velocity_trainer import (
  SuperMimicVelocityCfg,
  SuperMimicVelocityTrainer,
)
from supermimic.config.g1.velocity_env_cfgs import (
  DEFAULT_ANG_VEL_Z,
  DEFAULT_LIN_VEL_X,
  DEFAULT_LIN_VEL_Y,
  unitree_g1_velocity_env_cfg,
)
from supermimic.config.g1.velocity_rl_cfg import unitree_g1_velocity_cfg
from supermimic.runners.velocity_policy import (
  load_velocity_cfg,
  reward_cfg_from_checkpoint,
)
from supermimic.scripts.train import timestamped_name


@dataclass
class TrainVelocityArgs:
  num_envs: int = 4096
  episode_length_s: float = 20.0
  lin_vel_x: tuple[float, float] = DEFAULT_LIN_VEL_X
  lin_vel_y: tuple[float, float] = DEFAULT_LIN_VEL_Y
  ang_vel_z: tuple[float, float] = DEFAULT_ANG_VEL_Z
  rel_standing_envs: float = 0.1
  device: str = "cuda:0"
  seed: int | None = None
  log_dir: str = "logs/supermimic_velocity"
  experiment_name: str = "g1_velocity"
  resume: str | None = None
  """Run directory to continue from (must be a velocity checkpoint)."""
  reward: VelocityRewardCfg = field(default_factory=VelocityRewardCfg)
  """Reward weights and shaping-term settings."""
  table_a6_only: bool = False
  """Paper reward only: zero the posture / foot-slip / energy weights."""
  override_reward: bool = False
  """With ``--resume``: train on the ``--reward.*`` settings instead of the
  reward stored in the checkpoint."""
  sm: SuperMimicVelocityCfg = field(default_factory=unitree_g1_velocity_cfg)


def resolve_reward(args: TrainVelocityArgs) -> VelocityRewardCfg:
  """The reward to train on: CLI settings, or the checkpoint's when resuming."""
  reward = args.reward
  if args.table_a6_only:
    reward = VelocityRewardCfg.table_a6(**{
      k: v for k, v in asdict(reward).items()
      if k not in ("posture_weight", "foot_slip_weight", "energy_weight")
    })
  if args.resume is not None:
    resumed = load_velocity_cfg(args.resume, "cpu", expected_task="velocity")
  if args.resume is not None and not args.override_reward:
    # The critic and policy were trained on the checkpoint's reward; keep it.
    saved = reward_cfg_from_checkpoint(resumed)
    if saved != reward:
      print(
        "[INFO] Resuming with the reward stored in the checkpoint; the --reward.* / "
        "--table-a6-only settings are ignored (pass --override-reward to change it).",
        flush=True,
      )
    reward = saved
  return reward


def main() -> None:
  args = tyro.cli(TrainVelocityArgs)
  configure_torch_backends()
  reward = resolve_reward(args)
  env_cfg = unitree_g1_velocity_env_cfg(
    num_envs=args.num_envs,
    lin_vel_x=args.lin_vel_x,
    lin_vel_y=args.lin_vel_y,
    ang_vel_z=args.ang_vel_z,
    rel_standing_envs=args.rel_standing_envs,
    episode_length_s=args.episode_length_s,
    reward=reward,
  )
  if args.seed is not None:
    env_cfg.seed = args.seed

  cfg = args.sm
  cfg.device = args.device
  cfg.seed = args.seed
  cfg.log_dir = args.log_dir
  cfg.experiment_name = timestamped_name(args.experiment_name)
  cfg.extra = {
    **cfg.extra,
    "task": "velocity",
    "lin_vel_x": list(args.lin_vel_x),
    "lin_vel_y": list(args.lin_vel_y),
    "ang_vel_z": list(args.ang_vel_z),
    "rel_standing_envs": args.rel_standing_envs,
    "reward": asdict(reward),
  }
  cfg.lr_decay_iters = min(cfg.lr_decay_iters, cfg.num_iterations)
  print(f"[INFO] Logging to {Path(cfg.log_dir) / cfg.experiment_name}", flush=True)

  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  trainer = SuperMimicVelocityTrainer(env, cfg, log_dir=cfg.log_dir)
  if args.resume is not None:
    trainer.load(args.resume)
  try:
    trainer.train()
    trainer.save()
  except KeyboardInterrupt:
    print("[INFO] Interrupted; saving the checkpoint ...", flush=True)
    trainer.save()
  finally:
    trainer.close()
    env.close()


if __name__ == "__main__":
  main()
