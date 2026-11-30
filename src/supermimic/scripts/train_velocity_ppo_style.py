"""Train the PPO-style velocity task (world model + BPTT).

The env, reward, commands, domain randomization and pushes follow
unitree_rl_mjlab's ``Unitree-G1-Flat`` PPO task as far as an analytic reward
allows (see :mod:`supermimic.config.g1.velocity_ppo_env_cfgs` and
:mod:`supermimic.algo.velocity_ppo`).  The plain ``train_velocity`` task is
unchanged.  Example::

    python -m supermimic.scripts.train_velocity_ppo_style --num-envs 4096
    python -m supermimic.scripts.train_velocity_ppo_style --num-envs 64 \\
        --sm.num-iterations 200 --sm.wm-batch-size 256 --sm.policy-batch-size 256 \\
        --sm.policy-chunk-size 256      # smoke run
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

from supermimic.algo.velocity_ppo import VelocityPPORewardCfg
from supermimic.algo.velocity_ppo_trainer import (
  SuperMimicVelocityPPOCfg,
  SuperMimicVelocityPPOTrainer,
)
from supermimic.config.g1.velocity_ppo_env_cfgs import (
  PPO_ANG_VEL_Z,
  PPO_FINAL_LIN_VEL_X,
  PPO_FINAL_LIN_VEL_Y,
  unitree_g1_velocity_ppo_env_cfg,
)
from supermimic.config.g1.velocity_ppo_rl_cfg import unitree_g1_velocity_ppo_cfg
from supermimic.runners.velocity_policy import (
  load_velocity_cfg,
  reward_cfg_from_checkpoint,
)
from supermimic.scripts.train import timestamped_name


@dataclass
class TrainVelocityPPOStyleArgs:
  num_envs: int = 4096
  episode_length_s: float = 20.0
  curriculum_switch_fraction: float = 0.5
  """When the command box widens, as a fraction of ``--sm.num-iterations``
  (PPO: iteration 5000 of 10001).  Negative disables the curriculum."""
  heading_command: bool = True
  """Heading-controlled ``ωz`` like the PPO task; False samples ``ωz`` directly."""
  pushes: bool = True
  device: str = "cuda:0"
  seed: int | None = None
  log_dir: str = "logs/supermimic_velocity_ppo_style"
  experiment_name: str = "g1_velocity_ppo_style"
  resume: str | None = None
  """Run directory to continue from (keeps that run's reward unless
  ``--override-reward``)."""
  override_reward: bool = False
  reward: VelocityPPORewardCfg = field(default_factory=VelocityPPORewardCfg)
  sm: SuperMimicVelocityPPOCfg = field(default_factory=unitree_g1_velocity_ppo_cfg)


def resolve_reward(args: TrainVelocityPPOStyleArgs) -> VelocityPPORewardCfg:
  reward = args.reward
  if args.resume is not None:
    resumed = load_velocity_cfg(args.resume, "cpu", expected_task="velocity_ppo_style")
  if args.resume is not None and not args.override_reward:
    saved = reward_cfg_from_checkpoint(resumed)
    if saved != reward:
      print(
        "[INFO] Resuming with the reward stored in the checkpoint; --reward.* is "
        "ignored (pass --override-reward to change it).",
        flush=True,
      )
    reward = saved  # type: ignore[assignment]
  return reward


def main() -> None:
  args = tyro.cli(TrainVelocityPPOStyleArgs)
  configure_torch_backends()
  reward = resolve_reward(args)
  switch = (
    int(args.curriculum_switch_fraction * args.sm.num_iterations)
    if args.curriculum_switch_fraction >= 0
    else None
  )
  env_cfg = unitree_g1_velocity_ppo_env_cfg(
    num_envs=args.num_envs,
    curriculum_switch_step=switch,
    heading_command=args.heading_command,
    pushes=args.pushes,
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
  final_x = PPO_FINAL_LIN_VEL_X if switch is not None else env_cfg.commands["twist"].ranges.lin_vel_x
  final_y = PPO_FINAL_LIN_VEL_Y if switch is not None else env_cfg.commands["twist"].ranges.lin_vel_y
  cfg.extra = {
    **cfg.extra,
    "task": "velocity_ppo_style",
    "num_envs": args.num_envs,
    "lin_vel_x": list(final_x),
    "lin_vel_y": list(final_y),
    "ang_vel_z": list(PPO_ANG_VEL_Z),
    "rel_standing_envs": 0.05,
    "curriculum_switch_step": switch,
    "heading_command": args.heading_command,
    "pushes": args.pushes,
    "reward": asdict(reward),
  }
  cfg.lr_decay_iters = min(cfg.lr_decay_iters, cfg.num_iterations)
  print(f"[INFO] Logging to {Path(cfg.log_dir) / cfg.experiment_name}", flush=True)

  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  trainer = SuperMimicVelocityPPOTrainer(env, cfg, log_dir=cfg.log_dir)
  if args.resume is not None:
    trainer.load(args.resume)
    # The curriculum reads the env step counter; one env step per iteration.
    env.common_step_counter = int(trainer.iteration)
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
