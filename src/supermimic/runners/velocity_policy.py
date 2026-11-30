"""Load a trained velocity checkpoint and drive an mjlab env with it.

Shared by ``play_velocity`` (interactive viewer), ``evaluate_velocity`` and
``export_velocity_onnx``: one place rebuilds the trainer from the run
directory with compile / CUDA graphs disabled, loads the weights, and wraps
the deterministic actor as a viewer-compatible policy.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from supermimic.algo.velocity import VelocityRewardCfg
from supermimic.algo.velocity_trainer import (
  SuperMimicVelocityCfg,
  SuperMimicVelocityTrainer,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

VELOCITY_TASKS = ("velocity", "velocity_ppo_style")

#: Command ranges used when an old checkpoint does not record them.
FALLBACK_RANGES = {
  "lin_vel_x": (-1.0, 1.5),
  "lin_vel_y": (-0.5, 0.5),
  "ang_vel_z": (-1.0, 1.0),
}


def resolve_run_dir(path: str | Path) -> Path:
  """Accept the run directory or any of its ``*.pt`` files."""
  run_dir = Path(path).expanduser()
  if run_dir.is_file():
    run_dir = run_dir.parent
  if not (run_dir / "world_model.pt").is_file() or not (run_dir / "actor.pt").is_file():
    raise FileNotFoundError(
      f"{run_dir} is not a velocity run directory (needs world_model.pt and actor.pt)."
    )
  return run_dir


def load_velocity_cfg(
  run_dir: str | Path, device: str, *, expected_task: str | None = None
) -> SuperMimicVelocityCfg:
  """The training cfg saved with the checkpoint, set up for inference.

  ``expected_task`` makes a mismatch (e.g. resuming a PPO-style run with the
  plain velocity script) a clear error.
  """
  saved = torch.load(
    resolve_run_dir(run_dir) / "world_model.pt", map_location="cpu", weights_only=False
  )
  task = saved["cfg"].get("extra", {}).get("task") or "velocity"
  if task not in VELOCITY_TASKS:
    raise ValueError(f"This checkpoint was trained on {task!r}, not a velocity task.")
  if expected_task is not None and task != expected_task:
    raise ValueError(
      f"{run_dir} was trained on {task!r}, not {expected_task!r}; use the matching "
      "training script."
    )
  cfg_cls = _cfg_class(task)
  # Checkpoints written by other checkouts may carry extra (motion-only)
  # fields; keep the ones this cfg knows and report the rest.
  known = {f.name for f in dataclasses.fields(cfg_cls)}
  dropped = sorted(set(saved["cfg"]) - known)
  if dropped:
    print(f"[INFO] Ignoring checkpoint cfg fields unknown to this code: {dropped}")
  cfg = cfg_cls(**{k: v for k, v in saved["cfg"].items() if k in known})
  cfg.device = device
  cfg.use_cuda_graph = False
  cfg.compile = False
  cfg.compile_world_model = False
  return cfg


def checkpoint_task(cfg: SuperMimicVelocityCfg) -> str:
  """``"velocity"`` or ``"velocity_ppo_style"`` (from ``cfg.extra``)."""
  return (cfg.extra or {}).get("task") or "velocity"


def _cfg_class(task: str):
  if task == "velocity_ppo_style":
    from supermimic.algo.velocity_ppo_trainer import SuperMimicVelocityPPOCfg

    return SuperMimicVelocityPPOCfg
  return SuperMimicVelocityCfg


def _trainer_class(task: str):
  if task == "velocity_ppo_style":
    from supermimic.algo.velocity_ppo_trainer import SuperMimicVelocityPPOTrainer

    return SuperMimicVelocityPPOTrainer
  return SuperMimicVelocityTrainer


def _restore_frozen(cls, saved: dict):
  known = {f.name for f in dataclasses.fields(cls)}
  values = {}
  for key, value in saved.items():
    if key not in known:
      continue
    # JSON / torch round-trips turn tuples into lists; the cfg is frozen and
    # compared by value, so restore the tuple types.
    if isinstance(value, list):
      value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
    values[key] = value
  return cls(**values)


def command_ranges(cfg: SuperMimicVelocityCfg) -> dict[str, tuple[float, float]]:
  """The command ranges the policy was trained on (from ``cfg.extra``)."""
  extra = cfg.extra or {}
  return {
    key: tuple(float(v) for v in extra.get(key, default))  # type: ignore[misc]
    for key, default in FALLBACK_RANGES.items()
  }


def reward_cfg_from_checkpoint(cfg: SuperMimicVelocityCfg):
  """The reward the checkpoint was trained with.

  Plain velocity checkpoints from before the shaping terms existed record no
  reward and were trained on Table A.6 alone, so they get
  :meth:`VelocityRewardCfg.table_a6`.  PPO-style checkpoints return a
  :class:`~supermimic.algo.velocity_ppo.VelocityPPORewardCfg`.
  """
  saved = (cfg.extra or {}).get("reward")
  if checkpoint_task(cfg) == "velocity_ppo_style":
    from supermimic.algo.velocity_ppo import VelocityPPORewardCfg

    return VelocityPPORewardCfg() if saved is None else _restore_frozen(VelocityPPORewardCfg, saved)
  if saved is None:
    return VelocityRewardCfg.table_a6()
  return _restore_frozen(VelocityRewardCfg, saved)


def make_velocity_env_cfg(
  cfg: SuperMimicVelocityCfg,
  *,
  num_envs: int,
  play: bool = False,
  ranges: dict[str, tuple[float, float]] | None = None,
  rel_standing_envs: float | None = None,
  random_commands: bool = True,
):
  """The env a checkpoint was trained in, set up for play / evaluation.

  ``ranges`` defaults to the trained command box.  For the PPO-style task the
  pushes and the curriculum are off, and heading control stays on only while
  commands are sampled (``random_commands``); fixed or manual commands need
  ``ωz`` taken as given.
  """
  extra = cfg.extra or {}
  ranges = ranges or command_ranges(cfg)
  reward = reward_cfg_from_checkpoint(cfg)
  if checkpoint_task(cfg) == "velocity_ppo_style":
    from supermimic.config.g1.velocity_ppo_env_cfgs import (
      unitree_g1_velocity_ppo_env_cfg,
    )

    return unitree_g1_velocity_ppo_env_cfg(
      num_envs=num_envs,
      play=play,
      curriculum_switch_step=None,
      lin_vel_x=ranges["lin_vel_x"],
      lin_vel_y=ranges["lin_vel_y"],
      ang_vel_z=ranges["ang_vel_z"],
      heading_command=bool(extra.get("heading_command", True)) and random_commands,
      rel_standing_envs=float(
        extra.get("rel_standing_envs", 0.05) if rel_standing_envs is None else rel_standing_envs
      ),
      pushes=False,
      reward=reward,
    )
  from supermimic.config.g1.velocity_env_cfgs import unitree_g1_velocity_env_cfg

  return unitree_g1_velocity_env_cfg(
    num_envs=num_envs,
    play=play,
    rel_standing_envs=float(
      extra.get("rel_standing_envs", 0.1) if rel_standing_envs is None else rel_standing_envs
    ),
    reward=reward,
    **ranges,
  )


def build_velocity_trainer(
  env: ManagerBasedRlEnv,
  run_dir: str | Path,
  cfg: SuperMimicVelocityCfg,
  *,
  log_dir: str = "/tmp/supermimic_velocity_runner",
) -> SuperMimicVelocityTrainer:
  """Rebuild the trainer around ``env`` and load the checkpoint weights."""
  trainer = _trainer_class(checkpoint_task(cfg))(env, cfg, log_dir=log_dir)
  trainer.load(resolve_run_dir(run_dir))
  trainer.actor_critic.eval()
  return trainer


class VelocityPolicy:
  """Viewer policy: ``obs -> action`` with an optional manual command.

  When a manual command is set it is written into the env's velocity command
  term for every env before the actor runs, so the debug arrows, the reward
  and the actor all see the same command.  ``skip_manual`` lets a GUI control
  (the viser joystick sliders) take over while it is enabled.
  """

  def __init__(
    self,
    trainer: SuperMimicVelocityTrainer,
    *,
    manual_command: tuple[float, float, float] | None = None,
  ) -> None:
    self.trainer = trainer
    self.actor = trainer.actor_critic
    self.term = trainer.velocity_command
    self._manual: list[float] | None = (
      [float(v) for v in manual_command] if manual_command is not None else None
    )
    self.skip_manual = lambda: False

  @property
  def manual_command(self) -> tuple[float, float, float] | None:
    if self._manual is None:
      return None
    return (self._manual[0], self._manual[1], self._manual[2])

  def set_command(self, vx: float, vy: float, wz: float) -> None:
    # A plain list swap: safe to call from a viewer key-callback thread.
    self._manual = [float(vx), float(vy), float(wz)]

  def clear_command(self) -> None:
    self._manual = None

  @torch.no_grad()
  def __call__(self, obs: object) -> torch.Tensor:
    manual = self._manual
    if manual is not None and not self.skip_manual():
      self.term.vel_command_b[:] = torch.tensor(manual, device=self.trainer.device)
    trainer = self.trainer
    state = trainer.extractor.state()
    if trainer.actor_obs_mode == "proprio":
      # The env's (noise-free in play) proprio group is the deployable sensor.
      sensor = obs["proprio"] if isinstance(obs, dict) else None  # type: ignore[index]
      actor_obs = trainer.observation(state, sensor=sensor)
    else:
      actor_obs = trainer.observation(state)
    goal = trainer.policy_goal().clone()
    action = self.actor.act(actor_obs, goal)
    trainer.last_action = action
    return action
