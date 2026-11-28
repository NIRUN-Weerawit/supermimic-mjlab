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


def load_velocity_cfg(run_dir: str | Path, device: str) -> SuperMimicVelocityCfg:
  """The training cfg saved with the checkpoint, set up for inference."""
  saved = torch.load(
    resolve_run_dir(run_dir) / "world_model.pt", map_location="cpu", weights_only=False
  )
  if saved["cfg"].get("extra", {}).get("task") not in (None, "velocity"):
    raise ValueError("This checkpoint was not trained on the velocity task.")
  # Checkpoints written by other checkouts may carry extra (motion-only)
  # fields; keep the ones this cfg knows and report the rest.
  known = {f.name for f in dataclasses.fields(SuperMimicVelocityCfg)}
  dropped = sorted(set(saved["cfg"]) - known)
  if dropped:
    print(f"[INFO] Ignoring checkpoint cfg fields unknown to this code: {dropped}")
  cfg = SuperMimicVelocityCfg(**{k: v for k, v in saved["cfg"].items() if k in known})
  cfg.device = device
  cfg.use_cuda_graph = False
  cfg.compile = False
  cfg.compile_world_model = False
  return cfg


def command_ranges(cfg: SuperMimicVelocityCfg) -> dict[str, tuple[float, float]]:
  """The command ranges the policy was trained on (from ``cfg.extra``)."""
  extra = cfg.extra or {}
  return {
    key: tuple(float(v) for v in extra.get(key, default))  # type: ignore[misc]
    for key, default in FALLBACK_RANGES.items()
  }


def reward_cfg_from_checkpoint(cfg: SuperMimicVelocityCfg) -> VelocityRewardCfg:
  """The reward the checkpoint was trained with.

  Checkpoints from before the shaping terms existed record no reward and were
  trained on Table A.6 alone, so they get :meth:`VelocityRewardCfg.table_a6`.
  """
  saved = (cfg.extra or {}).get("reward")
  if saved is None:
    return VelocityRewardCfg.table_a6()
  known = {f.name for f in dataclasses.fields(VelocityRewardCfg)}
  values = {}
  for key, value in saved.items():
    if key not in known:
      continue
    # JSON / torch round-trips turn tuples into lists; the cfg is frozen and
    # compared by value, so restore the tuple types.
    if isinstance(value, list):
      value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
    values[key] = value
  return VelocityRewardCfg(**values)


def build_velocity_trainer(
  env: ManagerBasedRlEnv,
  run_dir: str | Path,
  cfg: SuperMimicVelocityCfg,
  *,
  log_dir: str = "/tmp/supermimic_velocity_runner",
) -> SuperMimicVelocityTrainer:
  """Rebuild the trainer around ``env`` and load the checkpoint weights."""
  trainer = SuperMimicVelocityTrainer(env, cfg, log_dir=log_dir)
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
    command = trainer.current_command().clone()
    action = self.actor.act(actor_obs, command)
    trainer.last_action = action
    return action
