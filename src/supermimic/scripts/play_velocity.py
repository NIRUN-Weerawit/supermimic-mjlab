"""Drive a trained velocity policy interactively (``supermimic-play-velocity``).

Opens the mjlab viewer on the velocity env and steers the robot with a live
``[vx, vy, ωz]`` command (heading frame, m/s and rad/s)::

    supermimic-play-velocity --checkpoint logs/supermimic_velocity/g1_velocity/<run>

Viewers
-------
``native`` (MuJoCo window, default when a display is available) — keys:

=====================  ==================================
Up / Down, KP8 / KP2   forward speed  vx  ± step
KP4 / KP6              sideways speed vy  ± step (+ = left)
Page Up / Page Down,   turn rate      ωz  ± step (+ = left)
KP7 / KP9
Home, KP5, Backspace   zero command (stand)
Enter                  reset   ·  Space  pause  ·  - / =  speed
=====================  ==================================

Most letter and number keys are MuJoCo's own render toggles, so the command
keys live on the arrows / paging block and the numeric keypad.

``viser`` (browser, default when headless) — open the printed URL, then in
*Commands → Twist* tick **Enable** and drag the ``lin_vel_x`` / ``lin_vel_y`` /
``ang_vel_z`` sliders.  While the sliders are disabled the robot follows
``--command``.

The command is clamped to the ranges the policy was trained on (stored in the
checkpoint).  ``--random-commands`` instead resamples commands every 3-8 s as
in training.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import tyro

from supermimic.config.g1.velocity_env_cfgs import VELOCITY_COMMAND_NAME
from supermimic.runners.velocity_policy import (
  VelocityPolicy,
  build_velocity_trainer,
  command_ranges,
  load_velocity_cfg,
  make_velocity_env_cfg,
  resolve_run_dir,
)

ViewerChoice = Literal["auto", "native", "viser"]


@dataclass
class PlayVelocityArgs:
  checkpoint: str
  """Run directory (or any ``*.pt`` inside it)."""
  command: tuple[float, float, float] = (0.0, 0.0, 0.0)
  """Initial ``vx vy wz`` command."""
  random_commands: bool = False
  """Resample commands from the training distribution instead of steering."""
  step: tuple[float, float, float] = (0.1, 0.1, 0.1)
  """Keyboard increment for ``vx vy wz``."""
  num_envs: int = 1
  viewer: ViewerChoice = "auto"
  viser_port: int | None = None
  device: str = "cuda:0"
  no_terminations: bool = False
  """Keep the robot alive after a fall (no auto-reset)."""


class CommandKeys:
  """Native-viewer key handler that edits the policy's manual command."""

  def __init__(
    self,
    policy: VelocityPolicy,
    ranges: dict[str, tuple[float, float]],
    step: tuple[float, float, float],
  ) -> None:
    from mjlab.viewer.native import keys as k

    self.policy = policy
    self.low = [ranges["lin_vel_x"][0], ranges["lin_vel_y"][0], ranges["ang_vel_z"][0]]
    self.high = [ranges["lin_vel_x"][1], ranges["lin_vel_y"][1], ranges["ang_vel_z"][1]]
    sx, sy, sw = step
    self.bindings: dict[int, tuple[int, float] | None] = {
      k.KEY_UP: (0, sx),
      k.KEY_KP_8: (0, sx),
      k.KEY_DOWN: (0, -sx),
      k.KEY_KP_2: (0, -sx),
      k.KEY_KP_4: (1, sy),
      k.KEY_KP_6: (1, -sy),
      k.KEY_PAGE_UP: (2, sw),
      k.KEY_KP_7: (2, sw),
      k.KEY_PAGE_DOWN: (2, -sw),
      k.KEY_KP_9: (2, -sw),
      k.KEY_HOME: None,
      k.KEY_KP_5: None,
      k.KEY_BACKSPACE: None,
    }

  def __call__(self, key: int) -> None:
    if key not in self.bindings:
      return
    binding = self.bindings[key]
    command = list(self.policy.manual_command or (0.0, 0.0, 0.0))
    if binding is None:
      command = [0.0, 0.0, 0.0]
    else:
      axis, delta = binding
      value = round(command[axis] + delta, 3)
      command[axis] = min(self.high[axis], max(self.low[axis], value))
    self.policy.set_command(*command)
    print(
      f"[CMD] vx={command[0]:+.2f} m/s  vy={command[1]:+.2f} m/s  "
      f"wz={command[2]:+.2f} rad/s",
      flush=True,
    )


def clamp_command(
  command: tuple[float, float, float], ranges: dict[str, tuple[float, float]]
) -> tuple[float, float, float]:
  keys = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
  clamped = tuple(
    min(ranges[key][1], max(ranges[key][0], float(v)))
    for key, v in zip(keys, command)
  )
  if clamped != tuple(float(v) for v in command):
    print(f"[WARN] --command {command} clamped to the training ranges: {clamped}")
  return clamped  # type: ignore[return-value]


def main() -> None:
  args = tyro.cli(PlayVelocityArgs)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.utils.torch import configure_torch_backends
  from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

  configure_torch_backends()
  run_dir = resolve_run_dir(args.checkpoint)
  cfg = load_velocity_cfg(run_dir, args.device)
  ranges = command_ranges(cfg)
  env_cfg = make_velocity_env_cfg(
    cfg,
    num_envs=args.num_envs,
    play=True,
    ranges=ranges,
    rel_standing_envs=None if args.random_commands else 0.0,
    random_commands=args.random_commands,
  )
  full_terminations = dict(env_cfg.terminations)
  if args.no_terminations:
    env_cfg.terminations = {
      k: v for k, v in env_cfg.terminations.items() if k not in ("fall", "fell_over")
    }
  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  # The trainer reads the fall thresholds from env.cfg; show it the full set
  # while it is built, then restore the env's own (fall-free) config.
  kept = env.cfg.terminations
  env.cfg.terminations = full_terminations
  try:
    trainer = build_velocity_trainer(env, run_dir, cfg)
  finally:
    env.cfg.terminations = kept
  manual = None if args.random_commands else clamp_command(args.command, ranges)
  policy = VelocityPolicy(trainer, manual_command=manual)
  print(
    f"[INFO] Loaded {run_dir} (iteration {trainer.iteration}, "
    f"actor obs: {trainer.actor_obs_mode}).  Command ranges: {ranges}",
    flush=True,
  )

  resolved = args.viewer
  if resolved == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved = "native" if has_display else "viser"
  try:
    if resolved == "native":
      keys = None if args.random_commands else CommandKeys(policy, ranges, args.step)
      if keys is not None:
        print(
          "[INFO] Keys: Up/Down vx, KP4/KP6 vy, PgUp/PgDn wz, Home stop "
          "(see --help).",
          flush=True,
        )
      NativeMujocoViewer(env, policy, key_callback=keys).run()
    else:
      server = None
      if args.viser_port is not None:
        import viser

        server = viser.ViserServer(port=args.viser_port, label="supermimic-velocity")
      viewer = ViserPlayViewer(env, policy, viser_server=server)
      term = env.command_manager.get_term(VELOCITY_COMMAND_NAME)

      def sliders_enabled() -> bool:
        enabled = getattr(term, "_joystick_enabled", None)
        return bool(enabled is not None and enabled.value)

      policy.skip_manual = sliders_enabled
      viewer.run()
  finally:
    trainer.close()
    env.close()


if __name__ == "__main__":
  main()
