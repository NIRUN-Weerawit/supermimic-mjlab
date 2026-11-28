"""Drive a simulated G1 with a SuperMimic policy from a live PICO stream.

Pipeline per 50 Hz control step::

  PICO streamer (ZMQ) or recorded episode
    -> SmplToG1Retargeter -> SampleInterpolator -> ReferenceBuffer
    -> actor goal --+
  sim state -> obs -+-> actor -> joint targets -> MuJoCo (mjlab env)

The env tracks a one-frame standing clip that only provides the start pose;
the motion command's goal is replaced by the live one, and the tracking
terminations are replaced by fall checks (pelvis height, tilt) that reset the
robot to standing.  Before the first frame arrives the robot is asked to
stand; on the first frame the operator's heading is aligned to the robot's.

The goal window follows the checkpoint: a ``goal_mode="causal"`` policy gets
frames t-45..t; a lookahead policy gets its window ``--delay-steps`` behind
the newest frame (45 = full window, 0.9 s behind the operator; 0 = no added
delay, every future slot repeats the newest frame).

Examples::

  # Live, native viewer (start the PICO streamer first; needs ``pip install pyzmq``)
  python tools/live_teleop_sim.py --checkpoint logs/supermimic/<run> \\
    --source zmq --endpoint tcp://<pico-pc>:5556

  # Headless check with a recorded episode, written to a video
  python tools/live_teleop_sim.py --checkpoint logs/supermimic/<run> \\
    --source replay --replay ../emotional_gestures_raw/run_1/<episode>.npz \\
    --viewer video --video /tmp/live.mp4
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as env_mdp
from mjlab.envs.mdp.dr import geom_friction
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.torch import configure_torch_backends

from supermimic.algo.config import SuperMimicCfg
from supermimic.algo.trainer import SuperMimicTrainer
from supermimic.config.g1.env_cfgs import unitree_g1_supermimic_env_cfg
from supermimic.mdp.commands import MotionLibraryCommandCfg
from supermimic.realtime.goal import GoalWindowCfg
from supermimic.realtime.live import (
  FrameSource,
  LiveReference,
  LiveReferenceCfg,
  ReplaySource,
  ZmqSource,
  resolve_joint_pos,
)
from supermimic.realtime.motion import write_motion
from supermimic.realtime.retarget import SmplToG1Retargeter


@dataclass
class Args:
  checkpoint: str
  """Run directory (``config.json`` + ``actor.pt`` ...) or legacy checkpoint file."""
  source: Literal["zmq", "replay"] = "zmq"
  endpoint: str = "tcp://localhost:5556"
  """ZMQ address of the PICO streamer's PUB socket."""
  replay: str | None = None
  """Recorded episode (``*.npz``) for ``--source replay``."""
  replay_speed: float = 1.0
  replay_delay: float = 1.0
  """Seconds of standing before the recording starts."""
  replay_loop: bool = False
  viewer: Literal["auto", "native", "viser", "video"] = "auto"
  video: str = "live_teleop.mp4"
  width: int = 960
  height: int = 720
  distance: float = 3.0
  video_seconds: float | None = None
  """Video length; default = replay length + 2 s (required for zmq)."""
  delay_steps: int | None = None
  """Lookahead checkpoints only (default: full window, 45 = 0.9 s)."""
  jitter_margin: float = 0.06
  """Seconds the reference trails the fastest delivery (absorbs network jitter)."""
  fall_height: float = 0.3
  device: str = "cuda:0"
  report: str | None = None
  """Optional JSON summary path."""
  trace: str | None = None
  """Optional ``.npz`` with per-step time, robot joints and target joints."""


def load_cfg(checkpoint: str, device: str) -> SuperMimicCfg:
  path = Path(checkpoint)
  if path.is_dir():
    cfg = SuperMimicCfg(**json.loads((path / "config.json").read_text()))
  else:
    cfg = SuperMimicCfg(**torch.load(path, map_location="cpu")["cfg"])
  cfg.device = device
  return cfg


def standing_clip(directory: Path, rt: SmplToG1Retargeter) -> Path:
  """One-second clip of the G1 default pose (the env's start/reset pose)."""
  default = resolve_joint_pos(rt.joint_names, get_g1_robot_cfg().init_state.joint_pos)
  frames = 50
  path = directory / "standing.npz"
  write_motion(
    path, rt, np.tile(default, (frames, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1))
  )
  return path


def build_env(args: Args, clip: Path, render: bool) -> ManagerBasedRlEnv:
  env_cfg = unitree_g1_supermimic_env_cfg([str(clip)], num_envs=1, play=True)
  env_cfg.viewer.width = args.width
  env_cfg.viewer.height = args.height
  env_cfg.viewer.distance = args.distance
  command_cfg = env_cfg.commands["motion"]
  assert isinstance(command_cfg, MotionLibraryCommandCfg)
  command_cfg.sampling_mode = "start"
  command_cfg.pose_range = {}
  command_cfg.velocity_range = {}
  command_cfg.joint_position_range = (0.0, 0.0)
  # Clean sim (as in evaluate.py): no domain randomization, foot friction 1.0.
  env_cfg.events = {
    "friction": EventTermCfg(
      mode="reset",
      func=geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", geom_names=r"^(left|right)_foot[1-7]_collision$"
        ),
        "operation": "abs",
        "ranges": (1.0, 1.0),
        "shared_random": True,
      },
    )
  }
  # The command tracks the standing clip, so its tracking terminations would
  # fire on any live motion; reset on falls only.
  env_cfg.terminations = {
    "fall_height": TerminationTermCfg(
      func=env_mdp.root_height_below_minimum,
      params={"minimum_height": args.fall_height},
    ),
    "fall_tilt": TerminationTermCfg(
      func=env_mdp.bad_orientation, params={"limit_angle": 1.2}
    ),
  }
  env_cfg.auto_reset = True
  return ManagerBasedRlEnv(
    env_cfg, device=args.device, render_mode="rgb_array" if render else None
  )


class LivePolicy:
  """``policy(obs) -> action`` for mjlab viewers, fed by a live frame source."""

  def __init__(
    self, trainer: SuperMimicTrainer, live: LiveReference, source: FrameSource
  ) -> None:
    self.trainer = trainer
    self.live = live
    self.source = source
    self.env = trainer.env
    self.robot = self.env.scene["robot"]
    self.actor = trainer.actor_critic
    self.actor.eval()
    self.current_slot = -1 if live.cfg.window.mode == "causal" else 0
    self.steps = 0
    self.falls = 0
    self._first = True
    self._err_sum = 0.0
    self._err_n = 0
    self._targets: list[np.ndarray] = []
    self.trace: dict[str, list] = {"t": [], "q": [], "target": []}
    self._last_print = time.monotonic()
    self.stale_max = 0.0

  @property
  def now(self) -> float:
    """Control clock: simulated time (tracks wall time when the viewer runs 1x)."""
    return self.steps * self.env.step_dt

  def reset(self) -> None:
    self._first = True
    self.trainer.last_action.zero_()

  @torch.no_grad()
  def __call__(self, obs) -> torch.Tensor:
    del obs
    trainer = self.trainer
    now = self.now
    self.live.ingest(self.source.poll(now), now)

    reset = self._first or bool(self.env.reset_buf[0])
    if reset and not self._first:
      self.falls += 1
    state = trainer.extractor.state()
    obs_t = trainer.observation(state)
    if reset:
      trainer.last_action.zero_()
      trainer.history[:] = obs_t[:, None, :].expand_as(trainer.history)
      if self.live.engaged:
        self.live.realign()
      self._first = False
    else:
      trainer.history = trainer.push_history(trainer.history, obs_t)

    root_quat = self.robot.data.root_link_quat_w[0].cpu().numpy()
    goal = self.live.step(now, root_quat, device=trainer.device)
    action = self.actor.act(trainer.history, goal)
    trainer.last_action = action

    if self.live.engaged:
      target = self.live.buffer.window()["joint_pos"][self.current_slot]
      q = self.robot.data.joint_pos[0].cpu().numpy()
      self._err_sum += float(np.abs(q - target).mean())
      self._err_n += 1
      self._targets.append(target)
      self.trace["t"].append(now)
      self.trace["q"].append(q)
      self.trace["target"].append(target)
      self.stale_max = max(self.stale_max, self.live.staleness)
    self.steps += 1
    self._maybe_print()
    return action

  def summary(self) -> dict:
    return {
      "steps": self.steps,
      "sim_seconds": self.now,
      "frames_in": self.live.frames_in,
      "engaged": self.live.engaged,
      "falls": self.falls,
      "max_staleness_s": self.stale_max,
      "mean_abs_joint_error_rad": self._err_sum / max(self._err_n, 1),
      # Scale for the error above: how far the reference itself moves.
      "reference_motion_rad": float(
        np.abs(np.stack(self._targets) - np.mean(self._targets, axis=0)).mean()
      )
      if self._targets
      else 0.0,
    }

  def _maybe_print(self) -> None:
    t = time.monotonic()
    if t - self._last_print < 2.0:
      return
    self._last_print = t
    s = self.summary()
    status = "LIVE" if s["engaged"] else "waiting for stream"
    print(
      f"[{status}] t={s['sim_seconds']:.1f}s frames={s['frames_in']} "
      f"stale={self.live.staleness:.2f}s joint_err={s['mean_abs_joint_error_rad']:.3f} "
      f"falls={s['falls']}",
      flush=True,
    )


def main() -> None:
  args = tyro.cli(Args)
  configure_torch_backends()
  cfg = load_cfg(args.checkpoint, args.device)
  window_cfg = GoalWindowCfg.from_supermimic(
    cfg, **({} if args.delay_steps is None else {"delay_steps": args.delay_steps})
  )
  print(
    f"[INFO] goal window: mode={window_cfg.mode} frames={window_cfg.num_frames} "
    f"stride={window_cfg.stride}"
    + (f" delay={window_cfg.delay_steps}" if window_cfg.mode == "lookahead" else ""),
    flush=True,
  )

  if args.source == "replay":
    if args.replay is None:
      raise SystemExit("--source replay needs --replay <episode.npz>")
    source: FrameSource = ReplaySource(
      args.replay, args.replay_speed, args.replay_delay, args.replay_loop
    )
  else:
    source = ZmqSource(args.endpoint)

  viewer = args.viewer
  if viewer == "auto":
    import os

    viewer = "native" if os.environ.get("DISPLAY") else "viser"

  rt = SmplToG1Retargeter()
  with tempfile.TemporaryDirectory() as tmp:
    env = build_env(args, standing_clip(Path(tmp), rt), render=viewer == "video")
    trainer = SuperMimicTrainer(env, cfg, log_dir=tmp)
    trainer.load(args.checkpoint)
    trainer.initialize()
    robot = env.scene["robot"]
    live = LiveReference(
      robot.joint_names,
      trainer.spec.default_joint_pos.cpu().numpy(),
      LiveReferenceCfg(window_cfg, args.jitter_margin),
      retargeter=rt,
    )
    policy = LivePolicy(trainer, live, source)

    try:
      if viewer == "video":
        run_video(args, env, policy, source)
      elif viewer == "native":
        from mjlab.viewer import NativeMujocoViewer

        NativeMujocoViewer(env, policy).run()
      else:
        from mjlab.viewer import ViserPlayViewer

        ViserPlayViewer(env, policy).run()
    finally:
      summary = policy.summary()
      print(json.dumps(summary, indent=2), flush=True)
      if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(summary, indent=2))
      if args.trace and policy.trace["t"]:
        np.savez(
          args.trace,
          joint_names=np.array(robot.joint_names),
          **{k: np.asarray(v) for k, v in policy.trace.items()},
        )
      if isinstance(source, ZmqSource):
        source.close()


def run_video(args: Args, env, policy: LivePolicy, source: FrameSource) -> None:
  import mediapy as media

  if args.video_seconds is not None:
    seconds = args.video_seconds
  elif isinstance(source, ReplaySource) and not source.loop:
    seconds = args.replay_delay + source._span / source.speed + 2.0
  else:
    raise SystemExit("--video-seconds is required for this source.")
  steps = round(seconds / env.step_dt)
  frames = []
  for _ in range(steps):
    with torch.no_grad():
      env.step(policy(None))
    frame = env.render()
    if frame is not None:
      frames.append(frame)
  Path(args.video).parent.mkdir(parents=True, exist_ok=True)
  media.write_video(args.video, frames, fps=round(1.0 / env.step_dt))
  print(f"[INFO] wrote {args.video} ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
  main()
