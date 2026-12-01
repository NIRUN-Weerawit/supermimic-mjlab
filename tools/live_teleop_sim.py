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

A translucent ghost shows the live reference: ``--ghost target`` (default)
is the frame the policy is tracking right now, ``--ghost operator`` the newest
streamed frame (they differ for a delayed lookahead window).  It walks the
operator's scaled world path, anchored to the robot on engage and after a
fall; press trigger + A on the PICO controller to re-anchor it at the robot's
current root (needs the streamer that publishes button states).  Heading
comes from the aligned stream.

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

import copy
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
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
from supermimic.realtime.goal import GoalWindowCfg, quat_yaw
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
from supermimic.realtime.stream import ComboDetector
from supermimic.realtime.world import LiveWorldRoot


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
  ghost: Literal["target", "operator", "off"] = "target"
  """Reference ghost: the tracked window slot, the newest frame, or none."""
  ghost_offset: float = 0.0
  """Shift the ghost this many metres to the robot's left (0 = overlaid)."""
  ghost_world: bool = True
  """Place the ghost on the operator's scaled world path and height (anchored
  to the robot on engage and after a fall); off = ride on the robot's root."""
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
  # Training rewards are never read here and cost ~25 ms per step.
  env_cfg.rewards = {}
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
    self._win_err = [0.0, 0]  # since the last status line
    self._targets: list[np.ndarray] = []
    self.trace: dict[str, list] = {"t": [], "q": [], "target": []}
    self._last_print = time.monotonic()
    self.stale_max = 0.0
    # World root of the reference (scaled operator path + floor-relative height).
    self.world = LiveWorldRoot(live.retargeter, dt=self.env.step_dt)
    self._anchor_pending = True
    self.ref_root: np.ndarray | None = None
    """Reference root for the tracked slot; None if the stream has no position."""
    self._xy_err = [0.0, 0]
    self._win_xy = [0.0, 0]
    # Trigger + A on the PICO controller: put the ghost back on the robot.
    self.recenter = ComboDetector("a_button")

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
    frames = self.source.poll(now)
    self.live.ingest(frames, now)
    if self.recenter.update(getattr(self.source, "controls", [])):
      self.recenter_ghost()
    if frames and self.world.scale is None and self.world.set_scale(frames):
      print(f"[INFO] operator scale (G1/human leg): {self.world.scale:.3f}", flush=True)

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
      self._anchor_pending = True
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
      err = float(np.abs(q - target).mean())
      self._err_sum += err
      self._err_n += 1
      self._win_err[0] += err
      self._win_err[1] += 1
      self._targets.append(target)
      self.trace["t"].append(now)
      self.trace["q"].append(q)
      self.trace["target"].append(target)
      self.stale_max = max(self.stale_max, self.live.staleness)
      self._update_world_root()
    self.steps += 1
    self._maybe_print()
    return action

  def recenter_ghost(self) -> None:
    """Re-anchor the reference path at the robot's current root position."""
    self._anchor_pending = True
    print("[INFO] trigger+A: ghost re-anchored to the robot", flush=True)

  def world_root(self, slot: int, update: bool = False) -> np.ndarray | None:
    """Reference root position for a goal-window slot (None without position)."""
    if not self.live.engaged or len(self.live.buffer) == 0 or not self.world.anchored:
      return None
    window = self.live.buffer.window()
    pelvis = window["anchor_pos_w"][slot]
    if not np.isfinite(pelvis).all():
      return None
    return self.world.root(
      pelvis, window["anchor_quat_w"][slot], window["joint_pos"][slot], update=update
    )

  def _update_world_root(self) -> None:
    window = self.live.buffer.window()
    pelvis = window["anchor_pos_w"][self.current_slot]
    if not np.isfinite(pelvis).all():
      self.ref_root = None
      return
    robot_xy = self.robot.data.root_link_pos_w[0, :2].cpu().numpy()
    if self._anchor_pending:
      self.world.anchor(pelvis, robot_xy)
      self._anchor_pending = False
    self.ref_root = self.world_root(self.current_slot, update=True)
    if self.ref_root is not None:
      err = float(np.linalg.norm(self.ref_root[:2] - robot_xy))
      self._xy_err[0] += err
      self._xy_err[1] += 1
      self._win_xy[0] += err
      self._win_xy[1] += 1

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
      "mean_root_xy_error_m": self._xy_err[0] / self._xy_err[1]
      if self._xy_err[1]
      else None,
      "operator_scale": self.world.scale,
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
    recent = self._win_err[0] / max(self._win_err[1], 1)
    self._win_err = [0.0, 0]
    xy = (
      f" root_xy_err={self._win_xy[0] / self._win_xy[1]:.2f}m" if self._win_xy[1] else ""
    )
    self._win_xy = [0.0, 0]
    hint = ""
    if s["engaged"] and self.live.staleness > 2.0:
      hint = "  <- no frames: is the streamer still in POSE mode?"
    print(
      f"[{status}] t={s['sim_seconds']:.1f}s frames={s['frames_in']} "
      f"stale={self.live.staleness:.2f}s joint_err={recent:.3f} (mean {s['mean_abs_joint_error_rad']:.3f})"
      f"{xy} falls={s['falls']}{hint}",
      flush=True,
    )


class LiveGhost:
  """Draw the live reference as a translucent robot (an env "visualizer").

  Registered in ``env.manager_visualizers``, so the native viewer, Viser and
  ``env.render()`` (video) all draw it through ``update_visualizers``.
  """

  COLOR = (0.35, 0.65, 1.0, 0.45)
  FEET = ("left_ankle_roll_link", "right_ankle_roll_link")

  def __init__(
    self,
    env,
    policy: LivePolicy,
    slot: int,
    lateral_offset: float = 0.0,
    world: bool = True,
  ) -> None:
    self.env = env
    self.policy = policy
    self.live = policy.live
    self.slot = slot
    self.lateral_offset = lateral_offset
    self.world = world
    self.robot = env.scene["robot"]
    model = copy.deepcopy(env.sim.mj_model)
    for g in range(model.ngeom):
      if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0:
        model.geom_rgba[g, 3] = 0.0  # hide collision geoms
      else:
        model.geom_rgba[g] = self.COLOR
    self.model = model
    self._data = mujoco.MjData(model)
    idx = self.robot.indexing
    self._free = idx.free_joint_q_adr.cpu().numpy()
    self._joints = idx.joint_q_adr.cpu().numpy()
    self._feet_robot = [self.robot.body_names.index(name) for name in self.FEET]
    # Scene bodies are entity-prefixed; map through the global body ids.
    body_ids = idx.body_ids.cpu().numpy()
    self._feet_mj = [int(body_ids[i]) for i in self._feet_robot]

  def qpos(self) -> np.ndarray | None:
    if not self.live.engaged or len(self.live.buffer) == 0:
      return None
    window = self.live.buffer.window()
    q = window["joint_pos"][self.slot]
    quat = window["anchor_quat_w"][self.slot]
    data = self.robot.data
    yaw = quat_yaw(data.root_link_quat_w[0].cpu().numpy())
    side = self.lateral_offset * np.array([-np.sin(yaw), np.cos(yaw)])
    world_root = None
    if self.world:
      p = self.policy
      world_root = (
        p.ref_root if self.slot == p.current_slot else p.world_root(self.slot)
      )

    qpos = np.zeros(self.model.nq)
    qpos[self._free[3:7]] = quat
    qpos[self._joints] = q
    if world_root is not None:
      # The operator's own (scaled) path and height in the robot's world.
      root = world_root.copy()
      root[:2] += side
      qpos[self._free[0:3]] = root
      return qpos
    # No streamed position: ride on the robot, lower foot level with its feet.
    root = data.root_link_pos_w[0].cpu().numpy().copy()
    root[:2] += side
    floor = float(data.body_link_pos_w[0, self._feet_robot, 2].min())
    qpos[self._free[0:3]] = root
    self._data.qpos[:] = qpos
    mujoco.mj_kinematics(self.model, self._data)
    qpos[self._free[2]] += floor - float(self._data.xpos[self._feet_mj, 2].min())
    return qpos

  def debug_vis(self, visualizer) -> None:
    qpos = self.qpos()
    if qpos is not None:
      visualizer.add_ghost_mesh(qpos, model=self.model, label="live_reference")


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
    if args.ghost != "off":
      slot = policy.current_slot if args.ghost == "target" else -1
      env.manager_visualizers["live_ghost"] = LiveGhost(
        env, policy, slot, args.ghost_offset, world=args.ghost_world
      )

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
  # A live stream runs on the wall clock: keep simulated time in step with it,
  # rendering every other step (25 fps) so a frame fits the 20 ms budget.
  pace = isinstance(source, ZmqSource)
  render_every = 2 if pace else 1
  start = time.perf_counter()
  frames = []
  for i in range(steps):
    if pace:
      delay = start + i * env.step_dt - time.perf_counter()
      if delay > 0:
        time.sleep(delay)
    with torch.no_grad():
      env.step(policy(None))
    if i % render_every:
      continue
    frame = env.render()
    if frame is not None:
      frames.append(frame)
  Path(args.video).parent.mkdir(parents=True, exist_ok=True)
  media.write_video(args.video, frames, fps=round(1.0 / (env.step_dt * render_every)))
  print(f"[INFO] wrote {args.video} ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
  main()
