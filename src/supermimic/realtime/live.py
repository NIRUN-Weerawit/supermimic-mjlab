"""Live teleoperation glue: PICO frames in, one SuperMimic goal per control step.

``LiveReference`` owns the per-step reference pipeline::

  frames (any time) --ingest--> retarget -> SampleInterpolator (producer clock)
  control step     --step-->    query at  now - clock_offset - jitter_margin
                                -> ReferenceBuffer -> actor goal (640)

Timing.  ``now`` is the consumer's control clock (simulation time in the sim
runner, a monotonic wall clock on hardware).  Each sample's arrival fixes an
estimate of ``consumer - producer`` (minimum over arrivals = fastest
delivery); querying ``jitter_margin`` behind that keeps the reference
interpolating between real samples instead of holding the newest one when
delivery jitters.  Because the offset is a running minimum, a control clock
that falls behind the stream (slow viewer, paused sim) re-anchors itself on
the next arrival: the robot jumps to the operator's current pose instead of
replaying the backlog.  The reference time never steps backwards.

States.  Before the first frame arrives the goal is a standing pose at the
robot's own heading (``standby``).  On the first frame the operator heading
is aligned to the robot's (``ReferenceBuffer.align_heading``); call
``realign`` to re-centre later.  When the stream stops the interpolator holds
the newest frame and ``staleness`` grows -- callers decide what to do.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from .goal import GoalWindowCfg, ReferenceBuffer, ReferenceFrame, quat_yaw, yaw_quat
from .retarget import SmplToG1Retargeter
from .smpl import SmplFrame
from .stream import RecordingSource, SampleInterpolator, ZmqPoseSubscriber


class FrameSource(Protocol):
  def poll(self, now: float) -> list[SmplFrame]:
    """Frames that became available by consumer time ``now``, oldest first."""
    ...


class ZmqSource:
  """The PICO streamer (GR00T/SONIC ``pico_manager_thread_server.py``)."""

  def __init__(self, endpoint: str = "tcp://localhost:5556", topic: str = "pose"):
    self._sub = ZmqPoseSubscriber(endpoint, topic)

  def poll(self, now: float) -> list[SmplFrame]:
    del now
    return self._sub.poll()

  @property
  def controls(self) -> list[dict[str, float]]:
    """Controller state of each message drained by the last ``poll``."""
    return self._sub.controls

  def close(self) -> None:
    self._sub.close()


class ReplaySource:
  """Release a recorded episode on the consumer clock, as if it were live.

  Frames are delivered when ``now - start >= (t_frame - t_first) / speed``,
  with ``start`` fixed by the first ``poll`` (plus ``delay``).  ``loop``
  restarts the episode with a fresh, later timeline.
  """

  def __init__(
    self,
    path: str | Path,
    speed: float = 1.0,
    delay: float = 0.0,
    loop: bool = False,
  ) -> None:
    self.frames = list(RecordingSource(path))
    if not self.frames:
      raise ValueError(f"{path} has no frames.")
    self.speed = speed
    self.delay = delay
    self.loop = loop
    self._start: float | None = None
    self._next = 0
    self._t0 = self.frames[0].timestamp
    self._span = self.frames[-1].timestamp - self._t0
    self._lap = 0

  @property
  def finished(self) -> bool:
    return not self.loop and self._next >= len(self.frames)

  def poll(self, now: float) -> list[SmplFrame]:
    if self._start is None:
      self._start = now + self.delay
    out: list[SmplFrame] = []
    while True:
      if self._next >= len(self.frames):
        if not self.loop:
          return out
        self._next = 0
        self._lap += 1
      frame = self.frames[self._next]
      # Each lap is shifted one span (+1 frame) later on the producer clock.
      shift = self._lap * (self._span + 0.02)
      t = frame.timestamp - self._t0 + shift
      if now - self._start < t / self.speed:
        return out
      out.append(
        SmplFrame(
          timestamp=frame.timestamp + shift,
          smpl_pose=frame.smpl_pose,
          body_quat_w=frame.body_quat_w,
          smpl_joints=frame.smpl_joints,
          pelvis_pos_w=frame.pelvis_pos_w,
          frame_index=None
          if frame.frame_index is None
          else frame.frame_index + self._lap * len(self.frames),
        )
      )
      self._next += 1


@dataclass
class LiveReferenceCfg:
  window: GoalWindowCfg = field(default_factory=GoalWindowCfg)
  jitter_margin: float = 0.06
  """Seconds behind the fastest observed delivery the reference is sampled."""


class LiveReference:
  """Retarget incoming frames and assemble the goal for each control step."""

  def __init__(
    self,
    joint_names: Sequence[str],
    default_joint_pos: np.ndarray,
    cfg: LiveReferenceCfg | None = None,
    retargeter: SmplToG1Retargeter | None = None,
  ) -> None:
    self.cfg = cfg or LiveReferenceCfg()
    self.retargeter = retargeter or SmplToG1Retargeter()
    missing = [n for n in joint_names if n not in self.retargeter.joint_names]
    if missing:
      raise ValueError(f"Retargeter has no joints {missing}.")
    # Retargeter solutions are in MJCF order; the policy wants ``joint_names``.
    self._order = np.array([self.retargeter.joint_names.index(n) for n in joint_names])
    self.num_joints = len(joint_names)
    self.default_joint_pos = np.asarray(default_joint_pos, dtype=np.float64)
    self.interp = SampleInterpolator(max_samples=512)
    self.buffer = ReferenceBuffer(self.num_joints, self.cfg.window)
    self._standby = ReferenceBuffer(self.num_joints, self.cfg.window)
    self._engaged = False
    self._needs_align = False
    self._last_arrival: float | None = None
    self._query_t: float | None = None
    self.frames_in = 0
    self.staleness = 0.0
    """Consumer seconds since the last frame arrived (0 before any frame)."""

  @property
  def engaged(self) -> bool:
    return self._engaged

  def ingest(self, frames: Iterable[SmplFrame], now: float) -> int:
    n = 0
    for frame in frames:
      q = self.retargeter.solve(frame)[self._order]
      self.interp.push(
        frame.timestamp, q, frame.body_quat_w, frame.pelvis_pos_w, received_at=now
      )
      self._last_arrival = now
      n += 1
    self.frames_in += n
    if n and not self._engaged:
      self._engaged = True
      self._needs_align = True
      self.buffer.clear()
    return n

  def realign(self) -> None:
    """Re-centre the operator heading on the robot's at the next step."""
    self._needs_align = True

  def _producer_time(self, now: float) -> float:
    offset = self.interp.clock_offset
    assert offset is not None and self.interp.newest_time is not None
    t = now - offset - self.cfg.jitter_margin
    if self._query_t is not None:
      t = max(t, self._query_t)  # never step the reference backwards
    self._query_t = t
    return t

  def step(
    self,
    now: float,
    robot_root_quat: np.ndarray,
    device: str | torch.device = "cpu",
  ) -> torch.Tensor:
    """Advance one control step; return the ``(1, goal_dim)`` actor goal."""
    robot_root_quat = np.asarray(robot_root_quat, dtype=np.float64)
    if not self._engaged:
      heading = yaw_quat(quat_yaw(robot_root_quat))
      self._standby.push(ReferenceFrame(self.default_joint_pos, heading))
      return self._standby.goal(robot_root_quat)[1].to(device)
    q, quat, pos, _ = self.interp.query(self._producer_time(now))
    self.buffer.push(ReferenceFrame(q, quat, pos))
    if self._needs_align:
      self.buffer.align_heading(robot_root_quat)
      self._needs_align = False
    assert self._last_arrival is not None
    self.staleness = now - self._last_arrival
    # Assemble on the CPU (tiny tensors) and copy once: ~0.4 ms vs ~10 ms.
    return self.buffer.goal(robot_root_quat)[1].to(device)


def resolve_joint_pos(
  joint_names: Sequence[str], pattern_values: dict[str, float]
) -> np.ndarray:
  """Expand an mjlab ``{regex: value}`` joint map into ``joint_names`` order."""
  import re

  out = np.zeros(len(joint_names))
  for i, name in enumerate(joint_names):
    for pattern, value in pattern_values.items():
      if re.fullmatch(pattern, name):
        out[i] = value
        break
  return out
