"""PICO pose sources and timing.

``PoseMessageDecoder`` reads the wire format of the GR00T/SONIC PICO streamer
(``gear_sonic/utils/teleop/zmq/zmq_planner_sender.py: pack_pose_message``)::

    [topic bytes]["1280-byte JSON header, NUL padded"][field bytes ...]

Each "pose" message carries a sliding window of the last N frames (50 Hz grid
on the producer clock, ``frame_index`` increasing), so a subscriber that
misses a message recovers the frames from the next one.  Only frames newer
than the last seen ``frame_index`` are returned.

``SampleInterpolator`` turns irregular samples into values at any query time:
linear in joint space, slerp for orientation, held at the newest sample when
the query runs past it (a dropout freezes the reference instead of inventing
motion).  It also estimates the producer->consumer clock offset from the
fastest observed delivery.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .smpl import SmplFrame

HEADER_SIZE = 1280
_DTYPES = {
  "f32": np.float32,
  "f64": np.float64,
  "i32": np.int32,
  "i64": np.int64,
  "u8": np.uint8,
  "bool": np.bool_,
}


class PoseMessageDecoder:
  def __init__(self, topic: str = "pose") -> None:
    self.topic = topic.encode("utf-8")

  def decode(self, message: bytes) -> dict[str, np.ndarray]:
    if not message.startswith(self.topic):
      raise ValueError(f"Message does not start with topic {self.topic!r}.")
    body = message[len(self.topic) :]
    header = json.loads(body[:HEADER_SIZE].rstrip(b"\x00").decode("utf-8"))
    if header.get("endian", "le") != "le":
      raise ValueError("Only little-endian pose messages are supported.")
    offset = HEADER_SIZE
    out: dict[str, np.ndarray] = {}
    for f in header["fields"]:
      dtype = np.dtype(_DTYPES[f["dtype"]]).newbyteorder("<")
      count = int(np.prod(f["shape"])) if f["shape"] else 1
      size = count * dtype.itemsize
      out[f["name"]] = (
        np.frombuffer(body, dtype=dtype, count=count, offset=offset)
        .reshape(f["shape"])
        .copy()
      )
      offset += size
    if offset != len(body):
      raise ValueError(f"Pose message has {len(body) - offset} trailing bytes.")
    return out


def frames_from_fields(fields: dict[str, np.ndarray]) -> list[SmplFrame]:
  """Split a decoded window into per-frame ``SmplFrame`` objects."""
  pose = fields["smpl_pose"].reshape(-1, 21, 3)
  n = pose.shape[0]
  joints = fields.get("smpl_joints")
  quat = fields["body_quat_w"].reshape(n, 4)
  pelvis = fields.get("pelvis_pos_w")
  if "frame_timestamp_ns" in fields:
    stamps = fields["frame_timestamp_ns"].reshape(n).astype(np.float64) * 1e-9
  elif "timestamp_monotonic" in fields:
    stamps = fields["timestamp_monotonic"].reshape(n).astype(np.float64)
  else:
    raise KeyError("Pose window has no per-frame timestamps.")
  index = fields.get("frame_index")
  index = None if index is None else index.reshape(n)
  return [
    SmplFrame(
      timestamp=float(stamps[i]),
      smpl_pose=pose[i],
      body_quat_w=quat[i],
      smpl_joints=None if joints is None else joints.reshape(n, 24, 3)[i],
      pelvis_pos_w=None if pelvis is None else pelvis.reshape(n, 3)[i],
      frame_index=None if index is None else int(index[i]),
    )
    for i in range(n)
  ]


class FrameDeduper:
  """Drop frames already delivered by an earlier (overlapping) message window.

  The streamer restarts ``frame_index`` at 0 whenever it re-enters POSE mode,
  so an index far below the last one seen is a restart, not a duplicate.
  """

  def __init__(self, restart_slack: int = 50) -> None:
    self.restart_slack = restart_slack
    """Indices more than this far behind the last one mean a restart (the
    window overlap is only ``num_frames_to_send`` = 5)."""
    self._last_index: int | None = None
    self.restarts = 0

  def filter(self, frames: list[SmplFrame]) -> list[SmplFrame]:
    new: list[SmplFrame] = []
    for frame in frames:
      idx = frame.frame_index
      if idx is None or self._last_index is None:
        fresh = True
      elif idx < self._last_index - self.restart_slack:
        self.restarts += 1
        fresh = True
      else:
        fresh = idx > self._last_index
      if fresh:
        new.append(frame)
        if idx is not None:
          self._last_index = idx
    return new


CONTROL_FIELDS = (
  "a_button",
  "b_button",
  "x_button",
  "y_button",
  "left_trigger",
  "right_trigger",
  "left_grip",
  "right_grip",
)
"""Controller state: triggers and grips ride on every pose message; the face
buttons come on the separate ``controls`` topic (patched streamer only -- the
pose header has no room left for them)."""

CONTROLS_TOPIC = "controls"


def controls_from_fields(fields: dict[str, np.ndarray]) -> dict[str, float]:
  return {k: float(np.asarray(fields[k]).reshape(-1)[0]) for k in CONTROL_FIELDS if k in fields}


class ComboDetector:
  """Rising edge of "trigger + button" over a sequence of control samples.

  Fires once per press: the combo must be released before it fires again.
  Samples may carry only some fields (pose messages have no buttons), so they
  are merged into a running state, latest value per field.
  """

  def __init__(self, button: str = "a_button", threshold: float = 0.5) -> None:
    self.button = button
    self.threshold = threshold
    self._held = False
    self.state: dict[str, float] = {}

  def update(self, controls: list[dict[str, float]]) -> bool:
    fired = False
    for c in controls:
      self.state.update(c)
      st = self.state
      trigger = max(st.get("left_trigger", 0.0), st.get("right_trigger", 0.0))
      held = st.get(self.button, 0.0) > 0.5 and trigger > self.threshold
      fired |= held and not self._held
      self._held = held
    return fired


class ZmqPoseSubscriber:
  """Non-blocking subscriber to the PICO streamer (default port 5556)."""

  def __init__(self, endpoint: str = "tcp://localhost:5556", topic: str = "pose"):
    import zmq  # optional dependency: pip install pyzmq

    self._zmq = zmq
    self._ctx = zmq.Context.instance()
    self._sock = self._ctx.socket(zmq.SUB)
    self._sock.setsockopt(zmq.RCVHWM, 4)
    self._sock.setsockopt(zmq.LINGER, 0)
    self._sock.setsockopt(zmq.SUBSCRIBE, topic.encode("utf-8"))
    self._sock.setsockopt(zmq.SUBSCRIBE, CONTROLS_TOPIC.encode("utf-8"))
    self._sock.connect(endpoint)
    self._decoder = PoseMessageDecoder(topic)
    self._controls_decoder = PoseMessageDecoder(CONTROLS_TOPIC)
    self.dedupe = FrameDeduper()
    self.controls: list[dict[str, float]] = []
    """Controller state of each message drained by the last ``poll``."""

  def poll(self) -> list[SmplFrame]:
    """Drain pending messages; return frames not seen before, oldest first."""
    new: list[SmplFrame] = []
    self.controls = []
    while True:
      try:
        msg = self._sock.recv(flags=self._zmq.NOBLOCK)
      except self._zmq.Again:
        break
      if msg.startswith(self._controls_decoder.topic):
        self.controls.append(controls_from_fields(self._controls_decoder.decode(msg)))
        continue
      fields = self._decoder.decode(msg)
      self.controls.append(controls_from_fields(fields))
      new.extend(self.dedupe.filter(frames_from_fields(fields)))
    return new

  def close(self) -> None:
    self._sock.close()


class RecordingSource:
  """Replay a raw ``emotional_gestures_raw`` episode as a frame stream."""

  def __init__(self, path: str | Path) -> None:
    self.path = Path(path)
    with np.load(self.path) as data:
      self.fields = {k: data[k] for k in data.files}

  def __iter__(self) -> Iterator[SmplFrame]:
    yield from frames_from_fields(self.fields)

  def __len__(self) -> int:
    return int(self.fields["smpl_pose"].shape[0])


@dataclass
class _Sample:
  t: float
  joint_pos: np.ndarray
  quat_wxyz: np.ndarray
  pos: np.ndarray | None


class SampleInterpolator:
  """Query retargeted samples at arbitrary times (see module docstring)."""

  def __init__(self, max_samples: int = 64) -> None:
    self._samples: list[_Sample] = []
    self.max_samples = max_samples
    self.clock_offset: float | None = None
    """Estimate of ``local_time - producer_time`` (min over samples)."""

  def push(
    self,
    t: float,
    joint_pos: np.ndarray,
    quat_wxyz: np.ndarray,
    pos: np.ndarray | None = None,
    received_at: float | None = None,
  ) -> None:
    if self._samples and t <= self._samples[-1].t:
      return  # out of order / duplicate
    self._samples.append(_Sample(t, np.asarray(joint_pos, float), quat_wxyz, pos))
    if len(self._samples) > self.max_samples:
      self._samples.pop(0)
    if received_at is not None:
      off = received_at - t
      self.clock_offset = off if self.clock_offset is None else min(self.clock_offset, off)

  @property
  def newest_time(self) -> float | None:
    return self._samples[-1].t if self._samples else None

  def query(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Return ``(joint_pos, quat_wxyz, pos, staleness_s)`` at producer time ``t``."""
    if not self._samples:
      raise RuntimeError("SampleInterpolator is empty.")
    s = self._samples
    if t >= s[-1].t:
      last = s[-1]
      return last.joint_pos.copy(), last.quat_wxyz.copy(), last.pos, t - last.t
    if t <= s[0].t:
      first = s[0]
      return first.joint_pos.copy(), first.quat_wxyz.copy(), first.pos, 0.0
    hi = next(i for i in range(1, len(s)) if s[i].t >= t)
    a, b = s[hi - 1], s[hi]
    alpha = (t - a.t) / (b.t - a.t)
    q = (1 - alpha) * a.joint_pos + alpha * b.joint_pos
    rots = Rotation.from_quat(np.stack([a.quat_wxyz, b.quat_wxyz]), scalar_first=True)
    quat = Slerp([0.0, 1.0], rots)([alpha]).as_quat(scalar_first=True)[0]
    pos = None
    if a.pos is not None and b.pos is not None:
      pos = (1 - alpha) * a.pos + alpha * b.pos
    return q, quat, pos, 0.0


class FixedRateResampler:
  """Offline helper: resample a whole frame sequence onto a ``dt`` grid."""

  def __init__(self, dt: float = 0.02) -> None:
    self.dt = dt

  def grid(self, t0: float, t1: float) -> np.ndarray:
    n = int(np.floor((t1 - t0) / self.dt + 1e-9)) + 1
    return t0 + np.arange(n) * self.dt
