"""50 Hz reference buffer -> SuperMimic goal window.

The trained actor sees ``N = 10`` reference frames, ``stride = 5`` control
steps apart, starting at the current frame (``mdp/features.py``).  A live
stream has no future, so the window is anchored ``delay_steps`` in the past:

* ``delay_steps = (N - 1) * stride`` (45 = 0.9 s): the window is fully
  populated with real frames -- exactly the training distribution, at the
  cost of 0.9 s of latency between operator and robot;
* ``delay_steps = 0``: zero added latency; every future slot repeats the
  newest frame.  The policy saw this only at clip ends, so expect lag;
* anything in between trades the two.

Frames that would be newer than the newest sample are clamped to it, the same
rule ``MotionLibrary.gather`` applies at clip ends.

A policy trained with ``goal_mode="causal"`` expects frames ``t-45 .. t``
(oldest first) with ``t`` the newest sample: use ``mode="causal"``.  That is
the live-teleoperation setting -- no added delay and no frames it never saw.
Build the config from a checkpoint with ``GoalWindowCfg.from_supermimic``.

Heading: the goal's ``rel_ori`` compares the operator's world pelvis
orientation with the robot's root orientation, and the PICO room frame and the
robot's IMU yaw are unrelated.  ``align_heading`` stores a yaw offset so the
two agree at that instant; call it on engage (and again to correct drift).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from ..mdp.features import (
  GOAL_FRAME_STRIDE,
  NUM_GOAL_FRAMES,
  GoalFeatures,
  GoalMode,
  goal_window_offset,
)


def quat_yaw(q: np.ndarray) -> float:
  w, x, y, z = q
  return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = a
  bw, bx, by, bz = b
  return np.array(
    [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ]
  )


def yaw_quat(angle: float) -> np.ndarray:
  return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


@dataclass
class ReferenceFrame:
  joint_pos: np.ndarray
  """(J,) G1 joint angles, MJCF order."""
  anchor_quat_w: np.ndarray
  """(4,) operator pelvis orientation, wxyz, stream world frame."""
  anchor_pos_w: np.ndarray | None = None
  """(3,) operator pelvis position, if streamed."""


@dataclass
class GoalWindowCfg:
  num_frames: int = NUM_GOAL_FRAMES
  stride: int = GOAL_FRAME_STRIDE
  mode: GoalMode = "lookahead"
  """Must match the policy's ``SuperMimicCfg.goal_mode``."""
  delay_steps: int = (NUM_GOAL_FRAMES - 1) * GOAL_FRAME_STRIDE
  """Lookahead mode only: how far behind the newest sample frame 0 sits."""
  dt: float = 0.02
  velocity_smoothing: float = 0.5
  """EMA factor on finite-difference joint velocity (0 = raw)."""
  capacity: int = 256

  @classmethod
  def from_supermimic(cls, sm_cfg, **overrides) -> GoalWindowCfg:
    """Window matching a trained policy's ``SuperMimicCfg`` (or its dict)."""
    if isinstance(sm_cfg, dict):
      get = sm_cfg.get
    else:
      def get(key, default):
        return getattr(sm_cfg, key, default)
    return cls(
      num_frames=int(get("goal_frames", NUM_GOAL_FRAMES)),
      stride=int(get("goal_stride", GOAL_FRAME_STRIDE)),
      mode=get("goal_mode", "lookahead"),
      **overrides,
    )


class ReferenceBuffer:
  """Fixed-rate history of retargeted frames plus goal assembly."""

  def __init__(self, num_joints: int, cfg: GoalWindowCfg | None = None) -> None:
    self.cfg = cfg or GoalWindowCfg()
    span = (self.cfg.num_frames - 1) * self.cfg.stride
    goal_window_offset(self.cfg.mode, self.cfg.num_frames, self.cfg.stride)
    if not 0 <= self.cfg.delay_steps <= span:
      raise ValueError(f"delay_steps must be in [0, {span}]")
    self.num_joints = num_joints
    self._pos: deque[np.ndarray] = deque(maxlen=self.cfg.capacity)
    self._vel: deque[np.ndarray] = deque(maxlen=self.cfg.capacity)
    self._quat: deque[np.ndarray] = deque(maxlen=self.cfg.capacity)
    self._anchor_pos: deque[np.ndarray | None] = deque(maxlen=self.cfg.capacity)
    self.yaw_offset = 0.0
    self._features = GoalFeatures(
      num_joints=num_joints, anchor_index=0, horizon=self.cfg.num_frames
    )

  def __len__(self) -> int:
    return len(self._pos)

  @property
  def _lag(self) -> int:
    """Steps between the newest sample and the window's first frame."""
    if self.cfg.mode == "lookahead":
      return self.cfg.delay_steps
    return -goal_window_offset(self.cfg.mode, self.cfg.num_frames, self.cfg.stride)

  @property
  def ready(self) -> bool:
    """True once every window slot is backed by a distinct real frame."""
    return len(self._pos) > self._lag

  def clear(self) -> None:
    for buf in (self._pos, self._vel, self._quat, self._anchor_pos):
      buf.clear()

  def push(self, frame: ReferenceFrame) -> None:
    q = np.asarray(frame.joint_pos, dtype=np.float64)
    if self._pos:
      raw = (q - self._pos[-1]) / self.cfg.dt
      a = self.cfg.velocity_smoothing
      vel = a * self._vel[-1] + (1.0 - a) * raw
    else:
      vel = np.zeros_like(q)
    quat = np.asarray(frame.anchor_quat_w, dtype=np.float64)
    if self._quat and float(np.dot(quat, self._quat[-1])) < 0.0:
      quat = -quat  # keep the hemisphere continuous
    self._pos.append(q)
    self._vel.append(vel)
    self._quat.append(quat / np.linalg.norm(quat))
    self._anchor_pos.append(
      None if frame.anchor_pos_w is None else np.asarray(frame.anchor_pos_w, float)
    )

  def align_heading(self, robot_root_quat: np.ndarray) -> float:
    """Rotate the stream so its newest heading equals the robot's; returns it."""
    if not self._quat:
      raise RuntimeError("align_heading needs at least one frame.")
    self.yaw_offset = quat_yaw(np.asarray(robot_root_quat, float)) - quat_yaw(
      self._quat[-1]
    )
    return self.yaw_offset

  def window_indices(self) -> np.ndarray:
    n = len(self._pos)
    if n == 0:
      raise RuntimeError("ReferenceBuffer is empty.")
    newest = n - 1
    start = newest - self._lag
    idx = start + np.arange(self.cfg.num_frames) * self.cfg.stride
    return np.clip(idx, 0, newest)

  def window(self) -> dict[str, np.ndarray]:
    """(N, ...) arrays of the goal window, heading offset applied."""
    idx = self.window_indices()
    rot = yaw_quat(self.yaw_offset)
    quat = np.stack([quat_mul(rot, self._quat[i]) for i in idx])
    pos = []
    for i in idx:
      p = self._anchor_pos[i]
      if p is None:
        pos.append(np.full(3, np.nan))
      else:
        c, s = np.cos(self.yaw_offset), np.sin(self.yaw_offset)
        pos.append(np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]))
    return {
      "joint_pos": np.stack([self._pos[i] for i in idx]),
      "joint_vel": np.stack([self._vel[i] for i in idx]),
      "anchor_quat_w": quat,
      "anchor_pos_w": np.stack(pos),
    }

  def goal(
    self,
    robot_root_quat: np.ndarray,
    robot_root_pos: np.ndarray | None = None,
    device: str | torch.device = "cpu",
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(wm_goal, actor_goal)`` with the exact ``GoalFeatures`` layout.

    ``rel_pos`` (world-model goal only) is zero when the stream has no pelvis
    position or ``robot_root_pos`` is not given; the actor goal never uses it.
    """
    win = self.window()
    root_quat = torch.as_tensor(robot_root_quat, dtype=torch.float32, device=device)
    anchor_pos = win["anchor_pos_w"]
    if robot_root_pos is None or np.isnan(anchor_pos).any():
      root_pos = torch.zeros(3, device=device)
      anchor_pos = np.zeros_like(anchor_pos)
    else:
      root_pos = torch.as_tensor(robot_root_pos, dtype=torch.float32, device=device)

    def t(x: np.ndarray) -> torch.Tensor:
      return torch.as_tensor(x, dtype=torch.float32, device=device)[None]

    reference = {
      "joint_pos": t(win["joint_pos"]),
      "joint_vel": t(win["joint_vel"]),
      "body_pos": t(anchor_pos)[:, :, None, :],
      "body_quat": t(win["anchor_quat_w"])[:, :, None, :],
    }
    return self._features.from_reference(reference, root_pos[None], root_quat[None])
