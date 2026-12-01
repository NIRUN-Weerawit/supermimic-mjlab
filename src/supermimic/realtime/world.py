"""World-grounded G1 reference motion from PICO captures that carry ``pelvis_pos_w``.

The older recordings only have pelvis-relative joints, so converted motions
pin the robot's pelvis in the air ("legs walking in place").  Captures from the
current streamer also record the pelvis position in PICO's room frame (z up),
which is real world motion: jumps, squats, steps and travel.  This module turns
such a capture into a G1 reference:

1. joints: retargeted per frame (``SmplToG1Retargeter``), resampled to 50 Hz;
2. root orientation: the streamed pelvis orientation, start heading set to 0;
3. root position:
   * horizontal: the human pelvis path scaled by G1/human leg length;
   * vertical: chosen so the G1's lowest sole sits at the (scaled) height of
     the human's lowest foot above the floor -- planted feet land exactly on
     the ground, jumps and lifts keep their height, landing dips are clamped;
4. foot sliding: while a human foot is planted (low and slow), the matching
   G1 foot is pinned with a horizontal root correction.

The floor is not part of the stream (and the room origin moves between
sessions), so it is estimated per capture from where each foot rests.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .goal import quat_mul, quat_yaw, yaw_quat
from .retarget import SmplToG1Retargeter
from .smpl import SmplFrame, SmplSkeleton

# SMPL joints: ankles 7/8, toes 10/11, hips 1/2, knees 4/5.
_FEET = {"left": (7, 10), "right": (8, 11)}
_G1_FOOT_BODY = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}


@dataclass
class WorldMotionCfg:
  dt: float = 0.02
  floor_percentile: float = 50.0
  """Floor = this percentile of the lower foot's height over the capture.

  The median is robust: at least one foot is down most of the time in
  standing, squatting and walking, while PICO body tracking sinks the feet
  4-6 cm below the real floor during deep knee bends (a low percentile would
  follow those dips and leave standing frames hovering)."""
  contact_height: float = 0.03
  """Human foot counts as planted below this height above its rest (m)..."""
  contact_speed: float = 0.25
  """...and below this horizontal speed (m/s)."""
  pin_feet: bool = True


@dataclass
class WorldMotion:
  joint_pos: np.ndarray  # (T, 29) MJCF order
  root_pos: np.ndarray  # (T, 3)
  root_quat: np.ndarray  # (T, 4) wxyz
  human_foot_height: np.ndarray  # (T, 2) left/right, m above rest (unscaled)
  human_contact: np.ndarray  # (T, 2) bool
  scale: float


class G1Feet:
  """Sole heights and foot positions of the G1 for a root + joint state."""

  def __init__(self, rt: SmplToG1Retargeter) -> None:
    self.rt = rt
    m = rt.model
    self.data = mujoco.MjData(m)  # own scratch: rt.data belongs to the IK solver
    self.body = {k: m.body(v).id for k, v in _G1_FOOT_BODY.items()}
    self.geoms = {
      k: [g for g in range(m.ngeom) if m.geom(g).name.startswith(f"{k}_foot")]
      for k in _G1_FOOT_BODY
    }

  def state(self, root_pos, root_quat, q) -> tuple[np.ndarray, np.ndarray]:
    """``(sole_z (2,), foot_xy (2, 2))`` for left/right."""
    m, d = self.rt.model, self.data
    d.qpos[:3] = root_pos
    d.qpos[3:7] = root_quat
    d.qpos[self.rt._qadr] = q
    mujoco.mj_kinematics(m, d)
    sole, xy = np.zeros(2), np.zeros((2, 2))
    for i, side in enumerate(("left", "right")):
      lows = []
      for g in self.geoms[side]:
        axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
        half = m.geom_size[g, 1]
        ends = d.geom_xpos[g][None] + np.outer([-half, half], axis)
        lows.append(ends[:, 2].min() - m.geom_size[g, 0])
      sole[i] = min(lows)
      xy[i] = d.xpos[self.body[side], :2]
    return sole, xy


def _human_world_joints(smpl_pose, smpl_joints, body_quat_w, pelvis_pos_w) -> np.ndarray:
  sk = SmplSkeleton.from_frames(smpl_pose, smpl_joints)
  local = np.stack([sk.joint_positions(p) for p in smpl_pose])  # pelvis frame, z up
  rot = Rotation.from_quat(body_quat_w, scalar_first=True)
  return np.einsum("tij,tkj->tki", rot.as_matrix(), local) + pelvis_pos_w[:, None, :]


def build_world_motion(
  smpl_pose: np.ndarray,
  smpl_joints: np.ndarray,
  body_quat_w: np.ndarray,
  pelvis_pos_w: np.ndarray,
  timestamps: np.ndarray,
  rt: SmplToG1Retargeter | None = None,
  cfg: WorldMotionCfg | None = None,
) -> WorldMotion:
  cfg = cfg or WorldMotionCfg()
  rt = rt or SmplToG1Retargeter()
  smpl_pose = np.asarray(smpl_pose, float)
  smpl_joints = np.asarray(smpl_joints, float)
  body_quat_w = np.asarray(body_quat_w, float)
  pelvis_pos_w = np.asarray(pelvis_pos_w, float)
  t = np.asarray(timestamps, float) - float(timestamps[0])

  # --- human: world joints, per-foot rest level, heights and contacts ------
  world = _human_world_joints(smpl_pose, smpl_joints, body_quat_w, pelvis_pos_w)
  foot_z = np.stack([world[:, list(j), 2].min(1) for j in _FEET.values()], 1)
  rest = np.full(2, np.percentile(foot_z.min(1), cfg.floor_percentile))  # one floor
  height = np.maximum(foot_z - rest, 0.0)  # (N, 2), landing dips clamped
  foot_xy = np.stack([world[:, j[0], :2] for j in _FEET.values()], 1)  # ankles

  # --- retarget on the sample times, then resample to the control grid -----
  q_raw = np.stack(
    [
      rt.solve(SmplFrame(float(ti), p, qw, smpl_joints=j))
      for ti, p, qw, j in zip(t, smpl_pose, body_quat_w, smpl_joints, strict=True)
    ]
  )
  grid = np.arange(0.0, t[-1] + 1e-9, cfg.dt)

  def lin(x):
    flat = x.reshape(len(t), -1)
    out = np.stack([np.interp(grid, t, flat[:, k]) for k in range(flat.shape[1])], 1)
    return out.reshape((len(grid),) + x.shape[1:])

  q = lin(q_raw)
  pelvis = lin(pelvis_pos_w)
  height_g = lin(height)
  foot_xy_g = lin(foot_xy)
  quat_g = Slerp(t, Rotation.from_quat(body_quat_w, scalar_first=True))(grid).as_quat(
    scalar_first=True
  )

  # Contacts: low and slow.
  speed = np.zeros_like(height_g)
  speed[1:] = np.linalg.norm(np.diff(foot_xy_g, axis=0), axis=-1) / cfg.dt
  contact = (height_g < cfg.contact_height) & (speed < cfg.contact_speed)

  # --- heading and scale ---------------------------------------------------
  yaw0 = quat_yaw(quat_g[0])
  unyaw = yaw_quat(-yaw0)
  quat_g = np.stack([quat_mul(unyaw, qq) for qq in quat_g])
  c, s_ = np.cos(-yaw0), np.sin(-yaw0)
  rel = pelvis[:, :2] - pelvis[0, :2]
  rel = np.stack([c * rel[:, 0] - s_ * rel[:, 1], s_ * rel[:, 0] + c * rel[:, 1]], 1)

  sk = SmplSkeleton.from_frames(smpl_pose, smpl_joints)
  human_leg = 0.5 * (sk.chain_length((4, 7)) + sk.chain_length((5, 8)))  # thigh + shank
  g1_leg = _g1_leg_length(rt)
  scale = g1_leg / human_leg

  # --- root position: horizontal path + ground-relative height -------------
  feet = G1Feet(rt)
  root = np.zeros((len(grid), 3))
  root[:, :2] = scale * rel
  for k in range(len(grid)):
    sole, _ = feet.state(np.array([root[k, 0], root[k, 1], 0.0]), quat_g[k], q[k])
    root[k, 2] = scale * height_g[k].min() - sole.min()

  if cfg.pin_feet:
    corr = np.zeros(2)
    anchors: dict[int, np.ndarray] = {}
    for k in range(len(grid)):
      _, xy = feet.state(root[k] + np.r_[corr, 0.0], quat_g[k], q[k])
      errs = []
      for i in range(2):
        if contact[k, i]:
          if i not in anchors:
            anchors[i] = xy[i].copy()
          errs.append(anchors[i] - xy[i])
        else:
          anchors.pop(i, None)
      if errs:
        corr = corr + np.mean(errs, axis=0)
      root[k, :2] += corr

  return WorldMotion(q, root, quat_g, height_g, contact, float(scale))


class LiveWorldRoot:
  """Online version of ``build_world_motion``'s root, for live streams.

  * horizontal: the operator's pelvis path scaled by G1/human leg length,
    anchored to the robot's position at ``anchor`` (engage, re-centre, reset);
  * vertical: the G1 root height that puts its lowest sole at the scaled
    height of the operator's feet above the floor.  The floor is the running
    median of where the feet would rest (``WorldMotionCfg.floor_percentile``
    50), over the last ``floor_window_s`` of samples; dips below it clamp to
    the ground.

  Positions are in the stream's (heading-aligned) frame, so pass the pelvis
  position as ``ReferenceBuffer.window`` returns it.
  """

  DEFAULT_SCALE = 0.84  # typical G1/adult leg ratio, until a skeleton arrives

  def __init__(
    self, rt: SmplToG1Retargeter, dt: float = 0.02, floor_window_s: float = 30.0
  ) -> None:
    self.feet = G1Feet(rt)
    self.g1_leg = _g1_leg_length(rt)
    self.scale: float | None = None
    self._floor = deque(maxlen=max(1, round(floor_window_s / dt)))
    self._origin: tuple[np.ndarray, np.ndarray] | None = None

  @property
  def anchored(self) -> bool:
    return self._origin is not None

  def set_scale(self, frames: Sequence[SmplFrame]) -> bool:
    """Estimate the scale from frames carrying ``smpl_joints``; True when set."""
    frames = [f for f in frames if f.smpl_joints is not None]
    if not frames:
      return False
    sk = SmplSkeleton.from_frames(
      np.stack([f.smpl_pose for f in frames]), np.stack([f.smpl_joints for f in frames])
    )
    human_leg = 0.5 * (sk.chain_length((4, 7)) + sk.chain_length((5, 8)))
    if not np.isfinite(human_leg) or human_leg < 0.3:
      return False
    self.scale = float(self.g1_leg / human_leg)
    return True

  def anchor(self, pelvis_pos: np.ndarray, robot_xy: np.ndarray) -> None:
    """Map the operator's current pelvis to the robot's current position."""
    self._origin = (np.asarray(pelvis_pos[:2], float), np.asarray(robot_xy, float))

  def reset_floor(self) -> None:
    self._floor.clear()

  def root(
    self,
    pelvis_pos: np.ndarray,
    root_quat: np.ndarray,
    joint_pos: np.ndarray,
    update: bool = True,
  ) -> np.ndarray:
    """``(3,)`` G1 root position for this reference frame.

    ``update`` adds the frame to the floor estimate (once per control step)."""
    if self._origin is None:
      raise RuntimeError("LiveWorldRoot.anchor must be called first.")
    s = self.scale or self.DEFAULT_SCALE
    sole, _ = self.feet.state(np.zeros(3), root_quat, joint_pos)
    rest = -float(sole.min())  # root height that puts the lowest sole on z=0
    if update or not self._floor:
      self._floor.append(s * float(pelvis_pos[2]) - rest)
    floor = float(np.median(self._floor))
    p0, r0 = self._origin
    xy = r0 + s * (np.asarray(pelvis_pos[:2], float) - p0)
    return np.array([xy[0], xy[1], max(s * float(pelvis_pos[2]) - floor, rest)])


def _g1_leg_length(rt: SmplToG1Retargeter) -> float:
  """Hip-pitch to ankle-roll chain length of the G1 at the zero pose."""
  m, d = rt.model, rt.data
  d.qpos[:] = 0.0
  d.qpos[3] = 1.0
  mujoco.mj_kinematics(m, d)
  chain = ["left_hip_pitch_link", "left_knee_link", "left_ankle_roll_link"]
  pts = [d.xpos[m.body(b).id] for b in chain]
  return float(sum(np.linalg.norm(b - a) for a, b in pairwise(pts)))


def foot_metrics(
  rt: SmplToG1Retargeter,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_pos: np.ndarray,
  dt: float = 0.02,
  contact_z: float = 0.02,
) -> dict[str, float]:
  """Physical-consistency numbers for a G1 trajectory (any source)."""
  feet = G1Feet(rt)
  soles, xys = [], []
  for p, qq, j in zip(root_pos, root_quat, joint_pos, strict=True):
    s, xy = feet.state(p, qq, j)
    soles.append(s)
    xys.append(xy)
  soles, xys = np.array(soles), np.array(xys)
  low = soles.min(1)
  vel = np.zeros(soles.shape)
  vel[1:] = np.linalg.norm(np.diff(xys, axis=0), axis=-1) / dt
  planted = (soles < contact_z) & np.r_[[[False, False]], soles[:-1] < contact_z]
  return {
    "root_xy_travel_m": float(np.ptp(root_pos[:, :2], axis=0).max()),
    "root_z_range_m": float(np.ptp(root_pos[:, 2])),
    "lowest_sole_median_m": float(np.median(low)),
    "penetration_mean_m": float(np.clip(-low, 0, None).mean()),
    "penetration_max_m": float(max(0.0, -low.min())),
    "airborne_frac": float(np.mean(low > 0.03)),
    "planted_foot_slide_mps": float(vel[planted].mean()) if planted.any() else 0.0,
  }
