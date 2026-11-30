"""Write retargeted G1 joint trajectories as SuperMimic/mjlab motion files."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .retarget import SmplToG1Retargeter

DT = 0.02


def finite_diff(x: np.ndarray, dt: float) -> np.ndarray:
  return np.gradient(x, dt, axis=0)


def angular_velocity(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
  """World-frame angular velocity from a (T, B, 4) quaternion sequence."""
  t, b = quat_wxyz.shape[:2]
  rot = Rotation.from_quat(quat_wxyz.reshape(-1, 4), scalar_first=True)
  mats = rot.as_matrix().reshape(t, b, 3, 3)
  out = np.zeros((t, b, 3))
  for i in range(t):
    lo, hi = max(i - 1, 0), min(i + 1, t - 1)
    if hi == lo:
      continue
    rel = mats[hi] @ np.transpose(mats[lo], (0, 2, 1))
    out[i] = Rotation.from_matrix(rel).as_rotvec() / ((hi - lo) * dt)
  return out


def write_motion(
  path: Path, rt: SmplToG1Retargeter, joint_pos, anchor_quat, root_pos=None
) -> None:
  """Save ``(T, J)`` joint angles (MJCF order) + ``(T, 4)`` pelvis quats.

  With ``root_pos`` (``(T, 3)``, e.g. from ``world.build_world_motion``) the
  pelvis follows it.  Without, the pelvis stays at x = y = 0 and its height
  puts the lower ankle at the G1's standing ankle height (captures that have
  no pelvis position).
  """
  m, d = rt.model, rt.data
  ankle_ids = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
  d.qpos[:] = 0
  d.qpos[2] = 0.793
  d.qpos[3] = 1.0
  mujoco.mj_kinematics(m, d)
  ankle_height = float(d.xpos[ankle_ids, 2].min())

  names = [m.body(i).name for i in range(1, m.nbody)]
  body_pos, body_quat = [], []
  roots = [None] * len(joint_pos) if root_pos is None else list(root_pos)
  for q, quat, root in zip(joint_pos, anchor_quat, roots, strict=True):
    d.qpos[:3] = 0.0 if root is None else root
    d.qpos[3:7] = quat
    d.qpos[rt._qadr] = q
    mujoco.mj_kinematics(m, d)
    if root is None:
      d.qpos[2] = ankle_height - float(d.xpos[ankle_ids, 2].min())
      mujoco.mj_kinematics(m, d)
    body_pos.append(d.xpos[1:].copy())
    body_quat.append(d.xquat[1:].copy())
  body_pos = np.stack(body_pos)
  body_quat = np.stack(body_quat)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    path,
    fps=np.array([1.0 / DT]),
    joint_pos=joint_pos.astype(np.float32),
    joint_vel=finite_diff(joint_pos, DT).astype(np.float32),
    body_pos_w=body_pos.astype(np.float32),
    body_quat_w=body_quat.astype(np.float32),
    body_lin_vel_w=finite_diff(body_pos, DT).astype(np.float32),
    body_ang_vel_w=angular_velocity(body_quat, DT).astype(np.float32),
    body_names=np.array(names),
    joint_names=np.array(rt.joint_names),
  )


