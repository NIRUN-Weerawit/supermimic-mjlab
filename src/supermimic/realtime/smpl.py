"""SMPL kinematics in the pelvis-local, Z-up frame the PICO streamer publishes.

The GR00T/SONIC PICO streamer (``pico_manager_thread_server.py``) sends per frame

* ``smpl_pose``   (21, 3) local axis-angle rotations of SMPL joints 1..21,
* ``smpl_joints`` (24, 3) joint positions with the root rotation removed,
* ``body_quat_w`` (4,)    world pelvis orientation, wxyz, Z-up, SMPL base
  rotation removed (identity = upright, facing +x),
* ``pelvis_pos_w`` (3,)   room position of the pelvis (newer streamer only).

``smpl_joints`` is expressed in a pelvis frame with x forward, y left, z up.
The SMPL canonical axes (x left, y up, z forward) map onto it through
``BASE_ROT`` (the quaternion ``[0.5, 0.5, 0.5, 0.5]``)::

    bone_local(k) = BASE_ROT @ G(parent(k)) @ rest_offset(k)

where ``G`` is the product of local rotations from the pelvis down (the root
rotation is excluded).  This identity is checked against the recordings in
``tests/test_realtime.py`` and lets us recover the operator's skeleton
(``rest_offset``) from the stream itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

SMPL_PARENTS: tuple[int, ...] = (
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
)  # fmt: skip
SMPL_NAMES: tuple[str, ...] = (
  "pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle",
  "r_ankle", "spine3", "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head",
  "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
  "l_hand", "r_hand",
)  # fmt: skip
NUM_SMPL_JOINTS = 24

# SMPL canonical axes -> pelvis-local Z-up axes (x->y, y->z, z->x).
BASE_ROT = Rotation.from_quat([0.5, 0.5, 0.5, 0.5]).as_matrix()


@dataclass
class SmplFrame:
  """One streamed operator pose."""

  timestamp: float
  """Seconds, monotonic clock of the producer."""
  smpl_pose: np.ndarray
  """(21, 3) local axis-angle, joints 1..21."""
  body_quat_w: np.ndarray
  """(4,) world pelvis orientation, wxyz."""
  smpl_joints: np.ndarray | None = None
  """(24, 3) pelvis-local joint positions (optional; used for calibration)."""
  pelvis_pos_w: np.ndarray | None = None
  """(3,) room position of the pelvis, if the streamer sends it."""
  frame_index: int | None = None


def local_rotations(smpl_pose: np.ndarray) -> np.ndarray:
  """(21, 3) axis-angle -> (24, 3, 3) local rotations; root and hands = I."""
  pose = np.asarray(smpl_pose, dtype=np.float64).reshape(21, 3)
  rot = np.tile(np.eye(3), (NUM_SMPL_JOINTS, 1, 1))
  rot[1:22] = Rotation.from_rotvec(pose).as_matrix()
  return rot


def chain_rotations(smpl_pose: np.ndarray) -> np.ndarray:
  """Global rotations ``G`` in SMPL canonical axes, root excluded (24, 3, 3)."""
  local = local_rotations(smpl_pose)
  out = np.empty_like(local)
  out[0] = np.eye(3)
  for k in range(1, NUM_SMPL_JOINTS):
    out[k] = out[SMPL_PARENTS[k]] @ local[k]
  return out


def pelvis_frame_rotations(smpl_pose: np.ndarray) -> np.ndarray:
  """Segment rotations in the pelvis-local Z-up frame, (24, 3, 3).

  ``R_k = BASE_ROT @ G_k @ BASE_ROT^T``: identity in the SMPL rest (T) pose,
  and it acts on pelvis-local vectors.
  """
  g = chain_rotations(smpl_pose)
  return BASE_ROT[None] @ g @ BASE_ROT.T[None]


@dataclass
class SmplSkeleton:
  """Operator bone offsets in SMPL canonical axes, recovered from the stream."""

  rest_offsets: np.ndarray
  """(24, 3); row 0 is zero."""

  @classmethod
  def from_frames(cls, smpl_pose: np.ndarray, smpl_joints: np.ndarray) -> SmplSkeleton:
    """Estimate offsets from ``(T, 21, 3)`` poses and ``(T, 24, 3)`` joints."""
    smpl_pose = np.asarray(smpl_pose).reshape(-1, 21, 3)
    smpl_joints = np.asarray(smpl_joints).reshape(-1, NUM_SMPL_JOINTS, 3)
    acc = np.zeros((NUM_SMPL_JOINTS, 3))
    for pose, joints in zip(smpl_pose, smpl_joints, strict=True):
      g = chain_rotations(pose)
      for k in range(1, NUM_SMPL_JOINTS):
        p = SMPL_PARENTS[k]
        bone = joints[k] - joints[p]
        acc[k] += g[p].T @ BASE_ROT.T @ bone
    return cls(rest_offsets=acc / len(smpl_pose))

  def joint_positions(self, smpl_pose: np.ndarray) -> np.ndarray:
    """Pelvis-local joint positions (24, 3), pelvis at the origin."""
    g = chain_rotations(smpl_pose)
    pos = np.zeros((NUM_SMPL_JOINTS, 3))
    for k in range(1, NUM_SMPL_JOINTS):
      p = SMPL_PARENTS[k]
      pos[k] = pos[p] + BASE_ROT @ g[p] @ self.rest_offsets[k]
    return pos

  def chain_length(self, joints: tuple[int, ...]) -> float:
    """Sum of bone lengths along ``joints`` (each entry's bone to its parent)."""
    return float(sum(np.linalg.norm(self.rest_offsets[k]) for k in joints))
