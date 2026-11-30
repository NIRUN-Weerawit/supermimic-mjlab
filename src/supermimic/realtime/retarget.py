"""Per-frame SMPL -> Unitree G1 retargeting by damped least-squares IK.

The pelvis is the anchor: the G1 is solved with a fixed base at the origin in
the operator's pelvis-local frame, so only the 29 joint angles are solved.
The world pelvis orientation is passed through from the stream unchanged; it
is exactly what the SuperMimic actor goal needs (``rel_ori``), and the actor
goal does not use the pelvis position.

Objective per frame (all in the pelvis frame):

* **segment orientations** -- each tracked G1 link gets the SMPL segment
  rotation composed with that link's orientation in a G1 "T-pose", i.e. the
  G1 configuration that looks like the SMPL rest pose (arms out, palms down);
* **limb vectors** -- hip->ankle and shoulder->wrist, scaled by the
  G1/operator limb-length ratio so the feet and hands land where a G1-sized
  operator would put them;
* **smoothness** -- a pull towards the previous solution.

Warm-started from the previous frame, 4 Gauss-Newton steps are enough at
50 Hz; the first frame runs more.  Joint limits are enforced by projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .smpl import SmplFrame, SmplSkeleton, pelvis_frame_rotations

# (G1 body, SMPL joint whose segment rotation it follows, weight)
ORIENTATION_TARGETS: tuple[tuple[str, int, float], ...] = (
  ("torso_link", 9, 2.0),
  ("left_hip_yaw_link", 1, 1.0),
  ("left_knee_link", 4, 1.0),
  ("left_ankle_roll_link", 7, 0.5),
  ("right_hip_yaw_link", 2, 1.0),
  ("right_knee_link", 5, 1.0),
  ("right_ankle_roll_link", 8, 0.5),
  ("left_shoulder_yaw_link", 16, 1.0),
  ("left_elbow_link", 18, 1.0),
  ("left_wrist_yaw_link", 20, 0.3),
  ("right_shoulder_yaw_link", 17, 1.0),
  ("right_elbow_link", 19, 1.0),
  ("right_wrist_yaw_link", 21, 0.3),
)

# (G1 root body, G1 tip body, SMPL root joint, SMPL middle joint, SMPL tip joint,
#  weight).  Limb vectors are matched after scaling by the limb-length ratio.
LIMB_TARGETS: tuple[tuple[str, str, int, int, int, float], ...] = (
  ("left_hip_pitch_link", "left_ankle_roll_link", 1, 4, 7, 4.0),
  ("right_hip_pitch_link", "right_ankle_roll_link", 2, 5, 8, 4.0),
  ("left_shoulder_roll_link", "left_wrist_roll_link", 16, 18, 20, 2.0),
  ("right_shoulder_roll_link", "right_wrist_roll_link", 17, 19, 21, 2.0),
)

# G1 configuration that matches the SMPL rest pose (T-pose, palms down).
G1_T_POSE: dict[str, float] = {
  "left_shoulder_roll_joint": np.pi / 2,
  "left_elbow_joint": np.pi / 2,
  "right_shoulder_roll_joint": -np.pi / 2,
  "right_elbow_joint": np.pi / 2,
}

# Bodies whose origins define each G1 limb's length (root, middle, tip).
_G1_LIMB_CHAINS: dict[str, tuple[str, str, str]] = {
  "left_ankle_roll_link": ("left_hip_pitch_link", "left_knee_link", "left_ankle_roll_link"),
  "right_ankle_roll_link": (
    "right_hip_pitch_link",
    "right_knee_link",
    "right_ankle_roll_link",
  ),
  "left_wrist_roll_link": (
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_roll_link",
  ),
  "right_wrist_roll_link": (
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_roll_link",
  ),
}


def default_g1_xml() -> Path:
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

  return Path(G1_XML)


@dataclass
class RetargetCfg:
  xml_path: Path | None = None
  """G1 MJCF; defaults to the mjlab asset used for training."""
  iterations: int = 4
  first_frame_iterations: int = 60
  damping: float = 1e-3
  smoothness: float = 0.05
  """Weight of the pull towards the previous solution (per joint, rad^-2)."""
  limit_margin: float = 0.0
  """Radians kept clear of each joint limit."""
  reseed_threshold: float = 0.8
  """Worst segment orientation error (rad) above which the warm-started
  solution counts as stuck (e.g. a chain pinned against joint limits); the
  frame is then also solved from the neutral pose and the better fit kept.
  Healthy tracking on the recorded episodes stays below ~0.55."""
  reseed_interval: int = 10
  """Minimum frames between reseed attempts while the fit is bad."""
  reseed_period: int = 25
  """Also try a fresh solve this often (frames) regardless: a chain stuck in
  a joint-limit corner can still fit fairly well (e.g. an arm held out
  sideways), below ``reseed_threshold``, while being a useless reference."""
  reseed_margin: float = 0.05
  """A fresh solution replaces the warm one only if its worst orientation
  error is lower by this much (rad), so healthy tracking never jumps."""
  orientation_targets: tuple[tuple[str, int, float], ...] = ORIENTATION_TARGETS
  limb_targets: tuple[tuple[str, str, int, int, int, float], ...] = LIMB_TARGETS
  t_pose: dict[str, float] = field(default_factory=lambda: dict(G1_T_POSE))


def _rotvec(mat: np.ndarray) -> np.ndarray:
  """Log map of a rotation matrix (fast path; scipy near angle = pi)."""
  cos = (mat[0, 0] + mat[1, 1] + mat[2, 2] - 1.0) * 0.5
  if cos > 0.99999:
    return 0.5 * np.array(
      [mat[2, 1] - mat[1, 2], mat[0, 2] - mat[2, 0], mat[1, 0] - mat[0, 1]]
    )
  if cos < -0.999:
    return Rotation.from_matrix(mat).as_rotvec()
  angle = np.arccos(cos)
  axis = np.array([mat[2, 1] - mat[1, 2], mat[0, 2] - mat[2, 0], mat[1, 0] - mat[0, 1]])
  return axis * (angle / (2.0 * np.sin(angle)))


class SmplToG1Retargeter:
  """Stateful (warm-started) SMPL -> G1 joint-angle solver."""

  def __init__(self, cfg: RetargetCfg | None = None) -> None:
    self.cfg = cfg or RetargetCfg()
    xml = self.cfg.xml_path or default_g1_xml()
    self.model = mujoco.MjModel.from_xml_path(str(xml))
    self.data = mujoco.MjData(self.model)
    m = self.model
    if m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
      raise ValueError("Expected a floating-base G1 model (free joint first).")
    self.joint_names: tuple[str, ...] = tuple(m.joint(j).name for j in range(1, m.njnt))
    self.num_joints = len(self.joint_names)
    if m.nv != 6 + self.num_joints:
      raise ValueError("Retargeter supports hinge/slide joints only.")
    self._qadr = np.array([m.jnt_qposadr[j] for j in range(1, m.njnt)])
    lo = m.jnt_range[1:, 0] + self.cfg.limit_margin
    hi = m.jnt_range[1:, 1] - self.cfg.limit_margin
    self.lower, self.upper = lo, hi

    self._ori = [
      (m.body(name).id, smpl, w) for name, smpl, w in self.cfg.orientation_targets
    ]
    self._limbs = [
      (m.body(a).id, m.body(b).id, j0, j1, j2, w, b)
      for a, b, j0, j1, j2, w in self.cfg.limb_targets
    ]

    # Link orientations in the T-pose = offsets applied to SMPL segment rots.
    t_q = np.zeros(self.num_joints)
    for name, value in self.cfg.t_pose.items():
      t_q[self.joint_names.index(name)] = value
    self._fk(t_q)
    self._t_pose_rot = {
      bid: self.data.xmat[bid].reshape(3, 3).copy() for bid, _, _ in self._ori
    }
    self._g1_limb_length = {}
    for tip, chain in _G1_LIMB_CHAINS.items():
      p = [self.data.xpos[m.body(n).id] for n in chain]
      self._g1_limb_length[tip] = float(
        np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[1])
      )

    self._jacp = np.zeros((3, m.nv))
    self._jacr = np.zeros((3, m.nv))
    self._jacp2 = np.zeros((3, m.nv))
    self.q = np.zeros(self.num_joints)
    self._initialized = False
    self._since_reseed = self.cfg.reseed_interval
    self.reseeds = 0
    self.skeleton: SmplSkeleton | None = None
    self._limb_scale: dict[str, float] | None = None
    self.last_residual: dict[str, float] = {}

  # ------------------------------------------------------------------ setup
  def set_skeleton(self, skeleton: SmplSkeleton) -> None:
    """Fix the operator skeleton (limb scales); otherwise read from each frame."""
    self.skeleton = skeleton
    rest = skeleton.joint_positions(np.zeros((21, 3)))
    self._limb_scale = self._scales_from_joints(rest)

  def _scales_from_joints(self, joints: np.ndarray) -> dict[str, float]:
    scales = {}
    for *_, j0, j1, j2, _w, tip in self._limbs:
      human = np.linalg.norm(joints[j1] - joints[j0]) + np.linalg.norm(
        joints[j2] - joints[j1]
      )
      scales[tip] = self._g1_limb_length[tip] / max(float(human), 1e-6)
    return scales

  @property
  def limb_scale(self) -> dict[str, float] | None:
    return self._limb_scale

  def reset(self, q: np.ndarray | None = None) -> None:
    self.q = np.zeros(self.num_joints) if q is None else np.asarray(q, float).copy()
    self._initialized = q is not None
    self._since_reseed = self.cfg.reseed_interval
    self.reseeds = 0
    """Times a stuck warm-started solution was replaced by a fresh solve."""

  # -------------------------------------------------------------- kinematics
  def _fk(self, q: np.ndarray) -> None:
    d = self.data
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    d.qpos[self._qadr] = q
    mujoco.mj_kinematics(self.model, d)
    mujoco.mj_comPos(self.model, d)

  def body_positions(self, q: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Pelvis-frame body origins for ``q`` (diagnostics / tests)."""
    self._fk(q)
    return np.stack([self.data.xpos[self.model.body(n).id].copy() for n in names])

  # ------------------------------------------------------------------ solve
  def solve(self, frame: SmplFrame) -> np.ndarray:
    """Return the (29,) G1 joint angles (MJCF order) for one SMPL frame."""
    seg_rot = pelvis_frame_rotations(frame.smpl_pose)
    if frame.smpl_joints is not None:
      joints = np.asarray(frame.smpl_joints, dtype=np.float64)
    elif self.skeleton is not None:
      joints = self.skeleton.joint_positions(frame.smpl_pose)
    else:
      joints = None
    if joints is not None and self._limb_scale is None:
      # Bone lengths are pose-invariant, so any frame gives the scale.
      self._limb_scale = self._scales_from_joints(joints)

    targets_rot = [
      (bid, seg_rot[smpl] @ self._t_pose_rot[bid], w) for bid, smpl, w in self._ori
    ]
    targets_vec = []
    if joints is not None:
      assert self._limb_scale is not None
      for a, b, j0, _j1, j2, w, tip in self._limbs:
        targets_vec.append((a, b, self._limb_scale[tip] * (joints[j2] - joints[j0]), w))

    if not self._initialized:
      q = self._iterate(self.q, self.q, self.cfg.first_frame_iterations, 0.0, targets_rot, targets_vec)
      res = self._residual(q, targets_rot, targets_vec)
    else:
      q = self._iterate(
        self.q, self.q, self.cfg.iterations, self.cfg.smoothness, targets_rot, targets_vec
      )
      res = self._residual(q, targets_rot, targets_vec)
      self._since_reseed += 1
      bad_fit = res["rot_max_rad"] > self.cfg.reseed_threshold
      if (bad_fit and self._since_reseed >= self.cfg.reseed_interval) or (
        self._since_reseed >= self.cfg.reseed_period
      ):
        # Warm starts cannot leave a local minimum where joints sit clipped
        # at their limits; solve this frame from scratch and keep it if it
        # fits clearly better.
        self._since_reseed = 0
        zero = np.zeros(self.num_joints)
        q2 = self._iterate(zero, zero, self.cfg.first_frame_iterations, 0.0, targets_rot, targets_vec)
        res2 = self._residual(q2, targets_rot, targets_vec)
        if res2["rot_max_rad"] < res["rot_max_rad"] - self.cfg.reseed_margin:
          q, res = q2, res2
          self.reseeds += 1

    self.q = q
    self._initialized = True
    self.last_residual = res
    return q.copy()

  def _iterate(self, q0, q_prev, iters, reg, targets_rot, targets_vec) -> np.ndarray:
    """Damped Gauss-Newton steps from ``q0``, pulled towards ``q_prev``."""
    q = np.asarray(q0, float).copy()
    q_prev = np.asarray(q_prev, float)
    nj = self.num_joints
    for _ in range(iters):
      self._fk(q)
      h = np.zeros((nj, nj))
      g = np.zeros(nj)
      for bid, r_tgt, w in targets_rot:
        r_cur = self.data.xmat[bid].reshape(3, 3)
        err = _rotvec(r_tgt @ r_cur.T)
        mujoco.mj_jacBody(self.model, self.data, None, self._jacr, bid)
        jac = self._jacr[:, 6:]
        h += w * jac.T @ jac
        g += w * jac.T @ err
      for a, b, vec, w in targets_vec:
        cur = self.data.xpos[b] - self.data.xpos[a]
        err = vec - cur
        mujoco.mj_jacBody(self.model, self.data, self._jacp, None, b)
        mujoco.mj_jacBody(self.model, self.data, self._jacp2, None, a)
        jac = (self._jacp - self._jacp2)[:, 6:]
        h += w * jac.T @ jac
        g += w * jac.T @ err
      h[np.diag_indices(nj)] += self.cfg.damping + reg
      g += reg * (q_prev - q)
      q = np.clip(q + np.linalg.solve(h, g), self.lower, self.upper)
    return q

  def _residual(self, q, targets_rot, targets_vec) -> dict[str, float]:
    self._fk(q)
    rot_err = [
      float(np.linalg.norm(_rotvec(r @ self.data.xmat[bid].reshape(3, 3).T)))
      for bid, r, _ in targets_rot
    ]
    vec_err = [
      float(np.linalg.norm(v - (self.data.xpos[b] - self.data.xpos[a])))
      for a, b, v, _ in targets_vec
    ]
    return {
      "rot_mean_rad": float(np.mean(rot_err)),
      "rot_max_rad": float(np.max(rot_err)),
      "limb_mean_m": float(np.mean(vec_err)) if vec_err else 0.0,
      "limb_max_m": float(np.max(vec_err)) if vec_err else 0.0,
    }
