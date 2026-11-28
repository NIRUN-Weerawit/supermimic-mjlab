"""Velocity-command reward and termination (paper Table A.6).

The velocity task has no motion reference.  The goal is a command
``c = [vx, vy, ωz]`` and the reward is a pure function of the robot state, so
the same code scores simulator transitions (env reward terms) and imagined
world-model transitions (differentiable, used for BPTT).

Table A.6 ("Velocity-tracking reward and termination used to train the RL
encoder"), every term multiplied by the control period ``Δt``:

=========================  ==========================================  ======
term                       value                                       weight
=========================  ==========================================  ======
linear velocity            exp(-‖v_xy - c_xy‖² / 0.5²)                 2.0
yaw rate                   exp(-(ω_z - c_z)² / 0.5)                    2.0
action smoothness          ‖a_t - a_{t-1}‖²                            -0.3
joint limit                Σ_j max(0, q-q_max) + max(0, q_min-q)       -2
torso sideways lean        sin²φ_torso                                 -4
torso roll/pitch rate      ω_roll² + ω_pitch²                          -0.05
=========================  ==========================================  ======

Additional shaping terms (not in Table A.6; set a weight to 0 to drop one):

=========================  ==========================================  ======
joint posture              mean_j (q_j - q0_j)² / σ_j(c)²              -0.5
foot slip                  Σ_feet ‖v_foot,xy‖² · contact(h_foot)       -0.2
energy                     Σ_j |τ_j q̇_j|,  τ = clip(kp(q* - q) - kd q̇)  -1e-3
=========================  ==========================================  ======

* Posture: ``σ_j(c)`` is a per-joint tolerance chosen by the command speed
  ``‖c_xy‖ + |c_z|`` (standing / walking / running bands, mjlab G1 values),
  so legs may swing while walking but the arms and waist stay near ``q0``.
* Foot slip: the foot is the sole site (``left_foot`` / ``right_foot``); its
  contact weight is ``σ((h_c - h_foot) / k)`` from the site height, because
  the world model predicts kinematics, not contact forces.
* Energy: mechanical power of the PD actuators, with ``q* = offset + scale·a``
  and the kp / kd / effort limits of the MuJoCo position actuators.

Every term is a function of the kinematic state, the action and the command,
so the simulator and the world model score it with the same code.

Termination (fall only): ``h_root < 0.35 m`` or ``1 + u_z > 0.7`` with ``u``
the body-frame gravity direction (≈73° of tilt).

Frames: ``v_xy`` and the torso quantities are expressed in the heading (yaw-only)
frame of the root; ``ω_z`` is the world yaw rate.  The command is interpreted in
that same heading frame.  ``sin φ_torso`` is the lateral (heading-frame ``y``)
component of the torso's up axis, which equals the sine of the roll angle for a
pure roll and ignores forward lean, as the paper specifies.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  yaw_quat,
)

TABLE_A6_TERMS: tuple[str, ...] = (
  "lin_vel",
  "yaw_rate",
  "action_rate",
  "joint_limit",
  "torso_lean",
  "torso_rate",
)
SHAPING_TERMS: tuple[str, ...] = ("posture", "foot_slip", "energy")
VELOCITY_REWARD_TERMS: tuple[str, ...] = TABLE_A6_TERMS + SHAPING_TERMS

JointValues = tuple[tuple[str, float], ...]
"""``((joint-name regex, value), ...)``; resolved against the robot's joints."""

#: Posture tolerances (rad), from mjlab's G1 velocity task.  Standing is
#: looser than mjlab's 0.05 because this is a quadratic penalty, not a kernel.
POSTURE_STD_STANDING: JointValues = ((".*", 0.1),)
POSTURE_STD_WALKING: JointValues = (
  (r".*hip_pitch.*", 0.3),
  (r".*hip_roll.*", 0.15),
  (r".*hip_yaw.*", 0.15),
  (r".*knee.*", 0.35),
  (r".*ankle_pitch.*", 0.25),
  (r".*ankle_roll.*", 0.1),
  (r".*waist_yaw.*", 0.2),
  (r".*waist_roll.*", 0.08),
  (r".*waist_pitch.*", 0.1),
  (r".*shoulder_pitch.*", 0.15),
  (r".*shoulder_roll.*", 0.15),
  (r".*shoulder_yaw.*", 0.1),
  (r".*elbow.*", 0.15),
  (r".*wrist.*", 0.3),
)
POSTURE_STD_RUNNING: JointValues = (
  (r".*hip_pitch.*", 0.5),
  (r".*hip_roll.*", 0.2),
  (r".*hip_yaw.*", 0.2),
  (r".*knee.*", 0.6),
  (r".*ankle_pitch.*", 0.35),
  (r".*ankle_roll.*", 0.15),
  (r".*waist_yaw.*", 0.3),
  (r".*waist_roll.*", 0.08),
  (r".*waist_pitch.*", 0.2),
  (r".*shoulder_pitch.*", 0.5),
  (r".*shoulder_roll.*", 0.2),
  (r".*shoulder_yaw.*", 0.15),
  (r".*elbow.*", 0.35),
  (r".*wrist.*", 0.3),
)


@dataclass(frozen=True)
class VelocityRewardCfg:
  """Weights, kernel widths and fall thresholds (Table A.6 + shaping terms)."""

  dt: float = 0.02
  lin_vel_weight: float = 2.0
  lin_vel_std: float = 0.5
  """``exp(-e² / std²)``."""
  yaw_rate_weight: float = 2.0
  yaw_rate_denominator: float = 0.5
  """``exp(-e² / 0.5)``: the paper does **not** square this 0.5."""
  action_rate_weight: float = -0.3
  joint_limit_weight: float = -2.0
  torso_lean_weight: float = -4.0
  torso_rate_weight: float = -0.05
  posture_weight: float = -0.5
  posture_std_standing: JointValues = POSTURE_STD_STANDING
  posture_std_walking: JointValues = POSTURE_STD_WALKING
  posture_std_running: JointValues = POSTURE_STD_RUNNING
  posture_walking_speed: float = 0.05
  """Command speed ``‖c_xy‖ + |c_z|`` at which the walking tolerances apply
  (mjlab G1: any non-zero command walks; below it the robot should stand)."""
  posture_running_speed: float = 1.5
  foot_slip_weight: float = -0.2
  foot_site_names: tuple[str, ...] = ("left_foot", "right_foot")
  foot_contact_height: float = 0.015
  """Sole-site height (m) at which the contact weight is 0.5 (planted soles sit
  at -0.004..0.003 m on flat ground; 0.95 at 0, 0.05 at 0.03)."""
  foot_contact_sharpness: float = 0.005
  """Width (m) of the sigmoid that turns foot height into a contact weight."""
  energy_weight: float = -1e-3
  fall_height: float = 0.35
  fall_tilt: float = 0.7
  """Threshold on ``1 + u_z`` (u = body-frame gravity direction)."""

  def weights(self) -> dict[str, float]:
    return {
      "lin_vel": self.lin_vel_weight,
      "yaw_rate": self.yaw_rate_weight,
      "action_rate": self.action_rate_weight,
      "joint_limit": self.joint_limit_weight,
      "torso_lean": self.torso_lean_weight,
      "torso_rate": self.torso_rate_weight,
      "posture": self.posture_weight,
      "foot_slip": self.foot_slip_weight,
      "energy": self.energy_weight,
    }

  @classmethod
  def table_a6(cls, **overrides: object) -> VelocityRewardCfg:
    """The paper's reward only (shaping terms off), e.g. for old checkpoints."""
    return replace(
      cls(**overrides),  # type: ignore[arg-type]
      posture_weight=0.0,
      foot_slip_weight=0.0,
      energy_weight=0.0,
    )

  @property
  def max_step_reward(self) -> float:
    """Largest attainable per-step reward (both tracking kernels at 1)."""
    positive = sum(w for w in self.weights().values() if w > 0.0)
    return positive * self.dt


@dataclass
class VelocityRewardConstants:
  """Per-robot tensors the shaping terms need (built once from the env).

  ``J`` joints in ``robot.joint_names`` order, ``F`` feet.
  """

  default_joint_pos: torch.Tensor  # (J,)
  posture_std: torch.Tensor  # (3, J): standing, walking, running
  stiffness: torch.Tensor  # (J,)
  damping: torch.Tensor  # (J,)
  effort_limit: torch.Tensor  # (J,); inf where unlimited
  action_scale: torch.Tensor  # (J,)
  action_offset: torch.Tensor  # (J,)
  foot_body_names: tuple[str, ...] = field(default=())
  foot_site_offset: torch.Tensor | None = None  # (F, 3) in the body frame

  def to(self, device: torch.device | str) -> VelocityRewardConstants:
    moved = {
      name: (value.to(device) if isinstance(value, torch.Tensor) else value)
      for name, value in self.__dict__.items()
    }
    return VelocityRewardConstants(**moved)


def site_kinematics(
  body_pos_w: torch.Tensor,
  body_quat_w: torch.Tensor,
  body_lin_vel_w: torch.Tensor,
  body_ang_vel_w: torch.Tensor,
  offset_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """World position and linear velocity of points rigidly attached to bodies.

  ``body_*``: ``(..., F, 3|4)``; ``offset_b``: ``(F, 3)`` in each body frame.
  """
  r = quat_apply(body_quat_w, offset_b.expand_as(body_pos_w))
  return body_pos_w + r, body_lin_vel_w + torch.cross(body_ang_vel_w, r, dim=-1)


def posture_std_for_command(
  command: torch.Tensor, posture_std: torch.Tensor, cfg: VelocityRewardCfg
) -> torch.Tensor:
  """``(B, J)`` tolerances: the standing / walking / running row by speed."""
  speed = torch.linalg.norm(command[..., :2], dim=-1) + command[..., 2].abs()
  band = (speed >= cfg.posture_walking_speed).long() + (
    speed >= cfg.posture_running_speed
  ).long()
  return posture_std[band]


def velocity_reward_terms(
  *,
  root_quat: torch.Tensor,
  root_lin_vel_w: torch.Tensor,
  root_ang_vel_w: torch.Tensor,
  torso_quat: torch.Tensor,
  torso_ang_vel_w: torch.Tensor,
  joint_pos: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  action: torch.Tensor,
  prev_action: torch.Tensor,
  command: torch.Tensor,
  joint_vel: torch.Tensor,
  foot_pos_w: torch.Tensor,
  foot_lin_vel_w: torch.Tensor,
  constants: VelocityRewardConstants,
  cfg: VelocityRewardCfg,
) -> dict[str, torch.Tensor]:
  """Unweighted reward terms, each of shape ``(B,)``.  Differentiable.

  ``foot_pos_w`` / ``foot_lin_vel_w``: ``(B, F, 3)`` sole-site position (height
  above the ground in ``z``) and world linear velocity.
  """
  heading = yaw_quat(root_quat)
  lin_vel_h = quat_apply_inverse(heading, root_lin_vel_w)
  lin_err = torch.sum(torch.square(lin_vel_h[..., :2] - command[..., :2]), dim=-1)
  yaw_err = torch.square(root_ang_vel_w[..., 2] - command[..., 2])

  torso_up_w = matrix_from_quat(torso_quat)[..., :, 2]
  torso_up_h = quat_apply_inverse(heading, torso_up_w)
  torso_ang_vel_h = quat_apply_inverse(heading, torso_ang_vel_w)

  lower = soft_joint_pos_limits[..., 0]
  upper = soft_joint_pos_limits[..., 1]
  violation = (joint_pos - upper).clamp_min(0.0) + (lower - joint_pos).clamp_min(0.0)

  std = posture_std_for_command(command, constants.posture_std, cfg)
  posture = torch.mean(torch.square((joint_pos - constants.default_joint_pos) / std), dim=-1)

  contact = torch.sigmoid(
    (cfg.foot_contact_height - foot_pos_w[..., 2]) / cfg.foot_contact_sharpness
  )
  foot_slip = torch.sum(torch.sum(torch.square(foot_lin_vel_w[..., :2]), dim=-1) * contact, dim=-1)

  target = constants.action_offset + constants.action_scale * action
  torque = constants.stiffness * (target - joint_pos) - constants.damping * joint_vel
  torque = torch.maximum(torch.minimum(torque, constants.effort_limit), -constants.effort_limit)
  energy = torch.sum(torch.abs(torque * joint_vel), dim=-1)

  return {
    "lin_vel": torch.exp(-lin_err / cfg.lin_vel_std**2),
    "yaw_rate": torch.exp(-yaw_err / cfg.yaw_rate_denominator),
    "action_rate": torch.sum(torch.square(action - prev_action), dim=-1),
    "joint_limit": torch.sum(violation, dim=-1),
    "torso_lean": torch.square(torso_up_h[..., 1]),
    "torso_rate": torch.sum(torch.square(torso_ang_vel_h[..., :2]), dim=-1),
    "posture": posture,
    "foot_slip": foot_slip,
    "energy": energy,
  }


def velocity_reward(
  cfg: VelocityRewardCfg, **inputs: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Weighted per-step reward ``Σ w_k r_k Δt`` and the unweighted terms."""
  terms = velocity_reward_terms(cfg=cfg, **inputs)
  weights = cfg.weights()
  total = sum(weights[name] * value for name, value in terms.items())
  return total * cfg.dt, terms


def gravity_z(root_quat: torch.Tensor) -> torch.Tensor:
  """Body-frame z component of the world gravity direction: ``2(x²+y²) - 1``."""
  return 2.0 * torch.sum(root_quat[..., 1:3] ** 2, dim=-1) - 1.0


def hard_fall(
  root_height: torch.Tensor, root_quat: torch.Tensor, cfg: VelocityRewardCfg
) -> torch.Tensor:
  """Simulator termination: ``h < 0.35`` or ``1 + u_z > 0.7``."""
  return (root_height < cfg.fall_height) | (1.0 + gravity_z(root_quat) > cfg.fall_tilt)


def soft_fall_prob(
  root_height: torch.Tensor,
  root_quat: torch.Tensor,
  cfg: VelocityRewardCfg,
  softness: float = 0.05,
) -> torch.Tensor:
  """Differentiable fall probability used in imagination.

  Each condition is normalized by its threshold, like the motion task's
  ``soft_termination_prob``: ``d = σ(max(m_h, m_t) / softness)`` with
  ``m_h = (0.35 - h) / 0.35`` and ``m_t = (1 + u_z - 0.7) / 0.7``.  Both
  margins are 0 exactly at the simulator threshold, so ``d = 0.5`` there and
  the band is ``softness`` (5 %) of the threshold wide.
  """
  height_margin = (cfg.fall_height - root_height) / cfg.fall_height
  tilt_margin = (1.0 + gravity_z(root_quat) - cfg.fall_tilt) / cfg.fall_tilt
  return torch.sigmoid(torch.maximum(height_margin, tilt_margin) / softness)
