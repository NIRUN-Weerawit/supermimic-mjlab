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

Termination (fall only): ``h_root < 0.35 m`` or ``1 + u_z > 0.7`` with ``u``
the body-frame gravity direction (≈73° of tilt).

Frames: ``v_xy`` and the torso quantities are expressed in the heading (yaw-only)
frame of the root; ``ω_z`` is the world yaw rate.  The command is interpreted in
that same heading frame.  ``sin φ_torso`` is the lateral (heading-frame ``y``)
component of the torso's up axis, which equals the sine of the roll angle for a
pure roll and ignores forward lean, as the paper specifies.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, yaw_quat

VELOCITY_REWARD_TERMS: tuple[str, ...] = (
  "lin_vel",
  "yaw_rate",
  "action_rate",
  "joint_limit",
  "torso_lean",
  "torso_rate",
)


@dataclass(frozen=True)
class VelocityRewardCfg:
  """Weights, kernel widths and fall thresholds of Table A.6."""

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
    }

  @property
  def max_step_reward(self) -> float:
    """Largest attainable per-step reward (both tracking kernels at 1)."""
    positive = sum(w for w in self.weights().values() if w > 0.0)
    return positive * self.dt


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
  cfg: VelocityRewardCfg,
) -> dict[str, torch.Tensor]:
  """Unweighted Table A.6 terms, each of shape ``(B,)``.  Differentiable."""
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

  return {
    "lin_vel": torch.exp(-lin_err / cfg.lin_vel_std**2),
    "yaw_rate": torch.exp(-yaw_err / cfg.yaw_rate_denominator),
    "action_rate": torch.sum(torch.square(action - prev_action), dim=-1),
    "joint_limit": torch.sum(violation, dim=-1),
    "torso_lean": torch.square(torso_up_h[..., 1]),
    "torso_rate": torch.sum(torch.square(torso_ang_vel_h[..., :2]), dim=-1),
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
