"""Velocity task shaped like unitree_rl_mjlab's PPO recipe, scored analytically.

Same robot, actions and policy optimizer as :mod:`supermimic.algo.velocity`
(world model + BPTT), but the reward, termination, observation extras and
command process follow ``Unitree-G1-Flat`` (unitree_rl_mjlab
``src/tasks/velocity``) as closely as a kinematic, differentiable reward
allows.  Every term below is a function of the kinematic state, the action,
the command and the episode step, so the simulator and the world model score
it with the same code.

=====================  ===============================================  =========
term                   value                                            weight
=====================  ===============================================  =========
track_linear_velocity  exp(-(‖c_xy - v_b,xy‖² + 2 v_b,z²) / 0.25)       1.0
track_angular_velocity exp(-((c_z - ω_b,z)² + 0.05 ‖ω_b,xy‖²) / 0.5)    1.0
body_orientation_l2    ‖g_xy‖² of the torso                             -1.0
pose                   exp(-mean_j (q - q0)² / σ_j(c)²)                 1.0
body_ang_vel           ω_xy² of the torso (world frame)                 -0.05
angular_momentum       ‖L‖², whole-body angular momentum about its COM  -0.025
is_terminated          1 on a fall (soft probability in imagination)    -200
joint_acc_l2           Σ q̈², q̈ = Δq̇ / Δt                               -2.5e-7
joint_pos_limits       Σ soft-limit violation                           -10
action_rate_l2         ‖a_t - a_{t-1}‖²                                 -0.05
foot_gait              mean_f [stance_f == contact_f], 0.6 s clock      0.5
foot_clearance         Σ_f |z_f - 0.10| ‖v_f,xy‖                        -1.0
foot_slip              Σ_f ‖v_f,xy‖² contact_f                          -0.25
stand_still            Σ (q - q0)² when standing                        -1.0
=====================  ===============================================  =========

``c_xy`` / ``c_z`` are the body-frame command (``v_b``, ``ω_b`` are root
velocities in the full body frame, as in the PPO task).  Terms with a command
gate are active only when ``‖c_xy‖ + |c_z| > 0.1`` (``stand_still`` only when
``≤ 0.1``).  Fall: root tilt above 70° (no height check).

Differences from the PPO task that a world model cannot avoid:

* ``soft_landing`` and ``self_collisions`` need contact forces: dropped.
* Foot contact is ``σ((h_c - h_foot) / k)`` of the sole-site height instead of
  a contact sensor (``foot_gait`` compares the stance flag with that weight).
* ``joint_acc_l2`` uses the per-control-step difference of joint velocity
  (the sim's ``qacc`` is not part of the state).
* ``angular_momentum`` uses nominal link masses and inertias; the torso COM
  is the per-env randomized one (simulator: the model; imagination: recovered
  from the context ``ξ``).
* Foot sites: the sole point of Unitree's G1 (z = -0.035 in the ankle-roll
  link); mjlab 1.6.1's asset puts the same site 2 mm lower.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from supermimic.algo.velocity import JointValues

PPO_REWARD_TERMS: tuple[str, ...] = (
  "track_linear_velocity",
  "track_angular_velocity",
  "body_orientation_l2",
  "pose",
  "body_ang_vel",
  "angular_momentum",
  "is_terminated",
  "joint_acc_l2",
  "joint_pos_limits",
  "action_rate_l2",
  "foot_gait",
  "foot_clearance",
  "foot_slip",
  "stand_still",
)

#: Unitree G1 posture tolerances (unitree_rl_mjlab config/g1/env_cfgs.py).
PPO_POSTURE_STD_STANDING: JointValues = ((".*", 0.05),)
PPO_POSTURE_STD_WALKING: JointValues = (
  (r".*hip_pitch.*", 0.5),
  (r".*hip_roll.*", 0.15),
  (r".*hip_yaw.*", 0.15),
  (r".*knee.*", 0.5),
  (r".*ankle_pitch.*", 0.15),
  (r".*ankle_roll.*", 0.1),
  (r".*waist_yaw.*", 0.15),
  (r".*waist_roll.*", 0.1),
  (r".*waist_pitch.*", 0.1),
  (r".*shoulder_pitch.*", 0.15),
  (r".*shoulder_roll.*", 0.1),
  (r".*shoulder_yaw.*", 0.1),
  (r".*elbow.*", 0.1),
  (r".*wrist.*", 0.1),
)
PPO_POSTURE_STD_RUNNING: JointValues = (
  (r".*hip_pitch.*", 0.5),
  (r".*hip_roll.*", 0.25),
  (r".*hip_yaw.*", 0.25),
  (r".*knee.*", 0.5),
  (r".*ankle_pitch.*", 0.25),
  (r".*ankle_roll.*", 0.1),
  (r".*waist_yaw.*", 0.25),
  (r".*waist_roll.*", 0.1),
  (r".*waist_pitch.*", 0.1),
  (r".*shoulder_pitch.*", 0.25),
  (r".*shoulder_roll.*", 0.1),
  (r".*shoulder_yaw.*", 0.1),
  (r".*elbow.*", 0.1),
  (r".*wrist.*", 0.1),
)


@dataclass(frozen=True)
class VelocityPPORewardCfg:
  """Weights and parameters of the PPO-style reward and termination."""

  dt: float = 0.02
  track_linear_velocity_weight: float = 1.0
  track_linear_velocity_std: float = 0.5
  track_angular_velocity_weight: float = 1.0
  track_angular_velocity_std: float = math.sqrt(0.5)
  body_orientation_l2_weight: float = -1.0
  pose_weight: float = 1.0
  posture_std_standing: JointValues = PPO_POSTURE_STD_STANDING
  posture_std_walking: JointValues = PPO_POSTURE_STD_WALKING
  posture_std_running: JointValues = PPO_POSTURE_STD_RUNNING
  posture_walking_speed: float = 0.1
  posture_running_speed: float = 1.5
  body_ang_vel_weight: float = -0.05
  angular_momentum_weight: float = -0.025
  is_terminated_weight: float = -200.0
  joint_acc_l2_weight: float = -2.5e-7
  joint_pos_limits_weight: float = -10.0
  action_rate_l2_weight: float = -0.05
  foot_gait_weight: float = 0.5
  gait_period: float = 0.6
  gait_offsets: tuple[float, ...] = (0.0, 0.5)
  gait_stance_threshold: float = 0.56
  foot_clearance_weight: float = -1.0
  foot_clearance_target: float = 0.10
  foot_slip_weight: float = -0.25
  stand_still_weight: float = -1.0
  command_threshold: float = 0.1
  """Gate on ``‖c_xy‖ + |c_z|`` for the gait/clearance/slip/stand-still terms."""
  phase_command_threshold: float = 0.1
  """The phase observation is zeroed when ``‖c‖₂ < 0.1`` (PPO ``mdp.phase``)."""
  foot_site_names: tuple[str, ...] = ("left_foot", "right_foot")
  foot_site_z: float | None = -0.035
  """Sole-site z in the ankle-roll link (Unitree g1.xml); None keeps the model's."""
  foot_contact_height: float = 0.015
  foot_contact_sharpness: float = 0.005
  fall_tilt_deg: float = 70.0
  """Root tilt that ends the episode (PPO ``bad_orientation``)."""

  def weights(self) -> dict[str, float]:
    return {name: float(getattr(self, f"{name}_weight")) for name in PPO_REWARD_TERMS}

  @property
  def max_step_reward(self) -> float:
    """Largest attainable per-step reward (every bounded bonus at 1)."""
    return sum(w for w in self.weights().values() if w > 0.0) * self.dt

  @property
  def fall_tilt_margin(self) -> float:
    """Threshold on ``1 + g_z`` equivalent to ``fall_tilt_deg``."""
    return 1.0 - math.cos(math.radians(self.fall_tilt_deg))


@dataclass
class VelocityPPORewardConstants:
  """Per-robot tensors the PPO-style terms need (built once from the env)."""

  default_joint_pos: torch.Tensor  # (J,)
  posture_std: torch.Tensor  # (3, J): standing, walking, running
  foot_site_offset: torch.Tensor  # (F, 3) in the parent body frame
  foot_body_names: tuple[str, ...]
  body_names: tuple[str, ...]  # bodies used for the angular momentum
  body_mass: torch.Tensor  # (N,)
  body_com: torch.Tensor  # (N, 3) COM in the body frame
  body_inertia_quat: torch.Tensor  # (N, 4) principal axes in the body frame
  body_inertia: torch.Tensor  # (N, 3) principal moments
  torso_link_index: int = -1  # position of the randomized-COM link in body_names
  extra: dict = field(default_factory=dict)

  def to(self, device: torch.device | str) -> VelocityPPORewardConstants:
    moved = {
      k: (v.to(device) if isinstance(v, torch.Tensor) else v)
      for k, v in self.__dict__.items()
    }
    return VelocityPPORewardConstants(**moved)


# ----------------------------------------------------------------------
# helpers shared by the env side and imagination
# ----------------------------------------------------------------------
def command_speed(command: torch.Tensor) -> torch.Tensor:
  """``‖c_xy‖ + |c_z|`` (the PPO gate quantity)."""
  return torch.linalg.norm(command[..., :2], dim=-1) + command[..., 2].abs()


def gait_phase(steps: torch.Tensor, cfg: VelocityPPORewardCfg, dt: float) -> torch.Tensor:
  """Global clock in ``[0, 1)`` from the episode step."""
  return torch.remainder(steps.to(torch.float32) * dt, cfg.gait_period) / cfg.gait_period


def phase_observation(
  steps: torch.Tensor, command: torch.Tensor, cfg: VelocityPPORewardCfg, dt: float
) -> torch.Tensor:
  """``[sin 2πφ, cos 2πφ]``, zero while ``‖c‖₂ < 0.1`` (PPO ``mdp.phase``)."""
  phi = gait_phase(steps, cfg, dt) * (2.0 * math.pi)
  obs = torch.stack([torch.sin(phi), torch.cos(phi)], dim=-1)
  moving = torch.linalg.norm(command[..., :3], dim=-1) >= cfg.phase_command_threshold
  return obs * moving[..., None].to(obs.dtype)


def heading_of(quat: torch.Tensor) -> torch.Tensor:
  """Yaw of the body x-axis in the world (mjlab ``heading_w``).

  Closed form of ``atan2`` of ``R @ [1, 0, 0]`` (no host tensors, so it is
  safe inside CUDA graph capture).
  """
  w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
  return torch.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
  return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def heading_yaw_rate(
  heading_target: torch.Tensor,
  root_quat: torch.Tensor,
  stiffness: float,
  low: float,
  high: float,
) -> torch.Tensor:
  """``clip(k · wrap(ψ* - ψ), low, high)`` (mjlab heading control)."""
  error = wrap_to_pi(heading_target - heading_of(root_quat))
  return torch.clamp(stiffness * error, low, high)


def foot_contact_weight(foot_pos_w: torch.Tensor, cfg: VelocityPPORewardCfg) -> torch.Tensor:
  return torch.sigmoid((cfg.foot_contact_height - foot_pos_w[..., 2]) / cfg.foot_contact_sharpness)


def angular_momentum(
  body_pos_w: torch.Tensor,
  body_quat_w: torch.Tensor,
  body_lin_vel_w: torch.Tensor,
  body_ang_vel_w: torch.Tensor,
  constants: VelocityPPORewardConstants,
  torso_com: torch.Tensor | None = None,
) -> torch.Tensor:
  """Whole-body angular momentum about the total COM, world frame ``(B, 3)``.

  ``torso_com`` ``(B, 3)``: per-env COM of ``constants.torso_link_index`` in
  its body frame (domain randomization); the nominal one when ``None``.

  Same quantity as MuJoCo's ``subtreeangmom`` of the root body:
  ``Σ m_i (c_i - c) × (ċ_i - ċ) + R_i I_i R_iᵀ ω_i``.  Body velocities are
  those of the body origin; the COM velocity adds ``ω × r``.
  """
  mass = constants.body_mass  # (N,)
  body_com = constants.body_com.expand_as(body_pos_w)
  if torso_com is not None:
    i = constants.torso_link_index
    body_com = torch.cat(
      [body_com[..., :i, :], torso_com[..., None, :].to(body_com.dtype), body_com[..., i + 1 :, :]],
      dim=-2,
    )
  r = quat_apply(body_quat_w, body_com)
  com = body_pos_w + r
  com_vel = body_lin_vel_w + torch.cross(body_ang_vel_w, r, dim=-1)
  total = mass.sum()
  c = torch.sum(mass[:, None] * com, dim=-2, keepdim=True) / total
  cv = torch.sum(mass[:, None] * com_vel, dim=-2, keepdim=True) / total
  orbital = torch.sum(
    mass[:, None] * torch.cross(com - c, com_vel - cv, dim=-1), dim=-2
  )
  # Spin: rotate ω into the principal frame, scale, rotate back.
  from mjlab.utils.lab_api.math import quat_mul

  frame = quat_mul(body_quat_w, constants.body_inertia_quat.expand_as(body_quat_w))
  w_p = quat_apply_inverse(frame, body_ang_vel_w)
  spin = quat_apply(frame, constants.body_inertia * w_p)
  return orbital + spin.sum(dim=-2)


def _posture_std(command: torch.Tensor, constants, cfg: VelocityPPORewardCfg) -> torch.Tensor:
  speed = command_speed(command)
  band = (speed >= cfg.posture_walking_speed).long() + (
    speed >= cfg.posture_running_speed
  ).long()
  return constants.posture_std[band]


def ppo_reward_terms(
  *,
  root_quat: torch.Tensor,
  root_lin_vel_w: torch.Tensor,
  root_ang_vel_w: torch.Tensor,
  torso_quat: torch.Tensor,
  torso_ang_vel_w: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  prev_joint_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  action: torch.Tensor,
  prev_action: torch.Tensor,
  command: torch.Tensor,
  reward_steps: torch.Tensor,
  foot_pos_w: torch.Tensor,
  foot_lin_vel_w: torch.Tensor,
  angmom_w: torch.Tensor,
  terminated: torch.Tensor,
  constants: VelocityPPORewardConstants,
  cfg: VelocityPPORewardCfg,
) -> dict[str, torch.Tensor]:
  """Unweighted PPO-style terms, each ``(B,)``.  Differentiable.

  ``command`` is the body-frame ``[vx, vy, ωz]`` the actor acted on;
  ``reward_steps`` the episode step *after* the transition (the PPO reward is
  computed after ``episode_length_buf += 1``); ``terminated`` is the fall flag
  (simulator) or the soft fall probability (imagination).
  """
  v_b = quat_apply_inverse(root_quat, root_lin_vel_w)
  w_b = quat_apply_inverse(root_quat, root_ang_vel_w)
  lin_err = torch.sum(torch.square(command[..., :2] - v_b[..., :2]), dim=-1) + 2.0 * torch.square(
    v_b[..., 2]
  )
  ang_err = torch.square(command[..., 2] - w_b[..., 2]) + 0.05 * torch.sum(
    torch.square(w_b[..., :2]), dim=-1
  )
  down = torch.zeros_like(root_lin_vel_w)
  down[..., 2] = -1.0
  g_torso = quat_apply_inverse(torso_quat, down)

  speed = command_speed(command)
  active = (speed > cfg.command_threshold).to(joint_pos.dtype)
  standing = (speed <= cfg.command_threshold).to(joint_pos.dtype)

  deviation = joint_pos - constants.default_joint_pos
  std = _posture_std(command, constants, cfg)
  lower = soft_joint_pos_limits[..., 0]
  upper = soft_joint_pos_limits[..., 1]
  violation = (joint_pos - upper).clamp_min(0.0) + (lower - joint_pos).clamp_min(0.0)

  contact = foot_contact_weight(foot_pos_w, cfg)
  foot_speed_sq = torch.sum(torch.square(foot_lin_vel_w[..., :2]), dim=-1)
  foot_speed = torch.sqrt(foot_speed_sq + 1e-12)
  phi = gait_phase(reward_steps, cfg, cfg.dt)[..., None]
  # Offsets as python floats (one column per foot): no host->device copy.
  leg_phase = torch.cat(
    [torch.remainder(phi + off, 1.0) for off in cfg.gait_offsets], dim=-1
  )
  stance = (leg_phase < cfg.gait_stance_threshold).to(contact.dtype)
  gait = torch.mean(stance * contact + (1.0 - stance) * (1.0 - contact), dim=-1)

  return {
    "track_linear_velocity": torch.exp(-lin_err / cfg.track_linear_velocity_std**2),
    "track_angular_velocity": torch.exp(-ang_err / cfg.track_angular_velocity_std**2),
    "body_orientation_l2": torch.sum(torch.square(g_torso[..., :2]), dim=-1),
    "pose": torch.exp(-torch.mean(torch.square(deviation / std), dim=-1)),
    "body_ang_vel": torch.sum(torch.square(torso_ang_vel_w[..., :2]), dim=-1),
    "angular_momentum": torch.sum(torch.square(angmom_w), dim=-1),
    "is_terminated": terminated.to(joint_pos.dtype),
    "joint_acc_l2": torch.sum(torch.square((joint_vel - prev_joint_vel) / cfg.dt), dim=-1),
    "joint_pos_limits": torch.sum(violation, dim=-1),
    "action_rate_l2": torch.sum(torch.square(action - prev_action), dim=-1),
    "foot_gait": gait * active,
    "foot_clearance": torch.sum(
      torch.abs(foot_pos_w[..., 2] - cfg.foot_clearance_target) * foot_speed, dim=-1
    )
    * active,
    "foot_slip": torch.sum(foot_speed_sq * contact, dim=-1) * active,
    "stand_still": torch.sum(torch.square(deviation), dim=-1) * standing,
  }


def ppo_reward(
  cfg: VelocityPPORewardCfg, **inputs: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Weighted per-step reward ``Σ w_k r_k Δt`` and the unweighted terms."""
  terms = ppo_reward_terms(cfg=cfg, **inputs)
  weights = cfg.weights()
  total = sum(weights[name] * value for name, value in terms.items())
  return total * cfg.dt, terms


def ppo_hard_fall(root_quat: torch.Tensor, cfg: VelocityPPORewardCfg) -> torch.Tensor:
  """Root tilt above ``fall_tilt_deg`` (``1 + g_z > 1 - cos θ``)."""
  from supermimic.algo.velocity import gravity_z

  return 1.0 + gravity_z(root_quat) > cfg.fall_tilt_margin


def ppo_soft_fall_prob(
  root_quat: torch.Tensor, cfg: VelocityPPORewardCfg, softness: float = 0.05
) -> torch.Tensor:
  """Differentiable tilt-only fall probability (0.5 at the threshold)."""
  from supermimic.algo.velocity import gravity_z

  margin = (1.0 + gravity_z(root_quat) - cfg.fall_tilt_margin) / cfg.fall_tilt_margin
  return torch.sigmoid(margin / softness)
