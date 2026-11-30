"""World model + BPTT on the PPO-style velocity task.

Same optimizer as :class:`SuperMimicVelocityTrainer`; the task-specific parts:

* Goal ``[vx, vy, ωz, sin 2πφ, cos 2πφ]``: the command plus the PPO 0.6 s
  gait clock, zeroed while the command is near zero.  The phase advances with
  the episode step along each imagined rollout (the buffer logs the step).
* Heading control inside imagination: the logged record carries the heading
  target, and ``ωz`` is recomputed every imagined step from the imagined root
  yaw, exactly as mjlab's command term does in the simulator.
* Reward / termination: :mod:`supermimic.algo.velocity_ppo` (``is_terminated``
  uses the soft fall probability, so the expected fall penalty is optimized).
* Pushes: transitions with an external velocity kick are marked so world-model
  training windows never span them; the pushed states remain imagination
  starts, so the policy still learns to recover.
* Proprio noise matches the PPO actor (joint velocity ±1.5 rad/s).
* Episodes start at a random episode step, like rsl_rl's
  ``init_at_random_ep_len``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from supermimic.algo.representation import (
  PROPRIO_NOISE_HALF_WIDTHS,
  decompose_full_state,
  decompose_rep_state,
)
from supermimic.algo.velocity import site_kinematics
from supermimic.algo.velocity_ppo import (
  PPO_REWARD_TERMS,
  VelocityPPORewardCfg,
  angular_momentum,
  heading_yaw_rate,
  phase_observation,
  ppo_reward,
  ppo_soft_fall_prob,
)
from supermimic.algo.velocity_trainer import (
  SuperMimicVelocityCfg,
  SuperMimicVelocityTrainer,
)
from supermimic.mdp.velocity_ppo import pop_push_flags, velocity_ppo_reward_constants

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

PPO_GOAL_DIM = 5
PPO_RECORD_DIM = 5  # [vx, vy, ωz, heading_target, heading_active]
PPO_PROPRIO_NOISE = {**PROPRIO_NOISE_HALF_WIDTHS, "joint_vel": 1.5}


@dataclass
class SuperMimicVelocityPPOCfg(SuperMimicVelocityCfg):
  """:class:`SuperMimicVelocityCfg` for the PPO-style task."""

  init_at_random_ep_len: bool = True
  export_onnx: bool = False
  """The motion-format auto-export does not describe this goal; use
  ``export_velocity_onnx`` (Unitree deploy layout) instead."""

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.actor_obs_mode != "proprio":
      raise ValueError(
        "velocity_ppo_style needs actor_obs_mode='proprio' (the PPO actor and the "
        "Unitree deploy layout have no privileged rep_state input)."
      )


def ppo_reward_cfg_from_env(env: ManagerBasedRlEnv) -> VelocityPPORewardCfg:
  """Reward cfg carried by the env terms, with the live term weights."""
  rewards = env.cfg.rewards
  if "track_linear_velocity" not in rewards:
    raise ValueError("Not a PPO-style velocity env (no track_linear_velocity term)")
  shared = rewards["track_linear_velocity"].params.get("reward_cfg") or VelocityPPORewardCfg()
  weights = {
    f"{name}_weight": float(rewards[name].weight) if name in rewards else 0.0
    for name in PPO_REWARD_TERMS
  }
  fall = env.cfg.terminations.get("fell_over")
  if fall is None:
    raise ValueError("PPO-style velocity env has no 'fell_over' termination")
  tilt = math.degrees(float(fall.params["limit_angle"]))
  return replace(shared, dt=env.step_dt, fall_tilt_deg=tilt, **weights)


class SuperMimicVelocityPPOTrainer(SuperMimicVelocityTrainer):
  """World-model policy optimization on the PPO-style velocity task."""

  goal_dim = PPO_GOAL_DIM
  command_record_dim = PPO_RECORD_DIM

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    cfg: SuperMimicVelocityPPOCfg,
    *,
    log_dir: str | Path | None = None,
  ) -> None:
    super().__init__(env, cfg, log_dir=log_dir)
    term_cfg = self.velocity_command.cfg
    self._heading_command = bool(term_cfg.heading_command)
    self._heading_stiffness = float(term_cfg.heading_control_stiffness)
    self._yaw_low, self._yaw_high = (float(v) for v in term_cfg.ranges.ang_vel_z)
    self.body_indices = self.spec.tracked_body_indices[3:].clone()
    self.pushes_logged = 0

  # ------------------------------------------------------------------
  # hooks
  # ------------------------------------------------------------------
  def _reward_cfg_from_env(self, env: ManagerBasedRlEnv) -> VelocityPPORewardCfg:  # type: ignore[override]
    return ppo_reward_cfg_from_env(env)

  def _reward_constants(self, env: ManagerBasedRlEnv):
    return velocity_ppo_reward_constants(env, self.reward_cfg)

  def _tracked_body_names(self) -> tuple[str, ...]:
    c = self.reward_constants
    return (self.cfg.torso_body_name, *c.foot_body_names, *c.body_names)

  def _configure_representation(self) -> None:
    self.representation.proprio_noise_half_widths = PPO_PROPRIO_NOISE

  def _phase(self, steps: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    return phase_observation(steps, command, self.reward_cfg, self.env.step_dt)

  def policy_goal(self) -> torch.Tensor:
    command = self.current_command()
    return torch.cat([command, self._phase(self.env.episode_length_buf, command)], dim=-1)

  def _command_record(self) -> torch.Tensor:
    term = self.velocity_command
    command = self.current_command()
    if self._heading_command:
      active = (term.is_heading_env & ~term.is_standing_env).to(command.dtype)
      target = term.heading_target.to(command.dtype)
    else:
      active = torch.zeros_like(command[:, 0])
      target = torch.zeros_like(command[:, 0])
    return torch.cat([command, target[:, None], active[:, None]], dim=-1)

  def _after_transition_logged(self) -> None:
    pushed = pop_push_flags(self.env)
    self.buffer.mark_breaks(pushed)

  def _imagined_goal(
    self, record: torch.Tensor, steps: torch.Tensor, aux: torch.Tensor
  ) -> torch.Tensor:
    yaw_rate = heading_yaw_rate(
      record[:, 3], aux[:, 3:7], self._heading_stiffness, self._yaw_low, self._yaw_high
    )
    wz = torch.where(record[:, 4] > 0.5, yaw_rate, record[:, 2])
    command = torch.stack([record[:, 0], record[:, 1], wz], dim=-1)
    return torch.cat([command, self._phase(steps, command)], dim=-1)

  # ------------------------------------------------------------------
  # training loop pieces
  # ------------------------------------------------------------------
  def initialize(self) -> None:
    super().initialize()
    if getattr(self.cfg, "init_at_random_ep_len", False):
      env = self.env
      env.episode_length_buf[:] = torch.randint_like(
        env.episode_length_buf, high=int(env.max_episode_length)
      )

  def sample_commands(self, n: int) -> torch.Tensor:  # type: ignore[override]
    """Fresh command records from the env's live (curriculum) distribution."""
    ranges = self.velocity_command.cfg.ranges
    dev = self.device
    u = torch.rand(n, 4, device=dev, generator=self._rng)
    vx = ranges.lin_vel_x[0] + u[:, 0] * (ranges.lin_vel_x[1] - ranges.lin_vel_x[0])
    vy = ranges.lin_vel_y[0] + u[:, 1] * (ranges.lin_vel_y[1] - ranges.lin_vel_y[0])
    wz = ranges.ang_vel_z[0] + u[:, 2] * (ranges.ang_vel_z[1] - ranges.ang_vel_z[0])
    if self._heading_command:
      heading = -math.pi + u[:, 3] * (2.0 * math.pi)
      active = torch.ones_like(vx)
    else:
      heading = torch.zeros_like(vx)
      active = torch.zeros_like(vx)
    record = torch.stack([vx, vy, wz, heading, active], dim=-1)
    standing = torch.rand(n, device=dev, generator=self._rng) < self._standing_prob
    return torch.where(standing[:, None], torch.zeros_like(record), record)

  def _imagine_step(
    self,
    aux: torch.Tensor,
    rep: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    context: torch.Tensor,
    command: torch.Tensor,
    steps: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamics → FK (torso, feet, all links) → PPO-style reward → soft fall."""
    next_aux, next_rep = self.world_model(aux, rep, action, context)
    full_state = self.representation.reconstruct_full_state(next_aux, next_rep)
    root_pos, root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel = (
      decompose_full_state(full_state, self.spec.num_joints)
    )
    body_pos, body_quat, body_lin_vel, body_ang_vel = self.forward_kinematics(
      root_pos, root_quat, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    )
    c = self.reward_constants
    feet = self.foot_indices
    foot_pos, foot_vel = site_kinematics(
      body_pos[:, feet],
      body_quat[:, feet],
      body_lin_vel[:, feet],
      body_ang_vel[:, feet],
      c.foot_site_offset,
    )
    links = self.body_indices
    # ξ columns 1:4 are the torso body_ipos, normalized by the DR range.
    sim_ctx = self.extractor.sim_context
    torso_com = context[:, 1:4] * sim_ctx.scale[1:4] + sim_ctx.mean[1:4]
    angmom = angular_momentum(
      body_pos[:, links],
      body_quat[:, links],
      body_lin_vel[:, links],
      body_ang_vel[:, links],
      c,
      torso_com=torso_com,
    )
    prev_joint_vel = decompose_rep_state(rep, self.spec.num_joints)[5]
    term_prob = ppo_soft_fall_prob(root_quat, self.reward_cfg, self.cfg.termination_softness)
    reward, _ = ppo_reward(
      self.reward_cfg,
      root_quat=root_quat,
      root_lin_vel_w=root_lin_vel,
      root_ang_vel_w=root_ang_vel,
      torso_quat=body_quat[:, self.torso_index],
      torso_ang_vel_w=body_ang_vel[:, self.torso_index],
      joint_pos=joint_pos,
      joint_vel=joint_vel,
      prev_joint_vel=prev_joint_vel,
      soft_joint_pos_limits=self.soft_joint_pos_limits,
      action=action,
      prev_action=prev_action,
      command=command[:, :3],
      reward_steps=steps + 1,
      foot_pos_w=foot_pos,
      foot_lin_vel_w=foot_vel,
      angmom_w=angmom,
      terminated=term_prob,
      constants=c,
    )
    return next_aux, next_rep, reward, term_prob

  def _record_tracking_error(self, state: torch.Tensor, command: torch.Tensor) -> None:
    """Body-frame errors, as the PPO task measures them."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    _, root_quat, _, lin_w, ang_w, _ = decompose_full_state(state, self.spec.num_joints)
    v_b = quat_apply_inverse(root_quat, lin_w)
    w_b = quat_apply_inverse(root_quat, ang_w)
    self._tracking_error["lin_vel_error"].copy_(
      torch.linalg.norm(v_b[:, :2] - command[:, :2], dim=-1)
    )
    self._tracking_error["yaw_rate_error"].copy_((w_b[:, 2] - command[:, 2]).abs())
