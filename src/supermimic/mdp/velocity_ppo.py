"""Simulator-side terms of the PPO-style velocity task.

Wraps :mod:`supermimic.algo.velocity_ppo` so the env reward and the imagined
reward share one definition.  All terms are computed once per env step and
memoised (``joint_acc_l2`` needs the previous joint velocity, so the cache
also carries that).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from supermimic.algo.velocity import site_kinematics
from supermimic.algo.velocity_ppo import (
  VelocityPPORewardCfg,
  VelocityPPORewardConstants,
  angular_momentum,
  ppo_reward_terms,
)
from supermimic.mdp.velocity import _resolve_joint_values, foot_sites

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_CACHE_ATTR = "_supermimic_velocity_ppo_cache"
PUSH_FLAG_ATTR = "_supermimic_pushed"


def _model_body_id(model, name: str) -> int:
  import mujoco

  for i in range(model.nbody):
    full = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    if full == name or full.split("/")[-1] == name:
      return i
  raise ValueError(f"No body named {name!r}")


def velocity_ppo_reward_constants(
  env: ManagerBasedRlEnv, cfg: VelocityPPORewardCfg
) -> VelocityPPORewardConstants:
  robot = env.scene["robot"]
  joint_names = list(robot.joint_names)
  model = env.sim.mj_model
  foot_bodies, foot_offset = foot_sites(env, cfg.foot_site_names)
  if cfg.foot_site_z is not None:
    foot_offset = foot_offset.clone()
    foot_offset[:, 2] = cfg.foot_site_z
  posture_std = torch.tensor(
    [
      _resolve_joint_values(cfg.posture_std_standing, joint_names),
      _resolve_joint_values(cfg.posture_std_walking, joint_names),
      _resolve_joint_values(cfg.posture_std_running, joint_names),
    ]
  )
  body_names = tuple(robot.body_names)
  ids = [_model_body_id(model, n) for n in body_names]
  as_t = lambda a: torch.tensor(a, dtype=torch.float32)
  return VelocityPPORewardConstants(
    default_joint_pos=robot.data.default_joint_pos[0].detach().float().cpu().clone(),
    posture_std=posture_std,
    foot_site_offset=foot_offset,
    foot_body_names=foot_bodies,
    body_names=body_names,
    body_mass=as_t(model.body_mass[ids]),
    body_com=as_t(model.body_ipos[ids]),
    body_inertia_quat=as_t(model.body_iquat[ids]),
    body_inertia=as_t(model.body_inertia[ids]),
    torso_link_index=body_names.index("torso_link"),
  ).to(env.device)


def _cache(env: ManagerBasedRlEnv, cfg: VelocityPPORewardCfg, torso: str) -> dict[str, Any]:
  cache = getattr(env, _CACHE_ATTR, None)
  if cache is None or cache["cfg"] != cfg:
    robot = env.scene["robot"]
    constants = velocity_ppo_reward_constants(env, cfg)
    foot_ids, _ = robot.find_bodies(constants.foot_body_names, preserve_order=True)
    torso_ids, _ = robot.find_bodies(torso)
    cache = {
      "cfg": cfg,
      "constants": constants,
      "foot_ids": list(foot_ids),
      "torso": int(torso_ids[0]),
      "torso_model_id": _model_body_id(env.sim.mj_model, torso),
      "step": None,
      "terms": None,
      "prev_joint_vel": robot.data.joint_vel.clone(),
    }
    setattr(env, _CACHE_ATTR, cache)
  return cache


def velocity_ppo_terms_from_env(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  torso_body_name: str = "torso_link",
  cfg: VelocityPPORewardCfg | None = None,
) -> dict[str, torch.Tensor]:
  """All unweighted terms for the current simulator step (memoised per step)."""
  cfg = cfg or VelocityPPORewardCfg(dt=env.step_dt)
  cache = _cache(env, cfg, torso_body_name)
  step = int(env.common_step_counter)
  if cache["step"] == step and cache["terms"] is not None:
    return cache["terms"]
  constants: VelocityPPORewardConstants = cache["constants"]
  robot = env.scene["robot"]
  data = robot.data
  origins = env.scene.env_origins[:, None, :]
  feet = cache["foot_ids"]
  foot_pos, foot_vel = site_kinematics(
    data.body_link_pos_w[:, feet] - origins,
    data.body_link_quat_w[:, feet],
    data.body_link_lin_vel_w[:, feet],
    data.body_link_ang_vel_w[:, feet],
    constants.foot_site_offset,
  )
  angmom = angular_momentum(
    data.body_link_pos_w - origins,
    data.body_link_quat_w,
    data.body_link_lin_vel_w,
    data.body_link_ang_vel_w,
    constants,
    torso_com=env.sim.model.body_ipos[:, cache["torso_model_id"]],
  )
  # First step of an episode: the previous velocity is the reset velocity,
  # which is zero (reset velocity range (0, 0)), as stored in the buffer.
  fresh = (env.episode_length_buf <= 1)[:, None]
  prev_vel = torch.where(fresh, torch.zeros_like(data.joint_vel), cache["prev_joint_vel"])
  torso = cache["torso"]
  terms = ppo_reward_terms(
    root_quat=data.root_link_quat_w,
    root_lin_vel_w=data.root_link_lin_vel_w,
    root_ang_vel_w=data.root_link_ang_vel_w,
    torso_quat=data.body_link_quat_w[:, torso],
    torso_ang_vel_w=data.body_link_ang_vel_w[:, torso],
    joint_pos=data.joint_pos,
    joint_vel=data.joint_vel,
    prev_joint_vel=prev_vel,
    soft_joint_pos_limits=data.soft_joint_pos_limits,
    action=env.action_manager.action,
    prev_action=env.action_manager.prev_action,
    command=env.command_manager.get_command(command_name),
    reward_steps=env.episode_length_buf,
    foot_pos_w=foot_pos,
    foot_lin_vel_w=foot_vel,
    angmom_w=angmom,
    terminated=env.termination_manager.terminated,
    constants=constants,
    cfg=cfg,
  )
  cache["prev_joint_vel"] = data.joint_vel.clone()
  cache["step"] = step
  cache["terms"] = terms
  return terms


def velocity_ppo_reward_term(
  env: ManagerBasedRlEnv,
  term: str,
  command_name: str = "twist",
  torso_body_name: str = "torso_link",
  reward_cfg: VelocityPPORewardCfg | None = None,
) -> torch.Tensor:
  """One unweighted term; the reward manager applies ``weight · Δt``."""
  return velocity_ppo_terms_from_env(env, command_name, torso_body_name, reward_cfg)[term]


def tracked_push_by_setting_velocity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  velocity_range: dict[str, tuple[float, float]],
  asset_cfg: Any = None,
) -> None:
  """mjlab ``push_by_setting_velocity`` that also flags the pushed envs.

  The trainer reads (and clears) ``env._supermimic_pushed`` after each step so
  the world model never trains on a transition with an external velocity kick.
  """
  from mjlab.envs.mdp.events import push_by_setting_velocity

  flags = getattr(env, PUSH_FLAG_ATTR, None)
  if flags is None:
    flags = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    setattr(env, PUSH_FLAG_ATTR, flags)
  if asset_cfg is None:
    push_by_setting_velocity(env, env_ids, velocity_range)
  else:
    push_by_setting_velocity(env, env_ids, velocity_range, asset_cfg)
  if env_ids is None:
    flags[:] = True
  else:
    flags[env_ids] = True


def pop_push_flags(env: ManagerBasedRlEnv) -> torch.Tensor:
  flags = getattr(env, PUSH_FLAG_ATTR, None)
  if flags is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  out = flags.clone()
  flags.zero_()
  return out
