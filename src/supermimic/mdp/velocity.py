"""Simulator-side terms of the reference-free velocity task.

These wrap :mod:`supermimic.algo.velocity` so the env reward/termination and
the imagined (world-model) reward/termination share one definition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from supermimic.algo.velocity import (
  VelocityRewardCfg,
  hard_fall,
  velocity_reward_terms,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_TORSO_INDEX_CACHE: dict[tuple[int, str], int] = {}


def _torso_index(env: ManagerBasedRlEnv, torso_body_name: str) -> int:
  key = (id(env), torso_body_name)
  if key not in _TORSO_INDEX_CACHE:
    ids, _ = env.scene["robot"].find_bodies(torso_body_name)
    if len(ids) != 1:
      raise ValueError(f"Expected one body named {torso_body_name!r}, got {ids}")
    _TORSO_INDEX_CACHE[key] = int(ids[0])
  return _TORSO_INDEX_CACHE[key]


def velocity_terms_from_env(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  torso_body_name: str = "torso_link",
  cfg: VelocityRewardCfg | None = None,
) -> dict[str, torch.Tensor]:
  """All unweighted Table A.6 terms for the current simulator state."""
  data = env.scene["robot"].data
  torso = _torso_index(env, torso_body_name)
  return velocity_reward_terms(
    root_quat=data.root_link_quat_w,
    root_lin_vel_w=data.root_link_lin_vel_w,
    root_ang_vel_w=data.root_link_ang_vel_w,
    torso_quat=data.body_link_quat_w[:, torso],
    torso_ang_vel_w=data.body_link_ang_vel_w[:, torso],
    joint_pos=data.joint_pos,
    soft_joint_pos_limits=data.soft_joint_pos_limits,
    action=env.action_manager.action,
    prev_action=env.action_manager.prev_action,
    command=env.command_manager.get_command(command_name),
    cfg=cfg or VelocityRewardCfg(dt=env.step_dt),
  )


def velocity_reward_term(
  env: ManagerBasedRlEnv,
  term: str,
  command_name: str = "twist",
  torso_body_name: str = "torso_link",
) -> torch.Tensor:
  """One unweighted Table A.6 term; the reward manager applies ``weight · Δt``."""
  return velocity_terms_from_env(env, command_name, torso_body_name)[term]


def root_fall(
  env: ManagerBasedRlEnv,
  height: float = 0.35,
  tilt: float = 0.7,
) -> torch.Tensor:
  """Fall-only termination of Table A.6 (root height or tilt)."""
  data = env.scene["robot"].data
  root_height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  cfg = VelocityRewardCfg(fall_height=height, fall_tilt=tilt)
  return hard_fall(root_height, data.root_link_quat_w, cfg)
