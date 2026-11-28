"""Simulator-side terms of the reference-free velocity task.

These wrap :mod:`supermimic.algo.velocity` so the env reward/termination and
the imagined (world-model) reward/termination share one definition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from supermimic.algo.velocity import (
  VelocityRewardCfg,
  VelocityRewardConstants,
  hard_fall,
  site_kinematics,
  velocity_reward_terms,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

#: Per-env cache attribute (stored on the env, so it dies with it).
_CACHE_ATTR = "_supermimic_velocity_reward_cache"


def actuator_pd_gains(env: ManagerBasedRlEnv) -> dict[str, list[float | None]]:
  """kp / kd / effort limit of the MuJoCo position actuators, in joint order.

  ``None`` where a joint has no actuator (stiffness / damping) or no force
  limit (effort).
  """
  import mujoco

  model = env.sim.mj_model
  kp: dict[str, float] = {}
  kd: dict[str, float] = {}
  effort: dict[str, float] = {}
  for a in range(model.nu):
    if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
      continue
    joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])
    if joint is None:
      continue
    kp[joint] = float(model.actuator_gainprm[a, 0])
    kd[joint] = float(-model.actuator_biasprm[a, 2])
    if model.actuator_forcelimited[a]:
      effort[joint] = float(model.actuator_forcerange[a, 1])
  short = {name.split("/")[-1]: name for name in kp}
  ordered = [short.get(n, n) for n in env.scene["robot"].joint_names]
  return {
    "stiffness": [kp.get(n) for n in ordered],
    "damping": [kd.get(n) for n in ordered],
    "effort_limit": [effort.get(n) for n in ordered],
  }


def _resolve_joint_values(values: Any, joint_names: list[str]) -> list[float]:
  from mjlab.utils.lab_api.string import resolve_matching_names_values

  ids, _, resolved = resolve_matching_names_values(
    data=dict(values), list_of_strings=joint_names
  )
  out = [0.0] * len(joint_names)
  for i, v in zip(ids, resolved):
    out[i] = float(v)
  missing = [joint_names[i] for i in range(len(joint_names)) if i not in set(ids)]
  if missing:
    raise ValueError(f"Posture tolerances do not cover joints {missing}")
  return out


def foot_sites(env: ManagerBasedRlEnv, site_names: tuple[str, ...]):
  """``(parent body names, (F, 3) site offsets in the body frame)``."""
  import mujoco

  model = env.sim.mj_model
  bodies, offsets = [], []
  for name in site_names:
    site_id = -1
    for i in range(model.nsite):
      full = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or ""
      if full == name or full.split("/")[-1] == name:
        site_id = i
        break
    if site_id < 0:
      raise ValueError(f"No site named {name!r} in the robot model")
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.site_bodyid[site_id])
    bodies.append(body.split("/")[-1])
    offsets.append(torch.tensor(model.site_pos[site_id], dtype=torch.float32))
  return tuple(bodies), torch.stack(offsets)


def velocity_reward_constants(
  env: ManagerBasedRlEnv, cfg: VelocityRewardCfg
) -> VelocityRewardConstants:
  """Joint defaults, posture tolerances, PD gains, action mapping, feet."""
  robot = env.scene["robot"]
  joint_names = list(robot.joint_names)
  gains = actuator_pd_gains(env)
  missing = [n for n, k in zip(joint_names, gains["stiffness"]) if k is None]
  if missing:
    raise ValueError(f"No position actuator found for joints {missing}")
  action = env.action_manager.get_term("joint_pos")
  target_ids = getattr(action, "_target_ids", None)
  if target_ids is not None and not torch.equal(
    torch.as_tensor(target_ids).cpu(), torch.arange(len(joint_names))
  ):
    raise ValueError("The energy term assumes actions in robot joint order.")

  def row(value: Any) -> torch.Tensor:
    t = torch.as_tensor(value, dtype=torch.float32)
    t = t[0] if t.dim() > 1 else t
    return t.reshape(-1).expand(len(joint_names)).clone().cpu()

  foot_bodies, foot_offset = foot_sites(env, cfg.foot_site_names)
  posture_std = torch.tensor(
    [
      _resolve_joint_values(cfg.posture_std_standing, joint_names),
      _resolve_joint_values(cfg.posture_std_walking, joint_names),
      _resolve_joint_values(cfg.posture_std_running, joint_names),
    ]
  )
  return VelocityRewardConstants(
    default_joint_pos=robot.data.default_joint_pos[0].detach().float().cpu().clone(),
    posture_std=posture_std,
    stiffness=torch.tensor(gains["stiffness"]),
    damping=torch.tensor(gains["damping"]),
    effort_limit=torch.tensor(
      [float("inf") if e is None else e for e in gains["effort_limit"]]
    ),
    action_scale=row(action._scale),
    action_offset=row(action._offset),
    foot_body_names=foot_bodies,
    foot_site_offset=foot_offset,
  ).to(env.device)


def _cache(env: ManagerBasedRlEnv, cfg: VelocityRewardCfg) -> dict[str, Any]:
  cache = getattr(env, _CACHE_ATTR, None)
  if cache is None or cache["cfg"] != cfg:
    robot = env.scene["robot"]
    constants = velocity_reward_constants(env, cfg)
    foot_ids, _ = robot.find_bodies(constants.foot_body_names, preserve_order=True)
    cache = {
      "cfg": cfg,
      "constants": constants,
      "foot_ids": list(foot_ids),
      "torso": {},
    }
    setattr(env, _CACHE_ATTR, cache)
  return cache


def _torso_index(env: ManagerBasedRlEnv, cache: dict[str, Any], name: str) -> int:
  if name not in cache["torso"]:
    ids, _ = env.scene["robot"].find_bodies(name)
    if len(ids) != 1:
      raise ValueError(f"Expected one body named {name!r}, got {ids}")
    cache["torso"][name] = int(ids[0])
  return cache["torso"][name]


def velocity_terms_from_env(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  torso_body_name: str = "torso_link",
  cfg: VelocityRewardCfg | None = None,
) -> dict[str, torch.Tensor]:
  """All unweighted reward terms for the current simulator state."""
  cfg = cfg or VelocityRewardCfg(dt=env.step_dt)
  cache = _cache(env, cfg)
  constants: VelocityRewardConstants = cache["constants"]
  data = env.scene["robot"].data
  torso = _torso_index(env, cache, torso_body_name)
  feet = cache["foot_ids"]
  foot_pos, foot_vel = site_kinematics(
    data.body_link_pos_w[:, feet] - env.scene.env_origins[:, None, :],
    data.body_link_quat_w[:, feet],
    data.body_link_lin_vel_w[:, feet],
    data.body_link_ang_vel_w[:, feet],
    constants.foot_site_offset,  # type: ignore[arg-type]
  )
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
    joint_vel=data.joint_vel,
    foot_pos_w=foot_pos,
    foot_lin_vel_w=foot_vel,
    constants=constants,
    cfg=cfg,
  )


def velocity_reward_term(
  env: ManagerBasedRlEnv,
  term: str,
  command_name: str = "twist",
  torso_body_name: str = "torso_link",
  reward_cfg: VelocityRewardCfg | None = None,
) -> torch.Tensor:
  """One unweighted term; the reward manager applies ``weight · Δt``."""
  return velocity_terms_from_env(env, command_name, torso_body_name, reward_cfg)[term]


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
