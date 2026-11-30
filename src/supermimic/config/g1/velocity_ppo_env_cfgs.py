"""Unitree G1 velocity env matched to unitree_rl_mjlab's ``Unitree-G1-Flat``.

Starts from :func:`unitree_g1_velocity_env_cfg` (same robot model, actuators,
sim settings and 50 Hz control) and swaps in the PPO task's conditions:

* Default pose / action offset: Unitree ``HOME_KEYFRAME`` (knee 0.3,
  hip_pitch -0.1, ankle -0.2, shoulder_pitch 0.35, shoulder_roll ±0.18,
  elbow 0.87, root z 0.8) instead of mjlab's ``KNEES_BENT``.
* Commands: heading control (stiffness 0.5, every non-standing env), 5 %
  standing, resample 3-8 s, curriculum from ``vx [-0.5, 1]``, ``vy ±0.5``
  to ``vx [-1, 2]``, ``vy ±1`` (``ωz ±1`` throughout).
* Actor proprio: joint positions without the encoder bias (``biased=False``).
  The trainer adds the noise (joint velocity ±1.5) and the 0.6 s phase clock.
* Domain randomization: foot friction 0.3-1.6, torso COM ±5 cm on xyz,
  encoder bias ±0.015 rad, joints reset exactly to the default pose, and a
  root velocity push every 5-6 s.
* Reward: :mod:`supermimic.algo.velocity_ppo`.  Fall: root tilt above 70°.

The PPO curriculum switches at 5000 PPO iterations x 24 steps = 120k env
steps, about half of its 10k-iteration run.  SuperMimic takes one env step per
iteration, so the switch is given in env steps and the training script
defaults it to half of ``num_iterations``.
"""

from __future__ import annotations

import math

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from supermimic.algo.velocity_ppo import VelocityPPORewardCfg
from supermimic.config.g1.velocity_env_cfgs import (
  VELOCITY_COMMAND_NAME,
  unitree_g1_velocity_env_cfg,
)
from supermimic.mdp.velocity_ppo import (
  tracked_push_by_setting_velocity,
  velocity_ppo_reward_term,
)

#: unitree_rl_mjlab ``src/assets/robots/unitree_g1/g1_constants.py`` HOME_KEYFRAME.
UNITREE_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.8),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.35,
    ".*_elbow_joint": 0.87,
    "left_shoulder_roll_joint": 0.18,
    "right_shoulder_roll_joint": -0.18,
  },
  joint_vel={".*": 0.0},
)

PPO_STAGE0_LIN_VEL_X = (-0.5, 1.0)
PPO_STAGE0_LIN_VEL_Y = (-0.5, 0.5)
PPO_FINAL_LIN_VEL_X = (-1.0, 2.0)
PPO_FINAL_LIN_VEL_Y = (-1.0, 1.0)
PPO_ANG_VEL_Z = (-1.0, 1.0)
PPO_PUSH_VELOCITY_RANGE = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.4, 0.4),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}


def unitree_g1_velocity_ppo_env_cfg(
  num_envs: int = 4096,
  play: bool = False,
  *,
  curriculum_switch_step: int | None = 50_000,
  lin_vel_x: tuple[float, float] | None = None,
  lin_vel_y: tuple[float, float] | None = None,
  ang_vel_z: tuple[float, float] = PPO_ANG_VEL_Z,
  heading_command: bool = True,
  rel_standing_envs: float = 0.05,
  pushes: bool = True,
  episode_length_s: float = 20.0,
  reward: VelocityPPORewardCfg | None = None,
) -> ManagerBasedRlEnvCfg:
  """PPO-style G1 velocity env.

  ``lin_vel_x`` / ``lin_vel_y`` override the command box (and disable the
  curriculum); by default training starts at the PPO stage-0 box and widens at
  ``curriculum_switch_step`` env steps, while ``play`` uses the final box.
  ``play`` also drops pushes, like the PPO play env.
  """
  reward = reward or VelocityPPORewardCfg()
  fixed_box = lin_vel_x is not None or lin_vel_y is not None or play
  x0 = lin_vel_x or (PPO_FINAL_LIN_VEL_X if play else PPO_STAGE0_LIN_VEL_X)
  y0 = lin_vel_y or (PPO_FINAL_LIN_VEL_Y if play else PPO_STAGE0_LIN_VEL_Y)
  cfg = unitree_g1_velocity_env_cfg(
    num_envs=num_envs,
    play=play,
    lin_vel_x=x0,
    lin_vel_y=y0,
    ang_vel_z=ang_vel_z,
    rel_standing_envs=rel_standing_envs,
    episode_length_s=episode_length_s,
  )
  cfg.sim.njmax = 300  # Unitree-G1-Flat

  robot = cfg.scene.entities["robot"]
  robot.init_state = UNITREE_HOME_KEYFRAME

  twist = cfg.commands[VELOCITY_COMMAND_NAME]
  twist.heading_command = heading_command
  twist.heading_control_stiffness = 0.5
  twist.rel_heading_envs = 1.0
  twist.ranges.heading = (-math.pi, math.pi) if heading_command else None

  proprio = cfg.observations["proprio"].terms
  proprio["joint_pos"] = ObservationTermCfg(func=env_mdp.joint_pos_rel)

  events = cfg.events
  events["foot_friction"].params["ranges"] = (0.3, 1.6)
  events["base_com"].params["ranges"] = {0: (-0.05, 0.05), 1: (-0.05, 0.05), 2: (-0.05, 0.05)}
  events["encoder_bias"].params["bias_range"] = (-0.015, 0.015)
  events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
  events["reset_base"].params["pose_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (0.0, 0.0),
    "yaw": (-3.14, 3.14),
  }
  if pushes and not play:
    events["push_robot"] = EventTermCfg(
      func=tracked_push_by_setting_velocity,
      mode="interval",
      interval_range_s=(5.0, 6.0),
      params={"velocity_range": dict(PPO_PUSH_VELOCITY_RANGE)},
    )

  cfg.rewards = {
    name: RewardTermCfg(
      func=velocity_ppo_reward_term,
      weight=weight,
      params={
        "term": name,
        "command_name": VELOCITY_COMMAND_NAME,
        "reward_cfg": reward,
      },
    )
    for name, weight in reward.weights().items()
  }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=env_mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=env_mdp.bad_orientation,
      params={"limit_angle": math.radians(reward.fall_tilt_deg)},
    ),
  }

  if not fixed_box and curriculum_switch_step is not None:
    cfg.curriculum = {
      "command_vel": CurriculumTermCfg(
        func=velocity_mdp.commands_vel,
        params={
          "command_name": VELOCITY_COMMAND_NAME,
          "velocity_stages": [
            {
              "step": 0,
              "lin_vel_x": PPO_STAGE0_LIN_VEL_X,
              "lin_vel_y": PPO_STAGE0_LIN_VEL_Y,
              "ang_vel_z": ang_vel_z,
            },
            {
              "step": int(curriculum_switch_step),
              "lin_vel_x": PPO_FINAL_LIN_VEL_X,
              "lin_vel_y": PPO_FINAL_LIN_VEL_Y,
            },
          ],
        },
      )
    }
  return cfg
