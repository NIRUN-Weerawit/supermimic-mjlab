"""Unitree G1 reference-free velocity-command environment.

No motion library and no motion reference: episodes start from the default
standing pose with a random heading, a ``UniformVelocityCommand`` samples
body/heading-frame ``[vx, vy, ωz]`` targets, the reward is paper Table A.6 and
the only failure is a fall.  Scene, simulation, robot, sensors and
domain-randomization events match the motion-tracking env, so the world-model
state (GenCoord) and simulator context ``ξ`` are identical.

Command ranges are a deliberate choice, not a paper value (the paper's velocity
commands were derived from reference clips).  They start inside what a G1 can do
from scratch and can be widened per run.
"""

from __future__ import annotations

from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.dr import body_com_offset, encoder_bias, geom_friction
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from supermimic.algo.velocity import VelocityRewardCfg
from supermimic.mdp.velocity import root_fall, velocity_reward_term

VELOCITY_COMMAND_NAME = "twist"

DEFAULT_LIN_VEL_X: tuple[float, float] = (-1.0, 1.5)
DEFAULT_LIN_VEL_Y: tuple[float, float] = (-0.5, 0.5)
DEFAULT_ANG_VEL_Z: tuple[float, float] = (-1.0, 1.0)


def unitree_g1_velocity_env_cfg(
  num_envs: int = 4096,
  play: bool = False,
  *,
  lin_vel_x: tuple[float, float] = DEFAULT_LIN_VEL_X,
  lin_vel_y: tuple[float, float] = DEFAULT_LIN_VEL_Y,
  ang_vel_z: tuple[float, float] = DEFAULT_ANG_VEL_Z,
  rel_standing_envs: float = 0.1,
  resampling_time_range: tuple[float, float] = (3.0, 8.0),
  episode_length_s: float = 20.0,
  reward: VelocityRewardCfg | None = None,
) -> ManagerBasedRlEnvCfg:
  """Create the G1 velocity-command environment (flat ground)."""
  reward = reward or VelocityRewardCfg()
  cfg = ManagerBasedRlEnvCfg(
    decimation=4,
    scene=SceneCfg(
      entities={"robot": get_g1_robot_cfg()},
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
    ),
    sim=SimulationCfg(
      nconmax=35,
      njmax=250,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=3.0,
      fovy=55.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    episode_length_s=1e9 if play else episode_length_s,
  )

  # Official G1 action scale (0.25 * effort / stiffness).  The gesture scale used
  # by the motion runs is tuned to 28 gesture clips and is asymmetric in the legs.
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=G1_ACTION_SCALE,
      use_default_offset=True,
    )
  }

  cfg.commands = {
    VELOCITY_COMMAND_NAME: UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=resampling_time_range,
      rel_standing_envs=rel_standing_envs,
      heading_command=False,
      debug_vis=play,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=lin_vel_x,
        lin_vel_y=lin_vel_y,
        ang_vel_z=ang_vel_z,
      ),
    )
  }

  # Same proprio layout as the motion env (``actor_obs_mode="proprio"``).
  cfg.observations = {
    "proprio": ObservationGroupCfg(
      terms={
        "projected_gravity": ObservationTermCfg(func=env_mdp.projected_gravity),
        "base_ang_vel": ObservationTermCfg(func=env_mdp.base_ang_vel),
        "joint_pos": ObservationTermCfg(
          func=env_mdp.joint_pos_rel, params={"biased": True}
        ),
        "joint_vel": ObservationTermCfg(func=env_mdp.joint_vel_rel),
        "last_action": ObservationTermCfg(func=env_mdp.last_action),
      },
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
      flatten_history_dim=True,
    ),
    "command": ObservationGroupCfg(
      terms={
        "velocity_command": ObservationTermCfg(
          func=env_mdp.generated_commands,
          params={"command_name": VELOCITY_COMMAND_NAME},
        ),
      },
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  cfg.events = {
    # Domain randomization: identical ranges to the motion env so ``ξ`` (and the
    # SimContext normalization) is unchanged.
    "base_com": EventTermCfg(
      mode="startup",
      func=body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)},
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", geom_names=r"^(left|right)_foot[1-7]_collision$"
        ),
        "operation": "abs",
        "ranges": (0.3, 1.2),
        "shared_random": True,
      },
    ),
    # Reference-free resets: default pose, random heading, small perturbation.
    "reset_base": EventTermCfg(
      func=env_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=env_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.05, 0.05),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
  }

  # Table A.6 + shaping terms.  The reward manager multiplies each term by
  # ``weight · Δt``, exactly like the analytic reward used in imagination; the
  # full ``reward`` cfg rides along so the trainer reads the same tolerances.
  weights = reward.weights()
  cfg.rewards = {
    name: RewardTermCfg(
      func=velocity_reward_term,
      weight=weight,
      params={
        "term": name,
        "command_name": VELOCITY_COMMAND_NAME,
        "reward_cfg": reward,
      },
    )
    for name, weight in weights.items()
  }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=env_mdp.time_out, time_out=True),
    "fall": TerminationTermCfg(
      func=root_fall,
      params={"height": reward.fall_height, "tilt": reward.fall_tilt},
    ),
  }
  return cfg
