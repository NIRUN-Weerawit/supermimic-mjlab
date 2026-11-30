"""PPO-style velocity task: reward terms, clocks, env cfg, export, buffer."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from supermimic.algo.velocity_ppo import (
  PPO_REWARD_TERMS,
  VelocityPPORewardCfg,
  VelocityPPORewardConstants,
  angular_momentum,
  heading_of,
  heading_yaw_rate,
  phase_observation,
  ppo_hard_fall,
  ppo_reward,
  ppo_reward_terms,
  ppo_soft_fall_prob,
)

J = 3
IDENTITY = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


def _quat_about(axis: str, angle: float) -> torch.Tensor:
  v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
  return torch.tensor([[math.cos(angle / 2), *(math.sin(angle / 2) * c for c in v)]])


def _constants(**overrides) -> VelocityPPORewardConstants:
  base = {
    "default_joint_pos": torch.zeros(J),
    "posture_std": torch.tensor([[0.05] * J, [0.2] * J, [0.4] * J]),
    "foot_site_offset": torch.zeros(2, 3),
    "foot_body_names": ("l", "r"),
    "body_names": ("b",),
    "body_mass": torch.ones(1),
    "body_com": torch.zeros(1, 3),
    "body_inertia_quat": IDENTITY.clone(),
    "body_inertia": torch.ones(1, 3),
  }
  base.update(overrides)
  return VelocityPPORewardConstants(**base)


def _inputs(**overrides):
  base = {
    "root_quat": IDENTITY.clone(),
    "root_lin_vel_w": torch.tensor([[1.0, 0.2, 0.0]]),
    "root_ang_vel_w": torch.tensor([[0.0, 0.0, 0.5]]),
    "torso_quat": IDENTITY.clone(),
    "torso_ang_vel_w": torch.zeros(1, 3),
    "joint_pos": torch.zeros(1, J),
    "joint_vel": torch.zeros(1, J),
    "prev_joint_vel": torch.zeros(1, J),
    "soft_joint_pos_limits": torch.tensor([[-1.0, 1.0]] * J),
    "action": torch.zeros(1, J),
    "prev_action": torch.zeros(1, J),
    "command": torch.tensor([[1.0, 0.2, 0.5]]),
    "reward_steps": torch.tensor([0]),
    "foot_pos_w": torch.zeros(1, 2, 3),
    "foot_lin_vel_w": torch.zeros(1, 2, 3),
    "angmom_w": torch.zeros(1, 3),
    "terminated": torch.zeros(1),
    "constants": _constants(),
  }
  base.update(overrides)
  return base


def test_weights_match_the_ppo_task():
  cfg = VelocityPPORewardCfg()
  w = cfg.weights()
  assert tuple(w) == PPO_REWARD_TERMS
  assert w == {
    "track_linear_velocity": 1.0,
    "track_angular_velocity": 1.0,
    "body_orientation_l2": -1.0,
    "pose": 1.0,
    "body_ang_vel": -0.05,
    "angular_momentum": -0.025,
    "is_terminated": -200.0,
    "joint_acc_l2": -2.5e-7,
    "joint_pos_limits": -10.0,
    "action_rate_l2": -0.05,
    "foot_gait": 0.5,
    "foot_clearance": -1.0,
    "foot_slip": -0.25,
    "stand_still": -1.0,
  }
  assert cfg.max_step_reward == pytest.approx(3.5 * 0.02)


def test_tracking_uses_the_body_frame_and_penalizes_bounce():
  cfg = VelocityPPORewardCfg()
  terms = ppo_reward_terms(cfg=cfg, **_inputs())
  assert terms["track_linear_velocity"].item() == pytest.approx(1.0)
  assert terms["track_angular_velocity"].item() == pytest.approx(1.0)
  bounce = ppo_reward_terms(cfg=cfg, **_inputs(root_lin_vel_w=torch.tensor([[1.0, 0.2, 0.1]])))
  assert bounce["track_linear_velocity"].item() == pytest.approx(math.exp(-2 * 0.01 / 0.25))
  # Pitched root: the command is compared in the full body frame.
  pitched = ppo_reward_terms(
    cfg=cfg, **_inputs(root_quat=_quat_about("y", 0.3), command=torch.tensor([[1.0, 0.0, 0.0]]),
                       root_lin_vel_w=torch.tensor([[1.0, 0.0, 0.0]]), root_ang_vel_w=torch.zeros(1, 3))
  )
  v_b = torch.tensor([math.cos(0.3), 0.0, math.sin(0.3)])
  err = (1 - v_b[0]) ** 2 + 2 * v_b[2] ** 2
  assert pitched["track_linear_velocity"].item() == pytest.approx(math.exp(-err / 0.25), rel=1e-5)
  # Roll rate enters the yaw kernel with weight 0.05.
  rolling = ppo_reward_terms(cfg=cfg, **_inputs(root_ang_vel_w=torch.tensor([[1.0, 0.0, 0.5]])))
  assert rolling["track_angular_velocity"].item() == pytest.approx(math.exp(-0.05 / 0.5))


def test_pose_kernel_bands_and_stand_still():
  cfg = VelocityPPORewardCfg()
  q = torch.tensor([[0.1, 0.0, 0.0]])
  stand = ppo_reward_terms(cfg=cfg, **_inputs(joint_pos=q, command=torch.zeros(1, 3)))
  assert stand["pose"].item() == pytest.approx(math.exp(-(0.1 / 0.05) ** 2 / 3))
  assert stand["stand_still"].item() == pytest.approx(0.01)
  walk = ppo_reward_terms(cfg=cfg, **_inputs(joint_pos=q, command=torch.tensor([[0.2, 0.0, 0.0]])))
  assert walk["pose"].item() == pytest.approx(math.exp(-(0.1 / 0.2) ** 2 / 3))
  assert walk["stand_still"].item() == 0.0
  run = ppo_reward_terms(cfg=cfg, **_inputs(joint_pos=q, command=torch.tensor([[1.5, 0.0, 0.0]])))
  assert run["pose"].item() == pytest.approx(math.exp(-(0.1 / 0.4) ** 2 / 3))


def test_gait_compares_the_stance_clock_with_contact():
  cfg = VelocityPPORewardCfg()
  planted = torch.zeros(1, 2, 3)  # both soles on the ground (contact ≈ 0.95)
  lifted = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.10]]])  # right foot up
  # Step 0: left phase 0 (stance), right phase 0.5 (stance, < 0.56).
  both = ppo_reward_terms(cfg=cfg, **_inputs(foot_pos_w=planted, reward_steps=torch.tensor([0])))
  c = torch.sigmoid(torch.tensor(cfg.foot_contact_height / cfg.foot_contact_sharpness)).item()
  assert both["foot_gait"].item() == pytest.approx(c, rel=1e-4)
  # Step 3: φ = 0.06/0.6 = 0.1 → left 0.1 stance, right 0.6 swing.
  good = ppo_reward_terms(cfg=cfg, **_inputs(foot_pos_w=lifted, reward_steps=torch.tensor([3])))
  bad = ppo_reward_terms(cfg=cfg, **_inputs(foot_pos_w=planted, reward_steps=torch.tensor([3])))
  assert good["foot_gait"].item() > 0.9 > bad["foot_gait"].item()
  # Gated off for near-zero commands.
  idle = ppo_reward_terms(
    cfg=cfg, **_inputs(foot_pos_w=lifted, reward_steps=torch.tensor([3]), command=torch.zeros(1, 3))
  )
  assert idle["foot_gait"].item() == 0.0


def test_clearance_slip_and_acceleration():
  cfg = VelocityPPORewardCfg()
  vel = torch.tensor([[[0.3, 0.4, 0.0], [0.0, 0.0, 0.0]]])
  pos = torch.tensor([[[0.0, 0.0, 0.04], [0.0, 0.0, 0.0]]])
  t = ppo_reward_terms(cfg=cfg, **_inputs(foot_lin_vel_w=vel, foot_pos_w=pos))
  assert t["foot_clearance"].item() == pytest.approx(abs(0.04 - 0.10) * 0.5, rel=1e-4)
  contact = torch.sigmoid(torch.tensor((0.015 - 0.04) / 0.005)).item()
  assert t["foot_slip"].item() == pytest.approx(0.25 * contact, rel=1e-4)
  acc = ppo_reward_terms(
    cfg=cfg, **_inputs(joint_vel=torch.tensor([[0.2, 0.0, 0.0]]), prev_joint_vel=torch.zeros(1, J))
  )
  assert acc["joint_acc_l2"].item() == pytest.approx((0.2 / 0.02) ** 2)


def test_termination_penalty_and_fall_threshold():
  cfg = VelocityPPORewardCfg()
  total, _ = ppo_reward(cfg, **_inputs(terminated=torch.ones(1)))
  base, _ = ppo_reward(cfg, **_inputs())
  assert (base - total).item() == pytest.approx(200 * 0.02)
  assert not ppo_hard_fall(_quat_about("x", math.radians(69)), cfg).item()
  assert ppo_hard_fall(_quat_about("x", math.radians(71)), cfg).item()
  assert ppo_soft_fall_prob(_quat_about("x", math.radians(70)), cfg).item() == pytest.approx(
    0.5, abs=1e-3
  )
  # Height alone never ends a PPO-style episode.
  assert ppo_soft_fall_prob(IDENTITY, cfg).item() < 1e-6


def test_phase_observation_matches_the_ppo_formula():
  cfg = VelocityPPORewardCfg()
  steps = torch.tensor([0, 7, 30, 31])
  cmd = torch.tensor([[1.0, 0, 0], [0.0, 0.0, 0.5], [0.05, 0.0, 0.05], [0.3, 0, 0]])
  got = phase_observation(steps, cmd, cfg, 0.02)
  phi = (steps.double() * 0.02 % 0.6) / 0.6 * 2 * math.pi
  expected = torch.stack([torch.sin(phi), torch.cos(phi)], -1).float()
  expected[2] = 0.0  # ‖c‖ = 0.0707 < 0.1
  assert torch.allclose(got, expected, atol=1e-5)


def test_heading_control_matches_mjlab():
  yaw = 0.4
  q = _quat_about("z", yaw)
  assert heading_of(q).item() == pytest.approx(yaw, abs=1e-6)
  rate = heading_yaw_rate(torch.tensor([yaw + 1.0]), q, 0.5, -1.0, 1.0)
  assert rate.item() == pytest.approx(0.5)
  wrapped = heading_yaw_rate(torch.tensor([yaw - 2 * math.pi + 0.2]), q, 0.5, -1.0, 1.0)
  assert wrapped.item() == pytest.approx(0.1, abs=1e-5)
  clipped = heading_yaw_rate(torch.tensor([yaw + 3.0]), q, 0.5, -1.0, 1.0)
  assert clipped.item() == pytest.approx(1.0)


def test_angular_momentum_matches_mujoco_subtree_angmom():
  mujoco = pytest.importorskip("mujoco")
  from mjlab.asset_zoo.robots import get_g1_robot_cfg

  model = get_g1_robot_cfg().spec_fn().compile()
  data = mujoco.MjData(model)
  rng = np.random.default_rng(0)
  data.qpos[:3] = [0.1, -0.2, 0.8]
  quat = rng.normal(size=4)
  data.qpos[3:7] = quat / np.linalg.norm(quat)
  data.qpos[7:] = rng.uniform(-0.3, 0.3, size=model.nq - 7)
  data.qvel[:] = rng.normal(scale=0.7, size=model.nv)
  mujoco.mj_forward(model, data)
  mujoco.mj_subtreeVel(model, data)
  root = 1  # first body after the world
  expected = data.subtree_angmom[root].copy()
  ids = list(range(1, model.nbody))
  vel = np.zeros((len(ids), 6))
  for k, b in enumerate(ids):
    # mj_objectVelocity reports a body's velocity at its COM; mjlab and the
    # FK give the body-origin velocity, so shift it back by ω × (com - origin).
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, vel[k], 0)
    vel[k, 3:] -= np.cross(vel[k, :3], data.xipos[b] - data.xpos[b])
  as_t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)
  c = _constants(
    body_mass=as_t(model.body_mass[ids]),
    body_com=as_t(model.body_ipos[ids]),
    body_inertia_quat=as_t(model.body_iquat[ids]),
    body_inertia=as_t(model.body_inertia[ids]),
  )
  got = angular_momentum(
    as_t(data.xpos[ids])[None],
    as_t(data.xquat[ids])[None],
    as_t(vel[:, 3:])[None],
    as_t(vel[:, :3])[None],
    c,
  )[0].numpy()
  assert np.allclose(got, expected, atol=1e-8), (got, expected)


def test_env_cfg_matches_the_ppo_task():
  from supermimic.config.g1.velocity_ppo_env_cfgs import (
    PPO_STAGE0_LIN_VEL_X,
    unitree_g1_velocity_ppo_env_cfg,
  )

  cfg = unitree_g1_velocity_ppo_env_cfg(num_envs=1, curriculum_switch_step=1234)
  assert set(cfg.rewards) == set(PPO_REWARD_TERMS)
  assert set(cfg.terminations) == {"time_out", "fell_over"}
  assert cfg.terminations["fell_over"].params["limit_angle"] == pytest.approx(math.radians(70))
  robot = cfg.scene.entities["robot"]
  assert robot.init_state.pos == (0.0, 0.0, 0.8)
  assert robot.init_state.joint_pos[".*_knee_joint"] == 0.3
  assert robot.init_state.joint_pos[".*_elbow_joint"] == 0.87
  twist = cfg.commands["twist"]
  assert twist.heading_command and twist.heading_control_stiffness == 0.5
  assert twist.rel_standing_envs == 0.05
  assert tuple(twist.ranges.lin_vel_x) == PPO_STAGE0_LIN_VEL_X
  stages = cfg.curriculum["command_vel"].params["velocity_stages"]
  assert stages[1]["step"] == 1234 and stages[1]["lin_vel_x"] == (-1.0, 2.0)
  ev = cfg.events
  assert ev["foot_friction"].params["ranges"] == (0.3, 1.6)
  assert ev["encoder_bias"].params["bias_range"] == (-0.015, 0.015)
  assert ev["base_com"].params["ranges"][0] == (-0.05, 0.05)
  assert ev["reset_robot_joints"].params["position_range"] == (0.0, 0.0)
  assert ev["push_robot"].interval_range_s == (5.0, 6.0)
  assert "biased" not in (cfg.observations["proprio"].terms["joint_pos"].params or {})
  play = unitree_g1_velocity_ppo_env_cfg(num_envs=1, play=True)
  assert "push_robot" not in play.events and not play.curriculum
  assert tuple(play.commands["twist"].ranges.lin_vel_x) == (-1.0, 2.0)


def test_ppo_reward_cfg_round_trips_through_a_checkpoint():
  from dataclasses import asdict

  from supermimic.algo.velocity_ppo_trainer import SuperMimicVelocityPPOCfg
  from supermimic.runners.velocity_policy import reward_cfg_from_checkpoint

  custom = VelocityPPORewardCfg(foot_gait_weight=0.8, gait_offsets=(0.0, 0.4))
  sm = SuperMimicVelocityPPOCfg(extra={"task": "velocity_ppo_style", "reward": asdict(custom)})
  assert reward_cfg_from_checkpoint(sm) == custom


def test_unitree_layout_export_reorders_inputs(tmp_path):
  from supermimic.algo.networks import ActorCritic, ActorCriticCfg
  from supermimic.runners.velocity_exporter import (
    export_velocity_onnx,
    onnx_session,
    unitree_ppo_observation,
  )

  j = 29
  actor = ActorCritic(
    ActorCriticCfg(obs_dim=6 + 3 * j, goal_dim=5, wm_goal_dim=5, action_dim=j,
                   encoder_hidden=(16,), decoder_hidden=(16,), critic_hidden=(8,))
  )
  actor.update_normalizers(torch.randn(256, 6 + 3 * j) * 2 + 1, torch.randn(256, 5))
  actor.eval()
  path = export_velocity_onnx(
    actor, tmp_path, actor_obs_mode="proprio", obs_dim=6 + 3 * j, action_dim=j,
    num_joints=j, layout="unitree",
  )
  run, _ = onnx_session(path)
  b = 4
  ang, grav, cmd, phase = (torch.randn(b, 3), torch.randn(b, 3), torch.randn(b, 3), torch.randn(b, 2))
  q, dq, a = torch.randn(b, j), torch.randn(b, j), torch.randn(b, j)
  x = torch.cat([ang, grav, cmd, phase, q, dq, a], -1)
  with torch.no_grad():
    expected = actor.act(torch.cat([grav, ang, q, dq, a], -1), torch.cat([cmd, phase], -1))
  assert np.max(np.abs(run(x.numpy()) - expected.numpy())) < 1e-4
  import json

  sidecar = json.loads((tmp_path / "policy.json").read_text())
  assert sidecar["input"]["dim"] == 98
  assert [t["name"] for t in sidecar["input"]["observation"]["terms"]] == [
    "base_ang_vel", "projected_gravity", "command", "phase",
    "joint_pos_rel", "joint_vel", "last_action",
  ]
  # The numpy contract builds the same layout.
  obs = unitree_ppo_observation(
    np.array([[1.0, 0, 0, 0]]), np.array([[0.1, 0.2, 0.3]]), np.ones((1, j)), np.zeros((1, j)),
    np.ones((1, j)), np.zeros((1, j)), np.array([[0.5, 0, 0]]), np.array([0]),
  )
  assert obs.shape == (1, 98)
  assert np.allclose(obs[0, :3], [0.1, 0.2, 0.3]) and np.allclose(obs[0, 3:6], [0, 0, -1])
  assert np.allclose(obs[0, 9:11], [0.0, 1.0]) and np.allclose(obs[0, 11:40], 0.0)


def test_buffer_breaks_keep_windows_off_pushed_transitions():
  from supermimic.algo.buffer import ReplayBuffer

  buf = ReplayBuffer(num_envs=1, capacity=20, state_dim=2, action_dim=1, context_dim=1, device="cpu")
  z = torch.zeros(1, dtype=torch.long)
  for t in range(20):
    buf.add(torch.full((1, 2), float(t)), torch.zeros(1, 1), torch.zeros(1),
            torch.zeros(1, dtype=torch.bool), torch.zeros(1, 1), z, z)
    if t == 9:
      buf.mark_breaks(torch.ones(1, dtype=torch.bool))
  gen = torch.Generator().manual_seed(0)
  _env_ids, ends = buf.sample_windows(512, 4, generator=gen)
  starts = ends - 3
  # A window may end at the pushed state's index 9, but never contain the
  # transition 9 -> 10 (indices 9 and 10 together).
  assert not bool(((starts <= 9) & (ends >= 10)).any())
  assert bool((ends == 9).any())


@pytest.mark.slow
def test_velocity_ppo_training_smoke(tmp_path):
  if not torch.cuda.is_available():
    pytest.skip("requires CUDA")
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.algo.velocity_ppo_trainer import (
    SuperMimicVelocityPPOCfg,
    SuperMimicVelocityPPOTrainer,
  )
  from supermimic.config.g1.velocity_ppo_env_cfgs import unitree_g1_velocity_ppo_env_cfg

  env_cfg = unitree_g1_velocity_ppo_env_cfg(num_envs=4, episode_length_s=1.0, curriculum_switch_step=2)
  env = ManagerBasedRlEnv(env_cfg, device="cuda:0")
  cfg = SuperMimicVelocityPPOCfg(
    buffer_steps=32, warmup_steps=20, wm_batch_size=8, wm_updates_per_iter=1,
    wm_hidden_dims=(32, 32), policy_batch_size=8, policy_chunk_size=8, horizon=4,
    encoder_hidden_dims=(32,), decoder_hidden_dims=(32,), critic_hidden_dims=(16,),
    critic_epochs=1, critic_minibatches=1, num_iterations=3, log_interval=1,
    save_interval=0, actor_obs_mode="proprio", imagine_command_resample_prob=0.5,
    log_dir=str(tmp_path), experiment_name="velocity_ppo_smoke", device="cuda:0",
  )
  trainer = SuperMimicVelocityPPOTrainer(env, cfg)
  try:
    assert trainer.actor_goal_dim == 5 and trainer.command_buffer.shape[-1] == 5
    trainer.train()
    logs = trainer._update_policy()
    assert all(math.isfinite(v) for v in logs.values())
    path = trainer.save()
    trainer.load(path)
  finally:
    trainer.close()
    env.close()


def test_angular_momentum_uses_the_randomized_torso_com():
  mujoco = pytest.importorskip("mujoco")
  from mjlab.asset_zoo.robots import get_g1_robot_cfg

  model = get_g1_robot_cfg().spec_fn().compile()
  ids = list(range(1, model.nbody))
  torso = next(i for i in ids if model.body(i).name.endswith("torso_link"))
  nominal = model.body_ipos[torso].copy()
  shift = np.array([0.04, -0.03, 0.05])
  model.body_ipos[torso] = nominal + shift  # what base_com DR does
  data = mujoco.MjData(model)
  rng = np.random.default_rng(1)
  data.qpos[:3] = [0.0, 0.0, 0.8]
  q = rng.normal(size=4)
  data.qpos[3:7] = q / np.linalg.norm(q)
  data.qpos[7:] = rng.uniform(-0.3, 0.3, size=model.nq - 7)
  data.qvel[:] = rng.normal(scale=0.7, size=model.nv)
  mujoco.mj_forward(model, data)
  mujoco.mj_subtreeVel(model, data)
  vel = np.zeros((len(ids), 6))
  for k, b in enumerate(ids):
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, vel[k], 0)
    vel[k, 3:] -= np.cross(vel[k, :3], data.xipos[b] - data.xpos[b])
  ipos = model.body_ipos[ids].copy()
  ipos[ids.index(torso)] = nominal  # constants hold the nominal COM
  as_t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)
  c = _constants(
    body_mass=as_t(model.body_mass[ids]),
    body_com=as_t(ipos),
    body_inertia_quat=as_t(model.body_iquat[ids]),
    body_inertia=as_t(model.body_inertia[ids]),
    torso_link_index=ids.index(torso),
  )
  args = (as_t(data.xpos[ids])[None], as_t(data.xquat[ids])[None],
          as_t(vel[:, 3:])[None], as_t(vel[:, :3])[None], c)
  expected = data.subtree_angmom[1]
  with_dr = angular_momentum(*args, torso_com=as_t(nominal + shift)[None])[0].numpy()
  without = angular_momentum(*args)[0].numpy()
  assert np.allclose(with_dr, expected, atol=1e-8)
  assert not np.allclose(without, expected, atol=1e-3)
