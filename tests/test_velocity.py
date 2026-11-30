"""Reference-free velocity task: Table A.6 reward, fall termination, trainer."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from supermimic.algo.velocity import (
  VELOCITY_REWARD_TERMS,
  VelocityRewardCfg,
  VelocityRewardConstants,
  gravity_z,
  hard_fall,
  site_kinematics,
  soft_fall_prob,
  velocity_reward,
  velocity_reward_terms,
)

IDENTITY = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


def _quat_about(axis: str, angle: float) -> torch.Tensor:
  half = angle / 2.0
  v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
  return torch.tensor([[math.cos(half), *(math.sin(half) * c for c in v)]])


def _constants(j: int = 3, **overrides) -> VelocityRewardConstants:
  base = {
    "default_joint_pos": torch.zeros(j),
    # standing / walking / running tolerances
    "posture_std": torch.tensor([[0.1] * j, [0.2] * j, [0.4] * j]),
    "stiffness": torch.full((j,), 100.0),
    "damping": torch.full((j,), 5.0),
    "effort_limit": torch.full((j,), 50.0),
    "action_scale": torch.full((j,), 0.25),
    "action_offset": torch.zeros(j),
    "foot_site_offset": torch.zeros(2, 3),
  }
  base.update(overrides)
  return VelocityRewardConstants(**base)


def _inputs(**overrides) -> dict[str, torch.Tensor]:
  j = 3
  base = {
    "root_quat": IDENTITY.clone(),
    "root_lin_vel_w": torch.tensor([[1.0, 0.2, 0.0]]),
    "root_ang_vel_w": torch.tensor([[0.0, 0.0, 0.5]]),
    "torso_quat": IDENTITY.clone(),
    "torso_ang_vel_w": torch.tensor([[0.0, 0.0, 0.5]]),
    "joint_pos": torch.zeros(1, j),
    "soft_joint_pos_limits": torch.tensor([[-1.0, 1.0]] * j),
    "action": torch.zeros(1, j),
    "prev_action": torch.zeros(1, j),
    "command": torch.tensor([[1.0, 0.2, 0.5]]),
    "joint_vel": torch.zeros(1, j),
    # Two feet, planted (sole at z=0) and still.
    "foot_pos_w": torch.zeros(1, 2, 3),
    "foot_lin_vel_w": torch.zeros(1, 2, 3),
    "constants": _constants(j),
  }
  base.update(overrides)
  return base


def test_perfect_tracking_reaches_the_ceiling():
  cfg = VelocityRewardCfg()
  total, terms = velocity_reward(cfg, **_inputs())
  assert set(terms) == set(VELOCITY_REWARD_TERMS)
  assert torch.allclose(total, torch.tensor([cfg.max_step_reward]), atol=1e-6)
  assert cfg.max_step_reward == pytest.approx((2.0 + 2.0) * 0.02)


def test_tracking_kernels_match_table_a6():
  cfg = VelocityRewardCfg()
  # 0.5 m/s planar error, 0.5 rad/s yaw error.
  terms = velocity_reward_terms(
    cfg=cfg, **_inputs(command=torch.tensor([[1.5, 0.2, 1.0]]))
  )
  assert terms["lin_vel"].item() == pytest.approx(math.exp(-0.25 / 0.25))
  # Yaw kernel divides by 0.5, not 0.5²: exp(-0.25 / 0.5).
  assert terms["yaw_rate"].item() == pytest.approx(math.exp(-0.25 / 0.5))


def test_velocity_is_measured_in_the_heading_frame():
  cfg = VelocityRewardCfg()
  yaw = _quat_about("z", math.pi / 2)
  # Facing +y and moving along world +y = forward in the heading frame.
  terms = velocity_reward_terms(
    cfg=cfg,
    **_inputs(
      root_quat=yaw,
      torso_quat=yaw,
      root_lin_vel_w=torch.tensor([[0.0, 1.0, 0.0]]),
      command=torch.tensor([[1.0, 0.0, 0.5]]),
    ),
  )
  assert terms["lin_vel"].item() == pytest.approx(1.0, abs=1e-6)


def test_penalty_terms():
  cfg = VelocityRewardCfg()
  roll = 0.3
  terms = velocity_reward_terms(
    cfg=cfg,
    **_inputs(
      action=torch.tensor([[0.1, -0.2, 0.0]]),
      joint_pos=torch.tensor([[1.25, -1.5, 0.0]]),
      torso_quat=_quat_about("x", roll),
      torso_ang_vel_w=torch.tensor([[0.3, -0.4, 2.0]]),
    ),
  )
  assert terms["action_rate"].item() == pytest.approx(0.05)
  assert terms["joint_limit"].item() == pytest.approx(0.25 + 0.5)
  assert terms["torso_lean"].item() == pytest.approx(math.sin(roll) ** 2, rel=1e-5)
  assert terms["torso_rate"].item() == pytest.approx(0.09 + 0.16)
  # Forward lean is not penalized.
  pitched = velocity_reward_terms(cfg=cfg, **_inputs(torso_quat=_quat_about("y", 0.5)))
  assert pitched["torso_lean"].item() == pytest.approx(0.0, abs=1e-7)


def test_posture_uses_the_speed_band_tolerance():
  cfg = VelocityRewardCfg()
  q = torch.tensor([[0.2, -0.2, 0.0]])
  # Speed ‖c_xy‖ + |c_z| = 0.5 + 0.2 in [0.5, 1.5) -> walking band (σ = 0.2).
  walking = velocity_reward_terms(
    cfg=cfg, **_inputs(joint_pos=q, command=torch.tensor([[0.5, 0.0, 0.2]]))
  )
  assert walking["posture"].item() == pytest.approx((1.0 + 1.0 + 0.0) / 3)
  standing = velocity_reward_terms(
    cfg=cfg, **_inputs(joint_pos=q, command=torch.zeros(1, 3))
  )
  assert standing["posture"].item() == pytest.approx((4.0 + 4.0) / 3)
  running = velocity_reward_terms(
    cfg=cfg, **_inputs(joint_pos=q, command=torch.tensor([[1.5, 0.0, 0.5]]))
  )
  assert running["posture"].item() == pytest.approx((0.25 + 0.25) / 3)
  at_default = velocity_reward_terms(cfg=cfg, **_inputs())
  assert at_default["posture"].item() == 0.0


def test_foot_slip_counts_planted_feet_only():
  cfg = VelocityRewardCfg()
  vel = torch.tensor([[[0.3, 0.4, 0.5], [0.3, 0.4, 0.0]]])  # ‖v_xy‖² = 0.25 each
  planted = velocity_reward_terms(cfg=cfg, **_inputs(foot_lin_vel_w=vel))
  contact = torch.sigmoid(torch.tensor(cfg.foot_contact_height / cfg.foot_contact_sharpness))
  assert planted["foot_slip"].item() == pytest.approx(2 * 0.25 * contact.item(), rel=1e-5)
  lifted = torch.tensor([[[0.0, 0.0, 0.10], [0.0, 0.0, 0.0]]])
  one_up = velocity_reward_terms(cfg=cfg, **_inputs(foot_lin_vel_w=vel, foot_pos_w=lifted))
  assert one_up["foot_slip"].item() == pytest.approx(0.25 * contact.item(), rel=1e-3)
  # Vertical velocity alone is not slip.
  vertical = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]])
  assert velocity_reward_terms(cfg=cfg, **_inputs(foot_lin_vel_w=vertical))[
    "foot_slip"
  ].item() == pytest.approx(0.0)


def test_site_kinematics_adds_the_lever_arm():
  # Body spinning about z at 2 rad/s, site 0.1 m ahead along body x.
  pos, vel = site_kinematics(
    torch.zeros(1, 1, 3),
    IDENTITY.clone().view(1, 1, 4),
    torch.zeros(1, 1, 3),
    torch.tensor([[[0.0, 0.0, 2.0]]]),
    torch.tensor([[0.1, 0.0, 0.0]]),
  )
  assert torch.allclose(pos, torch.tensor([[[0.1, 0.0, 0.0]]]))
  assert torch.allclose(vel, torch.tensor([[[0.0, 0.2, 0.0]]]))
  # Rotated body: the offset turns with it.
  pos, _ = site_kinematics(
    torch.zeros(1, 1, 3),
    _quat_about("z", math.pi / 2).view(1, 1, 4),
    torch.zeros(1, 1, 3),
    torch.zeros(1, 1, 3),
    torch.tensor([[0.1, 0.0, 0.0]]),
  )
  assert torch.allclose(pos, torch.tensor([[[0.0, 0.1, 0.0]]]), atol=1e-6)


def test_energy_is_pd_mechanical_power_with_effort_clipping():
  cfg = VelocityRewardCfg()
  # τ = 100 (0.25 a - q) - 5 q̇ ; a = (1, 0, 4), q = 0, q̇ = (1, -2, 1)
  terms = velocity_reward_terms(
    cfg=cfg,
    **_inputs(
      action=torch.tensor([[1.0, 0.0, 4.0]]),
      joint_vel=torch.tensor([[1.0, -2.0, 1.0]]),
    ),
  )
  # τ = (20, 10, 95 -> clipped 50); |τ q̇| = 20 + 20 + 50
  assert terms["energy"].item() == pytest.approx(90.0)
  still = velocity_reward_terms(cfg=cfg, **_inputs(action=torch.tensor([[1.0, 0.0, 4.0]])))
  assert still["energy"].item() == 0.0


def test_table_a6_turns_the_shaping_terms_off():
  cfg = VelocityRewardCfg.table_a6()
  weights = cfg.weights()
  assert weights["posture"] == weights["foot_slip"] == weights["energy"] == 0.0
  assert weights["lin_vel"] == 2.0 and weights["torso_lean"] == -4.0
  assert cfg.max_step_reward == VelocityRewardCfg().max_step_reward


def test_reward_cfg_round_trips_through_a_checkpoint():
  from dataclasses import asdict

  from supermimic.algo.velocity_trainer import SuperMimicVelocityCfg
  from supermimic.runners.velocity_policy import reward_cfg_from_checkpoint

  custom = VelocityRewardCfg(posture_weight=-1.0, energy_weight=0.0)
  saved = asdict(custom)
  # A JSON round-trip turns tuples into lists.
  as_lists = {
    k: [list(x) if isinstance(x, tuple) else x for x in v] if isinstance(v, tuple) else v
    for k, v in saved.items()
  }
  for payload in (saved, as_lists):
    sm = SuperMimicVelocityCfg(extra={"task": "velocity", "reward": payload})
    assert reward_cfg_from_checkpoint(sm) == custom
  old = SuperMimicVelocityCfg(extra={"task": "velocity"})
  assert reward_cfg_from_checkpoint(old) == VelocityRewardCfg.table_a6()


def test_train_cli_exposes_the_reward_weights():
  import tyro

  from supermimic.scripts.train_velocity import TrainVelocityArgs

  args = tyro.cli(
    TrainVelocityArgs,
    args=["--reward.posture-weight", "0", "--reward.energy-weight", "-0.002"],
  )
  assert args.reward.posture_weight == 0.0
  assert args.reward.energy_weight == -0.002
  assert args.reward.foot_slip_weight == VelocityRewardCfg().foot_slip_weight


def test_reward_is_differentiable_in_the_state():
  cfg = VelocityRewardCfg()
  lin = torch.tensor([[0.3, 0.1, 0.0]], requires_grad=True)
  quat = _quat_about("x", 0.2).requires_grad_(True)
  q = torch.tensor([[0.1, 0.0, -0.1]], requires_grad=True)
  qd = torch.tensor([[0.5, 0.2, 0.0]], requires_grad=True)
  foot_v = torch.tensor([[[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]], requires_grad=True)
  total, _ = velocity_reward(
    cfg,
    **_inputs(
      root_lin_vel_w=lin, torso_quat=quat, joint_pos=q, joint_vel=qd, foot_lin_vel_w=foot_v
    ),
  )
  total.sum().backward()
  for t in (lin, quat, q, qd, foot_v):
    assert t.grad is not None and t.grad.abs().sum() > 0


def test_fall_termination():
  cfg = VelocityRewardCfg()
  assert gravity_z(IDENTITY).item() == pytest.approx(-1.0)
  upright = soft_fall_prob(torch.tensor([0.78]), IDENTITY, cfg)
  fallen = soft_fall_prob(torch.tensor([0.0]), IDENTITY, cfg)
  at_height = soft_fall_prob(torch.tensor([0.35]), IDENTITY, cfg)
  assert upright.item() < 1e-6
  assert fallen.item() > 1 - 1e-6
  assert at_height.item() == pytest.approx(0.5)
  # 1 + u_z = 1 - cos(tilt) = 0.7 at the threshold tilt.
  tilt = math.acos(0.3)
  q = _quat_about("x", tilt)
  assert soft_fall_prob(torch.tensor([0.78]), q, cfg).item() == pytest.approx(0.5, abs=1e-4)
  assert math.degrees(tilt) == pytest.approx(72.5, abs=0.1)
  assert not hard_fall(torch.tensor([0.78]), _quat_about("x", tilt - 0.05), cfg).item()
  assert hard_fall(torch.tensor([0.78]), _quat_about("x", tilt + 0.05), cfg).item()
  assert hard_fall(torch.tensor([0.30]), IDENTITY, cfg).item()


def test_env_cfg_and_trainer_share_one_reward_definition():
  from supermimic.algo.velocity_trainer import reward_cfg_from_env
  from supermimic.config.g1.velocity_env_cfgs import unitree_g1_velocity_env_cfg

  env_cfg = unitree_g1_velocity_env_cfg(num_envs=1)
  assert "motion" not in env_cfg.commands
  assert set(env_cfg.rewards) == set(VELOCITY_REWARD_TERMS)
  assert set(env_cfg.terminations) == {"time_out", "fall"}
  fake_env = SimpleNamespace(cfg=env_cfg, step_dt=0.02)
  cfg = reward_cfg_from_env(fake_env)
  assert cfg == VelocityRewardCfg()


def test_velocity_cfg_carries_shared_defaults():
  from supermimic.config.g1.rl_cfg import unitree_g1_supermimic_cfg
  from supermimic.config.g1.velocity_rl_cfg import unitree_g1_velocity_cfg

  cfg = unitree_g1_velocity_cfg()
  base = unitree_g1_supermimic_cfg()
  for name in ("wm_hidden_dims", "wm_batch_size", "horizon", "policy_batch_size", "gamma"):
    assert getattr(cfg, name) == getattr(base, name)
  assert cfg.num_iterations == 100_000
  with pytest.raises(ValueError):
    type(cfg)(imagine_command_resample_prob=1.5)


@pytest.mark.slow
@pytest.mark.parametrize("actor_obs_mode", ["rep_state", "proprio"])
def test_velocity_training_smoke(tmp_path, actor_obs_mode):
  if not torch.cuda.is_available():
    pytest.skip("Velocity training smoke test requires CUDA.")
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.algo.velocity_trainer import (
    SuperMimicVelocityCfg,
    SuperMimicVelocityTrainer,
  )
  from supermimic.config.g1.velocity_env_cfgs import unitree_g1_velocity_env_cfg

  env_cfg = unitree_g1_velocity_env_cfg(num_envs=4, episode_length_s=1.0)
  env = ManagerBasedRlEnv(env_cfg, device="cuda:0")
  cfg = SuperMimicVelocityCfg(
    buffer_steps=32,
    warmup_steps=20,
    wm_batch_size=8,
    wm_updates_per_iter=1,
    wm_hidden_dims=(32, 32),
    policy_batch_size=8,
    policy_chunk_size=8,
    horizon=4,
    encoder_hidden_dims=(32,),
    decoder_hidden_dims=(32,),
    critic_hidden_dims=(16,),
    critic_epochs=1,
    critic_minibatches=1,
    num_iterations=3,
    log_interval=1,
    save_interval=0,
    actor_obs_mode=actor_obs_mode,
    imagine_command_resample_prob=0.5,
    log_dir=str(tmp_path),
    experiment_name="velocity_smoke",
    device="cuda:0",
  )
  trainer = SuperMimicVelocityTrainer(env, cfg)
  try:
    assert trainer.actor_goal_dim == 3
    trainer.train()
    # One policy round on demand, whatever the fractional schedule did.
    logs = trainer._update_policy()
    assert all(math.isfinite(v) for v in logs.values())
    inputs = trainer._policy_inputs(cfg.policy_batch_size)
    cmd = inputs["command"]
    assert cmd.shape == (cfg.policy_batch_size, 3)
    lo, hi = trainer._command_low, trainer._command_high
    assert bool(((cmd >= lo - 1e-6) & (cmd <= hi + 1e-6)).all())
    path = trainer.save()
    assert (path / "actor.pt").exists()
    trainer.load(path)
  finally:
    trainer.close()
    env.close()


def test_resume_keeps_the_checkpoint_reward(tmp_path, monkeypatch):
  import tyro

  import supermimic.scripts.train_velocity as tv

  stored = VelocityRewardCfg.table_a6()
  monkeypatch.setattr(tv, "load_velocity_cfg", lambda run, device, **kw: object())
  monkeypatch.setattr(tv, "reward_cfg_from_checkpoint", lambda cfg: stored)
  cli = ["--resume", str(tmp_path), "--reward.posture-weight", "-2"]
  assert tv.resolve_reward(tyro.cli(tv.TrainVelocityArgs, args=cli)) == stored
  overridden = tv.resolve_reward(
    tyro.cli(tv.TrainVelocityArgs, args=[*cli, "--override-reward"])
  )
  assert overridden.posture_weight == -2.0
  fresh = tv.resolve_reward(tyro.cli(tv.TrainVelocityArgs, args=["--table-a6-only"]))
  assert fresh == VelocityRewardCfg.table_a6()


def test_slow_commands_use_walking_tolerances():
  cfg = VelocityRewardCfg()
  q = torch.tensor([[0.2, 0.0, 0.0]])
  slow = velocity_reward_terms(
    cfg=cfg, **_inputs(joint_pos=q, command=torch.tensor([[0.3, 0.0, 0.0]]))
  )
  assert slow["posture"].item() == pytest.approx(1.0 / 3)  # σ = 0.2 (walking)
