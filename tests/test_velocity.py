"""Reference-free velocity task: Table A.6 reward, fall termination, trainer."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from supermimic.algo.velocity import (
  VELOCITY_REWARD_TERMS,
  VelocityRewardCfg,
  gravity_z,
  hard_fall,
  soft_fall_prob,
  velocity_reward,
  velocity_reward_terms,
)

IDENTITY = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


def _quat_about(axis: str, angle: float) -> torch.Tensor:
  half = angle / 2.0
  v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
  return torch.tensor([[math.cos(half), *(math.sin(half) * c for c in v)]])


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


def test_reward_is_differentiable_in_the_state():
  cfg = VelocityRewardCfg()
  lin = torch.tensor([[0.3, 0.1, 0.0]], requires_grad=True)
  quat = _quat_about("x", 0.2).requires_grad_(True)
  total, _ = velocity_reward(cfg, **_inputs(root_lin_vel_w=lin, torso_quat=quat))
  total.sum().backward()
  assert lin.grad is not None and lin.grad.abs().sum() > 0
  assert quat.grad is not None and quat.grad.abs().sum() > 0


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
