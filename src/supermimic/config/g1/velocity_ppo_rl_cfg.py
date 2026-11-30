"""Training configuration for the PPO-style G1 velocity task.

Same world-model / actor / critic recipe as :func:`unitree_g1_velocity_cfg`;
only the task (env, reward, goal) changes.  4096 envs is the PPO default.
"""

from __future__ import annotations

from dataclasses import asdict

from supermimic.algo.velocity_ppo_trainer import SuperMimicVelocityPPOCfg
from supermimic.config.g1.velocity_rl_cfg import unitree_g1_velocity_cfg


def unitree_g1_velocity_ppo_cfg() -> SuperMimicVelocityPPOCfg:
  fields = asdict(unitree_g1_velocity_cfg())
  fields.update(
    log_dir="logs/supermimic_velocity_ppo_style",
    experiment_name="g1_velocity_ppo_style",
    # The motion-format auto-export would describe the wrong input; use
    # export_velocity_onnx (Unitree deploy layout) instead.
    export_onnx=False,
  )
  return SuperMimicVelocityPPOCfg(**fields)
