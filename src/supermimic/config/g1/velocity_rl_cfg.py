"""Training configuration for the reference-free G1 velocity task.

Same world-model / policy / critic hyper-parameters as the motion task (the
paper trains the velocity encoder with the shared recipe, App. G.1); only the
goal, reward and termination differ.  Paper App. G.1 runs 100k iterations.
"""

from __future__ import annotations

from supermimic.algo.velocity_trainer import SuperMimicVelocityCfg
from supermimic.config.g1.rl_cfg import unitree_g1_supermimic_cfg


def unitree_g1_velocity_cfg() -> SuperMimicVelocityCfg:
  base = unitree_g1_supermimic_cfg()
  fields = {
    name: getattr(base, name)
    for name in SuperMimicVelocityCfg.__dataclass_fields__
    if hasattr(base, name)
  }
  fields.update(
    num_iterations=100_000,
    log_dir="logs/supermimic_velocity",
    experiment_name="g1_velocity",
    command_name="twist",
    torso_body_name="torso_link",
    imagine_command_resample_prob=0.2,
    history_length=1,
  )
  return SuperMimicVelocityCfg(**fields)
