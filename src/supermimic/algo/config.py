"""Configuration for the SuperMimic training loop.

Defaults follow the official implementation (``HybridRobotics/supermimic``,
``runners/supermimic_runner.py`` and ``learners/*``): GenCoord representation,
10 goal frames at stride 5, analytic soft termination, Bryson-weighted
world-model loss over 7 steps, Muon + Adam, per-step normalizer updates,
constant learning rate and a 1e6-iteration budget.

The actor observation defaults to the deployable 93-dim noisy proprio sensor
(``actor_obs_mode="proprio"``); the official's privileged ``rep_state`` variant
stays selectable.  The ``paper`` (equal-weight) world-model loss variant is
gone: one behaviour, the official one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class SuperMimicCfg:
  """Hyperparameters of the collect → fit → imagine loop."""

  # Data collection.
  buffer_steps: int = 1000
  """Replay-buffer length in simulator steps per environment."""
  replay_ratio: int = 16
  """Official update-to-data factor.

  One training round fires with probability
  ``num_envs / wm_updates_per_iter / wm_batch_size / wm_window * replay_ratio``
  (4096/10/2048/8 × 16 = 0.4), so ``num_iterations`` counts simulator steps and
  a round runs on ~40 % of them.
  """
  warmup_steps: int = 0
  """Extra collect-only steps before the loop (official starts at ``wm_window`` steps)."""
  action_noise: float = 0.1
  actor_obs_mode: Literal["rep_state", "proprio"] = "proprio"
  """Actor input.

  ``proprio`` (default here): the 93-dim deployable sensor observation
  ``[g_b, omega_b, q - q0, dq, a_{t-1}]`` with per-term uniform noise
  (``representations.py:114,330-355``).  It is the only mode the ONNX exporter
  accepts, because it can be assembled from the IMU and joint encoders.

  ``rep_state``: the 68-dim GenCoord state, single frame, no sensor noise —
  privileged simulator state (root height, base-frame linear velocity), the
  official training default but not deployable.
  """
  history_length: int = 10
  """Actor sensor history frames (paper Table A.1 uses ``H = 10``).

  ``proprio`` actors roll an ``H``-frame ring; ``rep_state`` actors always use a
  single frame (the 68-dim state already carries velocities), so selecting
  ``rep_state`` there requires ``history_length=1``.
  """

  # Goal.
  goal_frames: int = 10
  goal_stride: int = 5
  """Reference-frame spacing of the goal window (official ``GOAL_FRAME_STRIDE``)."""
  goal_mode: Literal["lookahead", "causal"] = "lookahead"
  """``lookahead`` (official): frames t..t+45; ``causal``: frames t-45..t, for
  live teleoperation (``mdp.features.GoalMode``).  Saved in checkpoints, so
  play/evaluate rebuild the same window."""

  # Termination.
  termination_softness: float = 0.05
  termination_pos_threshold: float = 0.25
  termination_ori_threshold: float = 0.8

  # World model.
  wm_window: int = 8
  wm_batch_size: int = 2048
  wm_updates_per_iter: int = 10
  wm_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm_lr: float = 2.0e-4
  wm_grad_clip: float = 1.0
  wm_nominal_error_root_pos: float = 0.01
  wm_nominal_error_root_ori: float = 0.02
  wm_nominal_error_joint_pos: float = 0.1
  wm_nominal_error_joint_vel: float = 3.14

  # Policy learner.
  policy_mode: Literal["actor-critic", "bptt"] = "actor-critic"
  """Which official learner to run.

  ``actor-critic`` (official default): short-horizon BPTT with a critic that
  bootstraps beyond ``horizon``; ``gamma = 0.99``.

  ``bptt``: the paper's Eq. (2) without a critic — the return is truncated at
  ``horizon`` and ``gamma = bptt_gamma = 1.0`` (official ``BpttPolicyLearnerCfg``
  default), so the objective is the undiscounted imagined return.
  """
  bptt_gamma: float = 1.0
  """Discount used by the ``bptt`` learner (official default 1.0)."""

  # Policy and critic.
  horizon: int = 32
  policy_batch_size: int = 4096
  policy_chunk_size: int = 4096
  """Imagination chunk size; the effective batch stays ``policy_batch_size``."""
  encoder_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  decoder_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_dim: int = 32
  actor_lr: float = 2.0e-4
  critic_lr: float = 2.0e-4
  gamma: float = 0.99
  lam: float = 0.95
  critic_epochs: int = 5
  critic_minibatches: int = 4
  grad_clip: float = 1.0
  grad_clip_elementwise: float = 0.1

  # Normalizer updates.

  # Schedule.
  num_iterations: int = 1_000_000
  lr_decay_iters: int = 0
  """0 = constant learning rate (official)."""
  lr_final_ratio: float = 0.03

  # Evaluation, logging, and checkpointing.
  eval_interval: int = 0
  eval_batch_size: int = 256
  log_interval: int = 10
  save_interval: int = 1000
  log_dir: str = "logs/supermimic"
  experiment_name: str = "g1_supermimic"
  seed: int | None = None
  """Random seed.  ``None`` (official default) leaves seeding to the environment."""
  device: str = "cuda:0"
  use_cuda_graph: bool = True
  """Capture the learner updates in a CUDA graph (official behaviour)."""
  compile: bool = False
  """Compile the differentiable-kinematics layer with ``torch.compile``."""
  export_onnx: bool = True
  """Refresh ``policy.onnx`` at every ``save()`` (proprio actors only)."""
  export_onnx_verify: bool = False
  """Run the onnxruntime round-trip check during training saves (slow)."""
  compile_world_model: bool = True
  """Compile the world-model rollout + loss (official always does, ``wm_learner.py:70-72``)."""
  extra: dict = field(default_factory=dict)

  def __post_init__(self) -> None:
    if self.replay_ratio <= 0:
      raise ValueError("replay_ratio must be positive")
    if self.history_length < 1:
      raise ValueError("history_length must be >= 1")
    if self.history_length > 1 and self.actor_obs_mode != "proprio":
      raise ValueError(
        "history_length > 1 requires actor_obs_mode='proprio': the rep_state "
        "actor is single-frame by construction (official runner too)."
      )
    if self.termination_softness <= 0:
      raise ValueError("termination_softness must be positive")
