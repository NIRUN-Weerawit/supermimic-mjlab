"""Reference-free velocity-command training through the world model.

The same collect → fit → imagine loop as :class:`SuperMimicTrainer`, with
the motion library removed:

* **goal** = the velocity command ``c = [vx, vy, ωz]`` (3-dim) for both the
  actor encoder and the critic, instead of the 640/670-dim reference window;
* **reward** = paper Table A.6, computed analytically from the imagined state
  (:func:`supermimic.algo.velocity.velocity_reward`);
* **termination** = a soft, reference-free fall probability
  (:func:`supermimic.algo.velocity.soft_fall_prob`);
* **imagination starts** come from the replay buffer as before.  Each start
  carries the command that was active when it was logged, and with probability
  ``imagine_command_resample_prob`` that command is replaced by a fresh sample,
  so the policy also learns command changes it has not yet seen in the data.
  The command is held constant over the imagined horizon (32 steps = 0.64 s,
  much shorter than the 3–8 s simulator resampling interval).

World model, representation, replay buffer, optimizers, CUDA-graph capture,
critic fit, logging and checkpoints are inherited unchanged.  The world model
never sees the goal, so it is the same task-agnostic dynamics model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from supermimic.algo.buffer import ReplayBuffer
from supermimic.algo.capture import CapturedUpdate, graph_state
from supermimic.algo.config import SuperMimicCfg
from supermimic.algo.networks import (
  ActorCritic,
  ActorCriticCfg,
  WorldModel,
  WorldModelCfg,
)
from supermimic.algo.representation import (
  GenCoordCfg,
  GenCoordRepresentation,
  decompose_full_state,
)
from supermimic.algo.state import (
  StateExtractor,
  SuperMimicStateSpec,
  build_kinematics,
)
from supermimic.algo.trainer import (
  SuperMimicTrainer,
  _episode_reward_extras,
  _set_requires_grad,
  build_optimizers,
)
from supermimic.algo.velocity import (
  SHAPING_TERMS,
  TABLE_A6_TERMS,
  VelocityRewardCfg,
  site_kinematics,
  soft_fall_prob,
  velocity_reward,
)
from supermimic.mdp.velocity import velocity_reward_constants

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

COMMAND_DIM = 3


@dataclass
class SuperMimicVelocityCfg(SuperMimicCfg):
  """:class:`SuperMimicCfg` plus the velocity-task knobs."""

  command_name: str = "twist"
  torso_body_name: str = "torso_link"
  imagine_command_resample_prob: float = 0.2
  """Fraction of imagined rollouts whose logged command is replaced by a fresh
  sample from the env's command distribution."""
  experiment_name: str = "g1_velocity"
  history_length: int = 1
  """The velocity trainer feeds the actor one observation frame per step."""

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.history_length != 1:
      raise ValueError("SuperMimicVelocityTrainer supports history_length=1 only.")
    if not 0.0 <= self.imagine_command_resample_prob <= 1.0:
      raise ValueError("imagine_command_resample_prob must be in [0, 1]")


def reward_cfg_from_env(env: ManagerBasedRlEnv) -> VelocityRewardCfg:
  """Read reward weights, tolerances and fall thresholds from the live env.

  The analytic (imagined) reward must score exactly what the simulator scores,
  so the env is the single source of truth, as in the motion trainer.  The
  Table A.6 terms are required; a shaping term the env does not define is
  scored with weight 0.
  """
  rewards = env.cfg.rewards
  missing = [name for name in TABLE_A6_TERMS if name not in rewards]
  if missing:
    raise ValueError(f"Velocity env is missing reward terms {missing}")
  shared = rewards["lin_vel"].params.get("reward_cfg")
  base = replace(shared or VelocityRewardCfg.table_a6(), dt=env.step_dt)
  shaping = {
    f"{name}_weight": float(rewards[name].weight) if name in rewards else 0.0
    for name in SHAPING_TERMS
  }
  fall = env.cfg.terminations.get("fall")
  if fall is None:
    raise ValueError("Velocity env has no 'fall' termination")
  return replace(
    base,
    lin_vel_weight=float(rewards["lin_vel"].weight),
    yaw_rate_weight=float(rewards["yaw_rate"].weight),
    action_rate_weight=float(rewards["action_rate"].weight),
    joint_limit_weight=float(rewards["joint_limit"].weight),
    torso_lean_weight=float(rewards["torso_lean"].weight),
    torso_rate_weight=float(rewards["torso_rate"].weight),
    **shaping,
    fall_height=float(fall.params["height"]),
    fall_tilt=float(fall.params["tilt"]),
  )


class SuperMimicVelocityTrainer(SuperMimicTrainer):
  """World-model policy optimization for a free velocity command."""

  #: Width of the actor/critic goal (the command; subclasses may append more).
  goal_dim: int = COMMAND_DIM
  #: Width of the per-step command record kept next to the replay buffer.
  command_record_dim: int = COMMAND_DIM

  # ------------------------------------------------------------------
  # task hooks (defaults are the plain velocity task)
  # ------------------------------------------------------------------
  def _reward_cfg_from_env(self, env: ManagerBasedRlEnv) -> VelocityRewardCfg:
    return reward_cfg_from_env(env)

  def _reward_constants(self, env: ManagerBasedRlEnv):
    return velocity_reward_constants(env, self.reward_cfg)

  def _tracked_body_names(self) -> tuple[str, ...]:
    """Bodies FK must reach: torso first, then the two feet, then any extras."""
    return (self.cfg.torso_body_name, *self.reward_constants.foot_body_names)

  def _configure_representation(self) -> None:
    """Adjust the representation (e.g. proprio noise) after it is built."""

  def policy_goal(self) -> torch.Tensor:
    """Actor/critic goal for the current simulator step."""
    return self.current_command()

  def _command_record(self) -> torch.Tensor:
    """What is logged per step to rebuild the goal inside imagination."""
    return self.current_command()

  def _after_transition_logged(self) -> None:
    """Called after each collect step once the transition is in the buffer."""

  def _imagined_goal(
    self, record: torch.Tensor, steps: torch.Tensor, aux: torch.Tensor
  ) -> torch.Tensor:
    """Goal at an imagined step from the logged record, episode step and root."""
    del steps, aux
    return record

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    cfg: SuperMimicVelocityCfg,
    *,
    log_dir: str | Path | None = None,
  ) -> None:
    self.env = env
    self.cfg = cfg
    self.device = torch.device(cfg.device)
    self.log_dir = Path(log_dir or cfg.log_dir) / cfg.experiment_name
    self.iteration = 0
    self.env_steps = 0
    self._rng = torch.Generator(device=self.device)
    if cfg.seed is not None:
      self._rng.manual_seed(int(cfg.seed))
      torch.manual_seed(int(cfg.seed))
      if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    self.velocity_command = env.command_manager.get_term(cfg.command_name)
    ranges = self.velocity_command.cfg.ranges
    self._command_low = torch.tensor(
      [ranges.lin_vel_x[0], ranges.lin_vel_y[0], ranges.ang_vel_z[0]],
      device=self.device,
    )
    self._command_high = torch.tensor(
      [ranges.lin_vel_x[1], ranges.lin_vel_y[1], ranges.ang_vel_z[1]],
      device=self.device,
    )
    self._standing_prob = float(self.velocity_command.cfg.rel_standing_envs)
    self.reward_cfg = self._reward_cfg_from_env(env)
    self.max_step_reward = self.reward_cfg.max_step_reward

    # Forward kinematics needs the torso and the feet (plus their ancestors).
    self.reward_constants = self._reward_constants(env)
    self.spec = SuperMimicStateSpec.from_env(env, self._tracked_body_names())
    self.extractor = StateExtractor(env, self.spec, torso_body_name=cfg.torso_body_name)
    self.kinematics = build_kinematics(env, self.spec)
    self.forward_kinematics = (
      torch.compile(self.kinematics.forward_with_velocity, mode="default")
      if cfg.compile
      else self.kinematics.forward_with_velocity
    )
    self.torso_index = int(self.spec.tracked_body_indices[0].item())
    self.foot_indices = self.spec.tracked_body_indices[1:3].clone()

    self.representation = GenCoordRepresentation(
      GenCoordCfg(
        num_joints=self.spec.num_joints,
        dt=env.step_dt,
        decimation=env.cfg.decimation,
      ),
      default_joint_pos=self.spec.default_joint_pos,
    ).to(self.device)
    self._configure_representation()
    self.soft_joint_pos_limits = self.spec.soft_joint_pos_limits.to(self.device)

    if cfg.compile and torch.cuda.is_available():
      self._imagine_step_eager = self._imagine_step
      self._imagine_step = torch.compile(self._imagine_step, mode="default")

    self.policy_mode = cfg.policy_mode
    self.gamma = cfg.gamma if cfg.policy_mode == "actor-critic" else cfg.bptt_gamma
    self.actor_obs_mode = cfg.actor_obs_mode
    self.obs_dim = (
      self.representation.proprio_obs_dim(self.spec.action_dim)
      if self.actor_obs_mode == "proprio"
      else self.representation.rep_state_dim
    )
    self.actor_goal_dim = self.goal_dim
    # Base-class ``initialize`` fills this single-frame observation history.
    self.history_len = 1
    self.history = torch.zeros(env.num_envs, 1, self.obs_dim, device=self.device)
    self.wm_goal_dim = self.goal_dim

    self.buffer = ReplayBuffer(
      num_envs=env.num_envs,
      capacity=cfg.buffer_steps,
      state_dim=self.spec.state_dim,
      action_dim=self.spec.action_dim,
      context_dim=self.spec.context_dim,
      device=self.device,
    )
    # The buffer has no goal column (the world model is goal-agnostic); the
    # command active at each logged step lives alongside it, same indexing.
    self.command_buffer = torch.zeros(
      env.num_envs, cfg.buffer_steps, self.command_record_dim, device=self.device
    )

    raw_scale = env.action_manager.get_term("joint_pos").scale
    action_scale = torch.as_tensor(raw_scale, dtype=torch.float32, device=self.device)
    if action_scale.dim() == 2:
      action_scale = action_scale[0]
    action_scale = action_scale.flatten()
    if action_scale.numel() == 1:
      action_scale = action_scale.expand(self.spec.num_joints)
    if action_scale.numel() != self.spec.num_joints:
      raise ValueError(
        f"action scale has {action_scale.numel()} entries, expected "
        f"{self.spec.num_joints}"
      )
    # Saved with every checkpoint (base ``save``) for deployment/export.
    self.action_scale = action_scale.detach()
    self.action_offset = torch.as_tensor(
      env.action_manager.get_term("joint_pos").offset,
      dtype=torch.float32,
      device=self.device,
    ).reshape(-1).detach()
    self.world_model = WorldModel(
      self.representation,
      WorldModelCfg(
        context_dim=self.spec.context_dim,
        hidden_dims=cfg.wm_hidden_dims,
        nominal_error_root_pos=cfg.wm_nominal_error_root_pos,
        nominal_error_root_ori=cfg.wm_nominal_error_root_ori,
        nominal_error_joint_pos=cfg.wm_nominal_error_joint_pos,
        nominal_error_joint_vel=cfg.wm_nominal_error_joint_vel,
      ),
      action_scale=action_scale,
      action_offset=self.spec.default_joint_pos,
    ).to(self.device)
    self.actor_critic = ActorCritic(
      ActorCriticCfg(
        obs_dim=self.obs_dim,
        goal_dim=self.goal_dim,
        wm_goal_dim=self.goal_dim,
        rep_state_dim=self.representation.rep_state_dim,
        context_dim=self.spec.context_dim,
        action_dim=self.spec.action_dim,
        latent_dim=cfg.latent_dim,
        encoder_hidden=cfg.encoder_hidden_dims,
        decoder_hidden=cfg.decoder_hidden_dims,
        critic_hidden=cfg.critic_hidden_dims,
        max_step_reward=self.max_step_reward,
        gamma=cfg.gamma,
      )
    ).to(self.device)
    self._rollout_act = (
      torch.compile(self.actor_critic.act, mode="default")
      if cfg.compile and torch.cuda.is_available()
      else self.actor_critic.act
    )

    self.wm_optimizers = build_optimizers([self.world_model], cfg.wm_lr)
    self.actor_params = list(self.actor_critic.encoder.parameters()) + list(
      self.actor_critic.decoder.parameters()
    )
    self.actor_optimizers = build_optimizers(
      [self.actor_critic.encoder, self.actor_critic.decoder],
      cfg.actor_lr,
      betas=(0.9, 0.95),
    )
    self.critic_optimizers = build_optimizers(
      [self.actor_critic.critic], cfg.critic_lr
    )

    self._wm_loss_fn = (
      torch.compile(self._wm_rollout_loss, mode="default")
      if cfg.compile_world_model
      else self._wm_rollout_loss
    )
    use_graph = cfg.use_cuda_graph and torch.cuda.is_available()
    self._wm_step = (
      CapturedUpdate(
        self._wm_update_from,
        lambda: graph_state(
          [self.world_model, self.representation], self.wm_optimizers
        ),
        warmup=3,
      )
      if use_graph
      else self._wm_update_from
    )
    self._graph_state_fn = lambda: graph_state(
      [self.actor_critic, self.world_model, self.representation],
      [*self.actor_optimizers, *self.critic_optimizers],
    )
    self._policy_step = (
      CapturedUpdate(self._policy_update_from, self._graph_state_fn, warmup=3)
      if use_graph
      else self._policy_update_from
    )

    self.last_action = torch.zeros(
      env.num_envs, self.spec.action_dim, device=self.device
    )
    self._env_sensor: torch.Tensor | None = None
    self.episode_len = torch.zeros(env.num_envs, dtype=torch.long, device=self.device)
    self.episode_return = torch.zeros(env.num_envs, device=self.device)
    self.episode_length = torch.zeros(
      env.num_envs, dtype=torch.long, device=self.device
    )
    self._fail_len = torch.zeros(env.num_envs, device=self.device)
    self._fail_rew = torch.zeros(env.num_envs, device=self.device)
    self._fail_len_buf: deque[float] = deque(maxlen=100)
    self._fail_rew_buf: deque[float] = deque(maxlen=100)
    self._max_episode_length = int(env.max_episode_length)
    self._ep_extras: list[dict[str, float]] = []
    self._action_std_sum = 0.0
    self._action_std_steps = 0
    self._step_reward_sum = 0.0
    self._step_reward_count = 0
    self._completed_returns: list[float] = []
    self._completed_lengths: list[int] = []
    self._completed_success: list[bool] = []
    self._train_start_time = 0.0
    self._start_iteration = 0
    self._start_env_steps = 0
    self._step_accumulator = 0.0
    self._writer = None

    # The inherited loop/logger read ``command.metrics`` and
    # ``command.library.clip_names``; expose live tracking errors instead.
    self._tracking_error = {
      "lin_vel_error": torch.zeros(env.num_envs, device=self.device),
      "yaw_rate_error": torch.zeros(env.num_envs, device=self.device),
    }
    self.command = SimpleNamespace(
      metrics=self._tracking_error,
      library=SimpleNamespace(clip_names=()),
    )

  # ------------------------------------------------------------------
  # commands
  # ------------------------------------------------------------------
  def current_command(self) -> torch.Tensor:
    return self.env.command_manager.get_command(self.cfg.command_name)

  def sample_commands(self, n: int) -> torch.Tensor:
    """Fresh commands from the env's distribution (uniform box + standing)."""
    u = torch.rand(n, COMMAND_DIM, device=self.device, generator=self._rng)
    command = self._command_low + u * (self._command_high - self._command_low)
    standing = (
      torch.rand(n, device=self.device, generator=self._rng) < self._standing_prob
    )
    return torch.where(standing[:, None], torch.zeros_like(command), command)

  # ------------------------------------------------------------------
  # collect
  # ------------------------------------------------------------------
  @torch.no_grad()
  def _collect(self, steps: int) -> dict[str, float]:
    if steps <= 0:
      return {"collect/reward": 0.0, "collect/done_rate": 0.0}
    rollout_rewards = []
    done_count = 0
    zeros_long = torch.zeros(self.env.num_envs, dtype=torch.long, device=self.device)
    env_ids = torch.arange(self.env.num_envs, device=self.device)
    for _ in range(steps):
      state = self.extractor.state()
      context = self.extractor.context()
      obs = (
        self.observation(state, sensor=self._env_sensor, noisy=True)
        if self.actor_obs_mode == "proprio"
        else self.observation(state)
      )
      command = self.current_command().clone()
      goal = self.policy_goal().clone()
      record = self._command_record().clone()
      time_steps = self.env.episode_length_buf.clone()
      self.actor_critic.update_normalizers(obs, goal)
      action = self.actor_critic.act(obs, goal)
      noise = torch.randn(
        action.shape, generator=self._rng, device=self.device, dtype=action.dtype
      )
      noisy_action = action + noise * self.cfg.action_noise
      # The world-model normalizer is over the GenCoord state, not the actor
      # observation (they differ in proprio mode: 93 vs 68 dims).
      self.world_model.update_normalizers(
        self.representation.represent(state), noisy_action
      )
      self._record_tracking_error(state, command)

      next_obs, reward, terminated, truncated, extras = self.env.step(noisy_action)
      if self.actor_obs_mode == "proprio":
        self._env_sensor = next_obs["proprio"]
      episode_extras = _episode_reward_extras(extras)
      if episode_extras:
        self._ep_extras.append(episode_extras)
      done = terminated | truncated
      self.command_buffer[env_ids, self.buffer.ptr] = record
      self.buffer.add(
        state,
        noisy_action,
        reward,
        done,
        context,
        zeros_long,
        time_steps,
        terminated=terminated,
      )
      self._after_transition_logged()
      self.env_steps += self.env.num_envs
      rollout_rewards.append(reward.mean())
      done_count += int(done.sum().item())
      self._step_reward_sum += float(reward.sum().item())
      self._step_reward_count += reward.numel()
      self._action_std_sum += float(action.std(dim=1).mean().item())
      self._action_std_steps += 1

      self._fail_len += 1
      self._fail_rew += reward
      flush = terminated | (self._fail_len >= self._max_episode_length)
      flush_ids = flush.nonzero(as_tuple=False).squeeze(-1)
      if flush_ids.numel() > 0:
        self._fail_len_buf.extend(self._fail_len[flush_ids].cpu().tolist())
        self._fail_rew_buf.extend(self._fail_rew[flush_ids].cpu().tolist())
        self._fail_len[flush_ids] = 0.0
        self._fail_rew[flush_ids] = 0.0

      self.episode_return += reward
      self.episode_length += 1
      self.last_action = noisy_action
      if bool(done.any()):
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        for env_id in done_ids.cpu().tolist():
          self._completed_returns.append(float(self.episode_return[env_id].item()))
          self._completed_lengths.append(int(self.episode_length[env_id].item()))
          self._completed_success.append(not bool(terminated[env_id].item()))
        self.last_action[done_ids] = 0.0
        self.episode_return[done_ids] = 0.0
        self.episode_length[done_ids] = 0
        self.episode_len[done_ids] = 0
    return {
      "collect/reward": float(torch.stack(rollout_rewards).mean().item()),
      "collect/done_rate": done_count / max(1, steps * self.env.num_envs),
    }

  def _record_tracking_error(self, state: torch.Tensor, command: torch.Tensor) -> None:
    from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

    _, root_quat, _, lin_w, ang_w, _ = decompose_full_state(state, self.spec.num_joints)
    lin_h = quat_apply_inverse(yaw_quat(root_quat), lin_w)
    self._tracking_error["lin_vel_error"].copy_(
      torch.linalg.norm(lin_h[:, :2] - command[:, :2], dim=-1)
    )
    self._tracking_error["yaw_rate_error"].copy_((ang_w[:, 2] - command[:, 2]).abs())

  # ------------------------------------------------------------------
  # imagination
  # ------------------------------------------------------------------
  def _imagine_step(
    self,
    aux: torch.Tensor,
    rep: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    context: torch.Tensor,
    command: torch.Tensor,
    steps: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One imagined step: dynamics → FK → reward → soft fall.

    ``command`` is the goal of this step (the plain command here) and
    ``steps`` the episode step of the current state; unused by this task.
    """
    del steps
    next_aux, next_rep = self.world_model(aux, rep, action, context)
    full_state = self.representation.reconstruct_full_state(next_aux, next_rep)
    root_pos, root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel = (
      decompose_full_state(full_state, self.spec.num_joints)
    )
    body_pos, body_quat, body_lin_vel, body_ang_vel = self.forward_kinematics(
      root_pos, root_quat, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    )
    feet = self.foot_indices
    foot_pos, foot_vel = site_kinematics(
      body_pos[:, feet],
      body_quat[:, feet],
      body_lin_vel[:, feet],
      body_ang_vel[:, feet],
      self.reward_constants.foot_site_offset,  # type: ignore[arg-type]
    )
    reward, _ = velocity_reward(
      self.reward_cfg,
      root_quat=root_quat,
      root_lin_vel_w=root_lin_vel,
      root_ang_vel_w=root_ang_vel,
      torso_quat=body_quat[:, self.torso_index],
      torso_ang_vel_w=body_ang_vel[:, self.torso_index],
      joint_pos=joint_pos,
      soft_joint_pos_limits=self.soft_joint_pos_limits,
      action=action,
      prev_action=prev_action,
      command=command,
      joint_vel=joint_vel,
      foot_pos_w=foot_pos,
      foot_lin_vel_w=foot_vel,
      constants=self.reward_constants,
    )
    term_prob = soft_fall_prob(
      root_pos[..., 2], root_quat, self.reward_cfg, self.cfg.termination_softness
    )
    return next_aux, next_rep, reward, term_prob

  def _policy_inputs(self, batch_size: int) -> dict[str, torch.Tensor]:
    starts = self._sample_imagination_starts(batch_size)
    command = self.command_buffer[starts["env_ids"], starts["positions"]]
    p = self.cfg.imagine_command_resample_prob
    if p > 0.0:
      resample = (
        torch.rand(batch_size, device=self.device, generator=self._rng) < p
      )
      command = torch.where(resample[:, None], self.sample_commands(batch_size), command)
    return {
      "state": starts["state"],
      "context": starts["context"],
      "prev_action": starts["prev_action"],
      "command": command,
      "steps": starts["time_steps"],
    }

  def _policy_update_from(
    self, inputs: dict[str, torch.Tensor]
  ) -> dict[str, torch.Tensor]:
    """Rollout + actor step + critic fit; capture-safe (no host syncs)."""
    cfg = self.cfg
    state_in = inputs["state"]
    total = state_in.shape[0]
    chunk = max(1, min(cfg.policy_chunk_size, total))
    _set_requires_grad(self.world_model.parameters(), False)
    _set_requires_grad(self.actor_critic.critic.parameters(), False)
    for optimizer in self.actor_optimizers:
      optimizer.zero_grad()

    all_rep: list[list[torch.Tensor]] = []
    all_rewards: list[list[torch.Tensor]] = []
    all_terms: list[list[torch.Tensor]] = []
    all_contexts: list[torch.Tensor] = []
    all_commands: list[list[torch.Tensor]] = []
    objective_acc = state_in.new_zeros(())
    reward_acc = state_in.new_zeros(())
    term_acc = state_in.new_zeros(())
    loss_acc = state_in.new_zeros(())

    for start_index in range(0, total, chunk):
      end_index = min(start_index + chunk, total)
      weight = (end_index - start_index) / total
      state = state_in[start_index:end_index]
      context = inputs["context"][start_index:end_index]
      prev_action = inputs["prev_action"][start_index:end_index]
      record = inputs["command"][start_index:end_index]
      steps = inputs["steps"][start_index:end_index]
      rep = self.representation.represent(state)
      aux = self.representation.extract_aux_state(state)
      obs = self._imagined_obs(rep, prev_action)

      chunk_rep: list[torch.Tensor] = [rep]
      chunk_goals: list[torch.Tensor] = []
      chunk_rewards: list[torch.Tensor] = []
      chunk_terms: list[torch.Tensor] = []
      for _t in range(cfg.horizon):
        command = self._imagined_goal(record, steps, aux)
        chunk_goals.append(command)
        action = self._rollout_act(obs, command)
        next_aux, next_rep, reward, term_prob = self._imagine_step(
          aux, rep, action, prev_action, context, command, steps
        )
        chunk_rewards.append(reward)
        chunk_terms.append(term_prob)
        chunk_rep.append(next_rep)
        aux, rep = next_aux, next_rep
        prev_action = action
        steps = steps + 1
        obs = self._imagined_obs(next_rep, action)
      command = self._imagined_goal(record, steps, aux)
      chunk_goals.append(command)

      reward_sum = torch.zeros_like(chunk_rewards[0])
      survival = torch.ones_like(chunk_rewards[0])
      for t, r in enumerate(chunk_rewards):
        reward_sum = reward_sum + (self.gamma**t) * survival * r
        survival = survival * (1.0 - chunk_terms[t])
      if self.policy_mode == "actor-critic":
        bootstrap = self.actor_critic.value(chunk_rep[-1], command, context)
      else:
        bootstrap = torch.zeros_like(reward_sum)
      objective = reward_sum + (self.gamma**cfg.horizon) * survival * bootstrap
      loss = -objective.mean() * weight
      loss.backward()

      objective_acc = objective_acc + objective.mean().detach() * weight
      reward_acc = reward_acc + reward_sum.mean().detach() * weight
      term_acc = term_acc + torch.stack(chunk_terms).mean().detach() * weight
      loss_acc = loss_acc + loss.detach()
      all_rep.append([t.detach() for t in chunk_rep])
      all_rewards.append([r.detach() for r in chunk_rewards])
      all_terms.append([d.detach() for d in chunk_terms])
      all_contexts.append(context.detach())
      all_commands.append([g.detach() for g in chunk_goals])

    torch.nn.utils.clip_grad_norm_(self.actor_params, cfg.grad_clip)
    for p in self.actor_params:
      if p.grad is not None:
        p.grad.clamp_(-cfg.grad_clip_elementwise, cfg.grad_clip_elementwise)
    for optimizer in self.actor_optimizers:
      optimizer.step()
    _set_requires_grad(self.world_model.parameters(), True)
    _set_requires_grad(self.actor_critic.critic.parameters(), True)

    reps = [
      torch.cat([c[i] for c in all_rep], dim=0) for i in range(cfg.horizon + 1)
    ]
    rewards = [
      torch.cat([c[i] for c in all_rewards], dim=0) for i in range(cfg.horizon)
    ]
    term_probs = [
      torch.cat([c[i] for c in all_terms], dim=0) for i in range(cfg.horizon)
    ]
    context = torch.cat(all_contexts, dim=0)
    goals = [
      torch.cat([c[i] for c in all_commands], dim=0) for i in range(cfg.horizon + 1)
    ]
    if self.policy_mode == "actor-critic":
      critic_loss = self._critic_fit_from(reps, goals, rewards, term_probs, context)
    else:
      critic_loss = state_in.new_zeros(())
    return {
      "objective": objective_acc,
      "reward": reward_acc,
      "term_prob": term_acc,
      "loss": loss_acc,
      "critic": critic_loss,
    }

  def _imagined_obs(self, rep: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
    if self.actor_obs_mode == "proprio":
      return self.representation.add_proprio_noise(
        self._sensor_from_rep(rep, last_action), self.spec.action_dim
      )
    return rep
