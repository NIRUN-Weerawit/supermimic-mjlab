# Plan: Velocity-Command Interface (Velocity Slot) for supermimic-mjlab

**Date:** 2026-11-28 · **Status:** proposed, not yet implemented
**Scope:** supermimic-mjlab only (`src/supermimic/{algo,mdp,config,scripts}`, `tests/`). `Unitree-G1-Flat`
(`unitree_rl_mjlab_pickleball3_exp/src/tasks/velocity`) is used as a reference for command ranges and the sim-side
evaluation, not as code to import (it pins mjlab 1.2.0; the port is on mjlab 1.6.1).

---

## 1. Goal

Add a second goal interface to the trained policy: a body-frame velocity command `[vx_b, vy_b, ωz_b]`. It shares the
world model and the action decoder with motion tracking, and it is trained **through the world model** on the paper's
velocity reward (Table A.6, §4.5, App. G.1). We also keep the official repo's distillation route (velocity encoder
trained on the motion-tracking reward, plus latent BC) as a switchable baseline.

Non-goals: rough terrain, contact-based gait rewards, PPO.

## 2. Ground truth this plan is built on

| Fact | Source |
|---|---|
| Velocity encoder trained jointly with a from-scratch motion tracker, one run per objective, 100k iters | paper App. G.1 |
| Half of the envs and half of each imagined batch use the velocity interface | paper App. G.1 |
| Velocity reward = Table A.6: lin-vel xy exp(−‖e‖²/0.5²) ×2.0, yaw-rate exp(−e²/0.5) ×2.0, action rate −0.3, joint limit −2, sin²(torso lean) −4, ω_roll²+ω_pitch² −0.05, all × Δt=0.02 | paper Table A.6 |
| Velocity termination: h_root < 0.35 m or 1+u_z > 0.7 (fall only) | paper Table A.6 |
| The velocity reward does not update the shared decoder | paper §6 |
| Training command = reference root velocity in body frame, 25-frame centred mean + per-step U(±0.5, ±0.5, ±0.785), clamped to ±1.5 / ±0.5 / ±3.14 | official `tasks/task_spec.py:134-190` |
| Official has **no** decoder stop-gradient and **no** velocity RL reward | official `policy_learner.py:117`, `utils/tracking_reward.py` |
| The current 150k checkpoint saw only 28 gesture clips, so it has no locomotion in its world model | `g1_contact_aware_150k/training.log:3` |

## 3. Design decisions

1. **Slot by env index (fixed per env).** Envs `[0, N·f_motion)` are motion and the rest are velocity, with
   `slot_mix = {"motion": 0.5, "velocity": 0.5}` matching App. G.1. The slot is then a pure function of `env_id`, so the
   replay buffer needs **no new field**: `sample_starts` already returns `env_ids`. Imagination batches are drawn
   stratified, half from each slot's env range, so the 50/50 imagined split is exact.
2. **The velocity goal is derived from the reference clip.** The command table is precomputed once per global frame
   from the library (centred 25-frame mean of the anchor's body-frame velocity). Noise is sampled per step. Velocity
   envs still follow a clip timeline: RSI from the clip, the command evolves with the clip, and the clip end works as
   before. This keeps imagination rooted in replay windows exactly like the motion slot, and reuses all of
   `MotionLibrary` / `global_frame_index`.
3. **Reward = Table A.6, computed analytically from the world-model state.** It uses only root velocities, torso
   orientation and joint positions, which forward kinematics already provides. No contact terms are used, because the
   world-model state has no contacts.
4. **Termination per slot.** The motion slot keeps the anchor pos/ori terminations, softened as now. The velocity slot
   gets a fall-only, reference-free soft termination (sigmoid around 0.35 m height / 0.7 tilt). The sim-side
   terminations get the same per-slot masking.
5. **Decoder isolation for the velocity slot (paper §6, not official).** Velocity rows run the decoder through
   `torch.func.functional_call(decoder, {k: p.detach()})`, so the return gradient reaches only `encoders["velocity"]`.
   This is graph-capture-safe because there is no `requires_grad` toggling inside the captured region. A flag
   `velocity_decoder_grad: bool = False` keeps the official behaviour available.
6. **Critic per slot.** `critics = ModuleDict({"motion": (670+68+33)→1, "velocity": (3+68+33)→1})`. The reward scales
   and goal spaces differ, so a shared critic would only add coupling. Each critic is (256,128) and cheap.
7. **Two training objectives for the velocity slot**, selected by `velocity_objective: Literal["rl", "distill"]`:
   - `rl` (paper): Table A.6 reward plus the fall termination in imagination.
   - `distill` (official): motion-tracking reward on velocity rows, plus `latent_bc_weight · MSE(z_vel, sg(z_motion))`.

## 4. Phases

### Phase 0: Data (blocks everything)
- Re-download the LAFAN1 G1 retargeting CSVs. This is an external download, so confirm the source and size with the
  user first. Then run `supermimic-preprocess-lafan1` into `~/motion_data/supermimic/g1_lafan1_loco`.
- Select walk/run/jog/sprint/turn clips. Write a small `tools/command_coverage.py` that histograms the derived commands.
- **Accept when:** the command histogram covers |vx| up to ≥1.5 m/s, |vy| ≥0.4 m/s and |ωz| ≥2 rad/s, with
  standing / near-zero ≥5 % of frames.
- Optionally mix in the 28 gesture clips (same library, motion slot only) if the final policy must keep the gestures.

### Phase 1: Task-spec layer (`src/supermimic/mdp/`)
- New `mdp/velocity.py`:
  - `build_command_table(library) -> (num_frames, 3)` (centred mean, body frame, unclamped);
  - `sample_command(table, frames, gen)` (noise + clamp);
  - `replay_command(table, frames)` (clamp, no noise; for play/eval);
  - `VelocityTaskCfg` with ranges, window, noise and termination thresholds.
- `MotionLibraryCommand` gains `slot_ids: (N,)` built from `slot_mix`, plus `velocity_goal()`. Return-based reset
  sampling (`record_step`) only updates bins from motion-slot envs, so velocity rewards don't pollute `G_b`.
- `mdp/terminations.py`: `slot_masked(term, slot)` wrapper, and `root_fall(height=0.35, tilt=0.7)`.
  `env_cfgs.py` applies the anchor terms to motion envs and the fall term to velocity envs.
- **Tests:** the command table matches the official formula on a synthetic clip (a constant 1 m/s walk gives vx≈1);
  clamping; window centring at clip boundaries (official mixes neighbouring clips, so document whichever we choose).

### Phase 2: Networks (`algo/networks.py`)
- `ActorCritic` changes:
  - `encoders: ModuleDict{"motion": 640→32, "velocity": 3→32}` (velocity encoder sized
    (256,128) or the official (2048,1024,512,256); start official);
  - one `decoder`;
  - `goal_norms` per slot;
  - `critics` per slot.
- `act(obs, goal, slot)` for a single-slot batch. `act_slotted(obs, goals: dict, slices)` for a contiguous mixed batch,
  routing blocks the way official `slot_ranges` does.
- `decoder_detached(z, obs)` via `functional_call`.
- `latent_bc_loss(goal_motion, goal_vel)` for the distillation mode.
- **Tests:**
  - shapes;
  - gradient isolation: with the velocity loss only and `velocity_decoder_grad=False`, decoder grads are 0 and
    `encoders.velocity` grads are ≠0;
  - with the motion loss only, `encoders.velocity` grads are 0.

### Phase 3: Reward and termination (`algo/reward.py`)
- `VelocityReward.forward(full_state, body_quat, action, prev_action, command)` implements Table A.6 exactly. Use the
  heading frame for vxy, the world yaw rate for ωz, the torso roll for lean, and the torso roll/pitch rate in the
  heading frame. Multiply by Δt.
- `soft_fall_prob(root_h, up_z, softness)`.
- **Tests:**
  - perfect tracking + upright gives reward = (2.0+2.0)·Δt;
  - the weights are checked term by term against a hand-computed state;
  - the reward is differentiable w.r.t. the state.

### Phase 4: Trainer (`algo/trainer.py`)
- `_collect`: build the goal per env (`motion` from `command.goal()`, `velocity` from `velocity_goal()`), act with
  `act_slotted`, and keep action noise as now.
- `_sample_imagination_starts`: stratified by slot, with the batch laid out `[motion | velocity]` contiguously and
  sizes fixed by the config, so the CUDA graph shapes stay static.
- `_imagine_step` → `_imagine_step_slotted`: shared dynamics and FK on the full batch. The reward and termination are
  computed per contiguous block (tracking for motion; Table A.6 or tracking for velocity depending on
  `velocity_objective`), then concatenated.
- `_goal_for` per slot (velocity: index the command table at `global_frame_index(clip_ids, times)` + noise from the
  trainer RNG).
- The policy loss sums the per-slot returns (+ `latent_bc` in distill mode). The critic fit runs per slot with its own
  GAE.
- WM update: unchanged. It is task-agnostic and already sees velocity-env transitions through the buffer.
- Logging: `velocity/lin_err`, `velocity/yaw_err`, `velocity/fall_rate`, and per-slot imagined return.
- **Tests:**
  - CUDA-graph capture still succeeds with both slots;
  - `slot_mix={"motion":1.0}` reproduces the current numbers bit-for-bit on a fixed seed (regression guard for the
    existing 24 contract tests).

### Phase 5: Config, checkpoint, schema
- `SuperMimicCfg`: `slot_mix`, `velocity_objective`, `velocity_decoder_grad`, `latent_bc_weight=0.1`, and the velocity
  task cfg.
- `SCHEMA_VERSION = 3`. `actor.pt` stores `encoders.*`, `decoder`, `goal_norms.*`; `critic.pt` stores `critics.*`.
- `load()` migration: v2 `encoder`/`goal_norm`/`critic` → `encoders.motion`/`goal_norms.motion`/`critics.motion`;
  velocity modules stay freshly initialised; print what was migrated.
- **Tests:** load the real `g1_contact_aware_150k` checkpoint into a two-slot trainer and check the motion-slot actions
  are identical to v2 on the same inputs.

### Phase 6: Play and evaluate (`scripts/`)
- `evaluate.py --slot velocity`: two modes.
  - (a) *replay*: clip-derived commands via `replay_command`.
  - (b) *random*: commands sampled like the `Unitree-G1-Flat` play ranges, resampled every 3–8 s.
  - It reports per-axis RMSE, fall rate, and episode survival.
- `play.py --slot velocity`: viewer with keyboard / fixed `--command vx vy wz` input (free command, no clip needed at
  inference). Optionally export the replay goal for video.

### Phase 7: Experiments
| Run | Data | slot_mix | velocity_objective | Iters | Purpose |
|---|---|---|---|---|---|
| A | loco | motion 1.0 | — | 100k | motion-only baseline on the new library |
| B | loco | 0.5 / 0.5 | `rl` | 100k | paper §4.5 RL encoder |
| C | loco | 0.5 / 0.5 | `distill` | 100k | official-style distillation baseline |
| D (optional) | — | — | — | — | `Unitree-G1-Flat` PPO in pickleball3_exp, evaluated with the same command protocol |

Rough cost: the 150k run ran at about 6.6 it/s with batch 1024 on the RTX 5060 Ti. Two slots add one small encoder and
critic, so expect about 4–5 h per 100k-iteration run at that batch size.

**Success criteria (run B):**
- random-command lin-vel RMSE < 0.25 m/s and yaw RMSE < 0.4 rad/s;
- fall rate < 5 % over 20-s episodes;
- motion-slot anchor error within 10 % of run A (the shared decoder isn't degraded).

## 5. Risks

- **World-model accuracy off-distribution.** Velocity envs drift from the reference, so imagined rollouts may be worse
  than for tracking. Watch the per-slot WM loss on velocity-env windows. If it diverges, lower the velocity share to
  0.25.
- **Commands outside the data.** Commands the library never shows (e.g. fast lateral motion) won't be learned. Phase 0
  coverage gates this.
- **Gait quality without contact rewards.** Table A.6 has no gait or foot-slip terms. Shuffling or foot-sliding gaits
  are possible. Mitigate in eval (foot-slip metric from FK + sim contacts). Only add a world-model contact head if the
  problem shows up.
- **Gesture action scale.** Use the official `G1_ACTION_SCALE` for the locomotion runs. The gesture scale was tuned to
  28 gesture clips, and its leg asymmetry (e.g. left knee 1.241 vs right 0.616) is wrong for walking. Keep it a
  per-run choice; the world model bakes it into `action_scale`.
- **Warm start from 150k.** Possible after the Phase 5 migration, but low value: no locomotion in its world model, and
  the gesture action scale differs. Train from scratch.

## 6. Order of work

Phase 0 → 1 → 3 (pure functions, unit-tested) → 2 → 4 → 5 → 6 → 7. Phases 1–3 can be reviewed independently of the
trainer change. Phase 4 is the only one that touches the captured hot path.
