# SuperMimic-mjlab

A reference implementation of **SuperMimic: Scaling Humanoid Whole-Body Control with One
Differentiable World Model** (CoRL 2026) on top of [mjlab](https://github.com/mujocolab/mjlab)
and its MuJoCo Warp simulator.

> Paper: [arXiv:2610.28480](https://arxiv.org/abs/2610.28480) · Project page: <https://supermimic.github.io>

The package trains **one** goal-conditioned whole-body controller over a multi-skill motion
library. Instead of running model-free RL on every motion, it fits a single differentiable
world model of the shared humanoid dynamics from logged simulator transitions, then improves
the policy by back-propagating an imagined return through that frozen model (short-horizon
BPTT with a critic that bootstraps beyond the horizon). The loop follows Algorithm A.1 of the
paper; the default G1 configuration reproduces Table A.5.

```text
(1) collect  π_θ ──a+ε──> MuJoCo Warp ──(s, a+ε, ξ)──> replay buffer B
(2) fit      B ──k-step autoregressive windows──> f_ω                    (L_WM)
(3) improve  frozen f_ω ──H imaginal steps──> θ ← θ + α ∇_θ Ĵ            (BPTT + GAE critic)
```

## What is implemented

| Component | Module |
|---|---|
| Training loop: collect → fit → imagine | [`algo/trainer.py`](src/supermimic/algo/trainer.py) |
| World model, goal encoder, shared decoder, critic | [`algo/networks.py`](src/supermimic/algo/networks.py) |
| Batched differentiable forward kinematics for hinge/slide trees | [`algo/kinematics.py`](src/supermimic/algo/kinematics.py) |
| Per-environment ring buffer with episode-aware window sampling | [`algo/buffer.py`](src/supermimic/algo/buffer.py) |
| Return-based reset sampling over 1-second bins | [`algo/sampler.py`](src/supermimic/algo/sampler.py) |
| Tracking reward, survival weight, termination | [`algo/reward.py`](src/supermimic/algo/reward.py) |
| GenCoord representation: `68 / 7 / 35` with semi-implicit integration | [`algo/representation.py`](src/supermimic/algo/representation.py) |
| Empirical normalizer (official `eps=1e-2`, train-only updates) | [`algo/empirical_norm.py`](src/supermimic/algo/empirical_norm.py) |
| CUDA-graph capture of the learner updates | [`algo/capture.py`](src/supermimic/algo/capture.py) |
| State layout (world-model state and simulator context) | [`algo/state.py`](src/supermimic/algo/state.py) |
| ONNX export of the proprio actor | [`runners/exporter.py`](src/supermimic/runners/exporter.py) |
| MDP terms: motion library, commands, features, terminations | [`mdp/`](src/supermimic/mdp) |
| Unitree G1 environment and RL configs | [`config/g1/`](src/supermimic/config/g1) |
| `train` / `play` / `evaluate` / `preprocess` / `export-onnx` / `export-motion` | [`scripts/`](src/supermimic/scripts) |

Everything else (envs, managers, assets, viewer) comes from `mjlab`.

## Install

Requires Python ≥ 3.10 and a CUDA GPU for the MuJoCo Warp simulator (CPU smoke tests work
too, but training does not).

```bash
git clone https://github.com/YHFone/supermimic-mjlab
cd supermimic-mjlab
pip install -e ".[dev]"        # or: uv pip install -e ".[dev]"
```

The `mjlab` dependency is pulled from PyPI; the code targets mjlab ≥ 1.6.

## Quick start

Preprocess a motion set into the on-disk format (BONES-SEED or LAFAN1 retargets):

```bash
supermimic-preprocess \
    --dataset-root ~/motion_data/bones-seed \
    --output-dir   ~/motion_data/supermimic/g1_1200 \
    --max-clips 1200 --min-duration-s 2.0 --max-duration-s 30.0
```

Train (4,096 parallel environments on one GPU by default):

```bash
supermimic-train --motion-dir ~/motion_data/supermimic/g1_1200 --num-envs 4096
```

### Choosing a GPU

Training runs on one GPU per process, selected with `--device` (default `cuda:0`).
On a shared machine, first check which cards are free:

```bash
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
```

Two equivalent ways to pick a card:

```bash
# 1) Direct index: all GPUs are visible, use physical GPU 1.
supermimic-train --motion-dir ~/motion_data/supermimic/g1_1200 --device cuda:1

# 2) Isolate the process (recommended on shared hosts): only GPU 1 is visible,
#    so it becomes cuda:0 inside the process.
CUDA_VISIBLE_DEVICES=1 supermimic-train --motion-dir ~/motion_data/supermimic/g1_1200 --device cuda:0
```

`CUDA_VISIBLE_DEVICES` is read before Python starts, so the visible indices are
remapped: `CUDA_VISIBLE_DEVICES=1` plus `--device cuda:0` means physical GPU 1,
while `--device cuda:1` would then be out of range. `--device` is also accepted
by `supermimic-play` and `supermimic-evaluate`.
Use `--device`, not `--sm.device`: the training script overwrites
`cfg.device` with `--device` after parsing.

This repo trains one GPU per process (no data-parallel launcher). To run
several jobs, start separate processes with different
`CUDA_VISIBLE_DEVICES`/`--device` values and separate `--log-dir` /
`--experiment-name`; MuJoCo Warp follows the same selected device, so there is
no CPU-training fallback.

Watch the policy (Viser at <http://localhost:8091>; the reference robot is overlaid and can be
toggled under "SuperMimic reference"):

```bash
supermimic-play --checkpoint logs/supermimic/g1_supermimic/<timestamp> \
                --motion-dir ~/motion_data/supermimic/g1_1200 --viewer viser
```

Evaluate deterministically, one rollout per motion:

```bash
supermimic-evaluate --checkpoint logs/supermimic/g1_supermimic/<timestamp> \
                    --motion-dir ~/motion_data/supermimic/g1_1200 \
                    --num-envs 64 --episodes-per-env 4
```

Every algorithm hyperparameter is a `--sm.<field>` override; the full list is in
[`algo/config.py`](src/supermimic/algo/config.py). The G1 defaults are in
[`config/g1/rl_cfg.py`](src/supermimic/config/g1/rl_cfg.py).

Defaults follow the official runner with the **deployable** observation:
`actor_obs_mode="proprio"` (93-dim noisy sensor), `history_length=10` (paper
Table A.1), 10 goal frames at stride 5, `replay_ratio=16` (0.4 training rounds
per simulator step, so `--sm.num-iterations` counts simulator steps). The
privileged variant is `--sm.actor-obs-mode rep_state --sm.history-length 1`.

## Checkpoints and ONNX

Every 1,000 steps the trainer overwrites `world_model.pt` / `actor.pt` /
`critic.pt` (official layout) plus `policy.pt`, and refreshes the deployment
artifacts.

ONNX is exported for **proprio** actors only: the rep-state actor consumes
privileged simulator state (root height, base-frame linear velocity) that the
IMU and encoders cannot provide. The exported graph is the **policy alone** —
no reference motion is baked into it:

```text
input : obs [1, 1570] = 10 frames x 93 (frame-major) + 640 goal
        frame = [g_b(3), omega_b(3), q-q0(29), dq(29), a_{t-1}(29)]
output: actions [1, 29] = q_target - q0 (apply action.scale / offset from policy.json)
```

Observation and goal normalizers and the encoder's `tanh` are constants inside
the graph, so the deployment side only assembles raw numbers. Reference
trajectories are exported separately:

```bash
# policy graph (offline re-export of any run directory, with onnxruntime check)
supermimic-export-onnx --checkpoint logs/<run> \
    --motion-dir ~/motion_data/supermimic/g1_lafan1_40

# reference clip -> deploy playback format (71 floats/frame)
supermimic-export-motion --motion walk1_subject1.npz --out walk1_subject1.bin
```

It writes `policy.onnx` + `policy.json` (layout sidecar: term order, history
length, action scale/offset, joint metadata) next to the checkpoints. Training
refreshes both at every save, and a failed export only logs a warning.

> The two console scripts are registered in `pyproject.toml`; with an editable
> install of this repo run `pip install -e .` once, otherwise use
> `python -m supermimic.scripts.export_onnx` / `...export_motion`.

## Results (historical)

> These numbers were measured with the **pre-alignment** implementation (22k / 24k
> checkpoints). The current defaults are the deployable proprio observation with
> `history_length=10`, so they are not directly reproducible with this code; they are kept
> as a record of that run, together with the media below.

Checkpoint at 22k iterations (LAFAN1 40-clip subset), evaluated deterministically on all 40
clips: one 60 s rollout per clip, no domain randomization, no observation noise, single
RTX 4090.

| Metric | Value |
|---|---|
| Clips evaluated | 40 (one rollout each, 60 s) |
| Success rate | **40/40** (no fall / anchor terminations) |
| Mean normalized return | **0.895** |
| Mean anchor position error | **8.1 cm** |
| Mean anchor rotation error | **0.053 rad** (≈ 3.0°) |
| Rollout speed | 75 steps/s with 40 environments |

Normalized return is the undiscounted episode return divided by the largest attainable value,
as in the paper (per-step ceiling 0.1). Per-clip records are in
[`docs/results/lafan1_40_eval_0022000.json`](docs/results/lafan1_40_eval_0022000.json); the
hardest clips by anchor error are `sprint1_subject4` (0.201 m), `run2_subject1` (0.197 m) and
`fallAndGetUp1_subject5` (0.172 m).

![SuperMimic on LAFAN1 dance: white policy, blue reference ghost](docs/assets/lafan1_dance_ghost.gif)

*`dance1_subject1`, 5 s excerpt (22k checkpoint). White: the policy. Blue: a translucent ghost of
the reference motion, rendered from the motion library and composited with a segmentation mask
so both skeletons share one camera.*

A full **60 s 1080p** clip with the 24k checkpoint is here:
[`docs/assets/lafan1_dance_60s_24k_1080p.mp4`](docs/assets/lafan1_dance_60s_24k_1080p.mp4)
(1920×1080, 25 fps, H.264). GitHub does not embed video in Markdown, so it is linked rather than
shown; the same ghost compositing is used.

## Documentation

- [`docs/training.rst`](docs/training.rst) — full training guide (data pipeline, spaces,
  reward, the three-phase loop, hyperparameters, evaluation protocol).
- [`docs/paper_reading_zh.md`](docs/paper_reading_zh.md) — 中文精读：逐节翻译、全部公式与符号拆解
  （式 (1)–(3)、(A.1)、奖励表、符号字典、复现清单与批判性点评）.
- [`docs/ppo_vs_bptt.md`](docs/ppo_vs_bptt.md) — 中文长文：PPO 与 BPTT 两种策略梯度估计的
  偏差/方差、成本、实测数字与选型建议.
- [`docs/gradient_flow_zh.md`](docs/gradient_flow_zh.md) — 中文：梯度在这份实现里到底怎么流
  （三次反向传播、BPTT 的反向递推、被切断的边界、`scratch/grad_probe.py` 的可复现消融实测）.

## Tests

```bash
pytest -q                      # unit tests (CPU; the GPU smoke test skips without CUDA)
pytest -q tests/test_smoke.py  # end-to-end smoke test (needs GPU + MuJoCo Warp)
```

`test_kinematics.py` asserts batched forward kinematics matches MuJoCo to `1e-6`;
`test_buffer.py` asserts replay windows never cross episode boundaries;
`test_official_contract.py` pins the official interfaces (state layout, goal layout, reward
terms, defaults); `test_export_onnx.py` pins the frame-major observation contract and the onnxruntime round trip.

## Citation

```bibtex
@inproceedings{liao2026supermimic,
  title     = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author    = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and
               Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026},
  eprint    = {2610.28480},
  archivePrefix = {arXiv}
}
```

If you use the simulator stack, please also cite mjlab / MuJoCo Warp.

## License

Apache-2.0. This package derives from [mjlab](https://github.com/mujocolab/mjlab)
(Copyright 2025, The mjlab Developers, Apache-2.0); see [`LICENSE`](LICENSE).

## Acknowledgements

The method is from the SuperMimic authors (UC Berkeley). The simulator, environment API,
robot assets and viewer are from mjlab. Motion data by Bones Studio (BONES-SEED) and LAFAN1.
