.. _supermimic:

SuperMimic: model-based humanoid motion tracking
================================================

This page documents an implementation of `SuperMimic: Scaling Humanoid
Whole-Body Control with One Differentiable World Model
<https://supermimic.github.io>`_ (CoRL 2026) inside mjlab. The implementation
trains a goal-conditioned motion-tracking policy for the Unitree G1 by
back-propagating an imagined return through a learned, differentiable world
model instead of running model-free PPO in the simulator.

What is implemented
-------------------

The training loop mirrors Algorithm A.1 of the paper:

1. **Collect.** The current policy acts in MuJoCo Warp with Gaussian action
   noise. Transitions are stored in a per-environment replay ring buffer.
   Resets are sampled from a return-based mixture over one-second motion bins
   (Appendix D.1).
2. **Fit the world model.** A residual MLP dynamics model is trained on
   ``k = 8`` step autoregressive windows of logged states and actions. The
   world model conditions on a per-episode simulator context
   ``xi = [friction, encoder bias, torso COM offset]``.
3. **Improve the policy.** The actor and critic are optimized on ``H = 32``
   imagined steps. The world model is frozen during this backward pass, and
   back-propagation through time supplies analytic policy gradients. The
   critic bootstraps the return beyond the horizon with GAE targets
   (Eq. 3).

The observation, reward, and termination are computed analytically from the
predicted state, so the world model only has to learn the dynamics. The
tracking reward matches the BeyondMimic instantiation in mjlab, including the
two changes of Appendix A: no self-collision penalty and a joint-limit weight
of ``-2``.

Implemented:

- multi-motion ``MotionLibraryCommand`` with per-environment clip/frame state,
  reference-state resets, and return-based start-bin sampling;
- differentiable G1 forward kinematics (hinge/slide trees) validated against
  MuJoCo for link poses, linear velocities, and angular velocities;
- world model, deterministic goal-conditioned actor, and critic;
- BPTT actor--critic update, GAE, survival weighting, gradient clipping;
- BONES-SEED G1 CSV preprocessing with the Appendix E name filter;
- deterministic evaluation and a Viser/video play script;
- unit and smoke tests.

Not implemented: the MaxCoord representation, the model-free PPO baseline,
multi-GPU training, and the full 129,514-clip library as one managed dataset.
The proprio actor is deployable: the ONNX exporter and the reference-clip
playback format are included (see *Checkpoints and deployment artifacts*
below).

Installation
------------

From the repository root:

.. code-block:: bash

   pip install -e . --no-deps

If ``pip`` reports a missing ``uv_build`` backend, run ``pip install uv_build``
first. The scripts are run as modules:

.. code-block:: bash

   python -m supermimic.scripts.<script> ...

Motion data
-----------

The paper trains on the G1-retargeted `BONES-SEED
<https://huggingface.co/datasets/bones-studio/seed>`_ release. Download and
extract ``g1.tar.gz`` into a dataset root, then convert a subset:

.. code-block:: bash

   python -m supermimic.scripts.preprocess \
       --dataset-root /data/bones-seed \
       --output-dir /data/supermimic/g1_1200 \
       --max-clips 1200 \
       --min-duration-s 2.0 --max-duration-s 30.0

A 1,200-clip / 2.24 h subset takes about 20 seconds and 0.7 GB on disk. Pass
``--skip-existing`` to resume.

Training
--------

.. code-block:: bash

   python -m supermimic.scripts.train \
       --motion-dir /data/supermimic/g1_1200 \
       --num-envs 4096

The G1 defaults live in
``src/supermimic/config/g1/rl_cfg.py``
(``unitree_g1_supermimic_cfg()``) and follow the **official implementation**
(``HybridRobotics/supermimic``), which differs from Table A.5 in three places:
4,096 environments, update-to-data ratio 0.4, a replay buffer of 1,000 steps per
environment, ``k=8``, 10 world-model batches of 2,048 windows, ``H=32``, 4,096
imagined rollouts, **1,000,000 simulator steps at a constant learning rate**, and
**Muon on the hidden Linear layers plus Adam** at 2e-4.

The loop follows the official runner (``supermimic_runner.py:663-731``): each
iteration collects **one** vectorized simulator step and then fires a training
round with probability

.. math::

   \text{ratio} = \frac{N}{n_b \cdot B \cdot H} \cdot r
                = \frac{4096}{10 \cdot 2048 \cdot 8} \cdot 16 = 0.4,

so ``--sm.num-iterations`` counts **simulator steps**, not update rounds
(``replay_ratio=16`` plays the role of the paper's update-to-data ratio).

The learned interfaces are the official GenCoord contract (schema v2):

* **state** — the world model consumes the 68-dimensional GenCoord state
  ``[z, g_b, v_b, w_b, qj, vj]`` plus the auxiliary 7-dimensional root pose,
  and predicts 35 acceleration-level deltas ``[dv_b, dw_b, dvj]`` which are
  integrated semi-implicitly with ``substep_coeff=(d+1)/(2d)``;
* **actor observation** — default ``proprio``: the 93-dimensional noisy sensor
  vector ``[g_b, omega_b, q - q0, dq, a_{t-1}]`` over ``history_length`` frames,
  default ``10`` as in the paper (Table A.1); it is the only
  deployable/ONNX-exportable mode.  ``rep_state`` (68-dim privileged simulator
  state, single frame) remains selectable with
  ``--sm.actor-obs-mode rep_state --sm.history-length 1``;
* **goal** — 10 reference frames at **stride 5**, 67 numbers per frame
  (absolute ``qj``, ``vj``, root-relative anchor position, 6D anchor
  orientation); the actor sees the 640-dimensional version (no anchor
  position) and the critic the 670-dimensional one;
* **termination** — analytic ``sigmoid((max(|dz|/0.25, |dg_z|/0.8) - 1)/0.05)``,
  no learned head;
* **world-model loss** — Bryson-weighted channel groups
  (``root_pos 0.01, root_ori 0.02, joint_pos 0.1, joint_vel 3.14``), scored over
  ``k-1 = 7`` steps; the critic is clamped at ``v_max = 0.1/(1-gamma) = 10``.

Every field of ``SuperMimicCfg`` can still be overridden with ``--sm.<field>``.

Checkpoints and deployment artifacts
-----------------------------------

Every ``save_interval`` (1,000 simulator steps) the trainer overwrites one
``world_model.pt`` / ``actor.pt`` / ``critic.pt`` (the official three-file
layout) plus ``policy.pt`` (actor-only, with the iteration and config), and then
refreshes the deployment artifacts:

* ``policy.onnx`` — **proprio actors only**; ``rep_state`` policies consume
  privileged simulator state (root height, base-frame linear velocity) and are
  skipped with a log line, matching the official runner
  (``supermimic_runner.py:709-718``);
* ``policy.json`` — layout sidecar (frame-major observation, goal block order,
  action scale/offset, joint metadata).

The graph is the **policy alone** — no reference motion is baked into it::

    input : obs [1, H*93 + 640]   (frame-major sensor history + goal)
    output: actions [1, 29]       (q_target - q0; scale/offset live in policy.json)

The history is **frame-major** — ``[f_0(93), ..., f_{H-1}(93)]`` with
``f = [g_b, omega_b, q-q0, dq, a_{t-1}]`` — so the deployment adapter stacks
frames in time order and the graph needs no reordering.  (The C++ adapter keeps
an ``obs_history_layout`` switch: ``frame`` for this contract, ``term`` for
graphs exported before the change, such as the bundled
``g1_supermimic_h10.onnx``.)  Observation and goal normalizers and the encoder's
``tanh`` are constants inside the graph.  Reference clips are exported separately in the deploy playback
format (71 floats/frame)::

    supermimic-export-motion --motion walk1_subject1.npz --out walk1_subject1.bin

Export runs on a CPU copy and never aborts training; the offline CLI re-exports
any run directory and verifies the graph against torch with onnxruntime::

    supermimic-export-onnx --checkpoint logs/<run> \
        --motion-dir ~/motion_data/supermimic/g1_lafan1_40

``policy_chunk_size`` (default 4,096) is not a paper parameter: it splits the
4,096 imagined rollouts into gradient-accumulation chunks so that the
*effective* batch and gradient remain the paper's 4,096. After the FK
optimizations below, the full 4,096 batch fits on a 24 GB GPU, so no chunking
is needed by default; lower it only if the policy update runs out of memory.

Iteration speed
---------------

The first version of this implementation took about 20 s per iteration on an
RTX 4090. Profiling one 512-rollout imagination chunk gave:

.. list-table::
   :header-rows: 1

   * - Component
     - Time per 32-step chunk
   * - Differentiable FK inside the reward
     - 723 ms
   * - Differentiable FK inside the termination
     - 390 ms
   * - Goal features
     - 172 ms
   * - World model
     - 75 ms
   * - Policy network
     - 23 ms
   * - Proprioception / reference gather
     - 14 ms

The FK was recomputed twice per imagined step (once by the reward, once by
the termination), for all 30 robot bodies, with a Python loop per body and an
autograd graph through every quaternion op. Eight chunks of 512 rolled out
serially, with no TF32 and no compiler.

The fixes are:

- **vectorized level-wise FK**: one batched pass per kinematic-tree depth
  instead of a Python loop per body;
- **one FK per step**: the reward and termination share the same body poses
  and velocities;
- **parameter-free analytic termination**: a soft sigmoid around the simulator
  thresholds (official), so the survival weight is differentiable;
- **full 4,096 rollout batch** after the FK memory reduction;
- **TF32 matmuls**, matching the precision the paper uses for world-model
  rollouts;
- **``torch.compile`` on the FK**, which is the single hottest kernel.

Measured on the same RTX 4090, with the exact paper hyperparameters and
4,096 environments, the steady-state iteration is now about **0.96 s**:
collection 0.36 s, world model 0.22 s, policy + critic 0.38 s. The first timed
iteration is slightly slower while CUDA warms up; the one-off FK compilation
is done before the timer and takes 2-50 s depending on the Inductor cache.

The paper reports 0.11 s per iteration on an H100 node. The remaining ~8x is
hardware, not a missing paper parameter: the H100 has roughly 3x the TF32
throughput and 3x the memory bandwidth of a 4090, and the paper's reference
run uses two GPUs with data-parallel gradients. At 0.96 s per iteration the
full 320,000-iteration schedule is about 85 hours on one 4090, versus the
paper's 9.8 hours on two H100s.

.. note::

   ``torch.compile`` caches per batch shape. If you change
   ``--sm.policy-batch-size``, the first iteration compiles again.

Every ``--sm.save-interval`` steps (and once at step 0), the run directory is
overwritten with the official checkpoint layout: ``world_model.pt`` (world
model + representation + config), ``actor.pt`` and ``critic.pt``. Ctrl+C and a
normal finish write the same three files, so a run directory is always the
play/evaluate entry point. Logs are printed as an rsl-rl-style table and
written to TensorBoard.

Each run writes to its own timestamped directory,
``<log-dir>/<experiment-name>/<YYYY-MM-DD_HH-MM-SS>/`` (for example
``logs/supermimic/g1_supermimic/2026-10-29_15-04-05/``), so repeated runs never
share TensorBoard event files. Point TensorBoard at the parent:

.. code-block:: bash

   tensorboard --logdir logs/supermimic

Play and visualize
------------------

.. code-block:: bash

   python -m supermimic.scripts.play \
       --checkpoint logs/supermimic/g1_supermimic/<timestamp> \
       --motion-dir /data/supermimic/g1_1200 \
       --viewer viser --viser-port 8091

The Viser viewer overlays a translucent light-blue copy of the reference robot
(45% opacity), synchronized to the current reference frame. Toggle
it with **SuperMimic reference → Show reference ghost** in the GUI. Use
``--viewer native`` on a machine with a display. For a headless video:

.. code-block:: bash

   python -m supermimic.scripts.play \
       --checkpoint ... --motion-dir /data/supermimic/g1_walk1 \
       --video rollout.mp4 --video-length 300 --compare-reference

``--compare-reference`` is only needed for the side-by-side video; Viser shows
the ghost by default.

``--clip`` accepts a clip name or index, and ``--agent zero``/``random`` runs
sanity-check policies without a checkpoint.

Evaluation
----------

.. code-block:: bash

   python -m supermimic.scripts.evaluate \
       --checkpoint logs/supermimic/g1_supermimic/<timestamp> \
       --motion-dir /data/supermimic/g1_1200 \
       --num-envs 64 --episodes-per-env 4

Evaluation uses deterministic physics, no domain randomization, and no
observation or action noise. A motion counts as failed when the training
termination fires. The script reports success rate and normalized return; the
normalizer is the maximum possible per-step reward (``0.1``) times the episode
length.

Implementation map
------------------

.. list-table::
   :header-rows: 1

   * - Component
     - Module
   * - Training loop
     - ``supermimic/algo/trainer.py``
   * - World model / actor / critic
     - ``supermimic/algo/networks.py``
   * - Differentiable G1 kinematics
     - ``supermimic/algo/kinematics.py``
   * - Replay buffer
     - ``supermimic/algo/buffer.py``
   * - Return-based resets
     - ``supermimic/algo/sampler.py``
   * - Tracking reward and termination
     - ``supermimic/algo/reward.py``
   * - Multi-motion command
     - ``supermimic/mdp/commands.py``
   * - Observation and goal features
     - ``supermimic/mdp/features.py``
   * - G1 environment configuration
     - ``supermimic/config/g1/env_cfgs.py``
   * - G1 algorithm/training configuration
     - ``supermimic/config/g1/rl_cfg.py``

Tests
-----

.. code-block:: bash

   pytest -q                       # unit tests (CPU)
   pytest -q tests/test_smoke.py   # end-to-end smoke test (needs GPU)
