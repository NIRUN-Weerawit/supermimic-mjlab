"""Export a trained proprio policy to ONNX (``supermimic-export-onnx``).

Only ``actor_obs_mode="proprio"`` policies are deployable: the ``rep_state``
actor consumes privileged simulator state (root height, base-frame linear
velocity) that the IMU and joint encoders cannot provide.  The exporter
refreshes ``policy.onnx`` and ``policy.json`` next to the run's checkpoints; the
training loop calls the same function at every ``save_interval``.

Example::

    supermimic-export-onnx \
        --checkpoint logs/g1_proprio/2026-11-12_12-00-00 \
        --motion-dir ~/motion_data/supermimic/g1_lafan1_40
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro


@dataclass
class ExportArgs:
  checkpoint: str
  """Run directory (``world_model.pt`` / ``actor.pt`` / ``config.json``) or a
  legacy single-file checkpoint."""

  motion_dir: str | None = None
  """Directory with the reference ``.npz`` clips (globbed)."""

  motion_files: tuple[str, ...] = ()
  """Explicit motion files (overrides ``--motion-dir``)."""

  output_dir: str | None = None
  """Where to write ``policy.onnx`` / ``policy.json`` (default: checkpoint dir)."""

  opset: int = 18
  """ONNX opset of the exported graph."""

  verify: bool = True
  """Check the graph against torch with onnxruntime."""

  device: str = "cuda:0"
  """Device used to rebuild the actor (export itself runs on CPU)."""


def main() -> None:
  args = tyro.cli(ExportArgs)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.utils.torch import configure_torch_backends

  from supermimic.algo.config import SuperMimicCfg
  from supermimic.algo.trainer import SuperMimicTrainer
  from supermimic.config.g1.env_cfgs import unitree_g1_supermimic_env_cfg
  from supermimic.runners.exporter import export_actor_as_onnx
  from supermimic.scripts.train import find_motion_files

  configure_torch_backends()
  path = Path(args.checkpoint)
  default_out = path if path.is_dir() else path.parent
  if path.is_dir():
    cfg = SuperMimicCfg(**json.loads((path / "config.json").read_text()))
  else:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SuperMimicCfg(**payload["cfg"])
  if cfg.actor_obs_mode != "proprio":
    raise SystemExit(
      "This checkpoint was trained with actor_obs_mode='rep_state', which is "
      "not deployable (it consumes privileged simulator state). Retrain with "
      "--sm.actor-obs-mode proprio."
    )

  files = find_motion_files(args.motion_dir, args.motion_files)
  env_cfg = unitree_g1_supermimic_env_cfg(files, num_envs=1, play=True)
  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  cfg.device = args.device
  trainer = SuperMimicTrainer(env, cfg, log_dir=str(args.output_dir or default_out))
  trainer.load(path)
  trainer.actor_critic.eval()
  out_dir = Path(args.output_dir) if args.output_dir else default_out
  onnx_path = export_actor_as_onnx(
    trainer.actor_critic,
    env,
    out_dir,
    run_name=cfg.experiment_name,
    actor_obs_mode=trainer.actor_obs_mode,
    history=trainer.history_len,
    obs_dim=trainer.obs_dim,
    goal_dim=trainer.actor_goal_dim,
    action_dim=trainer.spec.action_dim,
    num_joints=trainer.spec.num_joints,
    opset=args.opset,
    verify=args.verify,
    action_scale=trainer.action_scale,
    action_offset=trainer.action_offset,
  )
  print(f"[INFO] Wrote {onnx_path} and {onnx_path.with_suffix('.json')}")
  env.close()


if __name__ == "__main__":
  main()
