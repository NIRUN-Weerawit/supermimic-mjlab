"""Proprio-only ONNX export (``supermimic.runners.exporter``)."""

import types

import pytest
import torch

from supermimic.algo.networks import ActorCritic, ActorCriticCfg
from supermimic.runners.exporter import (
  ExportSpec,
  _ActorSliceOnnx,
  export_actor_as_onnx,
  proprio_term_widths,
)

J = 29
H = 4
GOAL = 640
OBS = 3 * J + 6


def _actor() -> ActorCritic:
  return ActorCritic(
    ActorCriticCfg(
      obs_dim=OBS,
      history=H,
      goal_dim=GOAL,
      wm_goal_dim=GOAL + 30,
      action_dim=J,
      latent_dim=8,
      encoder_hidden=(16,),
      decoder_hidden=(16,),
      critic_hidden=(8,),
    )
  )


def _spec() -> ExportSpec:
  return ExportSpec(
    obs_dim=OBS,
    history=H,
    goal_dim=GOAL,
    action_dim=J,
    num_joints=J,
    term_widths=proprio_term_widths(J),
  )


def test_frame_major_input_matches_actor():
  """The exported graph consumes the frame-major window the actor was trained on."""
  actor = _actor().eval()
  spec = _spec()
  frames = torch.randn(2, H, spec.obs_dim)
  goal = torch.randn(2, GOAL)
  with torch.no_grad():
    reference = actor.act(frames, goal)
    sliced = _ActorSliceOnnx(actor, spec)(
      torch.cat([frames.reshape(2, -1), goal], dim=-1)
    )
  assert torch.allclose(reference, sliced, atol=1e-6)


def test_export_rejects_rep_state(tmp_path):
  with pytest.raises(ValueError, match="proprio"):
    export_actor_as_onnx(
      _actor(),
      env=None,
      path=tmp_path,
      run_name="t",
      actor_obs_mode="rep_state",
      history=1,
      obs_dim=68,
      goal_dim=GOAL,
      action_dim=J,
      num_joints=J,
    )


def test_export_and_verify(tmp_path):
  pytest.importorskip("onnxruntime")
  path = export_actor_as_onnx(
    _actor().eval(),
    env=None,
    path=tmp_path,
    run_name="t",
    actor_obs_mode="proprio",
    history=H,
    obs_dim=OBS,
    goal_dim=GOAL,
    action_dim=J,
    num_joints=J,
    verify=True,
  )
  assert path.is_file() and path.with_suffix(".json").is_file()
  import json

  sidecar = json.loads(path.with_suffix(".json").read_text())
  hist = sidecar["input"]["obs"]["history"]
  assert hist["frames"] == H and hist["layout"] == "frame-major"
  assert sidecar["input"]["obs"]["dim"] == H * OBS + GOAL
  assert sidecar["output"]["actions"] == J
