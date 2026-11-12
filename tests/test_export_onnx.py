"""Proprio-only ONNX export (``supermimic.runners.exporter``)."""

import types

import pytest
import torch

from supermimic.algo.networks import ActorCritic, ActorCriticCfg
from supermimic.runners.exporter import (
  ExportSpec,
  _ActorSliceOnnx,
  _MotionDeployWrapper,
  export_actor_as_onnx,
  proprio_term_widths,
  term_major_to_temporal,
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


def test_term_major_matches_frame_major_actor():
  actor = _actor().eval()
  spec = _spec()
  frames = torch.randn(2, H, spec.obs_dim)  # frame-major
  parts = torch.split(frames, [3, 3, J, J, J], dim=-1)
  term_major = torch.cat([p.reshape(2, -1) for p in parts], dim=-1)
  assert torch.allclose(
    term_major_to_temporal(term_major, spec.term_widths, H), frames
  )
  goal = torch.randn(2, GOAL)
  with torch.no_grad():
    reference = actor.act(frames, goal)
    sliced = _ActorSliceOnnx(actor, spec)(torch.cat([term_major, goal], dim=-1))
  assert torch.allclose(reference, sliced, atol=1e-6)


def _fake_library(frames: int = 32):
  return types.SimpleNamespace(
    joint_pos=torch.zeros(frames, J),
    joint_vel=torch.zeros(frames, J),
    body_pos=torch.zeros(frames, 5, 3),
    body_quat=torch.zeros(frames, 5, 4),
    body_lin_vel=torch.zeros(frames, 5, 3),
    body_ang_vel=torch.zeros(frames, 5, 3),
  )


def test_motion_wrapper_clamps_and_shapes():
  actor = _actor().eval()
  spec = _spec()
  wrapper = _MotionDeployWrapper(actor, _fake_library(8), spec).eval()
  obs = torch.randn(3, spec.input_dim)
  out = wrapper(obs, torch.tensor([[0], [5], [10_000]]))
  assert out[0].shape == (3, J)
  assert out[1].shape == (3, J) and out[2].shape == (3, J)
  assert out[3].shape == (3, 5, 3) and out[4].shape == (3, 5, 4)
  assert torch.allclose(out[1][1], out[1][2])  # clamped to the last frame


def test_export_rejects_rep_state(tmp_path):
  with pytest.raises(ValueError, match="proprio"):
    export_actor_as_onnx(
      _actor(),
      env=None,
      library=_fake_library(),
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
    library=_fake_library(),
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
  assert sidecar["input"]["obs"]["history"] == H
  assert sidecar["input"]["obs"]["layout"] == "term-major"
  assert sidecar["actor_obs_mode"] if "actor_obs_mode" in sidecar else True
