"""Velocity runner: ONNX export contract, numpy observation, key handling."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from supermimic.algo.networks import ActorCritic, ActorCriticCfg
from supermimic.algo.representation import GenCoordCfg, GenCoordRepresentation
from supermimic.algo.state import make_state
from supermimic.runners.velocity_exporter import (
  VelocityActorOnnx,
  export_velocity_onnx,
  observation_layout,
  onnx_session,
  rep_state_observation,
)

J = 29


def _tiny_actor(obs_dim: int = 10 + 2 * J) -> ActorCritic:
  actor = ActorCritic(
    ActorCriticCfg(
      obs_dim=obs_dim,
      goal_dim=3,
      wm_goal_dim=3,
      action_dim=J,
      encoder_hidden=(16,),
      decoder_hidden=(16,),
      critic_hidden=(8,),
    )
  )
  # Non-trivial normalizer statistics so baking them in is actually tested.
  actor.update_normalizers(torch.randn(256, obs_dim) * 3 + 1, torch.randn(256, 3))
  return actor.eval()


def test_export_matches_torch_actor_and_writes_contract(tmp_path):
  actor = _tiny_actor()
  path = export_velocity_onnx(
    actor,
    tmp_path,
    actor_obs_mode="rep_state",
    obs_dim=68,
    action_dim=J,
    num_joints=J,
    deployment={"joint_names": [f"j{i}" for i in range(J)]},
  )
  run, _ = onnx_session(path)
  obs = torch.randn(5, 68)
  cmd = torch.randn(5, 3)
  with torch.no_grad():
    expected = actor.act(obs, cmd).numpy()
  got = run(torch.cat([obs, cmd], dim=-1).numpy())  # dynamic batch of 5
  assert np.max(np.abs(got - expected)) < 1e-4

  sidecar = json.loads((tmp_path / "policy.json").read_text())
  assert sidecar["input"]["dim"] == 71
  assert sidecar["input"]["command"]["start"] == 68
  assert sidecar["deployable_on_hardware"] is False
  terms = sidecar["input"]["observation"]["terms"]
  assert terms[-1]["start"] + terms[-1]["dim"] == 68


def test_observation_layouts_cover_the_actor_input():
  rep = observation_layout("rep_state", J)
  proprio = observation_layout("proprio", J)
  assert sum(t["dim"] for t in rep) == 68
  assert sum(t["dim"] for t in proprio) == 93


def test_numpy_rep_state_matches_the_representation():
  rep = GenCoordRepresentation(GenCoordCfg(num_joints=J))
  gen = torch.Generator().manual_seed(0)
  b = 6
  quat = torch.randn(b, 4, generator=gen)
  quat = quat / quat.norm(dim=-1, keepdim=True)
  pos = torch.randn(b, 3, generator=gen)
  lin, ang = torch.randn(b, 3, generator=gen), torch.randn(b, 3, generator=gen)
  qj, vj = torch.randn(b, J, generator=gen), torch.randn(b, J, generator=gen)
  expected = rep.represent(make_state(pos, quat, lin, ang, qj, vj)).numpy()
  got = rep_state_observation(
    *(t.double().numpy() for t in (pos, quat, lin, ang, qj, vj))
  )
  assert np.max(np.abs(got - expected)) < 1e-5


def test_onnx_module_handles_batch_one():
  actor = _tiny_actor()
  module = VelocityActorOnnx(actor, 68)
  with torch.no_grad():
    out = module(torch.zeros(1, 71))
  assert out.shape == (1, J) and all(math.isfinite(v) for v in out[0].tolist())


def test_keyboard_command_clamps_to_training_ranges():
  pytest.importorskip("mjlab.viewer.native")
  from mjlab.viewer.native import keys as k

  from supermimic.scripts.play_velocity import CommandKeys

  class _Policy:
    manual_command = (0.0, 0.0, 0.0)

    def set_command(self, *c):
      self.manual_command = tuple(c)

  policy = _Policy()
  ranges = {"lin_vel_x": (-1.0, 1.5), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)}
  keys = CommandKeys(policy, ranges, (0.1, 0.1, 0.1))  # type: ignore[arg-type]
  for _ in range(30):
    keys(k.KEY_UP)
  keys(k.KEY_KP_6)
  keys(k.KEY_PAGE_DOWN)
  assert policy.manual_command == (1.5, -0.1, -0.1)
  keys(k.KEY_HOME)
  assert policy.manual_command == (0.0, 0.0, 0.0)
  keys(ord("W"))  # MuJoCo's own key: ignored
  assert policy.manual_command == (0.0, 0.0, 0.0)
