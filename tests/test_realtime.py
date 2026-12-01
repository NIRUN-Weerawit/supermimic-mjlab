"""Real-time PICO -> G1 pipeline: SMPL frames, IK, wire format, goal window."""

import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from supermimic.mdp.features import GoalFeatures
from supermimic.realtime import (
  GoalWindowCfg,
  PoseMessageDecoder,
  ReferenceBuffer,
  ReferenceFrame,
  SampleInterpolator,
  SmplFrame,
  SmplSkeleton,
  SmplToG1Retargeter,
)
from supermimic.realtime.goal import quat_yaw, yaw_quat
from supermimic.realtime.live import LiveReference, LiveReferenceCfg, ReplaySource
from supermimic.realtime.retarget import G1_T_POSE
from supermimic.realtime.stream import HEADER_SIZE, frames_from_fields


def _frame(pose: np.ndarray, skeleton: SmplSkeleton | None = None) -> SmplFrame:
  return SmplFrame(
    timestamp=0.0,
    smpl_pose=pose,
    body_quat_w=np.array([1.0, 0.0, 0.0, 0.0]),
    smpl_joints=None if skeleton is None else skeleton.joint_positions(pose),
  )


def _skeleton() -> SmplSkeleton:
  # Rest offsets of a ~1.7 m SMPL body (canonical axes: x left, y up, z fwd).
  off = np.zeros((24, 3))
  off[1], off[2] = [0.06, -0.09, 0.0], [-0.06, -0.09, 0.0]
  off[4], off[5] = [0.0, -0.38, 0.0], [0.0, -0.38, 0.0]
  off[7], off[8] = [0.0, -0.40, 0.0], [0.0, -0.40, 0.0]
  off[10], off[11] = [0.0, -0.05, 0.12], [0.0, -0.05, 0.12]
  off[3], off[6], off[9] = [0, 0.11, 0], [0, 0.13, 0], [0, 0.06, 0]
  off[12], off[15] = [0, 0.21, 0], [0, 0.09, 0]
  off[13], off[14] = [0.08, 0.11, 0], [-0.08, 0.11, 0]
  off[16], off[17] = [0.12, 0.0, 0], [-0.12, 0.0, 0]
  off[18], off[19] = [0.26, 0.0, 0], [-0.26, 0.0, 0]
  off[20], off[21] = [0.25, 0.0, 0], [-0.25, 0.0, 0]
  off[22], off[23] = [0.08, 0.0, 0], [-0.08, 0.0, 0]
  return SmplSkeleton(rest_offsets=off)


def test_skeleton_round_trip_recovers_offsets():
  sk = _skeleton()
  rng = np.random.default_rng(0)
  poses = rng.normal(scale=0.3, size=(5, 21, 3))
  joints = np.stack([sk.joint_positions(p) for p in poses])
  est = SmplSkeleton.from_frames(poses, joints)
  assert np.allclose(est.rest_offsets, sk.rest_offsets, atol=1e-9)


def test_rest_pose_is_upright_in_pelvis_frame():
  joints = _skeleton().joint_positions(np.zeros((21, 3)))
  assert joints[15, 2] > 0.5  # head up (+z)
  assert joints[1, 1] > 0 > joints[2, 1]  # left hip on +y
  assert joints[10, 0] > joints[7, 0]  # toes forward (+x)


@pytest.fixture(scope="module")
def retargeter() -> SmplToG1Retargeter:
  return SmplToG1Retargeter()


def test_rest_pose_maps_to_g1_t_pose(retargeter):
  retargeter.reset()
  q = retargeter.solve(_frame(np.zeros((21, 3)), _skeleton()))
  for name, value in G1_T_POSE.items():
    assert q[retargeter.joint_names.index(name)] == pytest.approx(value, abs=0.1)
  legs = [i for i, n in enumerate(retargeter.joint_names) if "knee" in n]
  assert np.abs(q[legs]).max() < 0.15


def test_knee_flexion_transfers(retargeter):
  pose = np.zeros((21, 3))
  pose[3] = [1.0, 0.0, 0.0]  # SMPL l_knee (joint 4): +x = flex in canonical axes
  retargeter.reset()
  q = retargeter.solve(_frame(pose, _skeleton()))
  left = q[retargeter.joint_names.index("left_knee_joint")]
  right = q[retargeter.joint_names.index("right_knee_joint")]
  assert left == pytest.approx(1.0, abs=0.15)
  assert abs(right) < 0.15


def test_solutions_respect_joint_limits(retargeter):
  pose = np.random.default_rng(1).normal(scale=1.0, size=(21, 3))
  retargeter.reset()
  q = retargeter.solve(_frame(pose, _skeleton()))
  assert np.all(q >= retargeter.lower - 1e-9)
  assert np.all(q <= retargeter.upper + 1e-9)


def _pack(fields: dict[str, np.ndarray], topic: str = "pose") -> bytes:
  """Mirror of gear_sonic ``pack_pose_message`` (protocol v3)."""
  names = {np.float32: "f32", np.float64: "f64", np.int64: "i64", np.bool_: "bool"}
  meta, blobs = [], []
  for key, value in fields.items():
    meta.append({"name": key, "dtype": names[value.dtype.type], "shape": list(value.shape)})
    blobs.append(np.ascontiguousarray(value).tobytes())
  header = json.dumps({"v": 3, "endian": "le", "count": 1, "fields": meta})
  return topic.encode() + header.encode().ljust(HEADER_SIZE, b"\x00") + b"".join(blobs)


def test_wire_format_round_trip():
  n = 3
  fields = {
    "smpl_pose": np.arange(n * 63, dtype=np.float32).reshape(n, 21, 3),
    "smpl_joints": np.ones((n, 24, 3), dtype=np.float32),
    "body_quat_w": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
    "frame_timestamp_ns": np.array([0, 20_000_000, 40_000_000], dtype=np.int64),
    "frame_index": np.array([7, 8, 9], dtype=np.int64),
    "toggle_data_collection": np.array([False]),
  }
  decoded = PoseMessageDecoder().decode(_pack(fields))
  frames = frames_from_fields(decoded)
  assert [f.frame_index for f in frames] == [7, 8, 9]
  assert frames[1].timestamp == pytest.approx(0.02)
  assert np.array_equal(frames[2].smpl_pose, fields["smpl_pose"][2])
  with pytest.raises(ValueError):
    PoseMessageDecoder().decode(_pack(fields)[:-4])


def test_interpolator_interpolates_and_holds():
  interp = SampleInterpolator()
  q = np.zeros(2)
  interp.push(0.0, q, np.array([1.0, 0, 0, 0]), received_at=10.05)
  interp.push(0.1, q + 1.0, yaw_quat(1.0), received_at=10.12)
  mid, quat, _, stale = interp.query(0.05)
  assert np.allclose(mid, 0.5) and stale == 0.0
  assert quat_yaw(quat) == pytest.approx(0.5)
  held, _, _, stale = interp.query(0.3)
  assert np.allclose(held, 1.0) and stale == pytest.approx(0.2)
  assert interp.clock_offset == pytest.approx(10.02)


def _filled_buffer(delay: int, frames: int = 60) -> ReferenceBuffer:
  buf = ReferenceBuffer(29, GoalWindowCfg(delay_steps=delay))
  for i in range(frames):
    buf.push(ReferenceFrame(np.full(29, float(i)), yaw_quat(0.3)))
  return buf


def test_delayed_window_uses_only_past_frames():
  buf = _filled_buffer(delay=45)
  assert buf.ready
  assert buf.window_indices().tolist() == list(range(14, 60, 5))
  hold = _filled_buffer(delay=0)
  assert hold.window_indices().tolist() == [59] * 10


def test_goal_matches_goal_features_layout():
  buf = _filled_buffer(delay=45)
  root = np.array([1.0, 0.0, 0.0, 0.0])
  wm, actor = buf.goal(root)
  assert actor.shape == (1, 640) and wm.shape == (1, 670)
  win = buf.window()
  ref = {
    "joint_pos": torch.tensor(win["joint_pos"], dtype=torch.float32)[None],
    "joint_vel": torch.tensor(win["joint_vel"], dtype=torch.float32)[None],
    "body_pos": torch.zeros(1, 10, 1, 3),
    "body_quat": torch.tensor(win["anchor_quat_w"], dtype=torch.float32)[None, :, None],
  }
  _, expected = GoalFeatures(29, 0).from_reference(
    ref, torch.zeros(1, 3), torch.tensor(root, dtype=torch.float32)[None]
  )
  assert torch.allclose(actor, expected)
  # Constant +1 rad/frame ramp -> joint velocity converges to 50 rad/s.
  assert win["joint_vel"][-1, 0] == pytest.approx(50.0, rel=1e-3)


def test_align_heading_cancels_yaw_mismatch():
  buf = _filled_buffer(delay=0)
  robot = Rotation.from_euler("z", -1.2).as_quat(scalar_first=True)
  buf.align_heading(robot)
  _, actor = buf.goal(robot)
  rel_ori = actor[0, -6:].reshape(3, 2)
  assert torch.allclose(rel_ori, torch.eye(3)[:, :2], atol=1e-5)


def test_causal_window_ends_at_newest_frame():
  buf = ReferenceBuffer(29, GoalWindowCfg(mode="causal", delay_steps=0))
  for i in range(60):
    buf.push(ReferenceFrame(np.full(29, float(i)), yaw_quat(0.0)))
  assert buf.ready
  assert buf.window_indices().tolist() == list(range(14, 60, 5))
  assert buf.window()["joint_pos"][-1, 0] == 59.0


def test_causal_window_clamps_before_history_fills():
  buf = ReferenceBuffer(29, GoalWindowCfg(mode="causal"))
  for i in range(3):
    buf.push(ReferenceFrame(np.full(29, float(i)), yaw_quat(0.0)))
  assert not buf.ready
  # Same rule as MotionLibrary at a clip start: missing history repeats frame 0.
  assert buf.window_indices().tolist() == [0] * 9 + [2]


def test_window_cfg_follows_checkpoint_cfg():
  cfg = GoalWindowCfg.from_supermimic({"goal_frames": 10, "goal_stride": 5})
  assert cfg.mode == "lookahead"
  cfg = GoalWindowCfg.from_supermimic(
    {"goal_frames": 10, "goal_stride": 5, "goal_mode": "causal"}
  )
  assert cfg.mode == "causal"
  with pytest.raises(ValueError):
    ReferenceBuffer(29, GoalWindowCfg(mode="sideways"))


def _stream_frame(t: float, pose: np.ndarray, yaw: float = 0.0) -> SmplFrame:
  return SmplFrame(
    timestamp=t,
    smpl_pose=pose,
    body_quat_w=yaw_quat(yaw),
    smpl_joints=_skeleton().joint_positions(pose),
  )


def _live(retargeter, mode: str = "causal", names=None) -> LiveReference:
  names = list(retargeter.joint_names) if names is None else names
  return LiveReference(
    names,
    np.full(len(names), 0.1),
    LiveReferenceCfg(GoalWindowCfg(mode=mode), jitter_margin=0.04),
    retargeter=retargeter,
  )


def test_live_reference_stands_until_first_frame(retargeter):
  live = _live(retargeter)
  robot = yaw_quat(0.7)
  goal = live.step(0.0, robot)
  assert not live.engaged and goal.shape == (1, 640)
  assert np.allclose(live._standby.window()["joint_pos"], 0.1)
  # Standby frames carry the robot's own heading: rel_ori is identity.
  assert torch.allclose(goal[0, -6:].reshape(3, 2), torch.eye(3)[:, :2], atol=1e-5)


def test_live_reference_aligns_heading_and_orders_joints(retargeter):
  names = list(reversed(retargeter.joint_names))
  live = _live(retargeter, names=names)
  pose = np.zeros((21, 3))
  pose[3] = [1.0, 0.0, 0.0]  # left knee flex
  robot = yaw_quat(-1.0)
  for i in range(5):
    live.ingest([_stream_frame(i * 0.02, pose, yaw=2.0)], now=10.0 + i * 0.02)
  goal = live.step(10.1, robot)
  assert live.engaged
  newest = live.buffer.window()["joint_pos"][-1]
  assert newest[names.index("left_knee_joint")] == pytest.approx(1.0, abs=0.15)
  assert torch.allclose(goal[0, -6:].reshape(3, 2), torch.eye(3)[:, :2], atol=1e-4)


def test_live_reference_skips_backlog_when_control_clock_lags(retargeter):
  live = _live(retargeter)
  pose = np.zeros((21, 3))
  live.ingest([_stream_frame(0.0, pose)], now=0.0)
  live.step(0.0, yaw_quat(0.0))
  # 2 s of stream arrives while the controller is stalled at now = 0.02.
  live.ingest([_stream_frame(0.02 * k, pose) for k in range(1, 101)], now=0.02)
  live.step(0.02, yaw_quat(0.0))
  # Follow the operator's current pose (minus the margin), not the backlog.
  assert live._query_t == pytest.approx(2.0 - 0.04)


def test_replay_source_releases_on_consumer_clock(tmp_path):
  n = 10
  fields = {
    "smpl_pose": np.zeros((n, 21, 3), dtype=np.float32),
    "body_quat_w": np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1)),
    "frame_timestamp_ns": (np.arange(n) * 20_000_000).astype(np.int64),
    "frame_index": np.arange(n, dtype=np.int64),
  }
  path = tmp_path / "ep.npz"
  np.savez(path, **fields)
  src = ReplaySource(path, delay=1.0)
  assert src.poll(5.0) == []  # starts the clock: frames from t = 6.0
  assert len(src.poll(6.05)) == 3  # t = 0, 0.02, 0.04
  assert len(src.poll(100.0)) == 7 and src.finished


def test_deduper_accepts_restarted_frame_index():
  from supermimic.realtime.stream import FrameDeduper

  def frames(idx):
    return [SmplFrame(0.0, np.zeros((21, 3)), np.array([1.0, 0, 0, 0]), frame_index=i) for i in idx]

  d = FrameDeduper()
  assert [f.frame_index for f in d.filter(frames([0, 1, 2, 3, 4]))] == [0, 1, 2, 3, 4]
  # Overlapping window: only the new frame passes.
  assert [f.frame_index for f in d.filter(frames([1, 2, 3, 4, 5]))] == [5]
  d.filter(frames(range(1996, 2008)))
  # Streamer re-entered POSE mode: frame_index restarts at 0.
  assert [f.frame_index for f in d.filter(frames([0, 1, 2, 3, 4]))] == [0, 1, 2, 3, 4]
  assert d.restarts == 1
  assert [f.frame_index for f in d.filter(frames([2, 3, 4, 5, 6]))] == [5, 6]


def test_retargeter_escapes_joint_limit_corner():
  # A warm start pinned against three joint limits used to stay there forever.
  stuck = {
    "right_shoulder_pitch_joint": -3.09,
    "right_shoulder_roll_joint": -2.25,
    "right_shoulder_yaw_joint": 2.61,
  }
  frame = _frame(np.zeros((21, 3)), _skeleton())
  fresh = SmplToG1Retargeter()
  q_ref = fresh.solve(frame)
  rt = SmplToG1Retargeter()
  rt.solve(frame)
  for name, value in stuck.items():
    rt.q[rt.joint_names.index(name)] = value
  for _ in range(rt.cfg.reseed_period):  # escapes within one reseed period
    q = rt.solve(frame)
  assert rt.reseeds == 1
  assert rt.last_residual["rot_max_rad"] < rt.cfg.reseed_threshold
  ids = [rt.joint_names.index(n) for n in stuck]
  assert np.allclose(q[ids], q_ref[ids], atol=0.05)


def test_world_motion_grounds_feet_and_keeps_jumps():
  from supermimic.realtime.world import WorldMotionCfg, build_world_motion, foot_metrics

  sk = _skeleton()
  n = 120
  pose = np.zeros((n, 21, 3))
  joints = np.stack([sk.joint_positions(p) for p in pose])
  quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
  pelvis = np.tile([0.3, -0.2, -0.5], (n, 1))
  bump = np.zeros(n)
  bump[50:70] = 0.10 * np.sin(np.linspace(0, np.pi, 20))  # 10 cm hop
  pelvis[:, 2] += bump
  # 20 cm drift with the feet planted (no steps): foot sliding, not walking.
  pelvis[:, 0] += np.linspace(0.0, 0.2, n)
  rt = SmplToG1Retargeter()
  wm = build_world_motion(pose, joints, quat, pelvis, np.arange(n) * 0.02, rt=rt)
  m = foot_metrics(rt, wm.root_pos, wm.root_quat, wm.joint_pos)
  assert m["penetration_max_m"] < 1e-6
  assert abs(m["lowest_sole_median_m"]) < 0.005  # standing feet on the ground
  assert m["root_z_range_m"] == pytest.approx(wm.scale * 0.10, abs=0.01)  # hop kept
  assert m["root_xy_travel_m"] < 0.05  # planted feet pinned: the slide is removed

  free = build_world_motion(
    pose, joints, quat, pelvis, np.arange(n) * 0.02, rt=rt, cfg=WorldMotionCfg(pin_feet=False)
  )
  assert np.ptp(free.root_pos[:, 0]) == pytest.approx(free.scale * 0.2, abs=0.01)


def test_live_world_root_follows_path_and_height(retargeter):
  from supermimic.realtime.world import G1Feet, LiveWorldRoot

  sk = _skeleton()
  pose = np.zeros((21, 3))
  frame = SmplFrame(0.0, pose, np.array([1.0, 0, 0, 0]), smpl_joints=sk.joint_positions(pose))
  q = retargeter.solve(frame)
  quat = np.array([1.0, 0.0, 0.0, 0.0])
  world = LiveWorldRoot(retargeter)
  assert world.set_scale([frame])
  s = world.scale
  assert 0.7 < s < 1.0

  # Operator stands at an arbitrary room position; the robot is elsewhere.
  pelvis0 = np.array([1.5, -0.7, 0.9])
  world.anchor(pelvis0, robot_xy=np.array([0.2, 0.1]))
  feet = G1Feet(retargeter)
  for _ in range(50):  # standing: the floor estimate settles
    root = world.root(pelvis0, quat, q)
  sole, _ = feet.state(root, quat, q)
  assert root[:2] == pytest.approx([0.2, 0.1])
  assert sole.min() == pytest.approx(0.0, abs=1e-6)  # feet on the ground

  # A 1 m step forward and a 10 cm rise: scaled travel and height.
  up = world.root(pelvis0 + [1.0, 0.0, 0.10], quat, q, update=False)
  assert up[:2] == pytest.approx([0.2 + s, 0.1])
  assert up[2] - root[2] == pytest.approx(0.10 * s, abs=1e-6)
  # Dips below the floor clamp to the ground instead of sinking.
  down = world.root(pelvis0 - [0.0, 0.0, 0.10], quat, q, update=False)
  assert down[2] == pytest.approx(root[2], abs=1e-6)


def test_combo_detector_fires_once_per_press():
  from supermimic.realtime.stream import ComboDetector, controls_from_fields

  det = ComboDetector("a_button")
  idle = {"a_button": 0.0, "right_trigger": 0.0}
  a_only = {"a_button": 1.0, "right_trigger": 0.0}
  combo = {"a_button": 1.0, "right_trigger": 0.9}
  assert not det.update([idle, a_only])  # A alone does nothing
  assert det.update([combo, combo])  # fires on the rising edge only
  assert not det.update([combo])  # still held
  assert not det.update([idle])
  assert det.update([{"a_button": 1.0, "left_trigger": 0.8}])  # either trigger
  assert not det.update([])
  # Pose messages (triggers only) interleaved with controls (buttons): no flicker.
  det = ComboDetector("a_button")
  pose = {"left_trigger": 0.0, "right_trigger": 0.9}
  ctrl = {"a_button": 1.0, "right_trigger": 0.9}
  assert det.update([pose, ctrl])
  assert not det.update([pose, ctrl, pose, ctrl, pose])
  assert not det.update([{"a_button": 0.0}, pose])  # released
  assert det.update([ctrl])
  fields = {"a_button": np.array([True]), "right_trigger": np.array([0.7], np.float32)}
  assert controls_from_fields(fields) == pytest.approx({"a_button": 1.0, "right_trigger": 0.7})


def test_subscriber_reads_pose_and_controls_topics():
  zmq = pytest.importorskip("zmq")
  import time

  from supermimic.realtime.stream import ZmqPoseSubscriber

  pub = zmq.Context.instance().socket(zmq.PUB)
  port = pub.bind_to_random_port("tcp://127.0.0.1")
  sub = ZmqPoseSubscriber(f"tcp://127.0.0.1:{port}")
  try:
    time.sleep(0.3)  # slow joiner
    n = 2
    pose = {
      "smpl_pose": np.zeros((n, 21, 3), np.float32),
      "body_quat_w": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
      "frame_timestamp_ns": np.array([0, 20_000_000], np.int64),
      "frame_index": np.array([0, 1], np.int64),
      "right_trigger": np.array([0.9], np.float32),
    }
    controls = {"a_button": np.array([True]), "right_trigger": np.array([0.9], np.float32)}
    pub.send(_pack(pose))
    pub.send(_pack(controls, topic="controls"))
    frames, got = [], []
    for _ in range(50):
      frames += sub.poll()
      got += sub.controls
      if len(got) >= 2:
        break
      time.sleep(0.02)
    assert len(frames) == 2
    assert got == [{"right_trigger": pytest.approx(0.9)}, {"a_button": 1.0, "right_trigger": pytest.approx(0.9)}]
  finally:
    sub.close()
    pub.close()
