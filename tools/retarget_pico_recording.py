"""Replay raw PICO recordings through the real-time retarget pipeline.

For every ``*.npz`` episode recorded by the GR00T/SONIC PICO streamer
(``emotional_gestures_raw/run_*/``) this

1. feeds the frames one at a time, in arrival order, to
   ``SmplToG1Retargeter`` (the same code path a live stream uses);
2. resamples the solutions onto the 50 Hz control grid with
   ``SampleInterpolator``;
3. reports solver latency, IK residuals, joint-limit saturation and stream
   gaps;
4. optionally writes a SuperMimic/mjlab motion file (``--output-dir``) so the
   result can be played with ``supermimic-play`` / ``render_ghost_video.py``;
5. optionally compares against SONIC-rollout conversions of the same episodes
   (``--compare-dir``), aligning them by cross-correlation.

The recordings carry no pelvis position, so written motions keep the pelvis
at x = y = 0 and choose its height so the lower ankle sits at the G1's
standing ankle height.

Example::

  python tools/retarget_pico_recording.py \
    --input ../unitree_rl_mjlab_pickleball3_exp/emotional_gestures_raw \
    --output-dir data/pico_retarget \
    --compare-dir ../unitree_rl_mjlab_pickleball3_exp/emotional_gestures_mjlab
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.realtime.goal import GoalWindowCfg, ReferenceBuffer, ReferenceFrame
from supermimic.realtime.retarget import SmplToG1Retargeter
from supermimic.realtime.stream import (
  FixedRateResampler,
  RecordingSource,
  SampleInterpolator,
)

DT = 0.02


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--input", type=Path, required=True, help="npz file or directory")
  p.add_argument("--output-dir", type=Path, default=None)
  p.add_argument("--compare-dir", type=Path, default=None)
  p.add_argument("--report", type=Path, default=None, help="write JSON summary")
  return p.parse_args()


def find_episodes(path: Path) -> list[Path]:
  if path.is_file():
    return [path]
  return sorted(p for p in path.rglob("*.npz"))


def retarget_episode(path: Path) -> dict:
  source = RecordingSource(path)
  rt = SmplToG1Retargeter()
  interp = SampleInterpolator(max_samples=100_000)
  solve_ms, residuals, stamps = [], [], []
  for frame in source:
    t0 = time.perf_counter()
    q = rt.solve(frame)
    solve_ms.append((time.perf_counter() - t0) * 1e3)
    residuals.append(rt.last_residual)
    interp.push(frame.timestamp, q, frame.body_quat_w, frame.pelvis_pos_w)
    stamps.append(frame.timestamp)
  stamps = np.asarray(stamps)
  grid = FixedRateResampler(DT).grid(stamps[0], stamps[-1])
  qs, quats = [], []
  for t in grid:
    q, quat, _pos, _stale = interp.query(float(t))
    qs.append(q)
    quats.append(quat)
  joint_pos = np.stack(qs)
  span = rt.upper - rt.lower
  at_limit = (joint_pos <= rt.lower + 1e-3 * span) | (joint_pos >= rt.upper - 1e-3 * span)
  gaps = np.diff(stamps)
  return {
    "retargeter": rt,
    "joint_pos": joint_pos,
    "anchor_quat": np.stack(quats),
    "stats": {
      "frames_in": len(stamps),
      "frames_out": len(grid),
      "duration_s": float(stamps[-1] - stamps[0]),
      "solve_ms_first": solve_ms[0],
      "solve_ms_mean": float(np.mean(solve_ms[1:])),
      "solve_ms_p99": float(np.percentile(solve_ms[1:], 99)),
      "rot_err_mean_rad": float(np.mean([r["rot_mean_rad"] for r in residuals])),
      "rot_err_max_rad": float(np.max([r["rot_max_rad"] for r in residuals])),
      "limb_err_mean_m": float(np.mean([r["limb_mean_m"] for r in residuals])),
      "limb_err_max_m": float(np.max([r["limb_max_m"] for r in residuals])),
      "max_gap_ms": float(gaps.max() * 1e3) if len(gaps) else 0.0,
      "gaps_over_50ms": int((gaps > 0.05).sum()),
      "joints_at_limit_frac": {
        rt.joint_names[j]: float(at_limit[:, j].mean())
        for j in range(rt.num_joints)
        if at_limit[:, j].mean() > 0.05
      },
      "limb_scale": rt.limb_scale,
    },
  }


def streaming_goal_check(joint_pos: np.ndarray, quats: np.ndarray, num_joints: int):
  """Feed the 50 Hz frames tick by tick and build a goal each tick."""
  buf = ReferenceBuffer(num_joints, GoalWindowCfg())
  ident = np.array([1.0, 0.0, 0.0, 0.0])
  shapes = set()
  t0 = time.perf_counter()
  for i in range(len(joint_pos)):
    buf.push(ReferenceFrame(joint_pos[i], quats[i]))
    if i == 0:
      buf.align_heading(ident)
    _wm, actor = buf.goal(ident)
    shapes.add(tuple(actor.shape))
  per_tick = (time.perf_counter() - t0) / len(joint_pos) * 1e3
  return {"actor_goal_shapes": sorted(shapes), "goal_ms_per_tick": per_tick}


def finite_diff(x: np.ndarray, dt: float) -> np.ndarray:
  return np.gradient(x, dt, axis=0)


def angular_velocity(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
  """World-frame angular velocity from a (T, B, 4) quaternion sequence."""
  t, b = quat_wxyz.shape[:2]
  rot = Rotation.from_quat(quat_wxyz.reshape(-1, 4), scalar_first=True)
  mats = rot.as_matrix().reshape(t, b, 3, 3)
  out = np.zeros((t, b, 3))
  for i in range(t):
    lo, hi = max(i - 1, 0), min(i + 1, t - 1)
    if hi == lo:
      continue
    rel = mats[hi] @ np.transpose(mats[lo], (0, 2, 1))
    out[i] = Rotation.from_matrix(rel).as_rotvec() / ((hi - lo) * dt)
  return out


def write_motion(path: Path, rt: SmplToG1Retargeter, joint_pos, anchor_quat) -> None:
  m, d = rt.model, rt.data
  ankle_ids = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
  d.qpos[:] = 0
  d.qpos[2] = 0.793
  d.qpos[3] = 1.0
  mujoco.mj_kinematics(m, d)
  ankle_height = float(d.xpos[ankle_ids, 2].min())

  names = [m.body(i).name for i in range(1, m.nbody)]
  body_pos, body_quat = [], []
  for q, quat in zip(joint_pos, anchor_quat, strict=True):
    d.qpos[:3] = 0.0
    d.qpos[3:7] = quat
    d.qpos[rt._qadr] = q
    mujoco.mj_kinematics(m, d)
    d.qpos[2] = ankle_height - float(d.xpos[ankle_ids, 2].min())
    mujoco.mj_kinematics(m, d)
    body_pos.append(d.xpos[1:].copy())
    body_quat.append(d.xquat[1:].copy())
  body_pos = np.stack(body_pos)
  body_quat = np.stack(body_quat)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    path,
    fps=np.array([1.0 / DT]),
    joint_pos=joint_pos.astype(np.float32),
    joint_vel=finite_diff(joint_pos, DT).astype(np.float32),
    body_pos_w=body_pos.astype(np.float32),
    body_quat_w=body_quat.astype(np.float32),
    body_lin_vel_w=finite_diff(body_pos, DT).astype(np.float32),
    body_ang_vel_w=angular_velocity(body_quat, DT).astype(np.float32),
    body_names=np.array(names),
    joint_names=np.array(rt.joint_names),
  )


def compare(joint_pos: np.ndarray, names, other: Path) -> dict:
  with np.load(other) as data:
    ref = data["joint_pos"]
    ref_names = [str(x) for x in data["joint_names"]] if "joint_names" in data else names
  ref = ref[:, [ref_names.index(n) for n in names]]
  # Align by the lag that maximises total joint correlation.
  a = joint_pos - joint_pos.mean(0)
  b = ref - ref.mean(0)
  best, best_lag = -np.inf, 0
  for lag in range(-len(b) + 10, len(a) - 10):
    ia = slice(max(lag, 0), min(len(a), len(b) + lag))
    ib = slice(max(-lag, 0), max(-lag, 0) + (ia.stop - ia.start))
    if ia.stop - ia.start < 10:
      continue
    score = float((a[ia] * b[ib]).sum() / (ia.stop - ia.start))
    if score > best:
      best, best_lag = score, lag
  ia = slice(max(best_lag, 0), min(len(a), len(b) + best_lag))
  ib = slice(max(-best_lag, 0), max(-best_lag, 0) + (ia.stop - ia.start))
  diff = np.abs(joint_pos[ia] - ref[ib])
  groups = {
    "legs": [n for n in names if "hip" in n or "knee" in n or "ankle" in n],
    "waist": [n for n in names if "waist" in n],
    "arms": [n for n in names if "shoulder" in n or "elbow" in n],
    "wrists": [n for n in names if "wrist" in n],
  }
  out = {"lag_frames": best_lag, "overlap_frames": ia.stop - ia.start}
  for g, members in groups.items():
    idx = [names.index(n) for n in members]
    out[f"mae_rad_{g}"] = float(diff[:, idx].mean())
  corr = []
  for j in range(len(names)):
    x, y = joint_pos[ia, j], ref[ib, j]
    if x.std() > 0.05 and y.std() > 0.05:
      corr.append(float(np.corrcoef(x, y)[0, 1]))
  out["corr_moving_joints_mean"] = float(np.mean(corr)) if corr else None
  out["moving_joints"] = len(corr)
  return out


def main() -> None:
  args = parse_args()
  episodes = find_episodes(args.input)
  if not episodes:
    raise SystemExit(f"No episodes under {args.input}")
  report = {}
  for path in episodes:
    res = retarget_episode(path)
    rt = res["retargeter"]
    stats = res["stats"]
    stats.update(streaming_goal_check(res["joint_pos"], res["anchor_quat"], rt.num_joints))
    if args.output_dir is not None:
      out = args.output_dir / path.relative_to(args.input if args.input.is_dir() else path.parent)
      write_motion(out, rt, res["joint_pos"], res["anchor_quat"])
    if args.compare_dir is not None:
      matches = list(args.compare_dir.rglob(path.name))
      if matches:
        stats["vs_sonic"] = compare(res["joint_pos"], list(rt.joint_names), matches[0])
    report[str(path)] = stats
    print(
      f"{path.parent.name}/{path.name}: {stats['frames_in']}->{stats['frames_out']} fr, "
      f"solve {stats['solve_ms_mean']:.2f} ms (p99 {stats['solve_ms_p99']:.2f}), "
      f"rot {stats['rot_err_mean_rad']:.3f} rad, limb {stats['limb_err_mean_m'] * 100:.1f} cm, "
      f"max gap {stats['max_gap_ms']:.0f} ms"
      + (
        f", vs SONIC corr {stats['vs_sonic']['corr_moving_joints_mean']:.2f}"
        if stats.get("vs_sonic", {}).get("corr_moving_joints_mean") is not None
        else ""
      )
    )
  if args.report is not None:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
  main()
