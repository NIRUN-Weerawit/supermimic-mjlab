"""Convert PICO captures with ``pelvis_pos_w`` into world-grounded G1 motions.

Writes one SuperMimic/mjlab motion ``.npz`` per episode (``--output-dir``) and,
with ``--sonic-dir`` (``*_g1_qpos.npz`` SONIC rollouts of the same clips),
compares three references per clip:

* ``world``  -- this converter (root from the measured pelvis, feet grounded);
* ``pinned`` -- joints only, pelvis held at the origin (the old conversion);
* ``sonic``  -- SONIC's closed-loop rollout.

Metrics: root motion, sole penetration, planted-foot sliding, airborne time,
how well the root height follows the human pelvis, and joint agreement with
SONIC after time alignment.

Example::

  python tools/convert_pico_world_motion.py \\
    --input ../emotional_gestures_newer --output-dir data/pico_world \\
    --sonic-dir ../emotional_gestures_newer/g1_qpos --report data/pico_world/compare.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from supermimic.realtime.motion import write_motion
from supermimic.realtime.retarget import SmplToG1Retargeter
from supermimic.realtime.world import build_world_motion, foot_metrics


def pinned_root(rt: SmplToG1Retargeter, quats, joint_pos) -> np.ndarray:
  """Root of the old conversion: x = y = 0, lower ankle at standing height."""
  m, d = rt.model, rt.data
  ankles = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
  d.qpos[:] = 0
  d.qpos[2] = 0.793
  d.qpos[3] = 1.0
  mujoco.mj_kinematics(m, d)
  stand = float(d.xpos[ankles, 2].min())
  out = np.zeros((len(joint_pos), 3))
  for k, (qq, q) in enumerate(zip(quats, joint_pos, strict=True)):
    d.qpos[:3] = 0.0
    d.qpos[3:7] = qq
    d.qpos[rt._qadr] = q
    mujoco.mj_kinematics(m, d)
    out[k, 2] = stand - float(d.xpos[ankles, 2].min())
  return out


def align(a: np.ndarray, b: np.ndarray, max_lag: int = 80) -> tuple[int, float]:
  """Lag of ``b`` vs ``a`` maximising correlation of the most-moving joints."""
  cols = np.argsort(-a.std(0))[:8]
  best = (0, -np.inf)
  for lag in range(-max_lag, max_lag + 1):
    i0, j0 = max(0, -lag), max(0, lag)
    n = min(len(a) - i0, len(b) - j0)
    if n < 40:
      continue
    u = a[i0:i0 + n, cols] - a[i0:i0 + n, cols].mean(0)
    v = b[j0:j0 + n, cols] - b[j0:j0 + n, cols].mean(0)
    c = float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    if c > best[1]:
      best = (lag, c)
  return best


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--input", type=Path, required=True, help="dir with run_*/<clip>.npz")
  ap.add_argument("--output-dir", type=Path)
  ap.add_argument("--sonic-dir", type=Path)
  ap.add_argument("--report", type=Path)
  args = ap.parse_args()

  episodes = sorted(p for p in args.input.glob("run_*/*.npz"))
  rt = SmplToG1Retargeter()
  names = list(rt.joint_names)
  arm = [i for i, n in enumerate(names) if any(k in n for k in ("shoulder", "elbow", "wrist"))]
  leg = [i for i, n in enumerate(names) if any(k in n for k in ("hip", "knee", "ankle"))]
  report = {}
  for path in episodes:
    with np.load(path) as d:
      if "pelvis_pos_w" not in d.files:
        print(f"skip {path.name}: no pelvis_pos_w")
        continue
      ts = d["frame_timestamp_ns"] / 1e9 if "frame_timestamp_ns" in d.files else d["timestamp_monotonic"].ravel()
      wm = build_world_motion(d["smpl_pose"], d["smpl_joints"], d["body_quat_w"], d["pelvis_pos_w"], ts, rt=SmplToG1Retargeter())
      human_z = np.interp(np.arange(len(wm.root_pos)) * 0.02, ts - ts[0], d["pelvis_pos_w"][:, 2])
    clip = path.stem
    if args.output_dir is not None:
      write_motion(args.output_dir / f"{clip}.npz", rt, wm.joint_pos, wm.root_quat, root_pos=wm.root_pos)

    rows = {}
    pin = pinned_root(rt, wm.root_quat, wm.joint_pos)
    hz = (human_z - human_z.mean()) * wm.scale
    for name, root in (("world", wm.root_pos), ("pinned", pin)):
      m = foot_metrics(rt, root, wm.root_quat, wm.joint_pos)
      m["root_z_follows_human_corr"] = float(np.corrcoef(root[:, 2], hz)[0, 1]) if hz.std() > 1e-4 and root[:, 2].std() > 1e-6 else float("nan")
      rows[name] = m
    sonic = None if args.sonic_dir is None else args.sonic_dir / f"{clip}_g1_qpos.npz"
    if sonic is not None and sonic.exists():
      with np.load(sonic) as s:
        qpos = s["qpos"].astype(float)
      m = foot_metrics(rt, qpos[:, :3], qpos[:, 3:7], qpos[:, 7:])
      lag, corr = align(wm.joint_pos, qpos[:, 7:])
      i0, j0 = max(0, -lag), max(0, lag)
      n = min(len(wm.joint_pos) - i0, len(qpos) - j0)
      sz = qpos[j0:j0 + n, 2]
      hz_al = hz[i0:i0 + n]
      m["root_z_follows_human_corr"] = float(np.corrcoef(sz, hz_al)[0, 1]) if hz_al.std() > 1e-4 else float("nan")
      diff = np.abs(wm.joint_pos[i0:i0 + n] - qpos[j0:j0 + n, 7:])
      m["joint_diff_vs_world_rad"] = {"all": float(diff.mean()), "arms": float(diff[:, arm].mean()), "legs": float(diff[:, leg].mean())}
      m["alignment"] = {"lag_frames": lag, "corr": corr, "overlap": n}
      rows["sonic"] = m
    rows["human"] = {"pelvis_z_range_scaled_m": float(np.ptp(hz)), "scale": wm.scale, "contact_frac": wm.human_contact.mean(0).tolist()}
    report[clip] = rows
    w, p = rows["world"], rows["pinned"]
    sx = rows.get("sonic")
    print(
      f"{clip:28s} human dz {rows['human']['pelvis_z_range_scaled_m']*100:4.1f} cm | "
      f"root dz world {w['root_z_range_m']*100:4.1f} pinned {p['root_z_range_m']*100:4.1f}"
      + (f" sonic {sx['root_z_range_m']*100:4.1f}" if sx else "")
      + f" | slide world {w['planted_foot_slide_mps']:.3f} pinned {p['planted_foot_slide_mps']:.3f}"
      + (f" sonic {sx['planted_foot_slide_mps']:.3f}" if sx else "")
      + f" | pen world {w['penetration_max_m']*100:.1f} pinned {p['penetration_max_m']*100:.1f}"
      + (f" sonic {sx['penetration_max_m']*100:.1f} cm" if sx else " cm")
    )
  if args.report is not None:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
