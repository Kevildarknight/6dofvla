"""Reachability map of the Panthera-HT arm, for laying out a medicine shelf.

Joint 1 turns about the vertical axis, so whether a point can be grasped depends
only on its horizontal distance r from the base axis and its height z above the
mounting surface. For each (r, z) on a grid the script solves inverse kinematics
for four ways of grasping:

  any     position only, any gripper orientation
  top     gripper pointing straight down (pick from a tray or bin from above)
  front   gripper horizontal, pointing away from the base (pick from a shelf)
  tilt45  gripper pointing away from the base and 45 degrees down

The kinematics come from the SDK's follower URDF (TCP = gripper_center_link),
and the joint limits are the intersection of the URDF limits and the software
limits in robot_param/Follower.yaml. A solution counts only if every joint
origin stays above the mounting surface (z > 0). Self-collision and collision
with the shelf itself are not checked, so the map is an upper bound.

Usage: .venv/bin/python scripts/robotwin/reachability.py [--sdk ~/panthera/Panthera-HT_SDK] [--out outputs/reachability]
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = {
    "any": None,
    "top": np.array([0.0, 0.0, -1.0]),
    "front": np.array([1.0, 0.0, 0.0]),
    "tilt45": np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5)]),
}
TITLES = {
    "any": "Any orientation",
    "top": "Top-down grasp",
    "front": "Horizontal grasp (shelf)",
    "tilt45": "45° down grasp (shelf)",
}
POS_TOL = 0.005  # m
ANGLE_TOL = np.deg2rad(5.0)


def parse_vec(s, default="0 0 0"):
    return np.array([float(v) for v in (s or default).split()])


def rpy_matrix(rpy):
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def load_chain(urdf, tip="gripper_center_link"):
    """Joints from base_link to tip, as (origin 4x4, axis or None, (lower, upper) or None)."""
    root = ET.parse(urdf).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], tip
    while link in by_child:
        j = by_child[link]
        o = j.find("origin")
        T = np.eye(4)
        T[:3, :3] = rpy_matrix(parse_vec(o.get("rpy") if o is not None else None))
        T[:3, 3] = parse_vec(o.get("xyz") if o is not None else None)
        if j.get("type") == "revolute":
            lim = j.find("limit")
            chain.append((j.get("name"), T, parse_vec(j.find("axis").get("xyz")),
                          (float(lim.get("lower")), float(lim.get("upper")))))
        else:
            chain.append((j.get("name"), T, None, None))
        link = j.find("parent").get("link")
    return chain[::-1]


def load_soft_limits(yaml_path):
    lower = upper = None
    for line in Path(yaml_path).read_text().splitlines():
        s = line.strip()
        if s.startswith("lower:") and "[" in s:
            lower = json.loads(s.split(":", 1)[1])
        elif s.startswith("upper:") and "[" in s:
            upper = json.loads(s.split(":", 1)[1])
        if lower and upper:
            break
    return np.array(lower), np.array(upper)


def axis_rotation(axis, q):
    """Batched Rodrigues rotation, q of shape (B,) -> (B, 3, 3)."""
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = np.sin(q)[:, None, None], np.cos(q)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


def fk(chain, q):
    """Returns TCP position (B,3), approach axis (B,3), joint origins and axes (B,n,3)."""
    B = q.shape[0]
    T = np.tile(np.eye(4), (B, 1, 1))
    origins, axes, i = [], [], 0
    for _, origin, axis, _ in chain:
        T = T @ origin
        if axis is not None:
            R = T[:, :3, :3]
            origins.append(T[:, :3, 3].copy())
            axes.append(R @ (axis / np.linalg.norm(axis)))
            Rq = np.tile(np.eye(4), (B, 1, 1))
            Rq[:, :3, :3] = axis_rotation(axis, q[:, i])
            T = T @ Rq
            i += 1
    # The gripper closes along y and its TCP sits on link6's x axis, so x is the approach direction.
    return T[:, :3, 3], T[:, :3, 0], np.stack(origins, 1), np.stack(axes, 1)


def solve(chain, lo, hi, p_t, d_t, restarts, iters, rng):
    """Damped least-squares IK from random starts; returns a success mask per target."""
    n = p_t.shape[0]
    P = np.repeat(p_t, restarts, 0)
    D = None if d_t is None else np.repeat(d_t[None], n * restarts, 0)
    q = rng.uniform(lo, hi, size=(n * restarts, len(lo)))
    lam2 = 0.05 ** 2
    for _ in range(iters):
        p, d, o, a = fk(chain, q)
        e_p = P - p
        norm = np.linalg.norm(e_p, axis=1, keepdims=True)
        e_p = e_p * np.minimum(1.0, 0.05 / np.maximum(norm, 1e-9))
        Jv = np.cross(a, p[:, None, :] - o)  # (B, n, 3)
        if D is None:
            J = Jv.transpose(0, 2, 1)
            e = e_p
        else:
            J = np.concatenate([Jv, a], 2).transpose(0, 2, 1)
            e = np.concatenate([e_p, 0.5 * np.cross(d, D)], 1)
        JJt = J @ J.transpose(0, 2, 1) + lam2 * np.eye(J.shape[1])[None]
        dq = (J.transpose(0, 2, 1) @ np.linalg.solve(JJt, e[..., None]))[..., 0]
        q = np.clip(q + np.clip(dq, -0.3, 0.3), lo, hi)
    p, d, o, _ = fk(chain, q)
    ok = np.linalg.norm(P - p, axis=1) < POS_TOL
    if D is not None:
        ok &= np.arccos(np.clip((d * D).sum(1), -1, 1)) < ANGLE_TOL
    ok &= (o[:, 1:, 2] > 0.0).all(1)  # elbow and wrist stay above the mounting surface
    return ok.reshape(n, restarts).any(1)


def intervals(row, rs):
    """Contiguous reachable r ranges in one height row."""
    out, start = [], None
    for k, v in enumerate(row):
        if v and start is None:
            start = k
        if (not v or k == len(row) - 1) and start is not None:
            end = k if v else k - 1
            out.append((round(float(rs[start]), 3), round(float(rs[end]), 3)))
            start = None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sdk", default=str(Path.home() / "panthera/Panthera-HT_SDK"))
    ap.add_argument("--out", default="outputs/reachability")
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    py = Path(args.sdk) / "panthera_python"
    urdf = py / "Panthera-HT_description_V1.1.0/urdf/Panthera-HT_description_V1.1.0_follower.urdf"
    chain = load_chain(urdf)
    u_lo = np.array([c[3][0] for c in chain if c[2] is not None])
    u_hi = np.array([c[3][1] for c in chain if c[2] is not None])
    s_lo, s_hi = load_soft_limits(py / "robot_param/Follower.yaml")
    lo, hi = np.maximum(u_lo, s_lo), np.minimum(u_hi, s_hi)
    print("joint limits used (rad):", np.round(lo, 3).tolist(), np.round(hi, 3).tolist())

    rs = np.round(np.arange(0.0, 0.85 + 1e-9, args.step), 3)
    zs = np.round(np.arange(0.0, 0.85 + 1e-9, args.step), 3)
    R, Z = np.meshgrid(rs, zs)
    targets = np.stack([R.ravel(), np.zeros(R.size), Z.ravel()], 1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    maps, summary = {}, {"joint_limits": {"lower": lo.tolist(), "upper": hi.tolist()},
                         "grid_step_m": args.step, "modes": {}}
    for mode, d in MODES.items():
        ok = np.zeros(len(targets), bool)
        for s in range(0, len(targets), 1500):
            ok[s:s + 1500] = solve(chain, lo, hi, targets[s:s + 1500], d, args.restarts, args.iters, rng)
        m = ok.reshape(Z.shape)
        maps[mode] = m
        rows = {f"{z:.2f}": intervals(m[i], rs) for i, z in enumerate(zs) if m[i].any()}
        summary["modes"][mode] = {"reachable_fraction": float(m.mean()), "r_ranges_by_height": rows}
        print(f"{mode:7s} reachable cells: {m.sum()} / {m.size}")

    fig, axs = plt.subplots(1, 4, figsize=(20, 5.4), sharey=True)
    for ax, (mode, m) in zip(axs, maps.items()):
        ax.imshow(m, origin="lower", extent=[rs[0], rs[-1], zs[0], zs[-1]], cmap="Greens", vmin=0, vmax=1.4)
        ax.plot([0], [0], "k^", ms=10)
        ax.set_title(TITLES[mode])
        ax.set_xlabel("horizontal distance from base axis r (m)")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("height above mounting surface z (m)")
    fig.suptitle("Panthera-HT reachable grasp positions (green), URDF + Follower.yaml limits, no collision check")
    fig.tight_layout()
    fig.savefig(out / "reachability.png", dpi=110)
    np.savez_compressed(out / "reachability.npz", r=rs, z=zs, **maps)
    (out / "reachability.json").write_text(json.dumps(summary, indent=1))
    print("wrote", out / "reachability.png")


if __name__ == "__main__":
    main()
