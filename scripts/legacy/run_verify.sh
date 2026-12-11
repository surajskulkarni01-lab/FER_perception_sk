# Run on the Orin HOST with the container running: bash run_verify.sh
# Installs verify_grasps.py into grasp_mobileSam and checks the best grasps of the newest capture.
C=$(docker ps -q | head -n1)
if [ -z "$C" ]; then echo "No running container. Start it with ./docker/run_container.sh, leave it open, then run this again."; else
docker exec -it "$C" bash -ic "$(cat <<'EOF'
PKG=$HOME/ros2_ws/src/grasp_mobileSam
cd "$PKG" || { echo "ABORT: $PKG not found"; exit 1; }
cat > verify_grasps.py.new <<'PYEOF'
"""Check the best grasp of every object against the measured 3D points (no robot needed).

Usage: python3 verify_grasps.py [scene.npz] [--grasps grasps_cgn2.npz|grasps_nv.npz] [--rank 0]
Writes verify_grasps.png next to scene.npz and prints one line per object.

Checks per grasp (Panda gripper, Contact-GraspNet frame: z = approach, x = closing, origin = gripper base):
  between  : object points lie between the open fingers (>= 20 points)
  fits     : object width between the fingers <= 8 cm (Panda max opening)
  collision: measured points inside the fingers or the hand (<= 10 allowed for noise)
  table    : fingertips stay above the table plane (>= -3 mm)
The gripper boxes are approximate Panda dimensions. Hidden (unseen) object sides cannot be checked.
"""
import argparse
import glob
import os
import sys

import numpy as np

FINGER_Z = (0.0584, 0.1034)      # finger length along the approach (base -> fingertip)
OPEN = 0.08                      # max opening
FINGER_T = 0.02                  # finger thickness along x
FINGER_W = 0.024                 # finger width along y
HAND = (0.105, 0.035, 0.0584)    # hand half-width x, half-depth y, length z


def depth2pc(depth, K):
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    return np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], v, u


def check(P, lab, oid, T, n, d0):
    """P: scene points (camera), lab: labels. Returns dict of results + points in gripper frame."""
    G = (P - T[:3, 3]) @ T[:3, :3]                        # gripper frame
    x, y, z = G[:, 0], G[:, 1], G[:, 2]
    inz = (z > FINGER_Z[0]) & (z < FINGER_Z[1])
    close = inz & (np.abs(x) < OPEN / 2) & (np.abs(y) < FINGER_W / 2)
    finger = inz & (np.abs(x) >= OPEN / 2) & (np.abs(x) < OPEN / 2 + FINGER_T) & (np.abs(y) < FINGER_W / 2)
    hand = (z >= 0) & (z <= HAND[2]) & (np.abs(x) < HAND[0]) & (np.abs(y) < HAND[1])
    obj = lab == oid
    n_between = int((close & obj).sum())
    width = float(np.ptp(x[close & obj])) if n_between else 0.0
    coll = finger | hand
    tips = np.array([[s * (OPEN / 2 + FINGER_T / 2), 0, FINGER_Z[1]] for s in (-1, 1)]) @ T[:3, :3].T + T[:3, 3]
    clearance = float(np.min(n @ tips.T - d0))             # height of fingertips above the table plane
    r = dict(between=n_between, width=width, collision=int(coll.sum()), clearance=clearance)
    r["ok"] = dict(between=n_between >= 20, fits=width <= OPEN, collision=r["collision"] <= 10,
                   table=clearance >= -0.003)
    return r, G, obj, coll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?", default=None)
    ap.add_argument("--grasps", default="grasps_cgn2.npz")
    ap.add_argument("--rank", type=int, default=0, help="0 = best grasp of each object, 1 = second best, ...")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    npz = a.npz or sorted(glob.glob(os.path.join(here, "outputs", "capture_*", "scene.npz")))[-1]
    cap = os.path.dirname(os.path.abspath(npz))
    gp = os.path.join(cap, a.grasps)
    if not os.path.exists(gp):
        sys.exit(f"{gp} not found - run the grasp step first.")
    d, g = np.load(npz), np.load(gp)
    depth = d["depth"].astype(np.float32)
    P, v, u = depth2pc(depth, d["K"])
    lab = d["segmap"][v, u]
    n = g["table_up"] if "table_up" in g.files else np.array([0, -1.0, 0])
    tab = P[lab == 0]
    d0 = float(np.median(tab @ n)) if len(tab) else 0.0     # table plane: n.p = d0
    ids = sorted(int(k[3:-6]) for k in g.files if k.startswith("obj") and k.endswith("_poses"))
    print(f"[verify] {npz}\n[verify] grasps: {a.grasps}, rank {a.rank}; checks: between>=20 pts, width<=8cm, "
          f"collision<=10 pts, fingertips>=-3mm above table")
    rows = []
    for i in ids:
        poses, scores = g[f"obj{i}_poses"], g[f"obj{i}_scores"]
        h = float(np.median(P[lab == i] @ n - d0)) if (lab == i).any() else float("nan")
        if len(poses) <= a.rank:
            print(f"  object {i}: no grasp at rank {a.rank} (object height above table {h * 100:.1f} cm)")
            continue
        r, G, obj, coll = check(P, lab, i, poses[a.rank], n, d0)
        bad = [k for k, ok in r["ok"].items() if not ok]
        print(f"  object {i}: score {scores[a.rank]:.2f} | between {r['between']:4d} pts | width {r['width'] * 100:4.1f} cm | "
              f"collision {r['collision']:4d} pts | fingertips {r['clearance'] * 100:+5.1f} cm above table | "
              f"height {h * 100:4.1f} cm -> {'PASS' if not bad else 'FAIL (' + ', '.join(bad) + ')'}")
        rows.append((i, scores[a.rank], r, G, obj, coll, bad))
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, len(rows), figsize=(3.2 * len(rows), 6.4), squeeze=False)
    for c, (i, s, r, G, obj, coll, bad) in enumerate(rows):
        for row, (ax_i, sl, name) in enumerate(((0, 1, "front (x: closing)"), (1, 0, "side (y)"))):
            ax = axs[row, c]
            near = (np.abs(G[:, sl]) < 0.03) & (G[:, 2] > -0.05) & (G[:, 2] < 0.16) & (np.abs(G[:, ax_i]) < 0.15)
            for m, col, sz in ((near & ~obj, "0.75", 1), (near & obj, "tab:blue", 2), (near & coll, "red", 4)):
                ax.scatter(G[m, ax_i], G[m, 2], s=sz, c=col, linewidths=0)
            if ax_i == 0:   # fingers + hand outline in the closing plane
                for sx in (-1, 1):
                    x0 = sx * OPEN / 2
                    ax.add_patch(plt.Rectangle((min(x0, x0 + sx * FINGER_T), FINGER_Z[0]), FINGER_T, FINGER_Z[1] - FINGER_Z[0],
                                               fill=False, ec="k", lw=1.5))
                ax.add_patch(plt.Rectangle((-HAND[0], 0), 2 * HAND[0], HAND[2], fill=False, ec="k", lw=1.5))
            else:
                ax.add_patch(plt.Rectangle((-FINGER_W / 2, FINGER_Z[0]), FINGER_W, FINGER_Z[1] - FINGER_Z[0], fill=False, ec="k", lw=1.5))
                ax.add_patch(plt.Rectangle((-HAND[1], 0), 2 * HAND[1], HAND[2], fill=False, ec="k", lw=1.5))
            ax.set_xlim(-0.15, 0.15)
            ax.set_ylim(0.16, -0.05)           # approach points down the page, base at the top
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6)
            ax.set_xlabel(f"{name} [m]", fontsize=7)
            if row == 0:
                ax.set_title(f"object {i}  score {s:.2f}\n{'PASS' if not bad else 'FAIL: ' + ', '.join(bad)}",
                             fontsize=8, color="green" if not bad else "red")
    axs[0, 0].set_ylabel("approach z [m] (down = towards object)", fontsize=7)
    fig.suptitle("Best grasp per object in the gripper's own frame. Blue = object points, grey = other points "
                 "(table, other objects), red = points inside the gripper (collision). Black = Panda fingers and hand.", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(cap, "verify_grasps.png")
    fig.savefig(out, dpi=110)
    print(f"[verify] saved {out}")


if __name__ == "__main__":
    main()
PYEOF
if [ -f verify_grasps.py ] && cmp -s verify_grasps.py verify_grasps.py.new; then rm verify_grasps.py.new; else [ -f verify_grasps.py ] && cp verify_grasps.py verify_grasps.py.bak; mv verify_grasps.py.new verify_grasps.py; fi
python3 -c "import matplotlib" 2>/dev/null || echo "NOTE: matplotlib missing - checks are printed, but no picture is drawn"
python3 verify_grasps.py
EOF
)"
fi
