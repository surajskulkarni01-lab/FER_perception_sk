# Run on the Orin HOST with the container running:  bash run_check_grasp.sh   (all objects)  or  bash run_check_grasp.sh 1   (object 1)
OBJ=${1:-}
C=$(docker ps -q | head -n1)
if [ -z "$C" ]; then echo "No running container. Start it with ./docker/run_container.sh, leave it open, then run this again."; else
docker exec -it -e OBJ="$OBJ" "$C" bash -ic "$(cat <<'EOF'
PKG=$HOME/ros2_ws/src/grasp_mobileSam
cd "$PKG" || { echo "ABORT: $PKG not found"; exit 1; }
cat > check_grasp.py.new <<'PYEOF'
"""Check the best grasp of each object against the camera data. Prints GOOD or ERROR per object.
Usage: python3 check_grasp.py [object id] [--npz scene.npz] [--rank 0] [--grasps grasps_cgn2.npz]
No id = all objects. Saves check_grasp_obj<id>.png (photo with the grasp marked) next to scene.npz.
GOOD = valid pose, contact point on the object, camera depth agrees (<1.5 cm), object between the fingers,
       fingertips above the table. (Gripper collision is not checked.)
"""
import argparse
import glob
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("obj", type=int, nargs="?", default=None)
ap.add_argument("--npz", default=None)
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--grasps", default="grasps_cgn2.npz")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
npz = a.npz or sorted(glob.glob(os.path.join(here, "outputs", "capture_*", "scene.npz")))[-1]
cap = os.path.dirname(os.path.abspath(npz))
d, g = np.load(npz), np.load(os.path.join(cap, a.grasps))
K, depth, seg = d["K"], d["depth"], d["segmap"]
H, W = depth.shape
up = g["table_up"]
v, u = np.nonzero(depth > 0)
z = depth[v, u]
P = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
lab = seg[v, u]
d0 = float(np.median(P[lab == 0] @ up)) if (lab == 0).any() else 0.0


def px(p):
    return int(round(K[0, 0] * p[0] / p[2] + K[0, 2])), int(round(K[1, 1] * p[1] / p[2] + K[1, 2]))


ids = [a.obj] if a.obj is not None else sorted(int(k[3:-6]) for k in g.files if k.startswith("obj") and k.endswith("_poses"))
print(f"capture: {cap}")
for i in ids:
    if f"obj{i}_poses" not in g.files or len(g[f"obj{i}_poses"]) <= a.rank:
        print(f"object {i}: ERROR (no grasp found)")
        continue
    T, c = g[f"obj{i}_poses"][a.rank], g[f"obj{i}_contacts"][a.rank]
    R, base = T[:3, :3], T[:3, 3]
    tip = base + 0.1034 * R[:, 2]
    errs = []
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4):
        errs.append("invalid rotation")
    cu, cv_ = px(c)
    if not (0 <= cu < W and 0 <= cv_ < H) or seg[cv_, cu] != i:
        errs.append("contact not on object")
    else:
        win = depth[max(cv_ - 3, 0):cv_ + 4, max(cu - 3, 0):cu + 4]
        win = win[win > 0]
        if not len(win) or abs(float(np.median(win)) - c[2]) > 0.015:
            errs.append("depth mismatch")
    G = (P - base) @ R                                   # points in the gripper frame (Panda, approx.)
    inz = (G[:, 2] > 0.0584) & (G[:, 2] < 0.1034)
    between = inz & (np.abs(G[:, 0]) < 0.04) & (np.abs(G[:, 1]) < 0.012) & (lab == i)
    if between.sum() < 20:
        errs.append("object not between fingers")
    elif np.ptp(G[between, 0]) > 0.08:
        errs.append("object wider than 8 cm")
    tips = np.array([[s * 0.05, 0, 0.1034] for s in (-1, 1)]) @ R.T + base
    if np.min(tips @ up - d0) < -0.003:
        errs.append("fingertips below table")
    print(f"object {i}: GOOD" if not errs else f"object {i}: ERROR ({', '.join(errs)})")
    img = np.ascontiguousarray(d["rgb"][..., ::-1]).copy()
    cnts, _ = cv2.findContours((seg == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (255, 255, 0), 2)
    cv2.line(img, px(base), px(tip), (0, 0, 255), 2)
    for p, col in ((base, (0, 0, 255)), (tip, (0, 200, 255)), (c, (0, 255, 0)),
                   (tip + 0.04 * R[:, 0], (255, 0, 255)), (tip - 0.04 * R[:, 0], (255, 0, 255))):
        cv2.circle(img, px(p), 6, col, -1)
    cv2.putText(img, "GOOD" if not errs else "ERROR", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 200, 0) if not errs else (0, 0, 255), 3)
    cv2.imwrite(os.path.join(cap, f"check_grasp_obj{i}.png"), img)
PYEOF
if [ -f check_grasp.py ] && cmp -s check_grasp.py check_grasp.py.new; then rm check_grasp.py.new; else [ -f check_grasp.py ] && cp check_grasp.py check_grasp.py.bak; mv check_grasp.py.new check_grasp.py; fi
python3 check_grasp.py $OBJ
EOF
)"
fi
