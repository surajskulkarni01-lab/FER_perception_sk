C=$(docker ps -q | head -n1)
if [ -z "$C" ]; then echo "No running container. Start it with ./docker/run_container.sh, leave it open, then paste this again."; else
echo "Using container $C ($(docker ps --format '{{.Names}}' | head -n1))"
docker exec -it "$C" bash -ic "$(cat <<'EOF'
set -u
PKG=$HOME/ros2_ws/src/grasp_mobileSam
PIN=2d71da4e50a04aa353352d1cae99f20f7022145b
[ -d "$PKG" ] || { echo "ABORT: $PKG not found"; exit 1; }
if [ -d "$HOME/data" ] && [ -w "$HOME/data" ]; then R=$HOME/data/contact_graspnet_pytorch; else R=$HOME/contact_graspnet_pytorch; fi
echo "[1/5] python check"
python3 -c "import torch, numpy, scipy, yaml, PIL, cv2; print('      torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| numpy', numpy.__version__)" || { echo "ABORT: a base module is missing (see the error above)"; exit 1; }
echo "[2/5] Contact-GraspNet repo -> $R"
if [ ! -d "$R/.git" ]; then
  [ -e "$R" ] && { echo "ABORT: $R exists but is not a git clone. Move it away and paste again."; exit 1; }
  git clone -q --depth 1 https://github.com/elchun/contact_graspnet_pytorch.git "$R" || { echo "ABORT: git clone failed (no network in the container?)"; exit 1; }
fi
if [ "$(git -C "$R" rev-parse HEAD)" != "$PIN" ]; then
  git -C "$R" fetch -q --depth 1 origin "$PIN" && git -C "$R" checkout -q "$PIN" || { echo "ABORT: could not check out tested commit $PIN"; exit 1; }
fi
[ -f "$R/checkpoints/contact_graspnet/checkpoints/model.pt" ] || { echo "ABORT: model.pt missing in $R"; exit 1; }
touch "$R/COLCON_IGNORE"
echo "[3/5] extra python deps"
MISSING=$(python3 -c "import sys, importlib.util as u; sys.path.insert(0, '$R/_deps'); print(' '.join(m for m in ('trimesh', 'tqdm') if u.find_spec(m) is None))")
if [ -n "$MISSING" ]; then
  echo "      installing into $R/_deps: $MISSING"
  python3 -m pip install -q --no-deps --target "$R/_deps" $MISSING || { echo "ABORT: pip install failed"; exit 1; }
else echo "      none needed"; fi
echo "[4/5] runner -> $PKG/cgn_infer.py"
cat > "$PKG/cgn_infer.py.new" <<'PYEOF'
"""Headless Contact-GraspNet (elchun/contact_graspnet_pytorch) inference on a grasp_mobilesam scene.npz.

Usage:  python3 cgn_infer.py [scene.npz] [--repo DIR] [--z_min 0.10 --z_max 0.60] [--forward_passes 1]
Default scene: newest outputs/capture_*/scene.npz next to this file.
Writes grasps.npz + grasps.png into the capture folder and prints a per-object summary.
"""
import argparse
import glob
import os
import sys
import time
import types

import numpy as np

if not hasattr(np, "in1d"):                               # removed in NumPy 2.4; repo still calls it
    np.in1d = np.isin

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.expanduser("~/data/contact_graspnet_pytorch")


def _import_repo(repo):
    """Import the estimator without the training-only renderer (pyrender/OpenGL)."""
    deps = os.path.join(repo, "_deps")                    # trimesh installed here (pip --target)
    for p in (deps, os.path.join(repo, "Pointnet_Pointnet2_pytorch"), repo):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    stub = types.ModuleType("contact_graspnet_pytorch.scene_renderer")
    stub.SceneRenderer = object                           # only used for training data generation
    sys.modules["contact_graspnet_pytorch.scene_renderer"] = stub
    from contact_graspnet_pytorch import config_utils
    from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator
    return config_utils, GraspEstimator


def _load_weights(model, path):
    """torch>=2.6 loads with weights_only=True; the checkpoint only needs these numpy types allow-listed."""
    import torch
    try:                                                  # NumPy 2.x
        from numpy._core.multiarray import scalar
    except ImportError:                                   # NumPy 1.x
        from numpy.core.multiarray import scalar
    allow = [np.dtype, (scalar, "numpy.core.multiarray.scalar")]
    dt = getattr(np, "dtypes", None)                      # NumPy >= 1.25
    if dt is not None:
        allow += [dt.Float64DType, dt.Float32DType, dt.Int64DType, dt.Int32DType]
    with torch.serialization.safe_globals(allow):
        state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])


def _draw(rgb, K, grasps, path, top=5):
    """Project the top grasps of each object as Panda gripper outlines onto the image (BGR png)."""
    import cv2
    img = np.ascontiguousarray(rgb[..., ::-1])
    for oid, g in grasps.items():
        hsv = np.uint8([[[(int(oid) * 37) % 180, 230, 255]]])             # same colours as visualization.py
        col = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        for r, (T, w) in enumerate(zip(g["poses"][:top], g["widths"][:top])):
            h = max(float(w), 0.01) / 2
            pts = np.array([[0, 0, 0], [0, 0, 0.066], [-h, 0, 0.066], [h, 0, 0.066],
                            [-h, 0, 0.1034], [h, 0, 0.1034]])
            P = (T[:3, :3] @ pts.T).T + T[:3, 3]
            if np.any(P[:, 2] <= 0.01):
                continue
            uv = (K @ (P / P[:, 2:3]).T).T[:, :2].round().astype(int)
            th = 3 if r == 0 else 1
            for a, b in ((0, 1), (2, 3), (2, 4), (3, 5)):
                cv2.line(img, tuple(uv[a]), tuple(uv[b]), col, th, cv2.LINE_AA)
        if len(g["poses"]):
            c = g["contacts"][0]
            u, v = (K @ (c / c[2]))[:2].round().astype(int)
            cv2.putText(img, f"{oid}:{g['scores'][0]:.2f}", (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, f"{oid}:{g['scores'][0]:.2f}", (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?", default=None)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--ckpt_dir", default=None, help="default: <repo>/checkpoints/contact_graspnet")
    ap.add_argument("--z_min", type=float, default=0.10)
    ap.add_argument("--z_max", type=float, default=0.60)
    ap.add_argument("--forward_passes", type=int, default=1)
    ap.add_argument("--no_local_regions", action="store_true")
    ap.add_argument("--no_filter_grasps", action="store_true")
    ap.add_argument("--arg_configs", nargs="*", default=[], help="e.g. TEST.first_thres:0.15")
    a = ap.parse_args()

    path = a.npz
    if path is None:
        found = sorted(glob.glob(os.path.join(HERE, "outputs", "capture_*", "scene.npz")))
        if not found:
            sys.exit(f"No scene.npz under {HERE}/outputs/capture_*/ - take a capture first.")
        path = found[-1]
    ckpt = a.ckpt_dir or os.path.join(a.repo, "checkpoints", "contact_graspnet")

    config_utils, GraspEstimator = _import_repo(a.repo)
    cfg = config_utils.load_config(ckpt, batch_size=a.forward_passes, arg_configs=a.arg_configs)
    est = GraspEstimator(cfg)
    _load_weights(est.model, os.path.join(ckpt, "checkpoints", "model.pt"))
    est.model.eval()
    print(f"[cgn] device={est.device}  scene={path}", flush=True)

    d = np.load(path)
    depth, K, segmap = d["depth"].astype(np.float32), d["K"].astype(np.float64), d["segmap"]
    rgb = d["rgb"] if "rgb" in d.files else None          # already RGB, no colour swap

    import torch
    t0 = time.time()
    with torch.no_grad():
        pc_full, pc_segments, _ = est.extract_point_clouds(depth, K, segmap=segmap, rgb=rgb,
                                                           z_range=[a.z_min, a.z_max])
        poses, scores, contacts, widths = est.predict_scene_grasps(
            pc_full, pc_segments=pc_segments, local_regions=not a.no_local_regions,
            filter_grasps=not a.no_filter_grasps, forward_passes=a.forward_passes)
    secs = time.time() - t0

    out, grasps = {"K": K, "segmap": segmap}, {}
    print(f"[cgn] {len(pc_full)} scene points, {len(pc_segments)} segments, {secs:.1f}s")
    for oid in sorted(int(k) for k in np.unique(segmap) if k > 0):
        P = np.asarray(poses.get(oid, np.zeros((0, 4, 4)))).reshape(-1, 4, 4)
        S = np.asarray(scores.get(oid, np.zeros(0))).reshape(-1)
        C = np.asarray(contacts.get(oid, np.zeros((0, 3)))).reshape(-1, 3)
        W = np.asarray(widths.get(oid, np.zeros(0))).reshape(-1)
        if len(W) != len(S):
            W = np.full(len(S), np.nan)
        o = np.argsort(-S)
        g = dict(poses=P[o], scores=S[o], contacts=C[o], widths=W[o])
        grasps[oid] = g
        for k, v in g.items():
            out[f"obj{oid}_{k}"] = v
        npts = len(pc_segments.get(oid, []))
        if len(S):
            t = g["poses"][0][:3, 3]
            print(f"  object {oid}: {npts} pts, {len(S)} grasps, best score {S[o[0]]:.3f} "
                  f"at xyz=({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f}) m, width {g['widths'][0]:.3f} m")
        else:
            print(f"  object {oid}: {npts} pts, 0 grasps")

    cap = os.path.dirname(os.path.abspath(path))
    np.savez(os.path.join(cap, "grasps.npz"), **out)
    if rgb is not None:
        _draw(rgb, K, grasps, os.path.join(cap, "grasps.png"))
    print(f"[cgn] saved {cap}/grasps.npz" + (" and grasps.png" if rgb is not None else ""))


if __name__ == "__main__":
    main()
PYEOF
if [ -f "$PKG/cgn_infer.py" ] && cmp -s "$PKG/cgn_infer.py" "$PKG/cgn_infer.py.new"; then rm "$PKG/cgn_infer.py.new"; echo "      unchanged"
else [ -f "$PKG/cgn_infer.py" ] && cp "$PKG/cgn_infer.py" "$PKG/cgn_infer.py.bak"; mv "$PKG/cgn_infer.py.new" "$PKG/cgn_infer.py"; echo "      written"; fi
echo "[5/5] inference on newest capture"
cd "$PKG" && python3 cgn_infer.py --repo "$R" 2>&1 | grep -vE "^Extracted Region Cube Size|^using local regions|^model func|^Generated [0-9]+ grasps for"
EOF
)"
fi
