C=$(docker ps -q | head -n1); [ -z "$C" ] && echo "No running container - start ./docker/run_container.sh first." || docker exec -it "$C" bash -ic "$(cat <<'EOF'
cd ~/ros2_ws/src/grasp_mobileSam && python3 - <<'PY'
import glob, os, numpy as np, cv2
cap = sorted(glob.glob('outputs/capture_*/scene.npz'))[-1]; d = np.load(cap); print('scene:', cap)
D, S, K = d['depth'], d['segmap'], d['K']
g = np.load(cap.replace('scene.npz', 'grasps.npz')) if os.path.exists(cap.replace('scene.npz', 'grasps.npz')) else None
v = D > 0; z = D[v]
print(f'valid depth {v.mean():.2f} | z {z.min():.3f}-{z.max():.3f} m | pixels at the 0.60 m cut-off: {(np.abs(D-0.6)<0.01).mean():.3f}')
H, W = D.shape
for name, sl in (('top', np.s_[:H//3]), ('middle', np.s_[H//3:2*H//3]), ('bottom', np.s_[2*H//3:])):
    t = (S[sl] == 0); print(f'  table {name:6s}: valid {v[sl][t].mean():.2f}, median z {np.median(D[sl][t & v[sl]]) if (t & v[sl]).any() else float("nan"):.3f} m')
print(' id | pixels | valid | obj z  | table z | height | pts in [0.10,0.60] | grasps | best')
for i in [int(k) for k in np.unique(S) if k > 0]:
    m = S == i; ring = (cv2.dilate(m.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & (S == 0)
    oz = D[m & v]; tz = D[ring & v]
    om = np.median(oz) if len(oz) else np.nan; tm = np.median(tz) if len(tz) else np.nan
    n = int(((D[m] > 0.10) & (D[m] < 0.60)).sum())
    ng = len(g[f'obj{i}_scores']) if g is not None and f'obj{i}_scores' in g.files else -1
    bs = float(g[f'obj{i}_scores'][0]) if ng > 0 else 0.0
    print(f' {i:2d} | {int(m.sum()):6d} | {v[m].mean():.2f}  | {om:.3f} | {tm:.3f}  | {(tm-om)*100:5.1f}cm | {n:18d} | {ng:6d} | {bs:.2f}')
raw = cv2.imread(cap.replace('scene.npz', 'depth_mm.png'), -1)
print('depth_mm.png same clipping as scene.npz (raw depth beyond 0.60 m is not saved)' if raw is not None else '')
PY
EOF
)"
