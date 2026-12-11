import time
import traceback
from datetime import datetime

import cv2
import numpy as np

import config as C
from mask_filter import assign_ids, clean_mask, select_objects, split_mask
from mobile_sam import MobileSAMSegmenter
from realsense_camera import RealSenseCamera
from visualization import _text, draw, draw_debug, make_layer

WINDOW = "Click to capture | Q/ESC quit"


def _desc(masks):
    """Short description (centroid + area) of each mask, for the stage log."""
    out = []
    for m in masks:
        ys, xs = np.nonzero(m)
        out.append(f"({int(xs.mean())},{int(ys.mean())}) a={len(ys)}" if len(ys) else "(empty)")
    return out


def process(frame, depth, masks, sam):
    chosen, reasons = select_objects(frame, masks, depth)
    dbg = draw_debug(frame, masks, reasons) if C.SAVE_DEBUG else None
    print(f"[stage 1: selected+merged] {len(chosen)}: {_desc(chosen)}")

    # split masks made of far-apart pieces so nothing is lost in clean_mask
    parts = [p for m in chosen for p in split_mask(m)]
    print(f"[stage 2: after split]     {len(parts)}: {_desc(parts)}")

    refined = list(sam.refine(frame, np.stack(parts))) if parts else []
    print(f"[stage 3: after refine]    {len(refined)}: {_desc(refined)}")

    final = [m for m in map(clean_mask, refined) if m.sum() >= C.MIN_AREA_FRAC * m.size]
    print(f"[stage 4: after clean]     {len(final)}: {_desc(final)}")

    objs = [{"mask": m} for m in final]
    assign_ids(objs, [], 1)
    return objs, dbg


def segment(frame, depth, sam):
    return process(frame, depth, sam.generate(frame), sam)


def _grasps(npz):
    """Pretrained Contact-GraspNet on the capture just saved (GRASP_MODEL in config.py). Never breaks segmentation."""
    try:
        import sys
        if str(C.ROOT) not in sys.path:
            sys.path.insert(0, str(C.ROOT))
        if getattr(C, "GRASP_MODEL", "nvidia") == "nvidia":
            import nvcgn_scene
            print("[nvcgn] predicting grasps (NVIDIA Contact-GraspNet)...", flush=True)
            nvcgn_scene.run(str(npz), C.RS_DEPTH_MIN_M, C.RS_DEPTH_MAX_M, getattr(C, "GRASP_FORWARD_PASSES", 1))
        else:
            import cgn2_scene
            print("[cgn2] predicting grasps (cgn-pytorch)...", flush=True)
            cgn2_scene.run(str(npz), C.GRASP_THRES, C.GRASP_PASSES, C.RS_DEPTH_MIN_M, C.RS_DEPTH_MAX_M,
                           local_regions=getattr(C, "GRASP_LOCAL_REGIONS", True))
    except Exception:
        print("[grasps] grasp prediction failed (segmentation results are saved):")
        traceback.print_exc()


def save_results(frame, depth, objs, layer, dbg, K=None):
    out_dir = C.OUTPUT_DIR / datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "original.png"), frame)
    cv2.imwrite(str(out_dir / "segmentation.png"), draw(frame, layer))
    if depth is not None:
        depth_mm = np.where((depth > C.RS_DEPTH_MIN_M) & (depth < C.RS_DEPTH_MAX_M),
                            depth * 1000.0, 0.0)
        cv2.imwrite(str(out_dir / "depth_mm.png"), depth_mm.astype(np.uint16))
        dn = np.clip(depth / C.RS_DEPTH_MAX_M * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / "depth_vis.png"),
                    cv2.applyColorMap(dn, cv2.COLORMAP_JET))
    if dbg is not None:
        cv2.imwrite(str(out_dir / "debug_candidates.png"), dbg)
    instance_map = np.zeros(frame.shape[:2], np.uint16)
    for o in sorted(objs, key=lambda o: -int(o["mask"].sum())):
        cv2.imwrite(str(out_dir / f"object_{o['id']:02d}_mask.png"),
                    o["mask"].astype(np.uint8) * 255)
        instance_map[o["mask"]] = o["id"]
    cv2.imwrite(str(out_dir / "instance_map.png"), instance_map)
    if depth is not None and K is not None:          # input file for Contact-GraspNet
        d = np.where((depth > C.RS_DEPTH_MIN_M) & (depth < C.RS_DEPTH_MAX_M), depth, 0.0)
        np.savez(out_dir / "scene.npz",
                 rgb=frame[..., ::-1].copy(),        # RGB (not BGR)
                 depth=d.astype(np.float32),         # metres, 0 = invalid
                 K=K,
                 segmap=instance_map.astype(np.int32))
    if getattr(C, "GRASP_ENABLE", False) and (out_dir / "scene.npz").exists():
        _grasps(out_dir / "scene.npz")
    return out_dir


def main():
    cam = RealSenseCamera()
    sam = MobileSAMSegmenter()

    state = {"click": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = True

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    captured = None
    try:
        while True:
            if captured is None:
                frame, depth = cam.read()
                if frame is None:
                    cv2.waitKey(5)
                    continue
                if state["click"]:
                    state["click"] = False
                    busy = frame.copy()
                    _text(busy, "Processing... please wait", (10, 25), (0, 255, 255))
                    cv2.imshow(WINDOW, busy)
                    cv2.waitKey(1)
                    try:
                        t0 = time.time()
                        objs, dbg = segment(frame, depth, sam)
                        layer = make_layer(frame.shape, objs)
                        secs = time.time() - t0
                        out_dir = save_results(frame, depth, objs, layer, dbg, cam.K)
                        print(f"{len(objs)} object(s) in {secs:.1f}s -> saved to {out_dir}")
                        captured = (frame, layer, len(objs), secs)
                    except Exception:
                        print("Segmentation failed, returning to live view:")
                        traceback.print_exc()
                    state["click"] = False
                    continue
                view = frame.copy()
                _text(view, "LIVE - left-click to capture", (10, 25), (0, 255, 0))
                cv2.imshow(WINDOW, view)
            else:
                frame, layer, n, secs = captured
                left = frame.copy()
                _text(left, "Captured", (10, 25), (0, 255, 0))
                right = draw(frame, layer, f"({secs:.1f}s) click = back to live")
                cv2.imshow(WINDOW, np.hstack([left, right]))
                if state["click"]:
                    state["click"] = False
                    captured = None

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()