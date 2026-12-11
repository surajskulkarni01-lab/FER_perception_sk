import inspect
import os
import traceback

import numpy as np
import torch.nn.functional as F
from ultralytics.models.sam import Predictor as SAMPredictor

import config as C


class MobileSAMSegmenter:
    """Prompt-free 'segment everything' with Ultralytics MobileSAM (internal point grid),
    plus box-prompt refinement of the detected objects from zoomed crops."""

    def __init__(self):
        if not os.path.exists(C.MODEL_PATH):
            raise FileNotFoundError(f"MobileSAM weights not found at {C.MODEL_PATH} (see setup step 2)")
        overrides = dict(conf=0.25, task="segment", mode="predict", imgsz=C.SAM_IMGSZ,
                         model=C.MODEL_PATH, verbose=False, save=False)
        if C.DEVICE:
            overrides["device"] = C.DEVICE
        self.predictor = SAMPredictor(overrides=overrides)
        # Separate predictor for box-prompt refinement: keeps its image-embedding state
        # independent from the 'segment everything' predictor.
        self.refiner = SAMPredictor(overrides=dict(overrides))
        self._refine_warned = False

        wanted = dict(points_stride=C.SAM_POINTS_PER_SIDE,
                      points_batch_size=C.SAM_POINTS_BATCH,
                      conf_thres=C.SAM_PRED_IOU_THRESH,
                      stability_score_thresh=C.SAM_STABILITY_THRESH,
                      crop_nms_thresh=C.SAM_CROP_NMS_THRESH,
                      crop_n_layers=0)
        supported = set(inspect.signature(SAMPredictor.generate).parameters)
        self.gen_args = {k: v for k, v in wanted.items() if k in supported}
        dropped = set(wanted) - set(self.gen_args)
        if dropped:
            print(f"[MobileSAM] arguments not supported by installed Ultralytics, ignored: {dropped}")

        # Warm-up: loads the model once and fails early if the API call is wrong.
        noise = np.random.randint(0, 255, (C.FRAME_HEIGHT, C.FRAME_WIDTH, 3), dtype=np.uint8)
        self.generate(noise)
        print("[MobileSAM] ready")

    def generate(self, frame):
        """Return bool masks (N, H, W) at the frame's resolution."""
        h, w = frame.shape[:2]
        results = self.predictor(source=frame, **self.gen_args)   # BGR ndarray, no prompts
        if not results or results[0].masks is None:
            return np.zeros((0, h, w), dtype=bool)
        m = results[0].masks.data
        if tuple(m.shape[1:]) != (h, w):                          # safety net
            m = F.interpolate(m[None].float(), size=(h, w), mode="nearest")[0]
        return (m > 0.5).cpu().numpy()

    def refine(self, frame, masks):
        """Re-segment every object from a zoomed crop using its bounding box as the prompt.
        Falls back to the original mask for any object where refinement fails or disagrees.
        Skips trivial masks (too small or too large) — SAM can't improve them."""
        if not C.REFINE_MASKS or len(masks) == 0:
            return masks

        h, w = frame.shape[:2]
        frame_area = h * w
        # Skip refinement on masks too small (< REFINE_MIN_AREA_FRAC) or too large
        # (> REFINE_MAX_AREA_FRAC): SAM either can't improve or is already accurate.
        mask_area = masks.reshape(len(masks), -1).sum(1)
        do_refine = ((mask_area > C.REFINE_MIN_AREA_FRAC * frame_area) &
                     (mask_area < C.REFINE_MAX_AREA_FRAC * frame_area))

        out = []
        try:
            for idx, m in enumerate(masks):
                new = m
                if do_refine[idx]:
                    try:
                        ys, xs = np.nonzero(m)
                        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                        pad = int(C.REFINE_PAD * max(x1 - x0, y1 - y0)) + 4
                        cx0, cy0 = max(x0 - pad, 0), max(y0 - pad, 0)
                        cx1, cy1 = min(x1 + pad, w), min(y1 + pad, h)
                        crop = np.ascontiguousarray(frame[cy0:cy1, cx0:cx1])
                        box = [[int(x0 - cx0), int(y0 - cy0),
                                int(x1 - cx0), int(y1 - cy0)]]

                        self.refiner.set_image(crop)
                        res = self.refiner(bboxes=box)
                        if res and res[0].masks is not None:
                            r = res[0].masks.data[0]
                            if tuple(r.shape) != crop.shape[:2]:
                                r = F.interpolate(r[None, None].float(),
                                                  size=crop.shape[:2],
                                                  mode="nearest")[0, 0]
                            full = np.zeros((h, w), dtype=bool)
                            full[cy0:cy1, cx0:cx1] = (r > 0.5).cpu().numpy()
                            inter = np.logical_and(full, m).sum()
                            union = np.logical_or(full, m).sum()
                            if union > 0 and inter / union >= C.REFINE_MIN_IOU:
                                new = full
                    except Exception:
                        if not self._refine_warned:
                            self._refine_warned = True
                            print("[MobileSAM] refinement failed for an object, using the original mask:")
                            traceback.print_exc()
                out.append(new)
        finally:
            self.refiner.reset_image()
        return np.stack(out)