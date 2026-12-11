import cv2
import numpy as np

import config as C

_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class TableDetector:
    """RGB-only table detection.
    The table is modelled as a SMOOTH surface in Lab colour: each channel is a quadratic function
    of the pixel position (handles lighting gradients and glare). The surface is fitted robustly
    (iteratively dropping pixels that do not fit), so objects are outliers. A pixel is 'table
    coloured' when lightness AND chroma are close to the fitted surface. The table region is the
    connected table-coloured area overlapping the sampling area, closed with its convex hull."""

    def __init__(self):
        self.shadow = None            # bool mask (frame size): table-coloured but darker = cast shadow

    def detect(self, frame):
        """Return (table_color_mask, table_region_mask), both bool at frame resolution."""
        h, w = frame.shape[:2]
        sw = C.TABLE_WORK_WIDTH
        sh = max(1, int(round(h * sw / w)))
        small = cv2.GaussianBlur(cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA), (5, 5), 0)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)

        yy, xx = np.mgrid[0:sh, 0:sw]
        x = (xx.reshape(-1) / max(sw - 1, 1) * 2 - 1).astype(np.float32)
        y = (yy.reshape(-1) / max(sh - 1, 1) * 2 - 1).astype(np.float32)
        F = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)

        fx0, fy0, fx1, fy1 = C.TABLE_SEED_ROI
        x0, y0, x1, y1 = int(fx0 * sw), int(fy0 * sh), int(fx1 * sw), int(fy1 * sh)
        if (x1 - x0) * (y1 - y0) < 50:
            x0, y0, x1, y1 = 0, 0, sw, sh
        roi = np.zeros((sh, sw), bool)
        roi[y0:y1, x0:x1] = True
        roi = roi.reshape(-1)

        # Initial inliers: sampling-area pixels close to its median colour (the table is the majority)
        med = np.median(lab[roi], axis=0)
        inl = (roi & (np.abs(lab[:, 0] - med[0]) < 50) &
               (np.hypot(lab[:, 1] - med[1], lab[:, 2] - med[2]) < 2 * C.TABLE_CHROMA_TOL))
        if inl.sum() < 50:
            inl = roi

        coef = None
        ridge = 1e-3 * np.eye(F.shape[1], dtype=np.float32)
        for f in (1.0, 0.8, 0.6, 0.5):                    # fit, then tighten the inlier test
            if inl.sum() < 50:
                break
            A = F[inl]
            coef = np.linalg.solve(A.T @ A + ridge, A.T @ lab[inl])
            res = lab - F @ coef
            rl, rc = np.abs(res[:, 0]), np.hypot(res[:, 1], res[:, 2])
            inl = (rl < C.TABLE_L_TOL * (1 + f)) & (rc < C.TABLE_CHROMA_TOL * (1 + f))
        if coef is None:
            coef = np.tile(med[None], (F.shape[1], 1)) * 0
            coef[0] = med
        res = lab - F @ coef
        rl, rc = np.abs(res[:, 0]), np.hypot(res[:, 1], res[:, 2])
        color = ((rl < C.TABLE_L_TOL) & (rc < C.TABLE_CHROMA_TOL)).reshape(sh, sw).astype(np.uint8)
        color = cv2.morphologyEx(color, cv2.MORPH_OPEN, _K3)
        color = cv2.morphologyEx(color, cv2.MORPH_CLOSE, _K5)

        # Connected region overlapping the sampling area the most -> convex hull
        n_lbl, lbl = cv2.connectedComponents(color)
        counts = np.bincount(lbl[y0:y1, x0:x1].ravel(), minlength=n_lbl)
        counts[0] = 0
        region = np.zeros_like(color)
        if counts.max() > 0:
            comp = (lbl == counts.argmax()).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.fillPoly(region, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
        if region.mean() < C.TABLE_MIN_AREA_FRAC:         # detection failed -> use the sampling area
            region[y0:y1, x0:x1] = 1

        # Shadow map at full resolution: same chroma as the fitted table surface, but darker.
        # (black objects are far darker, coloured objects differ in chroma -> neither is shadow)
        big = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
        gy, gx = np.mgrid[0:h, 0:w]
        X = (gx.reshape(-1) / max(w - 1, 1) * 2 - 1).astype(np.float32)
        Y = (gy.reshape(-1) / max(h - 1, 1) * 2 - 1).astype(np.float32)
        surf = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], 1) @ coef
        ratio = big[:, 0] / np.maximum(surf[:, 0], 1.0)
        chroma = np.hypot(big[:, 1] - surf[:, 1], big[:, 2] - surf[:, 2])
        warm = cv2.blur((big[:, 1] - surf[:, 1]).reshape(h, w), (7, 7)).reshape(-1)   # shift toward red
        sh_map = ((chroma < C.SHADOW_CHROMA_TOL) & (warm < C.SHADOW_MAX_WARM) &
                  (ratio > C.SHADOW_MIN_RATIO) & (ratio < C.SHADOW_MAX_RATIO))
        self.shadow = sh_map.reshape(h, w)
        self.ratio = ratio.reshape(h, w)

        up = lambda m: cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return up(color), up(region)