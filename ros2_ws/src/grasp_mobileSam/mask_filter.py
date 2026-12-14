import cv2
import numpy as np

import config as C

_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _touch(a, b):
    ring = cv2.dilate(a, _K5) & ~a
    return max(float((ring & b).sum()) / max(int(ring.sum()), 1),
               float((a & b).sum()) / max(int(a.sum()), 1))


# ----------------------------------------------------------------------------------------
# Depth helpers
# ----------------------------------------------------------------------------------------
def _table_plane(depth, bg):
    """Robust plane fit z = a*x + b*y + c on the table (background) pixels. None if not enough data."""
    valid = bg & (depth > C.RS_DEPTH_MIN_M) & (depth < C.RS_DEPTH_MAX_M)
    ys, xs = np.nonzero(valid)
    if len(ys) < C.DEPTH_TABLE_MIN_PIXELS:
        return None
    if len(ys) > C.DEPTH_PLANE_MAX_SAMPLES:
        sel = np.random.default_rng(0).choice(len(ys), C.DEPTH_PLANE_MAX_SAMPLES, replace=False)
        ys, xs = ys[sel], xs[sel]
    A = np.c_[xs, ys, np.ones(len(xs))].astype(np.float64)
    z = depth[ys, xs].astype(np.float64)
    keep = np.ones(len(z), bool)
    coef = None
    for _ in range(5):                       # objects on the table are outliers -> iteratively dropped
        if keep.sum() < 50:
            break
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        r = np.abs(A @ coef - z)
        keep = r < max(2.5 * float(np.median(r[keep])), 0.003)
    return coef


def _depth_reject(depth, masks, reasons, bg_idx, on_border):
    """Reject masks that are clearly below the table plane, or have no usable depth AND touch
    the image border (floor / furniture outside the table). Glossy black objects often have
    holes in the stereo depth, so 'no depth' alone is NOT a reason to reject."""
    if depth is None or depth.shape != masks.shape[1:]:
        return
    if bg_idx is None:
        return
    coef = _table_plane(depth, masks[bg_idx])
    if coef is None:
        return
    # Table outline (convex hull of the largest mask): things mostly outside it are not on the table
    hull = None
    cs, _ = cv2.findContours(masks[bg_idx].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cs:
        hull = np.zeros(masks.shape[1:], np.uint8)
        cv2.fillPoly(hull, [cv2.convexHull(max(cs, key=cv2.contourArea))], 1)
        hull = hull > 0
    for k in np.where(reasons == "")[0]:
        ys, xs = np.nonzero(masks[k])
        if len(ys) == 0:
            continue
        z = depth[ys, xs]
        ok = z > C.RS_DEPTH_MIN_M                    # no max cap: far things (behind the table) count too
        if ok.mean() < C.DEPTH_MIN_VALID_FRAC:
            if on_border[k]:
                reasons[k] = "no depth (edge)"
            elif hull is not None and hull[ys, xs].mean() < C.OFF_TABLE_INSIDE_FRAC:
                reasons[k] = "off table"
            continue
        plane = np.c_[xs[ok], ys[ok], np.ones(ok.sum())] @ coef
        h = float(np.median(plane - z[ok]))          # > 0 = above the table
        if h < -C.DEPTH_TABLE_TOL:
            reasons[k] = "below table"


def select_objects(frame, masks, depth=None):
    n = len(masks)
    reasons = np.full(n, "", dtype="U32")
    if n == 0:
        return [], reasons

    s = C.FILTER_STRIDE
    sm = masks[:, ::s, ::s]
    M = sm.reshape(n, -1).astype(np.float32)
    total = M.shape[1]
    area = M.sum(1)

    # ---- 1) Colour statistics ----
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[::s, ::s].reshape(-1, 3).astype(np.float32)
    mean = (M @ lab) / np.maximum(area, 1)[:, None]

    has_bg = area.max() > C.BACKGROUND_FRAC * total
    if has_bg:
        pix = lab[M[area.argmax()] > 0]
    else:
        h, w = sm.shape[1:]
        ring = np.ones((h, w), bool)
        ring[h // 12:-(h // 12), w // 12:-(w // 12)] = False
        pix = lab[ring.reshape(-1)]
    t = np.median(pix, axis=0)
    chroma = np.hypot(mean[:, 1] - t[1], mean[:, 2] - t[2])
    ratio = mean[:, 0] / max(float(t[0]), 1.0)

    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    G = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 8
    edge = np.zeros(n, np.float32)
    for k in range(n):
        m8 = masks[k].astype(np.uint8)
        b = (m8 > 0) & (cv2.erode(m8, _K3) == 0)
        edge[k] = G[b].mean() if b.any() else 0.0

    # ---- 2) Noise / Background / Edges / Depth / Shadow / Glare ----
    reasons[area < C.MIN_AREA_FRAC * total] = "too small"
    reasons[(reasons == "") & (area > C.BACKGROUND_FRAC * total)] = "background"

    # If more than 2% of the mask touches the image border, it's a background artifact.
    h_sm, w_sm = sm.shape[1], sm.shape[2]
    border = np.zeros((h_sm, w_sm), dtype=np.float32)
    b = 2
    border[:b, :] = 1; border[-b:, :] = 1
    border[:, :b] = 1; border[:, -b:] = 1
    touch_edge = M @ border.reshape(-1)
    reasons[(reasons == "") & (touch_edge > 0.02 * area)] = "touches edge"

    # Depth: reject things below the table plane (floor, chair, furniture outside the table)
    if C.USE_DEPTH_FILTER and depth is not None:
        bg_idx = int(area.argmax()) if has_bg else None
        _depth_reject(depth, masks, reasons, bg_idx, touch_edge > 0)

    sm8 = sm.astype(np.uint8)
    cand = np.where(reasons == "")[0]
    for j in cand:
        if chroma[j] >= C.ILLUM_CHROMA_TOL or edge[j] >= C.ILLUM_SOFT_EDGE:
            continue
        if ratio[j] > C.GLARE_RATIO:
            reasons[j] = "glare"
        elif ratio[j] < C.SHADOW_RATIO and any(area[i] > area[j] and i != j and _touch(sm8[j], sm8[i]) >= C.TOUCH_MIN for i in cand):
            reasons[j] = "shadow"

    idx = np.where(reasons == "")[0]
    if len(idx) == 0:
        return [], reasons

    # ---- 3) Merged groups / duplicates / parts ----
    idx = idx[np.argsort(-area[idx])]
    Mi, a, S = M[idx], area[idx], (M @ lab)[idx]
    B = Mi > 0.5
    inter = Mi @ Mi.T
    iou = inter / np.maximum(a[:, None] + a[None, :] - inter, 1e-6)
    cont = inter / np.maximum(a[None, :], 1e-6)
    alive = np.ones(len(idx), bool)
    why = np.full(len(idx), "", dtype="U32")

    for i in range(len(idx)):
        if not alive[i]: continue
        later = np.arange(i + 1, len(idx))
        later = later[alive[later]]
        inside = later[cont[i, later] > C.NEST_FRAC]
        cand_parts = inside[(a[inside] <= 0.9 * a[i]) & (a[inside] >= C.GROUP_MIN_CHILD * a[i])]
        parts, union = [], np.zeros(B.shape[1], bool)
        for j in cand_parts:
            if (B[j] & union).sum() <= C.GROUP_MAX_OVERLAP * a[j]:
                parts.append(j)
                union |= B[j]
        if len(parts) >= 2 and union.sum() >= C.GROUP_COVER * a[i]:
            alive[i], why[i] = False, "merged group"
            dups = np.setdiff1d(later[iou[i, later] > C.DUP_IOU], parts)
            alive[dups], why[dups] = False, "merged group (copy)"
            continue
        dup = later[iou[i, later] > C.DUP_IOU]
        alive[dup], why[dup] = False, "duplicate"
        kids = inside[alive[inside]]
        if len(kids):
            mk = S[kids] / np.maximum(a[kids], 1)[:, None]
            mr = (S[i] - S[kids]) / np.maximum(a[i] - a[kids], 1)[:, None]
            d_lab = np.linalg.norm(mk - mr, axis=1)
            d_ab = np.hypot(mk[:, 1] - mr[:, 1], mk[:, 2] - mr[:, 2])
            distinct = ((d_lab > C.NEST_COLOR_DIFF) & (a[kids] >= C.GROUP_MIN_CHILD * a[i]) & ((d_ab > C.NEST_AB_DIFF) | (a[kids] >= C.NEST_BIG_FRAC * a[i])))
            kids = kids[~distinct]
        alive[kids], why[kids] = False, "part of #%d" % idx[i]

    reasons[idx] = why
    keep = [int(k) for k in idx[alive]][:C.MAX_OBJECTS]

    # ---- 4) MERGE: glue masks that really touch (e.g. headphones = band + two cups) ----
    # Needs >= MERGE_MIN_CONTACT px of contact (was: any single px) and the union is closed
    # so it stays one connected blob.
    out = {k: masks[k].copy() for k in keep}
    changed = True
    while changed:
        changed = False
        keys = list(out.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                contact = int((cv2.dilate(out[k1].astype(np.uint8), _K5) & out[k2].astype(np.uint8)).sum())
                if contact >= C.MERGE_MIN_CONTACT:
                    u = (out[k1] | out[k2]).astype(np.uint8)
                    out[k1] = cv2.morphologyEx(u, cv2.MORPH_CLOSE, _K5).astype(bool)
                    del out[k2]
                    changed = True
                    break
            if changed: break

    return list(out.values()), reasons


def split_mask(m):
    """Split a mask into separate objects when it consists of pieces that are far apart
    (> ~SPLIT_LINK_PX). Prevents clean_mask from silently throwing away every piece but
    the biggest one."""
    u = m.astype(np.uint8)
    k = C.SPLIT_LINK_PX | 1
    link = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    n, lbl = cv2.connectedComponents(cv2.dilate(u, link))
    if n <= 2:
        return [m]
    parts = [(m & (lbl == i)) for i in range(1, n)]
    sizes = np.array([int(p.sum()) for p in parts])
    ok = (sizes >= C.MIN_AREA_FRAC * m.size) & (sizes >= 0.05 * sizes.max())
    return [p for p, good in zip(parts, ok) if good] or [m]


def clean_mask(m):
    u = m.astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(u)
    if n > 2:
        u = (lbl == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cnts, hier = cv2.findContours(u, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        limit = C.HOLE_MAX_FRAC * u.sum()
        for c, hh in zip(cnts, hier[0]):
            if hh[3] >= 0 and cv2.contourArea(c) < limit:
                cv2.drawContours(u, [c], -1, 1, cv2.FILLED)
    if C.SMOOTH_SIGMA > 0:
        u = (cv2.GaussianBlur(u.astype(np.float32), (0, 0), C.SMOOTH_SIGMA) > 0.5).astype(np.uint8)
    return u.astype(bool)


def assign_ids(objs, prev, next_id):
    s = C.FILTER_STRIDE
    for o in objs:
        o["small"] = o["mask"][::s, ::s].reshape(-1).astype(np.float32)
    if prev and objs:
        A = np.stack([o["small"] for o in objs])
        B = np.stack([p["small"] for p in prev])
        inter = A @ B.T
        iou = inter / (A.sum(1)[:, None] + B.sum(1)[None, :] - inter + 1e-6)
        used = set()
        for i, j in sorted(np.ndindex(*iou.shape), key=lambda ij: -iou[ij]):
            if iou[i, j] < 0.3: break
            if "id" not in objs[i] and j not in used:
                objs[i]["id"] = prev[j]["id"]
                used.add(j)
    for o in objs:
        if "id" not in o:
            o["id"] = next_id
            next_id += 1
    return next_id