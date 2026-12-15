# -*- coding: utf-8 -*-
"""Line/feature output contract router (`contract_dispatch.py`).

Decouples NB3 return background verification from line extraction so that:
  * Native transparent RGBA returns (`contract='rgba'` or `'auto'`) pass directly without
    being misrouted through `supported_line(alpha > 235)` and losing pale central strokes
    (`mouth_closed ambiguous line` crash fix).
  * Pure `#FFFFFF` backdrop returns (`contract='white'`) use linear ink-prior projection
    with orthogonal residual diagnostics (`white_inverse`).
  * Bare-face overdraw returns (`contract='face'` or `'auto'`) route to `supported_line`
    only after verifying opaque skin exterior agreement (`q75_reference_error <= 18`).

Note: A successful contract extraction only certifies background contract & geometric bbox
plausibility; halo/pink-wash, centerline continuity, and tip taper still require 400% review.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import cv2
import numpy as np

from p1_core_ops import alpha_bbox
from feature_guard import supported_line


def white_inverse(im0: np.ndarray, ink: Sequence[float]) -> Tuple[np.ndarray, Dict]:
    """Linear projection on a verified `#FFFFFF` background given an ink RGB prior."""
    rgb = im0[:, :, :3].astype(np.float64)
    ink_arr = np.asarray(ink, np.float64)[:3]
    d = ink_arr - 255.0
    denom = float(d @ d)
    if denom < 1.0:
        raise ValueError("white foreground not identifiable from #FFFFFF background")
    a = np.clip(((rgb - 255.0) @ d) / denom, 0.0, 1.0)
    resid = np.linalg.norm(rgb - (255.0 + a[:, :, None] * d), axis=2)
    out = np.zeros((im0.shape[0], im0.shape[1], 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(np.rint(ink_arr), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    return out, {"p95_orthogonal_residual": float(np.percentile(resid, 95))}


def route_line_contract(
    draw: np.ndarray,
    base: np.ndarray,
    anchor: np.ndarray,
    role: str = "mouth_closed",
    contract: str = "auto",
    ink: Optional[Sequence[float]] = None,
    box: Optional[Sequence[int]] = None,
) -> Tuple[Optional[np.ndarray], Dict]:
    """Route a macro or full-canvas feature candidate (`mouth_closed`, `eye_closed_*`, `eye_smile_*`).

    Parameters
    ----------
    draw : uint8 [H, W, 4]
        Candidate image (either macro crop or full canvas matching `base` and `anchor`).
    base : uint8 [H, W, 4]
        Clean bare-face reference in the same coordinate frame as `draw`.
    anchor : bool/uint8 [H, W]
        Expected feature support mask in the same coordinate frame.
    role : str
        Target role (`mouth_closed`, `eye_closed_R`, `eye_smile_R`, etc.).
    contract : str
        `'auto'`, `'rgba'`, `'face'`, or `'white'`.
    ink : optional RGB sequence
        Prior ink RGB required when `contract == 'white'`.
    box : optional `[x0, y0, x1, y1]`
        If `draw`, `base`, and `anchor` are full-canvas arrays, restrict inspection to `box`
        and paste the extracted result back onto a full-canvas array.
    """
    if draw.shape != base.shape or draw.shape[:2] != anchor.shape[:2]:
        raise ValueError(f"unregistered shape: draw={draw.shape}, base={base.shape}, anchor={anchor.shape}")

    if box is not None:
        x0, y0, x1, y1 = [int(v) for v in box]
        sub_line, info = route_line_contract(
            draw[y0:y1, x0:x1],
            base[y0:y1, x0:x1],
            anchor[y0:y1, x0:x1],
            role=role,
            contract=contract,
            ink=ink,
            box=None,
        )
        if sub_line is None:
            return None, info
        full_out = np.zeros_like(base)
        full_out[y0:y1, x0:x1] = sub_line
        if "bbox" in info and info["bbox"] is not None:
            bx0, by0, bx1, by1 = info["bbox"]
            info = dict(info, bbox=[x0 + bx0, y0 + by0, x0 + bx1, y0 + by1])
        return full_out, info

    h, w = anchor.shape[:2]
    fg_u8 = (np.asarray(anchor) > 0).astype(np.uint8)
    x, y, bw, bh = cv2.boundingRect(fg_u8)
    rows, cols = np.indices((h, w))
    exterior = (
        (rows < y - 0.13 * bw)
        | (rows > y + bh + 0.13 * bw)
        | (cols < x - 0.08 * bw)
        | (cols > x + bw + 0.08 * bw)
    ) & (base[:, :, 3] > 245)
    if not bw or int(exterior.sum()) < max(30, int(0.03 * h * w)):
        return None, {"ok": False, "reason": "insufficient reference support"}

    a = draw[:, :, 3]
    out = draw[exterior]
    diff = np.linalg.norm(out[:, :3].astype(np.float32) - base[exterior, :3].astype(np.float32), axis=1)
    op = float(np.mean(out[:, 3] > 235))
    tr = float(np.mean(out[:, 3] <= 16))
    q = float(np.percentile(diff, 75))
    record: Dict = {
        "transparent_fraction": round(tr, 5),
        "opaque_fraction": round(op, 5),
        "q75_reference_error": round(q, 4),
    }

    m: Optional[np.ndarray] = None
    if tr >= 0.95 and int(a.max()) >= 64:
        if contract not in ("auto", "rgba"):
            return None, {**record, "ok": False, "reason": "unexpected alpha"}
        m = draw.copy()
        m[m[:, :, 3] == 0] = 0
        record["contract"] = "rgba"
        core = m[m[:, :, 3] > 64, :3]
        record["line_rgb"] = np.median(core, axis=0).round(1).tolist() if len(core) else [95.0, 58.0, 58.0]
    elif op >= 0.95 and contract == "white" and ink is not None and float(np.quantile(out[:, :3], 0.005)) >= 253.0:
        try:
            m, stats = white_inverse(draw, ink)
        except ValueError as e:
            return None, {**record, "ok": False, "reason": str(e)}
        record.update(contract="white", line_rgb=[float(v) for v in np.asarray(ink)[:3]], **stats)
    elif op >= 0.95 and q <= 18.0 and contract in ("auto", "face"):
        try:
            m, info = supported_line(draw, base, (0, 0, w, h), fg_u8, role)
            record.update(contract="face", line_rgb=info.get("line_rgb", [95.0, 58.0, 58.0]), extraction=info)
        except ValueError as e:
            return None, {**record, "ok": False, "reason": str(e)}
    else:
        return None, {**record, "ok": False, "reason": "unverified background"}

    bb = alpha_bbox(m, thr=24)
    if bb is None:
        return None, {**record, "ok": False, "reason": "empty extracted stroke"}
    l, t, r, b = bb
    W_line = r - l
    H_line = b - t
    dx = 0.5 * (l + r - 2 * x - bw)
    dy = 0.5 * (t + b - 2 * y - bh)
    is_mouth = (role == "mouth_closed")
    ok = (
        (0.42 * bw <= W_line <= 1.26 * bw)
        and (0 < H_line < (0.48 if is_mouth else 0.69) * W_line)
        and (abs(dx) <= 0.12 * bw)
        and (abs(dy) <= 0.18 * bw)
    )
    return m, {
        **record,
        "ok": bool(ok),
        "bbox": [int(l), int(t), int(r), int(b)],
        "dx": round(float(dx), 3),
        "dy": round(float(dy), 3),
        "review_required": True,
        "review": "manual: halo, centerline continuity and tip taper required",
    }


# Alias compatible with `p1_features/dispatch.py`
route = route_line_contract
