# -*- coding: utf-8 -*-
"""Deterministic image operators for Live2D P1 layer decomposition.

All public operators operate on straight-alpha uint8 RGBA arrays [H, W, 4] at boundaries,
while performing every spatial resampling, affine warp, and alpha compositing step strictly
in premultiplied float32 [0, 1] space to prevent dark/bright fringe halos.

Operators:
  0. Canvas & Palette helpers : normalize_canvas, sample_palette_clusters, color_contamination_mask
  1. Premultiplied geometry   : to_pm, from_pm, pm_resize, pm_warp, pm_over, pm_shift,
                                pm_crop_resize, pm_paste_box, pm_rotate_pivot
  2. Registration             : align_ecc_masked, align_photometric_stack
  3. Pure-interior fusion     : pull_push_fill, blend_pure_interior, soft_clip_under_opaque
  4. Known-bg line extraction : extract_line_on_known_bg
  5. Smooth low-freq fields   : project_alpha_on_known_bg, build_safe_skin_mask,
                                fit_smooth_alpha_field, split_lr_by_line
  6. Component hygiene        : keep_single_main_component, clean_soft,
                                count_enclosed_holes, fill_enclosed_holes
"""
from __future__ import annotations

import math
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


# ============================================================================
# 0. General Helpers, Canvas Normalization & Automatic Palette Clustering
# ============================================================================
def disk(r: int) -> np.ndarray:
    r = int(max(0, r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def r_safe_for(w: int, h: int) -> int:
    """Safe interior erosion radius (~0.4% of short canvas edge, min 3px)."""
    return int(max(3, round(0.004 * min(w, h))))


def luminance(rgb: np.ndarray) -> np.ndarray:
    f = rgb[..., :3].astype(np.float32)
    if rgb.dtype == np.uint8:
        f = f / 255.0
    return f @ _LUMA


def bbox_of(mask: np.ndarray) -> Optional[List[int]]:
    ys = np.nonzero(mask.any(1))[0]
    if len(ys) == 0:
        return None
    xs = np.nonzero(mask.any(0))[0]
    return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]


def alpha_bbox(rgba: np.ndarray, thr: int = 0) -> Optional[List[int]]:
    return bbox_of(rgba[..., 3] > thr)


def _as_rgba(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 4:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        a = np.full(img.shape[:2] + (1,), 255, np.uint8)
        return np.concatenate([img.astype(np.uint8), a], -1)
    raise ValueError(f"Expected HxWx3 or HxWx4 image, got {img.shape}")


def normalize_canvas(
    rgba: np.ndarray,
    target_short_edge: int = 1024,
    scale_num: Optional[int] = None,
    scale_den: Optional[int] = None,
    align_multiple: int = 16,
) -> Tuple[np.ndarray, Dict]:
    """Pad transparent borders to an integer multiple of scale_den and resample in premultiplied space.

    Guarantees exact integer pixel offsets when aligning cropped sub-views (e.g. head crop -> fullbody).
    """
    rgba = _as_rgba(rgba)
    h0, w0 = rgba.shape[:2]
    if scale_num is None or scale_den is None:
        short0 = min(w0, h0)
        if short0 == target_short_edge and (w0 % align_multiple == 0) and (h0 % align_multiple == 0):
            out = rgba.copy()
            out[out[..., 3] == 0] = 0
            return out, {
                "orig_wh": [w0, h0],
                "pad_ltrb": [0, 0, 0, 0],
                "scale_num": 1,
                "scale_den": 1,
                "canvas_wh": [w0, h0],
            }
        from fractions import Fraction
        frac = Fraction(target_short_edge, short0).limit_denominator(16)
        scale_num, scale_den = frac.numerator, frac.denominator

    step = int(np.lcm(scale_den, max(1, align_multiple // math.gcd(align_multiple, scale_num))))
    pw = ((w0 + step - 1) // step) * step - w0
    ph = ((h0 + step - 1) // step) * step - h0
    pad_l = pw // 2
    pad_r = pw - pad_l
    pad_t = 0
    pad_b = ph
    padded = np.zeros((h0 + ph, w0 + pw, 4), np.uint8)
    padded[pad_t:pad_t + h0, pad_l:pad_l + w0] = rgba
    out_w = (w0 + pw) * scale_num // scale_den
    out_h = (h0 + ph) * scale_num // scale_den
    interp = cv2.INTER_LANCZOS4 if scale_num >= scale_den else cv2.INTER_AREA
    out = pm_resize(padded, out_w, out_h, interp=interp)
    return out, {
        "orig_wh": [w0, h0],
        "pad_ltrb": [pad_l, pad_t, pad_r, pad_b],
        "scale_num": int(scale_num),
        "scale_den": int(scale_den),
        "canvas_wh": [int(out_w), int(out_h)],
    }


def sample_palette_clusters(
    orig_rgba: np.ndarray,
    skin_mask: Optional[np.ndarray] = None,
    hair_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Automatically calibrate character dominant skin and hair RGB vectors from original artwork."""
    rgba = _as_rgba(orig_rgba)
    solid = rgba[..., 3] >= 245
    rgb = rgba[..., :3].astype(np.float32)
    lum = luminance(rgba)
    non_line = solid & (lum > 0.18)

    if skin_mask is not None and (skin_mask & non_line).sum() >= 32:
        skin_rgb = np.median(rgb[skin_mask & non_line], axis=0)
    else:
        # Fallback warm high-luminance heuristic near upper-center region
        h, w = rgba.shape[:2]
        roi = np.zeros((h, w), bool)
        roi[int(0.15 * h):int(0.75 * h), int(0.25 * w):int(0.75 * w)] = True
        cand = roi & non_line & (lum > 0.65) & (rgb[..., 0] >= rgb[..., 2])
        skin_rgb = np.median(rgb[cand], axis=0) if cand.sum() >= 32 else np.array([245.0, 224.0, 212.0], np.float32)

    if hair_mask is not None and (hair_mask & non_line).sum() >= 32:
        hair_rgb = np.median(rgb[hair_mask & non_line], axis=0)
    else:
        h, w = rgba.shape[:2]
        roi = np.zeros((h, w), bool)
        roi[int(0.03 * h):int(0.45 * h), int(0.15 * w):int(0.85 * w)] = True
        cand = roi & non_line & (np.linalg.norm(rgb - skin_rgb[None, None, :], axis=-1) > 22.0)
        hair_rgb = np.median(rgb[cand], axis=0) if cand.sum() >= 32 else np.array([120.0, 130.0, 150.0], np.float32)

    return {"skin_rgb": skin_rgb.astype(np.float32), "hair_rgb": hair_rgb.astype(np.float32)}


def color_contamination_mask(
    rgba: np.ndarray,
    own_rgb: Sequence[float],
    foreign_rgb: Sequence[float],
    alpha_thr: int = 64,
    margin: float = 12.0,
) -> np.ndarray:
    """Chroma-plane contamination check (luminance-invariant so normal shadows/AA outlines never false-alarm)."""
    own = np.asarray(own_rgb, np.float32)[:3]
    forn = np.asarray(foreign_rgb, np.float32)[:3]
    own_c = own - own.mean()
    forn_c = forn - forn.mean()
    if float(np.linalg.norm(own_c - forn_c)) < 18.0:
        # Hair and skin share similar hue/chroma (e.g. warm brown/blonde hair); skip chroma gate
        return np.zeros(rgba.shape[:2], bool)
    rgb = rgba[..., :3].astype(np.float32)
    lum = luminance(rgba)
    # Only inspect reasonably opaque, non-black-ink pixels with non-trivial saturation
    pix_c = rgb - rgb.mean(axis=-1, keepdims=True)
    sat = np.linalg.norm(pix_c, axis=-1)
    valid = (rgba[..., 3] > alpha_thr) & (lum > 0.25) & (sat > 8.0)
    d_own = np.linalg.norm(pix_c - own_c[None, None, :], axis=-1)
    d_forn = np.linalg.norm(pix_c - forn_c[None, None, :], axis=-1)
    return valid & ((d_forn + margin) < d_own)


# ============================================================================
# 1. Premultiplied Alpha Geometry
# ============================================================================
def to_pm(rgba: np.ndarray) -> np.ndarray:
    rgba = _as_rgba(rgba) if rgba.dtype == np.uint8 else rgba
    f = rgba.astype(np.float32)
    if rgba.dtype == np.uint8:
        f = f / 255.0
    return np.concatenate([f[..., :3] * f[..., 3:4], f[..., 3:4]], -1)


def pm_clamp(pm: np.ndarray) -> np.ndarray:
    pm[..., 3] = np.clip(pm[..., 3], 0.0, 1.0)
    pm[..., :3] = np.clip(pm[..., :3], 0.0, None)
    pm[..., :3] = np.minimum(pm[..., :3], pm[..., 3:4])
    return pm


def from_pm(pm: np.ndarray) -> np.ndarray:
    p = pm_clamp(pm.copy())
    a = p[..., 3:4]
    rgb = np.where(a > 1e-6, p[..., :3] / np.maximum(a, 1e-6), 0.0)
    out = np.concatenate([np.clip(rgb, 0.0, 1.0), a], -1)
    u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    u8[u8[..., 3] == 0] = 0
    return u8


def pm_resize_pm(pm: np.ndarray, out_w: int, out_h: int, interp: Optional[int] = None) -> np.ndarray:
    h, w = pm.shape[:2]
    if (w, h) == (int(out_w), int(out_h)):
        return pm_clamp(pm.copy())
    if interp is None:
        interp = cv2.INTER_AREA if (out_w * out_h) < (w * h) else cv2.INTER_LANCZOS4
    r = cv2.resize(pm, (int(out_w), int(out_h)), interpolation=interp)
    return pm_clamp(r)


def pm_resize(rgba: np.ndarray, out_w: int, out_h: int, interp: Optional[int] = None) -> np.ndarray:
    return from_pm(pm_resize_pm(to_pm(rgba), out_w, out_h, interp))


def pm_warp(
    rgba: np.ndarray,
    M: np.ndarray,
    out_wh: Optional[Tuple[int, int]] = None,
    flags: int = cv2.INTER_CUBIC,
    inverse_map: bool = False,
) -> np.ndarray:
    pm = to_pm(rgba)
    h, w = pm.shape[:2]
    ow, oh = (w, h) if out_wh is None else (int(out_wh[0]), int(out_wh[1]))
    fl = flags | (cv2.WARP_INVERSE_MAP if inverse_map else 0)
    warped = cv2.warpAffine(
        pm,
        np.asarray(M, np.float32)[:2],
        (ow, oh),
        flags=fl,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    return from_pm(warped)


def pm_rotate_pivot(rgba: np.ndarray, pivot_xy: Tuple[float, float], angle_deg: float) -> np.ndarray:
    M = cv2.getRotationMatrix2D((float(pivot_xy[0]), float(pivot_xy[1])), float(angle_deg), 1.0)
    return pm_warp(rgba, M, flags=cv2.INTER_CUBIC, inverse_map=False)


def pm_over_pm(fg_pm: np.ndarray, bg_pm: np.ndarray) -> np.ndarray:
    return pm_clamp(fg_pm + bg_pm * (1.0 - fg_pm[..., 3:4]))


def pm_over(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    return from_pm(pm_over_pm(to_pm(fg), to_pm(bg)))


def pm_shift(rgba: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(rgba)
    h, w = rgba.shape[:2]
    dx, dy = int(dx), int(dy)
    xs0, xd0 = max(0, -dx), max(0, dx)
    ys0, yd0 = max(0, -dy), max(0, dy)
    ww, hh = w - abs(dx), h - abs(dy)
    if ww > 0 and hh > 0:
        out[yd0:yd0 + hh, xd0:xd0 + ww] = rgba[ys0:ys0 + hh, xs0:xs0 + ww]
    return out


def pm_crop_resize(
    rgba: np.ndarray,
    box: Sequence[int],
    out_wh: Tuple[int, int],
    interp: Optional[int] = None,
) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = rgba.shape[:2]
    crop = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = _as_rgba(rgba)[sy0:sy1, sx0:sx1]
    ow, oh = int(out_wh[0]), int(out_wh[1])
    if interp is None:
        interp = cv2.INTER_LANCZOS4 if ow * oh > crop.shape[0] * crop.shape[1] else cv2.INTER_AREA
    return pm_resize(crop, ow, oh, interp)


def pm_paste_box(rgba_macro: np.ndarray, box: Sequence[int], canvas_wh: Tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in box]
    W, H = int(canvas_wh[0]), int(canvas_wh[1])
    small = pm_resize(_as_rgba(rgba_macro), x1 - x0, y1 - y0, cv2.INTER_AREA)
    canvas = np.zeros((H, W, 4), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0:sy1, sx0:sx1] = small[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    canvas[canvas[..., 3] == 0] = 0
    return canvas


# ============================================================================
# 2. Masked ECC & Same-Background Photometric Registration
# ============================================================================
_MOTIONS = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
}


def _ecc_feature(img: np.ndarray, feature: str, sigma: float) -> np.ndarray:
    rgba = _as_rgba(img)
    if feature == "alpha":
        f = rgba[..., 3].astype(np.float32) / 255.0
    elif feature in ("grad", "gray"):
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        lum = luminance(rgba) * a[..., 0] + (1.0 - a[..., 0])
        if feature == "gray":
            f = lum
        else:
            g = cv2.GaussianBlur(lum, (0, 0), max(0.8, sigma * 0.5))
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            f = np.sqrt(gx * gx + gy * gy)
            f = f / max(1e-6, float(np.percentile(f, 99.5)))
    else:
        raise ValueError(feature)
    if sigma > 0:
        f = cv2.GaussianBlur(f, (0, 0), sigma)
    return f.astype(np.float32)


def align_ecc_masked(
    src: np.ndarray,
    ref: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    feature: str = "alpha",
    motion: str = "affine",
    blur_sigma: float = 2.0,
    iters: int = 300,
    eps: float = 1e-6,
    cc_min: float = 0.5,
    max_shift_px: Optional[float] = None,
    max_scale_dev: float = 0.08,
    gauss_filt_size: int = 5,
    init: Optional[np.ndarray] = None,
    warp_flags: int = cv2.INTER_CUBIC,
):
    if src.shape[:2] != ref.shape[:2]:
        raise ValueError("align_ecc_masked: src and ref must have identical dimensions")
    h, w = ref.shape[:2]
    if max_shift_px is None:
        max_shift_px = 0.05 * max(h, w)
    tmpl = _ecc_feature(ref, feature, blur_sigma)
    inp = _ecc_feature(src, feature, blur_sigma)
    M = np.eye(2, 3, dtype=np.float32) if init is None else np.asarray(init, np.float32)[:2].copy()
    mask = None if roi_mask is None else (np.asarray(roi_mask) > 0).astype(np.uint8)
    info: Dict = {"motion": motion, "feature": feature, "fallback": False, "warning": None}
    try:
        cc, M = cv2.findTransformECC(
            tmpl,
            inp,
            M,
            _MOTIONS[motion],
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(iters), float(eps)),
            mask,
            int(gauss_filt_size),
        )
        cc = float(cc)
    except cv2.error as e:
        cc = -1.0
        info["warning"] = f"ECC failed: {str(e).splitlines()[-1][:160]}"
    shift = float(np.hypot(M[0, 2], M[1, 2]))
    sv = np.linalg.svd(M[:, :2].astype(np.float64), compute_uv=False)
    scale_dev = float(np.max(np.abs(sv - 1.0)))
    bad = []
    if cc < cc_min:
        bad.append(f"cc={cc:.3f}<{cc_min}")
    if shift > max_shift_px:
        bad.append(f"shift={shift:.1f}px>{max_shift_px:.1f}")
    if scale_dev > max_scale_dev:
        bad.append(f"scale_dev={scale_dev:.3f}>{max_scale_dev}")
    if bad:
        info["fallback"] = True
        info["warning"] = (info["warning"] + "; " if info["warning"] else "") + "fallback identity: " + ", ".join(bad)
        M = np.eye(2, 3, dtype=np.float32)
    info.update(cc=cc, shift_px=shift, scale_dev=scale_dev, M=M.tolist())
    warped = pm_warp(src, M, (w, h), flags=warp_flags, inverse_map=True)
    return warped, M, info


def align_photometric_stack(
    cand_rgba: np.ndarray,
    bg_rgba: np.ndarray,
    orig_rgba: np.ndarray,
    roi_mask: np.ndarray,
    fg_rgba: Optional[np.ndarray] = None,
    clip_mask_alpha: Optional[np.ndarray] = None,
    search_radius_px: int = 6,
) -> Tuple[np.ndarray, Dict]:
    """Subpixel translation registration on true composited background with strict MSE non-degradation gate.

    Prevents fine line layers (eyelashes, lips, brows) from being pulled onto nearby hair strokes.
    Rejects any shift whose unoccluded RGB MSE against `orig_rgba` is not strictly lower than (0, 0).
    """
    bb = bbox_of(roi_mask)
    if bb is None:
        return cand_rgba.copy(), {"dx": 0.0, "dy": 0.0, "mse_keep": 0.0, "mse": 0.0, "src": "empty_roi"}
    pad = search_radius_px + 8
    H, W = orig_rgba.shape[:2]
    x0, y0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
    x1, y1 = min(W, bb[2] + pad), min(H, bb[3] + pad)

    P_cand = to_pm(cand_rgba)[y0:y1, x0:x1]
    P_bg = to_pm(bg_rgba)[y0:y1, x0:x1]
    P_orig = to_pm(orig_rgba)[y0:y1, x0:x1]
    P_fg = None if fg_rgba is None else to_pm(fg_rgba)[y0:y1, x0:x1]
    clip_a = None if clip_mask_alpha is None else (clip_mask_alpha[y0:y1, x0:x1].astype(np.float32) / (255.0 if clip_mask_alpha.dtype == np.uint8 else 1.0))[..., None]
    roi = roi_mask[y0:y1, x0:x1] & (orig_rgba[y0:y1, x0:x1, 3] >= 245)
    if not roi.any():
        return cand_rgba.copy(), {"dx": 0.0, "dy": 0.0, "mse_keep": 0.0, "mse": 0.0, "src": "empty_roi"}

    ch, cw = P_cand.shape[:2]

    def _shift_p(dx: float, dy: float) -> np.ndarray:
        if dx == 0.0 and dy == 0.0:
            return P_cand
        M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        s = cv2.warpAffine(P_cand, M, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return pm_clamp(s)

    def _eval_mse(dx: float, dy: float) -> float:
        L = _shift_p(dx, dy)
        if clip_a is not None:
            L = L * clip_a
        comp = L + P_bg * (1.0 - L[..., 3:4])
        if P_fg is not None:
            comp = P_fg + comp * (1.0 - P_fg[..., 3:4])
        diff = (comp[..., :3] - P_orig[..., :3])[roi] * 255.0
        return float((diff * diff).mean())

    m0 = _eval_mse(0.0, 0.0)
    best = (m0, 0.0, 0.0, "keep")
    R = int(search_radius_px)
    grid = {(dx, dy): _eval_mse(float(dx), float(dy)) for dy in range(-R, R + 1) for dx in range(-R, R + 1)}
    gx, gy = min(grid, key=grid.get)
    bx, by, bm = float(gx), float(gy), grid[(gx, gy)]
    for step in (0.5, 0.25):
        loc = [(_eval_mse(bx + i * step, by + j * step), bx + i * step, by + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        bm, bx, by = min(loc)
    if bm < best[0] - 1e-4:
        best = (bm, bx, by, "photometric_subpx")

    dx_b, dy_b = best[1], best[2]
    if dx_b == 0.0 and dy_b == 0.0:
        aligned = cand_rgba.copy()
    else:
        M_full = np.float32([[1.0, 0.0, dx_b], [0.0, 1.0, dy_b]])
        aligned = pm_warp(cand_rgba, M_full, (W, H), flags=cv2.INTER_CUBIC, inverse_map=False)
    return aligned, {"mse_keep": round(m0, 4), "mse": round(best[0], 4), "dx": round(dx_b, 3), "dy": round(dy_b, 3), "src": best[3]}


# ============================================================================
# 3. Pure-Interior Restoration, Pull-Push Harmonization & Opaque-Core Soft Clip
# ============================================================================
def pull_push_fill(values: np.ndarray, weights: np.ndarray, smooth_sigma: float = 0.0) -> np.ndarray:
    v = values.astype(np.float32)
    if v.ndim == 2:
        v = v[..., None]
    wt = np.clip(weights.astype(np.float32), 0.0, None)
    if wt.sum() <= 0:
        return np.zeros_like(values, np.float32)
    pyr_v, pyr_w = [v * wt[..., None]], [wt]
    while min(pyr_w[-1].shape[:2]) > 2:
        hh, ww = pyr_w[-1].shape[:2]
        nh, nw = (hh + 1) // 2, (ww + 1) // 2
        pv = cv2.resize(pyr_v[-1], (nw, nh), interpolation=cv2.INTER_AREA)
        pw = cv2.resize(pyr_w[-1], (nw, nh), interpolation=cv2.INTER_AREA)
        if pv.ndim == 2:
            pv = pv[..., None]
        pyr_v.append(pv * 4.0)
        pyr_w.append(pw * 4.0)
    est = pyr_v[-1] / np.maximum(pyr_w[-1][..., None], 1e-8)
    gw = pyr_w[-1][..., None]
    if (gw <= 0).any():
        tot = pyr_v[-1].sum((0, 1)) / max(1e-8, float(pyr_w[-1].sum()))
        est = np.where(gw > 0, est, tot[None, None, :])
    for lv in range(len(pyr_v) - 2, -1, -1):
        hh, ww = pyr_w[lv].shape[:2]
        up = cv2.resize(est, (ww, hh), interpolation=cv2.INTER_LINEAR)
        if up.ndim == 2:
            up = up[..., None]
        wl = pyr_w[lv][..., None]
        a = np.clip(wl, 0.0, 1.0)
        cur = pyr_v[lv] / np.maximum(wl, 1e-8)
        est = a * cur + (1.0 - a) * up
    if smooth_sigma > 0:
        est = cv2.GaussianBlur(est, (0, 0), smooth_sigma)
        if est.ndim == 2:
            est = est[..., None]
    return est if values.ndim == 3 else est[..., 0]


def blend_pure_interior(
    nb3_rgba: np.ndarray,
    orig_rgba: np.ndarray,
    forbid_mask: Optional[np.ndarray] = None,
    r_safe: Optional[int] = None,
    w_band: float = 8.0,
    self_thr: int = 250,
    harmonize: bool = True,
    lowfreq_sigma: float = 6.0,
    max_components: int = 1,
    cleanup: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """Restore original artwork sharpness strictly inside eroded pure-material interiors,
    using NB3 redraw for all boundaries, anti-aliased edges, and occluded completions.
    """
    nb3 = _as_rgba(nb3_rgba)
    orig = _as_rgba(orig_rgba)
    H, W = orig.shape[:2]
    if r_safe is None:
        r_safe = r_safe_for(W, H)

    m_self = (nb3[..., 3] >= self_thr) & (orig[..., 3] >= self_thr)
    m_pure = cv2.erode(m_self.astype(np.uint8), disk(r_safe)).astype(bool)
    if forbid_mask is not None:
        f_dil = cv2.dilate((np.asarray(forbid_mask) > 0).astype(np.uint8), disk(r_safe)).astype(bool)
        m_pure &= ~f_dil

    if not m_pure.any():
        out = keep_single_main_component(nb3, max_components=max_components) if cleanup else nb3.copy()
        return out, {"pure_px": 0, "w": np.zeros((H, W), np.float32)}

    dist = ndi.distance_transform_edt(m_pure).astype(np.float32)
    w = 0.5 * (1.0 - np.cos(np.pi * np.clip(dist / max(1.0, float(w_band)), 0.0, 1.0)))

    p_orig = to_pm(orig)
    p_nb3 = to_pm(nb3)

    if harmonize:
        ring = (w > 0.05) & (w < 0.95) & (luminance(orig) > 0.22) & (luminance(nb3) > 0.22)
        diff_rgb = (orig[..., :3].astype(np.float32) - nb3[..., :3].astype(np.float32)) / 255.0
        not_outlier = np.linalg.norm(diff_rgb, axis=-1) < 0.20
        samp_w = (ring & not_outlier).astype(np.float32)
        if samp_w.sum() >= 16:
            delta = pull_push_fill(diff_rgb, samp_w, smooth_sigma=lowfreq_sigma)
            nb3_straight = np.clip(nb3[..., :3].astype(np.float32) / 255.0 + delta, 0.0, 1.0)
            a_nb3 = p_nb3[..., 3:4]
            p_nb3 = pm_clamp(np.concatenate([nb3_straight * a_nb3, a_nb3], -1))

    p_mix = pm_clamp(w[..., None] * p_orig + (1.0 - w[..., None]) * p_nb3)
    out = from_pm(p_mix)
    if cleanup:
        out = keep_single_main_component(out, max_components=max_components)
    return out, {"pure_px": int(m_pure.sum()), "w": w}


def soft_clip_under_opaque(
    lower_rgba: np.ndarray,
    upper_rgba: np.ndarray,
    keep_overlap_px: float = 0.0,
    aa_band_px: float = 3.0,
    opaque_thr: int = 250,
) -> np.ndarray:
    """Trim hidden overlap of `lower_rgba` strictly inside the opaque core (alpha >= 250) of `upper_rgba`
    with a smooth cosine taper, avoiding 1-bit staircase edges on texture atlases and zero front gap.
    """
    core = upper_rgba[..., 3] >= opaque_thr
    if not core.any():
        return lower_rgba.copy()
    d_in = ndi.distance_transform_edt(core).astype(np.float32)
    # Start attenuating only after `keep_overlap_px + 0.5` inside the solid opaque core
    t = np.clip((d_in - (float(keep_overlap_px) + 0.5)) / max(0.5, float(aa_band_px)), 0.0, 1.0)
    atten = 0.5 * (1.0 + np.cos(np.pi * t))
    pm = to_pm(lower_rgba)
    pm *= atten[..., None]
    return from_pm(pm)


# ============================================================================
# 4. Line Extraction on Known Clean Background
# ============================================================================
def extract_line_on_known_bg(
    drawn_rgba: np.ndarray,
    clean_bg_rgba: np.ndarray,
    target_box: Sequence[int],
    alpha_floor: float = 0.04,
    max_components: int = 1,
) -> Tuple[np.ndarray, Dict]:
    """Extract expression line art (closed eye, smile arc, closed mouth) drawn onto a known clean face."""
    I = _as_rgba(drawn_rgba).astype(np.float32) / 255.0
    B = _as_rgba(clean_bg_rgba).astype(np.float32) / 255.0
    H, W = B.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in target_box]

    roi = np.zeros((H, W), bool)
    roi[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    far = (~cv2.dilate(roi.astype(np.uint8), disk(10)).astype(bool)) & (B[..., 3] > 0.95) & (I[..., 3] > 0.95)
    if far.sum() >= 32:
        bias = np.median(I[..., :3][far] - B[..., :3][far], axis=0)
    else:
        bias = np.zeros(3, np.float32)
    Ic = np.clip(I[..., :3] - bias[None, None, :], 0.0, 1.0)

    diff = Ic - B[..., :3]
    mag = np.linalg.norm(diff, axis=-1) * roi
    if mag.max() < 1e-3:
        return np.zeros((H, W, 4), np.uint8), {"line_rgb": [0, 0, 0], "px": 0}
    thr_top = float(np.percentile(mag[roi], 99.5))
    core_pts = roi & (mag >= max(thr_top, 0.05))
    c_line = np.median(Ic[core_pts], axis=0) if core_pts.any() else np.array([0.22, 0.14, 0.14], np.float32)

    v = c_line[None, None, :] - B[..., :3]
    v2 = np.maximum((v * v).sum(-1), 1e-4)
    alpha = np.clip(((Ic - B[..., :3]) * v).sum(-1) / v2, 0.0, 1.0) * roi
    alpha[alpha < alpha_floor] = 0.0

    # Unmix true stroke RGB where alpha > 0.25, smoothly fall back to c_line on faint anti-aliased fringe
    a_safe = np.maximum(alpha[..., None], 1e-3)
    c_unmix = np.clip((Ic - (1.0 - alpha[..., None]) * B[..., :3]) / a_safe, 0.0, 1.0)
    w_unmix = np.clip((alpha[..., None] - 0.15) / 0.25, 0.0, 1.0)
    rgb = w_unmix * c_unmix + (1.0 - w_unmix) * c_line[None, None, :]

    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    out = keep_single_main_component(out, max_components=max_components)
    return out, {"line_rgb": (c_line * 255.0).round(1).tolist(), "px": int((out[..., 3] > 0).sum())}


# ============================================================================
# 5. Global Smooth Field Solver for Translucent Shading (Blush / HairShadow)
# ============================================================================
def project_alpha_on_known_bg(
    orig_rgba: np.ndarray,
    clean_bg_rgba: np.ndarray,
    overlay_rgb: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    O = _as_rgba(orig_rgba)[..., :3].astype(np.float32) / 255.0
    B = _as_rgba(clean_bg_rgba)[..., :3].astype(np.float32) / 255.0
    C = np.asarray(overlay_rgb, np.float32)[:3]
    if C.max() > 1.0:
        C = C / 255.0
    v = C[None, None, :] - B
    v2 = np.maximum((v * v).sum(-1), 1e-4)
    a_raw = np.clip(((O - B) * v).sum(-1) / v2, 0.0, 1.0)
    ortho = np.linalg.norm((O - B) - a_raw[..., None] * v, axis=-1)
    return a_raw, ortho


def build_safe_skin_mask(
    face_rgba: np.ndarray,
    orig_rgba: np.ndarray,
    forbid_features_mask: np.ndarray,
    ortho_residual: Optional[np.ndarray] = None,
    r_feature: int = 9,
    r_border: int = 4,
    ortho_max: float = 0.06,
) -> np.ndarray:
    skin = (face_rgba[..., 3] >= 250) & (orig_rgba[..., 3] >= 250) & (luminance(orig_rgba) > 0.40)
    skin = cv2.erode(skin.astype(np.uint8), disk(r_border)).astype(bool)
    forb = cv2.dilate((np.asarray(forbid_features_mask) > 0).astype(np.uint8), disk(r_feature)).astype(bool)
    safe = skin & (~forb)
    if ortho_residual is not None:
        anom = cv2.dilate((ortho_residual > ortho_max).astype(np.uint8), disk(3)).astype(bool)
        safe &= (~anom)
    return safe


def _diff_ops(gh: int, gw: int):
    import scipy.sparse as sp
    idx = np.arange(gh * gw).reshape(gh, gw)
    rx = sp.coo_matrix(
        (
            np.r_[-np.ones(gh * (gw - 1)), np.ones(gh * (gw - 1))],
            (
                np.r_[np.arange(gh * (gw - 1)), np.arange(gh * (gw - 1))],
                np.r_[idx[:, :-1].ravel(), idx[:, 1:].ravel()],
            ),
        ),
        shape=(gh * (gw - 1), gh * gw),
    ).tocsr()
    ry = sp.coo_matrix(
        (
            np.r_[-np.ones((gh - 1) * gw), np.ones((gh - 1) * gw)],
            (
                np.r_[np.arange((gh - 1) * gw), np.arange((gh - 1) * gw)],
                np.r_[idx[:-1, :].ravel(), idx[1:, :].ravel()],
            ),
        ),
        shape=((gh - 1) * gw, gh * gw),
    ).tocsr()
    return rx, ry


def fit_smooth_alpha_field(
    a_obs: np.ndarray,
    safe_mask: np.ndarray,
    color_rgb: Sequence[float],
    anchor_mask: Optional[np.ndarray] = None,
    support: Optional[np.ndarray] = None,
    box: Optional[Sequence[int]] = None,
    ds: int = 2,
    wz: float = 20.0,
    lam2: float = 180.0,
    lam1: float = 8.0,
    lam0: float = 0.05,
) -> Tuple[np.ndarray, Dict]:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    H, W = a_obs.shape
    safe = np.asarray(safe_mask, bool).copy()
    anchor = np.zeros((H, W), bool) if anchor_mask is None else np.asarray(anchor_mask, bool)
    safe &= ~anchor
    if box is None:
        bb = bbox_of(safe | anchor)
        if bb is None:
            return np.zeros((H, W, 4), np.uint8), {"empty": True}
        pad = max(32, int(0.1 * max(bb[2] - bb[0], bb[3] - bb[1])))
        box = [max(0, bb[0] - pad), max(0, bb[1] - pad), min(W, bb[2] + pad), min(H, bb[3] + pad)]
    x0, y0, x1, y1 = [int(v) for v in box]
    gh, gw = max(4, (y1 - y0) // ds), max(4, (x1 - x0) // ds)
    y1, x1 = y0 + gh * ds, x0 + gw * ds

    def pool(v):
        return v[y0:y1, x0:x1].reshape(gh, ds, gw, ds).mean((1, 3))

    wd = pool(safe.astype(np.float32))
    dd = pool(np.where(safe, a_obs, 0).astype(np.float32)) / np.maximum(wd, 1e-6)
    wzg = pool(anchor.astype(np.float32)) * wz
    Gx, Gy = _diff_ops(gh, gw)
    Lp = (Gy.T @ Gy + Gx.T @ Gx).tocsr()
    s2 = float(ds * ds)
    A = sp.diags((wd * s2 + wzg * s2).ravel() + lam0) + lam2 * (Lp.T @ Lp) + lam1 * Lp
    b = (wd * s2 * dd).ravel()
    ag = spl.spsolve(A.tocsc(), b).reshape(gh, gw).astype(np.float32)

    a_fit = np.zeros((H, W), np.float32)
    a_fit[y0:y1, x0:x1] = cv2.resize(ag, (gw * ds, gh * ds), interpolation=cv2.INTER_CUBIC)
    a_fit = np.clip(a_fit, 0.0, 1.0)
    if support is not None:
        a_fit *= np.clip(np.asarray(support, np.float32), 0.0, 1.0)
    col = np.asarray(color_rgb, np.float32)[:3]
    if col.max() <= 1.0:
        col = col * 255.0
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = np.round(np.clip(col, 0, 255)).astype(np.uint8)[None, None, :]
    out[..., 3] = np.round(a_fit * 255.0).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out, {"box": [x0, y0, x1, y1], "grid": [gh, gw], "n_safe": int(safe.sum())}


def split_lr_by_line(rgba: np.ndarray, point_xy: Sequence[float], tilt_deg: float = 0.0, gap_px: float = 4.0):
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w)).astype(np.float32)
    t = math.radians(tilt_deg)
    nx, ny = math.cos(t), -math.sin(t)
    s = (xx - point_xy[0]) * nx + (yy - point_xy[1]) * ny
    R = rgba.copy()
    L = rgba.copy()
    R[s > -gap_px / 2.0] = 0
    L[s < gap_px / 2.0] = 0
    return R, L


# ============================================================================
# 6. Component Hygiene & Enclosed Hole Inspection
# ============================================================================
def clean_soft(role: str, rgba: np.ndarray) -> None:
    """Drop <24px detached micro-specks on soft low-frequency shading masks in place."""
    if role in ("hair_shadow", "cheek_blush", "eye_open_shading_R", "eye_open_shading_L"):
        _, labels, stats, _ = cv2.connectedComponentsWithStats((rgba[..., 3] > 0).astype(np.uint8))
        rgba[(stats[:, cv2.CC_STAT_AREA] < 24)[labels]] = 0


def keep_single_main_component(
    rgba: np.ndarray,
    max_components: int = 1,
    alpha_seed_thr: int = 8,
    dilate_px: int = 2,
    hard_floor: int = 3,
) -> np.ndarray:
    out = _as_rgba(rgba).copy()
    out[out[..., 3] <= hard_floor] = 0
    seed = (out[..., 3] > alpha_seed_thr).astype(np.uint8)
    ncc, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    if ncc <= 1:
        out[:] = 0
        return out
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = 1 + np.argsort(areas)[::-1][:max_components]
    core = np.isin(labels, keep_ids).astype(np.uint8)
    allow = cv2.dilate(core, disk(dilate_px)).astype(bool) if dilate_px > 0 else core.astype(bool)
    out[~allow] = 0
    ncc2, labels2, stats2, _ = cv2.connectedComponentsWithStats((out[..., 3] > 0).astype(np.uint8), connectivity=8)
    if ncc2 - 1 > max_components:
        areas2 = stats2[1:, cv2.CC_STAT_AREA]
        keep2 = 1 + np.argsort(areas2)[::-1][:max_components]
        out[~np.isin(labels2, keep2)] = 0
    out[out[..., 3] == 0] = 0
    return out


def count_enclosed_holes(rgba: np.ndarray, alpha_thr: int = 128, min_hole_area: int = 4) -> Tuple[int, np.ndarray]:
    """Count enclosed transparent holes inside a solid layer silhouette (e.g. BackHair BH-3 gate)."""
    solid = rgba[..., 3] > alpha_thr
    padded = np.pad(solid, 1, mode="constant", constant_values=False)
    empty = (~padded).astype(np.uint8)
    ncc, labels, stats, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    bg_label = int(labels[0, 0])
    hole_mask = np.zeros_like(padded, bool)
    count = 0
    for lid in range(1, ncc):
        if lid == bg_label:
            continue
        if int(stats[lid, cv2.CC_STAT_AREA]) >= min_hole_area:
            count += 1
            hole_mask |= (labels == lid)
    return count, hole_mask[1:-1, 1:-1]


def fill_enclosed_holes(rgba: np.ndarray, fill_rgb: Optional[Sequence[int]] = None, alpha_thr: int = 128) -> np.ndarray:
    """Fill enclosed interior transparent holes via pull-push color diffusion."""
    n_holes, hmask = count_enclosed_holes(rgba, alpha_thr=alpha_thr, min_hole_area=1)
    if n_holes == 0:
        return rgba.copy()
    out = rgba.copy()
    dil_hole = cv2.dilate(hmask.astype(np.uint8), disk(2)).astype(bool)
    valid = (rgba[..., 3] >= 240) & (~dil_hole)
    if fill_rgb is not None:
        rgb_fill = np.broadcast_to(np.asarray(fill_rgb, np.uint8)[:3], out[..., :3].shape)
    else:
        est = pull_push_fill(rgba[..., :3].astype(np.float32), valid.astype(np.float32), smooth_sigma=2.0)
        rgb_fill = np.clip(np.round(est), 0, 255).astype(np.uint8)
    fix_zone = hmask | (dil_hole & (out[..., 3] < 255))
    out[..., :3] = np.where(fix_zone[..., None], rgb_fill, out[..., :3])
    out[..., 3] = np.where(fix_zone, 255, out[..., 3])
    return out
