# -*- coding: utf-8 -*-
"""Separated-state quality gates (G1-G8 + BackHair BH-1..3 + Head/Fullbody Stress Renders).

Completely character-agnostic:
  * Supports arbitrary portrait or full-body canvas dimensions `(W, H)`.
  * Calibrates hair and skin chromaticity vectors automatically from the artwork.
  * Exposes both `check_single_layer(...)` (millisecond per-layer micro-gate for immediate retry
    during concurrent generation) and `run_qc_gate(...)` (full PSD + Manifest acceptance CLI).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from p1_core_ops import (
    alpha_bbox,
    bbox_of,
    color_contamination_mask,
    count_enclosed_holes,
    disk,
    luminance,
    pm_over,
    pm_rotate_pivot,
    pm_shift,
    r_safe_for,
    sample_palette_clusters,
)
from psd_packager import (
    PSDLayer,
    SOFT_ROLES,
    composite_ps,
    layer_side,
    read_psd_layers,
    validate_manifest,
)


# ============================================================================
# Per-Layer Micro-Gate (Millisecond Inline Check Before Accepting a Layer)
# ============================================================================
def reviewed_voids(img: np.ndarray, original: Optional[np.ndarray]) -> int:
    count, holes = count_enclosed_holes(img, alpha_thr=128, min_hole_area=6)
    if original is None or not count:
        return count
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes.astype("uint8"), connectivity=4)
    for k in range(1, n):
        x, y, w, h, _ = stats[k]
        roi = np.s_[y:y + h, x:x + w]
        src = original[roi][..., 3][lab[roi] == k]
        if (src.max() <= 128 and (src == 0).mean() >= 0.4) or (
            float(np.percentile(src, 92)) <= 128.0 and (src == 0).mean() >= 0.65
        ):
            count -= 1
    return count


def check_single_layer(
    rgba: np.ndarray,
    role: str,
    max_cc: int = 1,
    palette: Optional[Dict[str, np.ndarray]] = None,
    original: Optional[np.ndarray] = None,
) -> Dict:
    """Fast per-layer gate (G1 + G2 + Hygiene + BH-3 + Chroma Contamination)."""
    H, W = rgba.shape[:2]
    rs = r_safe_for(W, H)
    a = rgba[..., 3]
    errors: List[str] = []

    bb_all = alpha_bbox(rgba, thr=0)
    if bb_all is None:
        return {"pass": False, "role": role, "errors": ["empty_layer"]}
    sub_tight = rgba[bb_all[1]:bb_all[3], bb_all[0]:bb_all[2]]
    if int((sub_tight[..., 3] > 16).sum()) == 0:
        return {"pass": False, "role": role, "errors": ["empty_layer"]}

    dirty_rgb = int(((a == 0) & ((rgba[..., 0] | rgba[..., 1] | rgba[..., 2]) != 0)).sum())

    is_soft = role in SOFT_ROLES
    env_r = rs * 2 if is_soft else max(2, rs)
    pad = env_r + 2
    cx0, cy0 = max(0, bb_all[0] - pad), max(0, bb_all[1] - pad)
    cx1, cy1 = min(W, bb_all[2] + pad), min(H, bb_all[3] + pad)
    sub = rgba[cy0:cy1, cx0:cx1]
    sub_a = sub[..., 3]

    seed_thr = 2 if is_soft else 8
    seed = (sub_a > seed_thr).astype(np.uint8)
    ncc_seed, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    n_main = max(0, ncc_seed - 1)
    if n_main == 0:
        return {"pass": False, "role": role, "errors": ["no_core_pixels"]}

    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = 1 + np.argsort(areas)[::-1][:max_cc]
    core_mask = ((labels == int(keep_ids[0])) if len(keep_ids) == 1 else np.isin(labels, keep_ids)).astype(np.uint8)
    env = cv2.dilate(core_mask, disk(env_r)).astype(bool)
    stray_px = int(((sub_a > 0) & (~env)).sum())
    if dirty_rgb:
        errors.append(f'G1_dirty_rgb={dirty_rgb}')
    if stray_px > 0:
        errors.append(f"G1_stray_px={stray_px}")

    ncc_raw, _, stats_raw, _ = cv2.connectedComponentsWithStats((sub_a > 0).astype(np.uint8), connectivity=8)
    if (ncc_raw - 1) > max_cc:
        big_frags = int((stats_raw[1:, cv2.CC_STAT_AREA] > 4).sum())
        if big_frags > max_cc:
            errors.append(f"G1_cc_count={ncc_raw - 1}>max={max_cc}")

    bb_core_sub = alpha_bbox(sub_tight, thr=16)
    bb_core = [bb_core_sub[0] + bb_all[0], bb_core_sub[1] + bb_all[1], bb_core_sub[2] + bb_all[0], bb_core_sub[3] + bb_all[1]] if bb_core_sub else None
    margin_max = 0
    if not is_soft and bb_all and bb_core:
        margin_max = max(
            bb_core[0] - bb_all[0],
            bb_core[1] - bb_all[1],
            bb_all[2] - bb_core[2],
            bb_all[3] - bb_core[3],
        )
        lim = max(8, int(round(0.008 * min(W, H))))
        if margin_max > lim:
            errors.append(f"G2_bbox_ bloat={margin_max}px>{lim}px")

    holes = 0
    if role == "back_hair":
        orig_sub = original[cy0:cy1, cx0:cx1] if original is not None else None
        holes = reviewed_voids(sub, orig_sub)
        if holes > 0:
            errors.append(f"BH3_enclosed_holes={holes}")

    contam_px = 0
    if palette is not None and role == "face_base":
        cm = color_contamination_mask(sub_tight, own_rgb=palette["skin_rgb"], foreign_rgb=palette["hair_rgb"], alpha_thr=32, margin=14.0)
        contam_px = int(cm.sum())
        if contam_px > max(24, int(0.002 * (sub_tight[..., 3] > 32).sum())):
            errors.append(f"G4_hair_tint_on_face={contam_px}px")

    return {
        "pass": len(errors) == 0,
        "role": role,
        "n_cc_raw": int(ncc_raw - 1),
        "stray_px": stray_px,
        "dirty_transparent_rgb_px": dirty_rgb,
        "bbox_margin_px": int(margin_max),
        "enclosed_holes": holes,
        "contam_px": contam_px,
        "errors": errors,
    }


# ============================================================================
# Commercial Back-Hair Specific Gates (BH-1..3)
# ============================================================================
def check_back_hair_commercial_spec(
    back_rgba: np.ndarray,
    upper_hair_union: np.ndarray,
    face_neck_body_union: np.ndarray,
    original: Optional[np.ndarray] = None,
    allow_inner_strands: bool = True,
) -> Dict:
    """Verify v9.3 inner-concave Live2D back-hair rules:
      BH-1: Reject blatant copies of the foreground hair silhouette (`coincide_ratio >= 0.35`).
      BH-2: Record occluded interior gradient ratio as diagnostic telemetry (never reject natural
            longitudinal inner-concave strand flow).
      BH-3: Zero enclosed holes inside back-hair silhouette (exempting genuine air gaps in source art).
    """
    errors = []
    warnings = []
    bh_solid = back_rgba[..., 3] > 128
    if not bh_solid.any():
        return {"pass": False, "errors": ["empty_back_hair"]}

    occluder = (upper_hair_union > 200) | (face_neck_body_union > 200)
    H_zone = bh_solid & occluder
    V_zone = bh_solid & (~occluder)

    # BH-1: Guard only against blatant duplication of upper hair contour inside occluded region
    bh_edge = bh_solid & (~cv2.erode(bh_solid.astype(np.uint8), disk(1)).astype(bool))
    uh_solid = upper_hair_union > 128
    uh_edge = uh_solid & (~cv2.erode(uh_solid.astype(np.uint8), disk(1)).astype(bool))
    uh_near = cv2.dilate(uh_edge.astype(np.uint8), disk(2)).astype(bool)
    coincide_ratio = float((bh_edge & H_zone & uh_near).sum()) / max(1.0, float(bh_edge.sum()))
    if coincide_ratio >= 0.35:
        errors.append(f"BH1_contour_coincidence={coincide_ratio:.3f}>=0.35")

    # BH-2: Diagnostic gradient measurement only (inner-concave longitudinal hair flow is valid)
    H_deep = cv2.erode(H_zone.astype(np.uint8), disk(8)).astype(bool)
    high_grad_ratio = 0.0
    if int(H_deep.sum()) > 64:
        lum = luminance(back_rgba) * 255.0
        gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy) / 4.0
        high_grad_ratio = float((grad[H_deep] > 12.0).mean())

    # BH-3: Zero enclosed holes (except genuine transparent strand gaps present in original art)
    n_holes = reviewed_voids(back_rgba, original)
    if n_holes > 0:
        errors.append(f"BH3_enclosed_holes={n_holes}")

    return {
        "pass": len(errors) == 0,
        "bh1_contour_coincidence": round(coincide_ratio, 4),
        "bh2_occluded_high_grad_ratio": round(high_grad_ratio, 4),
        "bh3_enclosed_holes": n_holes,
        "visible_px": int(V_zone.sum()),
        "occluded_px": int(H_zone.sum()),
        "warnings": warnings,
        "errors": errors,
    }


# ============================================================================
# G7 Displacement Stress Tests & G8 400% Nearest-Neighbor Bare Tile Export
# ============================================================================
def _checkerboard(h: int, w: int, cell: int = 8) -> np.ndarray:
    yy, xx = np.indices((h, w))
    c = ((yy // cell + xx // cell) % 2 == 0)
    bg = np.where(c[..., None], 236, 196).astype(np.uint8)
    return np.concatenate([np.repeat(bg, 3, axis=-1), np.full((h, w, 1), 255, np.uint8)], -1)


def render_400pct_bare_tile(rgba_crop: np.ndarray, backdrop: str = "checker") -> np.ndarray:
    h, w = rgba_crop.shape[:2]
    if backdrop == "dual":
        bg_blk = np.concatenate([np.full((h, w, 3), 18, np.uint8), np.full((h, w, 1), 255, np.uint8)], -1)
        bg_chk = _checkerboard(h, w, cell=6)
        comp = np.hstack([pm_over(rgba_crop, bg_blk), pm_over(rgba_crop, bg_chk)])
        return cv2.resize(comp, (w * 8, h * 4), interpolation=cv2.INTER_NEAREST)
    if backdrop == "checker":
        bg = _checkerboard(h, w, cell=6)
    elif backdrop == "black":
        bg = np.concatenate([np.zeros((h, w, 3), np.uint8), np.full((h, w, 1), 255, np.uint8)], -1)
    else:
        bg = np.full((h, w, 4), 255, np.uint8)
    comp = pm_over(rgba_crop, bg)
    return cv2.resize(comp, (w * 4, h * 4), interpolation=cv2.INTER_NEAREST)


def _head_collar_isotropic_box(
    role_map: Dict[str, PSDLayer],
    layers: List[PSDLayer],
    W: int,
    H: int,
    pw: int = 480,
    ph: int = 540,
) -> Tuple[int, int, int, int]:
    fbb = alpha_bbox(role_map["face_base"].rgba, thr=32) if "face_base" in role_map else None
    if fbb:
        fh = max(32, fbb[3] - fbb[1])
        fw = max(32, fbb[2] - fbb[0])
        cx = 0.5 * (fbb[0] + fbb[2])
        tops = [fbb[1]]
        for r, L in role_map.items():
            if r == "front_hair" or r.startswith("ear_"):
                bb = alpha_bbox(L.rgba, thr=32)
                if bb:
                    tops.append(bb[1])
        top = min(tops) - 0.08 * fh
        nbb = alpha_bbox(role_map["neck"].rgba, thr=32) if "neck" in role_map else None
        bot = (
            max(fbb[3] + 0.35 * fh, min(nbb[3] + 0.18 * fh, fbb[3] + 0.95 * fh))
            if nbb
            else fbb[3] + 0.45 * fh
        )
        min_w = max(fw * 1.95, 64.0)
        min_h = max(bot - top, 64.0)
    else:
        bbs = [alpha_bbox(L.rgba, thr=16) for L in layers]
        bbs = [b for b in bbs if b]
        bx0, by0, bx1, by1 = (
            (min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs))
            if bbs
            else (0, 0, W, H)
        )
        cx = 0.5 * (bx0 + bx1)
        top, bot = float(by0), float(by1)
        min_w = max(float(bx1 - bx0), 64.0)
        min_h = max(float(by1 - by0), 64.0)
    g = math.gcd(pw, ph)
    ux, uy = pw // g, ph // g
    m = max(1, int(math.ceil(max(min_w / ux, min_h / uy))))
    bw, bh = m * ux, m * uy
    cy = 0.5 * (top + bot)
    x0 = int(round(cx - 0.5 * bw))
    y0 = int(round(cy - 0.5 * bh))
    return (x0, y0, x0 + bw, y0 + bh)


def _crop_resize_iso(arr: np.ndarray, box: Tuple[int, int, int, int], pw: int, ph: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    H, W = arr.shape[:2]
    pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)
    if pl or pt or pr or pb:
        pad_spec = ((pt, pb), (pl, pr), (0, 0)) if arr.ndim == 3 else ((pt, pb), (pl, pr))
        arr = np.pad(arr, pad_spec, mode="constant", constant_values=0)
        x0 += pl
        x1 += pl
        y0 += pt
        y1 += pt
    sub = arr[y0:y1, x0:x1]
    interp = cv2.INTER_AREA if (x1 - x0) >= pw else cv2.INTER_LINEAR
    return cv2.resize(sub, (pw, ph), interpolation=interp)


def _add_header_bar(rgb: np.ndarray, title: str, bar_h: int = 26) -> np.ndarray:
    bar = np.full((bar_h, rgb.shape[1], 3), (20, 26, 34), np.uint8)
    pil = Image.fromarray(bar)
    ImageDraw.Draw(pil).text((8, 6), title, fill=(235, 242, 250))
    return np.vstack([np.asarray(pil), rgb])


def _rgba_on_slate(rgba: np.ndarray, bg: Tuple[int, int, int] = (46, 56, 68)) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    fg = rgba[..., :3].astype(np.float32)
    b = np.array(bg, np.float32)[None, None, :]
    return np.uint8(np.clip(fg * a + b * (1.0 - a), 0.0, 255.0) + 0.5)


def run_g7_stress_renders(
    layers: List[PSDLayer],
    role_map: Dict[str, PSDLayer],
    manifest: Dict,
    out_dir: str,
    orig: Optional[np.ndarray] = None,
    comp: Optional[np.ndarray] = None,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    H, W = layers[0].rgba.shape[:2]
    short = min(W, H)
    dy_chin = -max(14, int(round(0.018 * H)))
    dy_bangs = -max(32, int(round(0.04 * short)))
    dx_side = max(24, int(round(0.03 * short)))
    generated = []
    errors = []

    # 1. Chin lift stress test (checks jaw-neck gap & neck seam lines)
    static_roles = {"neck", "body", "shirt", "collar", "ribbon", "pendant", "ornament", "coat_back", "skirt", "leg_R", "leg_L", "arm_R", "arm_L", "coat_flap_R", "coat_flap_L", "back_hair", "long_lock_R", "long_lock_L"}
    name_to_role = {m["name"]: m["role"] for m in manifest["layers"]}
    off_chin = {L.name: (0, dy_chin) for L in layers if name_to_role.get(L.name) not in static_roles}
    c_chin = composite_ps(layers, offsets=off_chin)
    p_chin = os.path.join(out_dir, "g7_01_chin_lift.png")
    Image.fromarray(c_chin).save(p_chin)
    generated.append(p_chin)

    # Check if lifting chin exposes transparent hole directly between lifted face bottom and neck top
    if "face_base" in role_map and "neck" in role_map:
        fbb = alpha_bbox(role_map["face_base"].rgba, thr=128)
        nbb = alpha_bbox(role_map["neck"].rgba, thr=128)
        if fbb and nbb:
            if (fbb[3] + dy_chin) < (nbb[1] + 2):
                errors.append(f"G7_neck_top_gap_on_chin_lift: lifted_jaw_y={fbb[3] + dy_chin} < neck_top_y+2={nbb[1]+2}")

    # 2. Front bangs lift
    off_bangs = {L.name: (0, dy_bangs) for L in layers if name_to_role.get(L.name) in ("front_hair", "hair_shadow")}
    p_bangs = os.path.join(out_dir, "g7_02_bangs_lift.png")
    Image.fromarray(composite_ps(layers, offsets=off_bangs)).save(p_bangs)
    generated.append(p_bangs)

    # 3. Side hair outward swing
    off_side = {}
    for L in layers:
        r = name_to_role.get(L.name)
        if r == "side_hair_R":
            off_side[L.name] = (-dx_side, 0)
        elif r == "side_hair_L":
            off_side[L.name] = (dx_side, 0)
    p_side = os.path.join(out_dir, "g7_03_side_hair_swing.png")
    Image.fromarray(composite_ps(layers, offsets=off_side)).save(p_side)
    generated.append(p_side)

    # 4. Upper eyelash drop
    off_lash = {L.name: (0, max(8, int(round(0.01 * short)))) for L in layers if name_to_role.get(L.name) in ("eye_upper_lash_R", "eye_upper_lash_L")}
    if off_lash:
        p_lash = os.path.join(out_dir, "g7_04_upper_lash_drop.png")
        Image.fromarray(composite_ps(layers, offsets=off_lash)).save(p_lash)
        generated.append(p_lash)

    # 5. Fullbody garment & limb sway test (when tier == fullbody)
    if manifest.get("tier") == "fullbody":
        sway_layers = []
        for L in layers:
            r = name_to_role.get(L.name, "")
            rgba = L.rgba
            if r in ("arm_R", "arm_L") and (rgba[..., 3] > 16).any():
                bb = alpha_bbox(rgba, thr=16)
                piv = (0.5 * (bb[0] + bb[2]), float(bb[1] + 16))
                deg = 6.0 if r == "arm_R" else -6.0
                rgba = pm_rotate_pivot(rgba, piv, deg)
            elif r in ("skirt",):
                rgba = pm_shift(rgba, int(round(0.012 * short)), 0)
            elif r in ("coat_flap_R", "coat_flap_L", "ribbon", "pendant"):
                rgba = pm_shift(rgba, int(round(0.01 * short)), 0)
            sway_layers.append(PSDLayer(name=L.name, rgba=rgba, visible=L.visible, opacity=L.opacity, clipping=L.clipping))
        p_body = os.path.join(out_dir, "g7_05_fullbody_limb_garment_sway.png")
        Image.fromarray(composite_ps(sway_layers)).save(p_body)
        generated.append(p_body)

    # 6. Isolated hair on high-contrast cyan-green backdrop (exposes trapped skin/collar colour between strands)
    hair_layers = [
        PSDLayer(name=L.name, rgba=L.rgba, visible=True, opacity=L.opacity, clipping=False)
        for L in layers
        if name_to_role.get(L.name) in ("front_hair", "side_hair_R", "side_hair_L") and (L.rgba[..., 3] > 0).any()
    ]
    if hair_layers:
        chroma_bg = np.concatenate([np.full((H, W, 3), (36, 178, 146), np.uint8), np.full((H, W, 1), 255, np.uint8)], -1)
        p_hair_chroma = os.path.join(out_dir, "g7_06_hair_isolated_chroma.png")
        Image.fromarray(pm_over(composite_ps(hair_layers), chroma_bg)).save(p_hair_chroma)
        generated.append(p_hair_chroma)

    # 7. Bright-yellow hidden overlap margin reveal board (1:1 isotropic, composited only inside hbox for speed)
    pw, ph = 480, 540
    hbox = _head_collar_isotropic_box(role_map, layers, W, H, pw=pw, ph=ph)
    hx0, hy0, hx1, hy1 = max(0, hbox[0]), max(0, hbox[1]), min(W, hbox[2]), min(H, hbox[3])
    local_hbox = (hbox[0] - hx0, hbox[1] - hy0, hbox[2] - hx0, hbox[3] - hy0)

    def _comp_roles_hbox(roles_keep):
        if hx1 <= hx0 or hy1 <= hy0:
            return np.zeros((ph, pw, 4), np.uint8)
        kept = []
        for L in layers:
            if name_to_role.get(L.name) in roles_keep:
                sub = L.rgba[hy0:hy1, hx0:hx1]
                if (sub[..., 3] > 0).any():
                    kept.append(PSDLayer(name=L.name, rgba=sub, visible=True, opacity=L.opacity, clipping=False))
        roi_rgba = composite_ps(kept) if kept else np.zeros((hy1 - hy0, hx1 - hx0, 4), np.uint8)
        return _crop_resize_iso(roi_rgba, local_hbox, pw, ph)

    def _render_stain_tile(under_small, occ_small, title):
        u_rgb = _rgba_on_slate(under_small).astype(np.float32)
        u_a = under_small[..., 3] >= 110
        o_a = occ_small[..., 3] >= 110
        overlap = u_a & o_a
        empty_occ = (~u_a) & o_a
        out = u_rgb.copy()
        out[empty_occ] = 0.35 * out[empty_occ] + 0.65 * np.array([38.0, 68.0, 120.0], np.float32)
        out[overlap] = 0.38 * out[overlap] + 0.62 * np.array([255.0, 208.0, 50.0], np.float32)
        out_u8 = np.uint8(np.clip(out, 0.0, 255.0) + 0.5)
        if o_a.any():
            cnts, _ = cv2.findContours(np.uint8(o_a) * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
            cv2.drawContours(bgr, cnts, -1, (255, 245, 65), 2, cv2.LINE_AA)
            out_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return _add_header_bar(out_u8, title)

    fg_hair_small = _comp_roles_hbox({"front_hair", "side_hair_R", "side_hair_L"})
    front_small = _comp_roles_hbox({"front_hair"})
    ear_roles = {r for r in role_map if r.startswith("ear_")}
    t1 = _render_stain_tile(_comp_roles_hbox({"face_base"}), fg_hair_small, "[1] Face under Hair (Yellow=hidden margin, Cyan=hair)")
    t2 = _render_stain_tile(
        _comp_roles_hbox(ear_roles),
        _comp_roles_hbox({"face_base", "front_hair", "side_hair_R", "side_hair_L"}),
        "[2] Ears under Face+Hair (Yellow=hidden root, Cyan=occluder)",
    )
    t3 = _render_stain_tile(_comp_roles_hbox({"side_hair_R", "side_hair_L"}), front_small, "[3] SideHair under FrontBangs (Yellow=root tongue)")
    t4 = _render_stain_tile(
        _comp_roles_hbox({"neck", "shirt", "body"}),
        _comp_roles_hbox({"face_base", "collar", "ribbon", "pendant", "ornament"}),
        "[4] Neck+Torso under Jaw+Collar+Ornament (Yellow=overlap)",
    )
    overlap_board = np.vstack([np.hstack([t1, t2]), np.hstack([t3, t4])])
    p_overlap = os.path.join(out_dir, "g7_07_hidden_overlap_margin.png")
    Image.fromarray(overlap_board).save(p_overlap)
    generated.append(p_overlap)

    # 8. P0 Original vs P1 Closed-Mouth Composite |Diff|x4 + Dual-Eye 1:1 Macro Level Board
    if orig is not None:
        c_rest = comp if comp is not None else composite_ps(layers)
        p0_h_rgba = _crop_resize_iso(orig[hy0:hy1, hx0:hx1], local_hbox, pw, ph) if (hx1 > hx0 and hy1 > hy0) else np.zeros((ph, pw, 4), np.uint8)
        p1_h_rgba = _crop_resize_iso(c_rest[hy0:hy1, hx0:hx1], local_hbox, pw, ph) if (hx1 > hx0 and hy1 > hy0) else np.zeros((ph, pw, 4), np.uint8)
        p0_head = _rgba_on_slate(p0_h_rgba)
        p1_head = _rgba_on_slate(p1_h_rgba)
        a_d = cv2.absdiff(p0_h_rgba[..., 3], p1_h_rgba[..., 3])[..., None]
        d4_head = cv2.convertScaleAbs(np.maximum(cv2.absdiff(p0_head, p1_head), a_d), alpha=4.0)
        row_top = np.hstack([
            _add_header_bar(p0_head, "[1] P0 Original (Head+Collar 1:1)"),
            _add_header_bar(p1_head, "[2] P1 Closed-Mouth Composite (1:1)"),
            _add_header_bar(d4_head, "[3] Head+Collar |P0 - P1| x4"),
        ])

        bh_bot = 480
        full_box = _head_collar_isotropic_box({}, layers, W, H, pw=pw, ph=bh_bot)
        raw_d4 = cv2.convertScaleAbs(cv2.absdiff(orig, c_rest), alpha=4.0)
        full_d4_rgb = np.maximum(raw_d4[..., :3], raw_d4[..., 3:4])
        d4_full = _add_header_bar(_crop_resize_iso(full_d4_rgb, full_box, pw, bh_bot), "[4] Full-Canvas |P0 - P1| x4 (1:1)")

        ew, eh_half = 2 * pw, (bh_bot - 4) // 2
        eye_bbs = [
            alpha_bbox(role_map[r].rgba, thr=16)
            for r in ("brow_R", "brow_L", "iris_R", "iris_L", "eye_lower_lash_R", "eye_lower_lash_L")
            if r in role_map
        ]
        eye_bbs = [b for b in eye_bbs if b]
        if eye_bbs and (hbox[3] > hbox[1]):
            ecy = (0.5 * (min(b[1] for b in eye_bbs) + max(b[3] for b in eye_bbs)) - hbox[1]) * (ph / float(hbox[3] - hbox[1]))
        else:
            ecy = 0.47 * ph
        src_h = max(16, int(0.28 * ph))
        src_w = min(pw, max(32, int(round(src_h * (ew / float(eh_half))))))
        src_h = max(16, int(round(src_w * (eh_half / float(ew)))))
        ex0 = max(0, (pw - src_w) // 2)
        ey0 = max(0, min(ph - src_h, int(round(ecy - 0.5 * src_h))))
        p0_eye = cv2.resize(p0_head[ey0:ey0 + src_h, ex0:ex0 + src_w], (ew, eh_half), interpolation=cv2.INTER_LANCZOS4)
        p1_eye = cv2.resize(p1_head[ey0:ey0 + src_h, ex0:ex0 + src_w], (ew, eh_half), interpolation=cv2.INTER_LANCZOS4)
        eye_ab = np.full((bh_bot, ew, 3), (18, 24, 32), np.uint8)
        eye_ab[:eh_half] = p0_eye
        eye_ab[bh_bot - eh_half:] = p1_eye
        for frac in (0.28, 0.54, 0.78):
            ry1 = int(frac * eh_half)
            ry2 = (bh_bot - eh_half) + int(frac * eh_half)
            eye_ab[ry1, :] = (65, 225, 235)
            eye_ab[ry2, :] = (65, 225, 235)
        pil_eye = Image.fromarray(eye_ab)
        de = ImageDraw.Draw(pil_eye)
        de.rectangle([6, 4, 92, 20], fill=(16, 22, 30))
        de.text((10, 6), "Top: P0", fill=(235, 242, 250))
        de.rectangle([6, bh_bot - eh_half + 4, 108, bh_bot - eh_half + 20], fill=(16, 22, 30))
        de.text((10, bh_bot - eh_half + 6), "Bottom: P1", fill=(235, 242, 250))
        eye_panel = _add_header_bar(np.asarray(pil_eye), "[5] Eyes+Brows Macro (Top: P0 vs Bottom: P1, Cyan=level)")

        diff_board = np.vstack([row_top, np.hstack([d4_full, eye_panel])])
        p_diff = os.path.join(out_dir, "g7_08_p0_vs_p1_diff4x.png")
        Image.fromarray(diff_board).save(p_diff)
        generated.append(p_diff)

    return {"pass": len(errors) == 0, "renders": generated, "errors": errors}


# ============================================================================
# Full Package Gate Runner
# ============================================================================
def run_qc_gate(
    psd_path: str,
    manifest_path: str,
    orig_path: str,
    out_dir: str,
    export_400: bool = True,
    subset_mode: bool = False,
    tiles_only: Optional[Sequence[str]] = None,
    preloaded: Optional[Tuple[List[PSDLayer], Tuple[int, int]]] = None,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    layers, (W, H) = preloaded if preloaded is not None else read_psd_layers(psd_path)
    orig = np.array(Image.open(orig_path).convert("RGBA"))
    if orig.shape[:2] != (H, W):
        from p1_core_ops import pm_resize
        orig = pm_resize(orig, W, H)

    schema_errs = validate_manifest(manifest, layers=layers, strict_roles=not subset_mode)
    role_map = {m["role"]: L for L, m in zip(layers, manifest["layers"])}

    skin_m = (role_map["face_base"].rgba[..., 3] > 200) if "face_base" in role_map else None
    hair_m = None
    for hr in ("front_hair", "side_hair_R", "side_hair_L", "back_hair"):
        if hr in role_map:
            hm = role_map[hr].rgba[..., 3] > 200
            hair_m = hm if hair_m is None else (hair_m | hm)
    palette = sample_palette_clusters(orig, skin_mask=skin_m, hair_mask=hair_m)

    per_layer = {}
    all_errors = list(schema_errs)
    for L, m in zip(layers, manifest["layers"]):
        max_cc = int(m.get("whitelist_max_cc", 1))
        res = check_single_layer(L.rgba, m["role"], max_cc=max_cc, palette=palette, original=orig)
        per_layer[L.name] = res
        for e in res["errors"]:
            all_errors.append(f"{L.name}: {e}")

    # G3: Pairwise bilateral overlap == 0
    g3_errors = []
    names = [L.name for L in layers]
    by_base_side: Dict[str, Dict[str, PSDLayer]] = {}
    for L, m in zip(layers, manifest["layers"]):
        s = layer_side(m["role"], L.name, names)
        if s in ("R", "L"):
            bkey = m["role"][:-2] if m["role"].endswith(("_R", "_L")) else L.name[:-1]
            by_base_side.setdefault(bkey, {})[s] = L
    for bkey, pair in by_base_side.items():
        if "R" in pair and "L" in pair:
            ov = int(((pair["R"].rgba[..., 3] > 128) & (pair["L"].rgba[..., 3] > 128)).sum())
            if ov > 0:
                msg = f"G3_bilateral_overlap({bkey})={ov}px"
                g3_errors.append(msg)
                all_errors.append(msg)

    # Commercial Back-Hair BH-1..3
    bh_report = None
    if "back_hair" in role_map:
        uh = np.zeros((H, W), np.uint8)
        for hr in ("front_hair", "side_hair_R", "side_hair_L"):
            if hr in role_map:
                uh = np.maximum(uh, role_map[hr].rgba[..., 3])
        fnb = np.zeros((H, W), np.uint8)
        for fr in ("face_base", "neck", "body", "shirt"):
            if fr in role_map:
                fnb = np.maximum(fnb, role_map[fr].rgba[..., 3])
        allow_strands = bool((manifest.get("meta") or {}).get("back_hair_style") == "inner_strands")
        bh_report = check_back_hair_commercial_spec(
            role_map["back_hair"].rgba, uh, fnb, original=orig, allow_inner_strands=allow_strands
        )
        for e in bh_report["errors"]:
            all_errors.append(f"BackHair: {e}")

    # G7 & G8: Composite once, run stress/overlap/diff renders, then compute composite PSNR & 400% bare tiles
    comp = composite_ps(layers)
    g7 = run_g7_stress_renders(layers, role_map, manifest, os.path.join(out_dir, "stress_g7"), orig=orig, comp=comp)
    all_errors.extend(g7["errors"])

    valid = (orig[..., 3] > 128) | (comp[..., 3] > 128)
    # Exclude mouth area from closed-mouth composite PSNR if original art had open mouth
    if "mouth_mask" in role_map:
        m_dil = cv2.dilate((role_map["mouth_mask"].rgba[..., 3] > 8).astype(np.uint8), disk(12)).astype(bool)
        valid &= (~m_dil)
    mse = float(np.mean(((comp[..., :3].astype(np.float32) - orig[..., :3].astype(np.float32))[valid] / 255.0) ** 2)) if valid.any() else 0.0
    psnr_db = round(float(10.0 * np.log10(1.0 / max(mse, 1e-10))), 2)

    tiles_exported = []
    tiles_only_set = None if (not tiles_only or "all" in tiles_only) else set(tiles_only)
    if export_400:
        tdir = os.path.join(out_dir, "tiles_400pct")
        os.makedirs(tdir, exist_ok=True)
        for idx, (L, m) in enumerate(zip(layers, manifest["layers"])):
            if tiles_only_set is not None and m["role"] not in tiles_only_set and L.name not in tiles_only_set:
                continue
            bb = alpha_bbox(L.rgba, thr=0)
            if not bb:
                continue
            pad = 12
            x0, y0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
            x1, y1 = min(W, bb[2] + pad), min(H, bb[3] + pad)
            # Slice large layers into <=384px source tiles so 400% images stay crisp and readable
            for ty in range(y0, y1, 384):
                for tx in range(x0, x1, 384):
                    crop = L.rgba[ty:min(y1, ty + 384), tx:min(x1, tx + 384)]
                    if (crop[..., 3] > 0).sum() == 0:
                        continue
                    tile = render_400pct_bare_tile(crop, backdrop="dual")
                    fn = os.path.join(tdir, f"{idx:02d}_{m['role']}_y{ty}_x{tx}_400.png")
                    Image.fromarray(tile).save(fn)
                    tiles_exported.append(fn)

    report = {
        "pass": len(all_errors) == 0,
        "psd": psd_path,
        "canvas": [W, H],
        "layer_count": len(layers),
        "palette_calibrated": {k: v.round(1).tolist() for k, v in palette.items()},
        "rest_composite_psnr_db": psnr_db,
        "schema_errors": schema_errs,
        "g3_errors": g3_errors,
        "back_hair_spec": bh_report,
        "g7_stress": g7,
        "tiles_400pct_count": len(tiles_exported),
        "tiles_400pct_filter": sorted(tiles_only_set) if tiles_only_set is not None else "all",
        "per_layer": per_layer,
        "all_errors": all_errors,
    }
    rep_path = os.path.join(out_dir, "qc_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Live2D P1 Separated-State Quality Gate (G1-G8 + BH-1..3)")
    ap.add_argument("--psd", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-400", action="store_true")
    ap.add_argument("--tiles-only", nargs="+", default=None, help="Export 400%% tiles only for specified roles/layer names (or 'all')")
    ap.add_argument("--subset-mode", action="store_true")
    import gate_policy
    gate_policy.add_args(ap)
    args = ap.parse_args()

    rep = run_qc_gate(
        psd_path=args.psd,
        manifest_path=args.manifest,
        orig_path=args.orig,
        out_dir=args.out_dir,
        export_400=not args.no_400,
        subset_mode=args.subset_mode,
        tiles_only=args.tiles_only,
    )
    print(json.dumps({"pass": rep["pass"], "psnr_db": rep["rest_composite_psnr_db"], "errors": rep["all_errors"]}, ensure_ascii=False, indent=2))
    # Heuristic P1 gates (G1_stray_px / G3_bilateral_overlap / G7 chin-lift gap) are soft; the rest stay hard.
    gate_policy.enforce(rep["all_errors"], args.bypass_gate, args.bypass_reason, "p1_qc_gate")


if __name__ == "__main__":
    main()
