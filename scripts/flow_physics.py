# -*- coding: utf-8 -*-
"""Character-Agnostic Continuous Rear-Hair Flow & Zero-Extra-Layer Expressive Micro-Physics (`flow_physics.py`).

Distills and generalizes the verified `LyraFlow R7` (`REV=C`) + `Q4b` expressive physics architecture without any
character-specific pixel coordinates:
  1. Decoupled 4-channel continuous rear-hair hierarchy (`RearJoint -> RearBody -> RearBreath -> RearHead -> RearSlow
     -> RearFast -> back_hair`): 100% phase-locked to R7 non-rigid spatial teacher at the crown, transitioning smoothly
     to shoulder bearing and free lower drape with 4th-order Bernstein spatial basis weights + idle breath breeze.
  2. Automatic iris highlight blob detection driving primary/secondary glint differential & jelly eyeball shear
     (`ParamJellyX`, `ParamJellyYR`, `ParamJellyYL`) on single-layer unsplit iris textures.
  3. Open-gated upper eyelash & `C+` outer-corner hook micro-flutter (`ParamFlickR`, `ParamFlickL`), fading strictly
     to `0.000 px` at `ParamEye{R/L}Open <= 0.25` so closed/smile-blink/wink poses preserve exact teacher alignment.
  4. Crown-safe ahoge bounce + `ParamCurlSmile` smile linkage (`ParamAhoge`) automatically confined above the skull
     crown arc and `back_hair` top rim (auto-skipped on smooth crowns without a protruding tuft).
  5. Anchor-safe 2D bodice fabric inertia (`ParamClothX`, `ParamClothY`) confined strictly below collar/ribbon/pendant
     pins and above waist/hem boundaries (auto-skipped on tight bust crops or `ShirtCast_` leg-shadow rigs).

Agents may override any individual feature or gain via `flow_physics` in `fit.json` (stored in `rig["calibration"]`).
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from body_binding import smooth
from cubism_physics_sim import calibrate_rear_flow_scale_factors
from p1_core_ops import alpha_bbox
from p2_distill_cli import rect_grid, untangle_lattice_if_folded


def _mix(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + (b - a) * t[..., None]


def _canvas_bbox(layer: Dict, thr: int = 24) -> Optional[Tuple[int, int, int, int]]:
    bb = alpha_bbox(layer["rgba"], thr=thr)
    if not bb:
        return None
    x0, y0 = int(layer["x0"]), int(layer["y0"])
    return (x0 + bb[0], y0 + bb[1], x0 + bb[2], y0 + bb[3])


def _detect_iris_glints(layer: Dict) -> Dict:
    rgba = layer["rgba"]
    h, w = rgba.shape[:2]
    x0, y0 = float(layer["x0"]), float(layer["y0"])
    cx, cy = x0 + 0.5 * w, y0 + 0.5 * h
    alpha = rgba[..., 3]
    opaque = alpha > 200
    blobs: List[Tuple[int, float, float]] = []
    if int(opaque.sum()) >= 20:
        min_rgb = rgba[..., :3].min(axis=2)
        mask = (opaque & (min_rgb > 220)).astype(np.uint8)
        if int(mask.sum()) < 15:
            lum = 0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]
            thr = max(185.0, float(np.percentile(lum[opaque], 96)))
            mask = (opaque & (lum >= thr)).astype(np.uint8)
        n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        min_area = max(4, int(round(0.0005 * w * h)))
        blobs = sorted(
            [(int(stats[i, 4]), float(centroids[i, 0] + x0), float(centroids[i, 1] + y0)) for i in range(1, n) if stats[i, 4] >= min_area],
            reverse=True,
        )
    main_spot = blobs[0] if blobs else None
    sub_spot = None
    if len(blobs) >= 2:
        lower = [t for t in blobs[1:] if t[2] > cy + 0.065 * h]
        if lower:
            sub_spot = max(lower, key=lambda t: t[0])
        else:
            far = [t for t in blobs[1:] if np.hypot(t[1] - main_spot[1], t[2] - main_spot[2]) > 0.22 * w]
            if far:
                sub_spot = far[0]
    return {
        "center": [round(cx, 2), round(cy, 2)],
        "size": [int(w), int(h)],
        "main_glint": list(main_spot) if main_spot else None,
        "sub_glint": list(sub_spot) if sub_spot else None,
    }


def inspect_flow_features(
    raw_layers: List[Dict],
    pivots: Dict,
    canvas_wh: Tuple[int, int],
    overrides: Optional[Dict] = None,
) -> Dict:
    """Inspect character layers and semantic anchors to derive normalized parameters for all 5 flow physics modules."""
    W, H = canvas_wh
    cfg = dict(overrides or {})
    if cfg.get("enabled") is False:
        return {"enabled": False, "rear_flow": {"enabled": False}, "skirt_flow": {"enabled": False},
                "iris_jelly": {"enabled": False}, "lid_flick": {"enabled": False},
                "ahoge": {"enabled": False}, "bodice_cloth": {"enabled": False}}

    by_role = {L["role"]: L for L in raw_layers}
    bbs = {r: _canvas_bbox(L, thr=24) for r, L in by_role.items()}
    fh = max(64.0, float(pivots["face_h"]))
    f_top = float(pivots["face_top_y"])
    chin_y = f_top + fh
    f_bb = bbs.get("face_base") or (int(0.33 * W), int(f_top), int(0.67 * W), int(chin_y))
    fw = max(48.0, float(f_bb[2] - f_bb[0]))
    cx = float(pivots["face_center"][0])

    # 1. Continuous 4-channel rear hair flow
    rear_info = {"enabled": False, "reason": "no_back_hair"}
    bh_bb = bbs.get("back_hair")
    if bh_bb is not None:
        drape_px = float(bh_bb[3] - chin_y)
        drape_over_fh = drape_px / fh
        want_rear = cfg.get("rear_flow", "auto")
        if want_rear is True or (want_rear == "auto" and drape_over_fh >= 0.25):
            drape_scale = float(np.clip(drape_over_fh / 1.435, 0.38, 1.15))
            rear_info = {
                "enabled": True,
                "bbox": list(bh_bb),
                "drape_px": round(drape_px, 2),
                "drape_over_face_h": round(drape_over_fh, 4),
                "drape_scale": round(drape_scale, 4),
                "gain": float(cfg.get("rear_gain", 1.0)),
            }
        else:
            rear_info = {"enabled": False, "reason": "short_cropped_back_hair", "drape_over_face_h": round(drape_over_fh, 4)}

    # 2. Iris glint differential & jelly eyeball
    iris_eyes = {}
    for s in ("R", "L"):
        role = f"iris_{s}"
        if role in by_role:
            iris_eyes[s] = _detect_iris_glints(by_role[role])
    want_jelly = cfg.get("iris_jelly", True)
    iris_info = {
        "enabled": bool(want_jelly and len(iris_eyes) > 0),
        "gain": float(cfg.get("iris_gain", 1.0)),
        "eyes": iris_eyes,
    }

    # 3. Upper lash & C+ outer corner hook flutter (closed-lid gated)
    flick_sides = {}
    for s in ("R", "L"):
        l_bb = bbs.get(f"eye_upper_lash_{s}")
        if l_bb is not None:
            lw = max(16.0, float(l_bb[2] - l_bb[0]))
            x_inner = float(l_bb[2]) if s == "R" else float(l_bb[0])
            flick_sides[s] = {
                "lash_w": round(lw, 2),
                "x_inner": round(x_inner, 2),
                "hinge_offset": round(0.59 * lw, 2),
                "hinge_span": round(0.35 * lw, 2),
            }
    want_flick = cfg.get("lid_flick", True)
    flick_info = {
        "enabled": bool(want_flick and len(flick_sides) > 0),
        "gain": float(cfg.get("flick_gain", 1.0)),
        "sides": flick_sides,
    }

    # 4. Crown-safe Ahoge bounce + MouthForm smile linkage
    ahoge_info = {"enabled": False, "reason": "no_front_hair"}
    fh_bb = bbs.get("front_hair")
    if fh_bb is not None and "front_hair" in by_role:
        L_fh = by_role["front_hair"]
        a_crop = L_fh["rgba"][..., 3] > 24
        row_widths = np.zeros(a_crop.shape[0], dtype=np.float64)
        for ry in range(a_crop.shape[0]):
            xs = np.flatnonzero(a_crop[ry])
            if len(xs):
                row_widths[ry] = float(xs[-1] - xs[0])
        wide_rows = np.flatnonzero(row_widths >= 0.45 * fw)
        crown_y = float(L_fh["y0"] + int(wide_rows[0])) if len(wide_rows) else float(fh_bb[1])
        stop_y = min(crown_y, float(bh_bb[1]) + 0.008 * fh) if bh_bb is not None else crown_y
        tuft_h = stop_y - float(fh_bb[1])
        tuft_ratio = tuft_h / fh
        want_ahoge = cfg.get("ahoge", "auto")
        if want_ahoge is True or (want_ahoge == "auto" and tuft_ratio >= 0.08):
            eff_stop = stop_y if tuft_h >= 12.0 else float(fh_bb[1]) + 0.16 * fh
            eff_span = max(16.0, eff_stop - float(fh_bb[1]))
            top_slice_h = max(4, min(a_crop.shape[0], int(round(eff_stop - L_fh["y0"]))))
            yy_t, xx_t = np.nonzero(a_crop[:top_slice_h])
            root_x = float(xx_t.mean() + L_fh["x0"]) if len(xx_t) else cx
            ahoge_info = {
                "enabled": True,
                "fh_top": float(fh_bb[1]),
                "stop_y": round(eff_stop, 2),
                "span_px": round(eff_span, 2),
                "tuft_over_face_h": round(tuft_ratio, 4),
                "root_x": round(root_x, 2),
                "smile_link": bool(cfg.get("ahoge_smile_link", True)),
                "gain": float(cfg.get("ahoge_gain", 1.0)),
            }
        else:
            ahoge_info = {"enabled": False, "reason": "smooth_crown_no_protruding_tuft", "tuft_over_face_h": round(tuft_ratio, 4)}

    # 5. Anchor-safe 2D bodice fabric inertia on `shirt`
    cloth_info = {"enabled": False, "reason": "no_shirt"}
    sh_bb = bbs.get("shirt")
    has_shirt_cast = any(L["role"].startswith("ShirtCast_") for L in raw_layers)
    if sh_bb is not None and not has_shirt_cast:
        sx0, sy0, sx1, sy1 = [float(v) for v in sh_bb]
        sw = max(32.0, sx1 - sx0)
        scx = 0.5 * (sx0 + sx1)
        anchors_top = [sy0 + 0.18 * fh]
        if bbs.get("collar"):
            anchors_top.append(float(bbs["collar"][3]) - 0.037 * fh)
        if bbs.get("ribbon"):
            anchors_top.append(float(bbs["ribbon"][1]) + 0.015 * fh)
        if "pendant" in by_role:
            p_ld = by_role["pendant"]
            pyy, _ = np.nonzero(p_ld["rgba"][..., 3] > 32)
            if len(pyy) >= 8:
                pin_y = float(np.sort(pyy)[:max(4, int(0.10 * len(pyy)))].mean() + p_ld["y0"])
                anchors_top.append(pin_y + 0.015 * fh)
        top_lock = max(anchors_top)
        bot_candidates = [sy1 - 0.075 * fh]
        if bbs.get("skirt") and bbs["skirt"][1] < sy1:
            bot_candidates.append(float(bbs["skirt"][1]) + 0.048 * fh)
        bot_lock = min(bot_candidates)
        touches_canvas_bottom = (sy1 >= H - 4) and (bbs.get("skirt") is None)
        free_span = bot_lock - top_lock
        want_cloth = cfg.get("bodice_cloth", "auto")
        if want_cloth is True or (want_cloth == "auto" and not touches_canvas_bottom and free_span >= 0.35 * fh):
            eff_top = top_lock if free_span >= 0.20 * fh else sy0 + 0.25 * (sy1 - sy0)
            eff_bot = bot_lock if free_span >= 0.20 * fh else sy1 - 0.12 * (sy1 - sy0)
            cloth_info = {
                "enabled": True,
                "top_lock_y": round(eff_top, 2),
                "bot_lock_y": round(eff_bot, 2),
                "top_taper_px": round(min(0.205 * fh, 0.45 * max(24.0, eff_bot - eff_top)), 2),
                "bot_taper_px": round(min(0.305 * fh, 0.55 * max(24.0, eff_bot - eff_top)), 2),
                "center_x": round(scx, 2),
                "half_w_px": round(0.485 * sw, 2),
                "x_taper_px": round(0.157 * sw, 2),
                "shear_w_px": round(0.168 * sw, 2),
                "free_span_over_face_h": round(free_span / fh, 4),
                "gain": float(cfg.get("cloth_gain", 1.0)),
            }
        else:
            reason = "touches_canvas_bottom" if touches_canvas_bottom else "insufficient_free_bodice_span"
            cloth_info = {"enabled": False, "reason": reason, "free_span_over_face_h": round(free_span / fh, 4)}
    elif has_shirt_cast:
        cloth_info = {"enabled": False, "reason": "shirt_cast_requires_rigid_hem"}

    want_skirt = cfg.get("skirt_flow", True)
    if "skirt" in by_role:
        skirt_info = {
            "enabled": bool(want_skirt),
            "bbox": list(bbs["skirt"]) if bbs.get("skirt") else None,
            "reason": "enabled" if want_skirt else "disabled_by_profile_fitted_lower_garment",
        }
    else:
        skirt_info = {"enabled": False, "reason": "no_skirt_layer"}

    return {
        "enabled": True,
        "face_h": round(fh, 2),
        "face_cx": round(cx, 2),
        "rear_flow": rear_info,
        "skirt_flow": skirt_info,
        "iris_jelly": iris_info,
        "lid_flick": flick_info,
        "ahoge": ahoge_info,
        "bodice_cloth": cloth_info,
    }


def bind_rear_flow_hierarchy(
    D: Dict[str, Dict],
    plan: Dict,
    pivots: Dict,
    has_spatial_teacher: bool = True,
) -> List[str]:
    """Isolate `back_hair` onto a crown-locked, lower-drape-decoupled 4-channel continuous inertia parent chain."""
    from p3_compiler import _enclosing_box

    rear_cfg = plan.get("rear_flow", {})
    if not rear_cfg.get("enabled") or "back_hair" not in D:
        return []

    fh = float(pivots["face_h"])
    f_top = float(pivots["face_top_y"])
    chin_y = f_top + fh
    jaw_y = float(pivots["jaw_y"])
    cx = float(pivots["face_center"][0])
    bh_bb = rear_cfg["bbox"]
    drape = max(0.25 * fh, float(bh_bb[3]) - chin_y)
    drape_scale = float(rear_cfg.get("drape_scale", 1.0))
    gain_mul = float(rear_cfg.get("gain", 1.0))
    stroke_norm = 0.75 if has_spatial_teacher else 0.92

    # 1. Dampen only mid-backhair spatial curvature while preserving full 2D pitch & zero-crossing tangents
    d_bh = D["back_hair"]
    r_bh = np.asarray(d_bh["rest"], np.float64)
    y_bh = r_bh[..., 1]
    ax_keys, ay_keys = d_bh["bindings"][0][1], d_bh["bindings"][1][1]
    curv_mask = 0.97 * smooth((y_bh - (f_top + 0.087 * fh)) / (0.394 * fh)) * (
        1.0 - smooth((y_bh - (chin_y + 0.124 * fh)) / (0.464 * fh))
    )
    yaw_add_px = 0.0464 * fh * drape_scale
    yaw_span = max(0.35 * fh, 0.765 * drape)
    cell_h = (float(r_bh[-1, 0, 1]) - float(r_bh[0, 0, 1])) / max(1, r_bh.shape[0] - 1)
    cell_w = (float(r_bh[0, -1, 0]) - float(r_bh[0, 0, 0])) / max(1, r_bh.shape[1] - 1)
    sig_y = max(1.0, (0.0970 * fh) / max(1e-6, cell_h))
    sig_x = max(0.8, (0.0383 * fh) / max(1e-6, cell_w))
    new_bh_kfs = []
    for form, (ay, ax) in zip(d_bh["kfs"], itertools.product(ay_keys, ax_keys)):
        v = np.asarray(form, np.float64) - r_bh
        v = _mix(v, gaussian_filter(v, (sig_y, sig_x, 0.0), mode="nearest"), curv_mask)
        v[..., 0] += (float(ax) / 30.0) * yaw_add_px * smooth((y_bh - chin_y) / yaw_span)
        new_bh_kfs.append(r_bh + v)
    d_bh["kfs"] = new_bh_kfs
    d_bh["parent"] = "RearFast"

    # 2. 4-channel continuous Bernstein basis transient grids (`RearFast` + `RearSlow`)
    box = _enclosing_box([d_bh], pad=max(12.0, 0.01 * fh))
    g = rect_grid(box, 90, 38)
    t_top = f_top + 0.35 * fh
    t_span = max(0.45 * fh, (float(bh_bb[3]) - 0.35 * fh) - t_top)
    t = np.clip((g[..., 1] - t_top) / t_span, 0.0, 1.0)
    t = 0.56 * t + 0.44 * smooth(t)
    coeff = np.array([
        4.0 * t * ((1.0 - t) ** 3),
        6.0 * (t ** 2) * ((1.0 - t) ** 2),
        4.0 * (t ** 3) * (1.0 - t),
        t ** 4,
    ])
    scale_factors = calibrate_rear_flow_scale_factors()
    base_strokes = np.array([1.5 * 0.3434, 1.1 * 0.3434, 0.400, 0.99 * 0.460], dtype=np.float64) * fh
    gains = (base_strokes * stroke_norm * drape_scale * gain_mul) / np.maximum(1e-6, scale_factors)
    lifts = np.array([0.00155, 0.00464, 0.01083, 0.01933], dtype=np.float64) * fh * drape_scale * gain_mul
    breath_px = 0.01315 * fh * drape_scale
    p_keys = [-1.0, 0.0, 1.0]
    param_names = ("ParamRearNear", "ParamRearBridge", "ParamRear1", "ParamRear2")

    for i, (label, group, parent) in enumerate((("RearFast", (0, 1), "RearSlow"), ("RearSlow", (2, 3), "RearHead"))):
        forms = []
        bnds = [(param_names[j], p_keys) for j in group]
        if i == 0:
            bnds.append(("ParamBreath", [0.0, 1.0]))
        for breath, b_val, a_val in itertools.product(([0.0, 1.0] if i == 0 else [0.0]), p_keys, p_keys):
            f_grid = g.copy()
            if i == 0 and breath:
                f_grid[..., 0] += breath_px * breath * smooth(t)
            for j, z_val in zip(group, (a_val, b_val)):
                f_grid[..., 0] += coeff[j] * z_val * gains[j]
                f_grid[..., 1] -= coeff[j] * abs(z_val) * lifts[j]
            forms.append(f_grid)
        D[label] = {"kind": "phys", "parent": parent, "box": box, "rest": g, "kfs": forms, "bindings": bnds}

    # 3. Decoupled crown-locked parent chain (`RearHead -> RearBreath -> RearBody -> RearJoint`)
    top_parent = D["BodyRoot"]["parent"] if "BodyRoot" in D else None
    chain_specs = [
        ("HeadZ", "RearHead", "RearBreath"),
        ("UpperBody", "RearBreath", "RearBody"),
        ("BodyRoot", "RearBody", top_parent),
    ]
    for src, label, parent in chain_specs:
        if src not in D:
            continue
        base = D[src]
        r_src = np.asarray(base["rest"], np.float64)
        kfs_src = base["kfs"]
        ny_s, nx_s = r_src.shape[0] - 1, r_src.shape[1] - 1
        if ny_s < 28 or nx_s < 12:
            ry, rx = max(ny_s, 28), max(nx_s, 12)
            r0 = rect_grid(base["box"], ry, rx)
            ij = np.meshgrid(np.linspace(0, ny_s, ry + 1), np.linspace(0, nx_s, rx + 1), indexing="ij")
            kfs_src = [
                r0 + np.stack([map_coordinates(v, ij, order=1, mode="nearest") for v in (np.asarray(kf, np.float64) - r_src).transpose(2, 0, 1)], axis=-1)
                for kf in base["kfs"]
            ]
        else:
            r0 = r_src
        x, y = r0[..., 0], r0[..., 1]
        forms = []
        w_lev = smooth((y - (f_top + 0.335 * fh)) / max(0.60 * fh, 1.516 * fh * drape_scale))
        smooth_mask = 0.98 * smooth((y - (f_top + 0.080 * fh)) / (0.425 * fh))
        for kf, vs in zip(kfs_src, itertools.product(*(e[1] for e in base["bindings"][::-1]))):
            v = np.asarray(kf, np.float64) - r0
            if src == "HeadZ":
                az = float(vs[0])
                fade = smooth((y - (f_top + 0.242 * fh)) / (0.959 * fh))
                th = np.deg2rad(az * 0.36)
                goal = np.zeros_like(v)
                goal[..., 0] = 0.0758 * fh * (az / 30.0) + (np.cos(th) - 1.0) * (x - cx) * (1.0 - w_lev)
                goal[..., 1] = (np.sin(th) * (x - cx) + (np.cos(th) - 1.0) * (y - jaw_y)) * (1.0 - w_lev)
            elif src == "BodyRoot":
                bz, bx = float(vs[0]), float(vs[1])
                fade = smooth((y - (f_top + 0.142 * fh)) / (0.874 * fh))
                goal = np.zeros_like(v)
                goal[..., 0] = (bx / 10.0) * (
                    0.0464 * fh + 0.00773 * fh * smooth((y - (f_top + 0.621 * fh)) / (1.021 * fh))
                ) + 0.1431 * fh * (bz / 10.0)
                goal[..., 0] += (bx / 10.0) * (0.0572 * fh) * np.exp(-0.5 * (((y - (chin_y + 0.135 * fh)) / (0.271 * fh)) ** 2))
                goal[..., 1] = (x - cx) * (bz / 10.0) * 0.068 * (1.0 - w_lev) + v[..., 1] * 0.12
            else:
                fade = smooth((y - (f_top + 0.242 * fh)) / (0.959 * fh))
                goal = v
            move = _mix(v, goal, fade)
            move = _mix(move, gaussian_filter(move, (3.15, 1.75, 0.0), mode="nearest"), smooth_mask)
            forms.append(untangle_lattice_if_folded(r0 + move, r0))
        D[label] = dict(base, parent=parent, rest=r0, kfs=forms)

    if "JointResidual" in D and "RearBody" in D:
        base_jr = D["JointResidual"]
        r_jr = np.asarray(base_jr["rest"], np.float64)
        w_jr = smooth((r_jr[..., 1] - (f_top + 0.107 * fh)) / (0.541 * fh))
        fms_jr = []
        for kf in base_jr["kfs"]:
            v = np.asarray(kf, np.float64) - r_jr
            fms_jr.append(r_jr + _mix(v, gaussian_filter(v, (1.45, 1.2, 0.0), mode="nearest") * 0.65, w_jr))
        D["RearJoint"] = dict(base_jr, rest=r_jr, kfs=fms_jr)
        D["RearBody"]["parent"] = "RearJoint"

    return ["rear_near", "rear_bridge", "rear_1", "rear_2"]


def mesh_padding_for_deformer(
    deformer_name: str,
    raw_layers: List[Dict],
    layer_def: Dict[str, str],
    rects: List,
    plan: Dict,
) -> Optional[List[float]]:
    """Extra canvas-pixel bounding-box margin required on parent deformer so mesh keyforms stay inside `[0, 1]`."""
    if not plan.get("enabled"):
        return None
    pad = 0.0
    for li, L in enumerate(raw_layers):
        if rects[li] is None or layer_def.get(L["name"]) != deformer_name:
            continue
        role = L["role"]
        if role == "front_hair" and plan["ahoge"].get("enabled"):
            pad = max(pad, 0.42 * float(plan["ahoge"]["span_px"]) * float(plan["ahoge"]["gain"]))
        elif role.startswith("iris_") and plan["iris_jelly"].get("enabled"):
            side = role[-1]
            iw = float((plan["iris_jelly"]["eyes"].get(side) or {}).get("size", [120, 120])[0])
            pad = max(pad, 0.10 * iw * float(plan["iris_jelly"]["gain"]))
        elif role.startswith(("eye_upper_lash_", "outer_corner_hook_")) and plan["lid_flick"].get("enabled"):
            side = role[-1]
            lw = float((plan["lid_flick"]["sides"].get(side) or {}).get("lash_w", 200.0))
            pad = max(pad, 0.04 * lw * float(plan["lid_flick"]["gain"]))
    if pad <= 0.0:
        return None
    need = [np.inf, np.inf, -np.inf, -np.inf]
    for li, L in enumerate(raw_layers):
        if rects[li] is not None and layer_def.get(L["name"]) == deformer_name:
            _, _, _, cx0, cy0, w, h = rects[li]
            need = [min(need[0], cx0 - pad), min(need[1], cy0 - pad), max(need[2], cx0 + w + pad), max(need[3], cy0 + h + pad)]
    return need if np.isfinite(need[0]) else None


def apply_mesh_flow_bindings(
    layer: Dict,
    V_canvas: np.ndarray,
    dbox: Sequence[float],
    bindings: List,
    keyforms: List[np.ndarray],
    opacities: Optional[List[float]],
    plan: Dict,
) -> Tuple[List, List[np.ndarray], Optional[List[float]], List[str]]:
    """Attach zero-extra-layer mesh-level keyforms (`ahoge`, `bodice_cloth`, `iris_jelly`, `lid_flick`)."""
    if not plan.get("enabled"):
        return bindings, keyforms, opacities, []

    role = layer["role"]
    x, y = V_canvas[:, 0], V_canvas[:, 1]
    span = np.array([max(1e-6, float(dbox[2] - dbox[0])), max(1e-6, float(dbox[3] - dbox[1]))], dtype=np.float64)
    p_keys = [-1.0, 0.0, 1.0]
    extra: List[Tuple[str, List[float]]] = []
    added_chs: List[str] = []
    delta_fn = None

    if role == "front_hair" and plan["ahoge"].get("enabled"):
        ac = plan["ahoge"]
        stop_y, span_px, root_x = float(ac["stop_y"]), float(ac["span_px"]), float(ac["root_x"])
        g_mul = float(ac["gain"])
        w = smooth((stop_y - y) / span_px)
        if float(w.max()) > 1e-4:
            sm_keys = [0.0, 1.0] if ac.get("smile_link", True) else [0.0]
            extra = [("ParamAhoge", p_keys)] + ([("ParamCurlSmile", sm_keys)] if len(sm_keys) > 1 else [])
            added_chs.append("ahoge")

            def delta_fn(a: float, sm: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
                dx = g_mul * (0.28 * span_px * a + 0.091 * span_px * sm) * w
                dy = g_mul * ((x - root_x) * 0.135 * a - 0.058 * span_px * sm + 0.045 * span_px * abs(a)) * w
                return dx, dy

    elif role == "shirt" and plan["bodice_cloth"].get("enabled"):
        cc = plan["bodice_cloth"]
        fh = float(plan["face_h"])
        g_mul = float(cc["gain"])
        scx = float(cc["center_x"])
        w = (
            smooth((y - float(cc["top_lock_y"])) / max(8.0, float(cc["top_taper_px"])))
            * smooth((float(cc["bot_lock_y"]) - y) / max(8.0, float(cc["bot_taper_px"])))
            * smooth((float(cc["half_w_px"]) - np.abs(x - scx)) / max(8.0, float(cc["x_taper_px"])))
        )
        if float(w.max()) > 1e-4:
            extra = [("ParamClothX", p_keys), ("ParamClothY", p_keys)]
            added_chs.extend(["cloth_x", "cloth_y"])
            sh_w = max(12.0, float(cc["shear_w_px"]))

            def delta_fn(a: float, b: float) -> Tuple[np.ndarray, np.ndarray]:
                dx = g_mul * w * (0.0186 * fh * a + 0.0023 * fh * b * np.tanh((x - scx) / sh_w))
                dy = g_mul * w * (0.0263 * fh * b - 0.0035 * fh * abs(a))
                return dx, dy

    elif role.startswith("iris_") and plan["iris_jelly"].get("enabled"):
        side = role[-1]
        ic = plan["iris_jelly"]["eyes"].get(side)
        if ic:
            g_mul = float(plan["iris_jelly"]["gain"])
            icx, icy = float(ic["center"][0]), float(ic["center"][1])
            iw = max(24.0, float(ic["size"][0]))
            s_iris = iw / 151.0
            main_g = ic.get("main_glint")
            sub_g = ic.get("sub_glint")
            sig_m = max(3.0, 0.16 * iw)
            sig_s = max(2.0, 0.093 * iw)
            main_w = np.exp(-0.5 * (((x - main_g[1]) ** 2 + (y - main_g[2]) ** 2) / (sig_m ** 2))) if main_g else 0.0
            sub_w = np.exp(-0.5 * (((x - sub_g[1]) ** 2 + (y - sub_g[2]) ** 2) / (sig_s ** 2))) if sub_g else 0.0
            extra = [("ParamJellyX", p_keys), (f"ParamJellyY{side}", p_keys)]
            added_chs.extend(["jelly_x", f"jelly_y_{side}"])

            def delta_fn(a: float, b: float) -> Tuple[np.ndarray, np.ndarray]:
                dx = g_mul * (a * s_iris * (2.3 + 6.5 * main_w - 5.4 * sub_w) + 0.018 * (a - b) * (x - icx))
                dy = g_mul * (b * s_iris * (2.8 + 4.8 * main_w + 1.9 * sub_w) - 0.018 * (a - b) * (y - icy))
                return dx, dy

    elif role.startswith(("eye_upper_lash_", "outer_corner_hook_")) and plan["lid_flick"].get("enabled"):
        side = role[-1]
        fc = plan["lid_flick"]["sides"].get(side)
        if fc:
            g_mul = float(plan["lid_flick"]["gain"])
            sg = -1.0 if side == "R" else 1.0
            lw = float(fc["lash_w"])
            x_in = float(fc["x_inner"])
            w = smooth((sg * (x - x_in) - float(fc["hinge_offset"])) / max(6.0, float(fc["hinge_span"])))
            if float(w.max()) > 1e-4:
                extra = [(f"ParamFlick{side}", p_keys), (f"ParamEye{side}Open", [0.0, 0.25, 0.8, 1.0])]
                added_chs.append(f"flick_{side}")

                def delta_fn(a: float, o: float) -> Tuple[np.ndarray, np.ndarray]:
                    open_gate = float(smooth((o - 0.25) / 0.55))
                    dx = g_mul * w * a * open_gate * (0.0054 * lw) * sg
                    dy = g_mul * w * a * open_gate * (0.0235 * lw)
                    return dx, dy

    existing_pids = {p for p, _ in bindings}
    if not extra or delta_fn is None or any(p in existing_pids for p, _ in extra):
        return bindings, keyforms, opacities, []

    op0 = opacities if opacities is not None else [1.0] * len(keyforms)
    new_kfs: List[np.ndarray] = []
    new_ops: List[float] = []
    if len(extra) == 1:
        for a_val in extra[0][1]:
            dx, dy = delta_fn(float(a_val))
            off = np.stack([dx, dy], axis=1) / span
            for kf, op in zip(keyforms, op0):
                new_kfs.append(kf + off)
                new_ops.append(op)
    else:
        # Cubism keyform order: earlier binding varies faster (`existing` fastest -> `extra[0]` -> `extra[1]`).
        for b_val, a_val in itertools.product(extra[1][1], extra[0][1]):
            dx, dy = delta_fn(float(a_val), float(b_val))
            off = np.stack([dx, dy], axis=1) / span
            for kf, op in zip(keyforms, op0):
                new_kfs.append(kf + off)
                new_ops.append(op)

    out_ops = new_ops if opacities is not None else None
    return list(bindings) + extra, new_kfs, out_ops, added_chs
