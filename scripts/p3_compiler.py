# -*- coding: utf-8 -*-
"""Character-Agnostic Live2D Cubism .moc3 / VTube Studio Model Compiler (`p3_compiler.py`).

Pure CPU (<3 seconds). Zero character coordinate hardcoding:
  * Automatically derives all kinematic pivots (HeadZ neck-top pivot, NeckZ jaw-to-collar Hermite bend,
    ear base-to-tip axes, ponytail root-to-tip axis, UpperBody chest breath, BodyRoot waist pivot)
    directly from `layers_manifest.json` bounding boxes and alpha masks.
  * Standardized `[-1.0, +1.0]` 2-link pendulum physics deformers paired with auto-calibrated
    `CubismPhysics` `.physics3.json` (`cubism_physics_sim.py`).
  * Emits VTube Studio plug-and-play directories (`<name>/` and optional `<name>_transbrow/`),
    complete with `.moc3`, `.model3.json`, `*_nophys.model3.json`, `.physics3.json`, `.cdi3.json`,
    pre-mapped `.vtube.json`, and optional `.cmo3` (when `moc2cmo` is installed).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import time
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from cubism_physics_sim import build_and_calibrate_physics3
from moc3_writer import MocBuilder, extend_deformer, grid_mesh, pack_atlas, product_keys, to_uv
from p1_core_ops import alpha_bbox, disk
from p2_distill_cli import rect_grid, run_p2_distill, untangle_lattice_if_folded
from psd_packager import SOFT_ROLES, decode_mouth_mask_sqrt, read_psd_layers


# ============================================================================
# Geometry Helpers & Automatic Pivot Derivation
# ============================================================================
def _rot2d(pts: np.ndarray, pivot: Tuple[float, float], deg: float) -> np.ndarray:
    if abs(deg) < 1e-7:
        return pts.copy()
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    px, py = float(pivot[0]), float(pivot[1])
    dx = pts[..., 0] - px
    dy = pts[..., 1] - py
    return np.stack([px + dx * c - dy * s, py + dx * s + dy * c], axis=-1)


def _enclosing_box(deformers: Sequence[Dict], pad: float = 40.0) -> Tuple[float, float, float, float]:
    uniq = []
    seen = set()
    for d in deformers:
        for k in d["kfs"]:
            oid = id(k)
            if oid not in seen:
                seen.add(oid)
                uniq.append(np.asarray(k, np.float64).reshape(-1, 2))
    pts = np.concatenate(uniq, axis=0)
    return (
        float(pts[:, 0].min() - pad),
        float(pts[:, 1].min() - pad),
        float(pts[:, 0].max() + pad),
        float(pts[:, 1].max() + pad),
    )


def _clean_layer_alpha(rgba: np.ndarray, role: str) -> np.ndarray:
    out = rgba.copy()
    a = out[..., 3]
    if int(a.max()) == 0:
        return out
    # P1.5 has already checked isolated specks. Dropping weak nonzero samples
    # again here would recreate stair steps on the outline before atlas bleeding.
    out[a == 0] = 0
    return out


def _extremal_axis_from_alpha(
    layer_dict: Dict,
    anchor_xy: Tuple[float, float],
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Find proximal root `p_base` (closest 15% to `anchor_xy`) and distal tip `p_tip` (farthest 10%)."""
    yy, xx = np.nonzero(layer_dict["rgba"][..., 3] > 32)
    if len(xx) < 16:
        x0, y0 = layer_dict["x0"], layer_dict["y0"]
        h, w = layer_dict["rgba"].shape[:2]
        return (float(x0 + 0.5 * w), float(y0 + 0.2 * h)), (float(x0 + 0.5 * w), float(y0 + 0.9 * h))
    gx = xx.astype(np.float64) + layer_dict["x0"]
    gy = yy.astype(np.float64) + layer_dict["y0"]
    d2 = (gx - anchor_xy[0]) ** 2 + (gy - anchor_xy[1]) ** 2
    order = np.argsort(d2)
    n_base = max(4, int(0.15 * len(order)))
    n_tip = max(4, int(0.10 * len(order)))
    p_base = (float(gx[order[:n_base]].mean()), float(gy[order[:n_base]].mean()))
    p_tip = (float(gx[order[-n_tip:]].mean()), float(gy[order[-n_tip:]].mean()))
    return p_base, p_tip


def derive_character_pivots(raw_layers: List[Dict], canvas_wh: Tuple[int, int], tier: str) -> Dict:
    W, H = canvas_wh
    by_role = {L["role"]: L for L in raw_layers}

    def _c_bb(role: str) -> Optional[List[int]]:
        if role not in by_role:
            return None
        L = by_role[role]
        bb = alpha_bbox(L["rgba"], thr=24)
        if not bb:
            return None
        return [L["x0"] + bb[0], L["y0"] + bb[1], L["x0"] + bb[2], L["y0"] + bb[3]]

    f_bb = _c_bb("face_base") or [W // 3, H // 8, 2 * W // 3, H // 2]
    n_bb = _c_bb("neck") or [int(0.4 * W), f_bb[3] - 20, int(0.6 * W), min(H, f_bb[3] + 80)]
    face_cx = 0.5 * (f_bb[0] + f_bb[2])
    face_cy = 0.5 * (f_bb[1] + f_bb[3])
    face_h = max(64.0, float(f_bb[3] - f_bb[1]))

    jaw_y = float(f_bb[3] - 0.06 * face_h)
    head_pivot = (face_cx, jaw_y)
    collar_y = float(n_bb[3] - 0.12 * max(20.0, n_bb[3] - n_bb[1]))
    if collar_y <= jaw_y + 12.0:
        collar_y = jaw_y + max(32.0, 0.18 * face_h)

    sk_bb = _c_bb("skirt")
    sh_bb = _c_bb("shirt") or _c_bb("body")
    if tier == "fullbody" and sk_bb:
        waist_pivot = (face_cx, float(sk_bb[1] + 0.15 * (sk_bb[3] - sk_bb[1])))
    elif sh_bb:
        waist_pivot = (face_cx, float(sh_bb[3]))
    else:
        waist_pivot = (face_cx, float(H))

    return {
        "face_center": (face_cx, face_cy),
        "face_h": face_h,
        "face_top_y": float(f_bb[1]),
        "jaw_y": jaw_y,
        "collar_y": collar_y,
        "head_pivot": head_pivot,
        "waist_pivot": waist_pivot,
    }


# ============================================================================
# 2-Link Physics & Full-Body / Portrait Kinematic Tree Wrapper
# ============================================================================
def wrap_kinematics_and_2link_physics(
    D: Dict[str, Dict],
    raw_layers: List[Dict],
    layer_def: Dict[str, str],
    pivots: Dict,
    tier: str,
    flow_plan: Optional[Dict] = None,
    tail_parent: str = "HeadZ",
) -> List[str]:
    """Wrap P2 head/expression deformers in normalized [-1, 1] 2-link physics & VTS tracking deformers."""
    active_phys: List[str] = []
    fh = pivots["face_h"]
    f_top = pivots["face_top_y"]
    f_center = pivots["face_center"]
    p_keys = [-1.0, 0.0, 1.0]

    by_role = {L["role"]: L for L in raw_layers}

    # Ensure standalone fullbody garment groups have base rest deformers if not in P2 head dict
    for L in raw_layers:
        if L['role'].startswith(('SkirtCast_', 'ShirtCast_')) or L['role']=='collar_fill':continue
        g = L["group"]
        if g not in D:
            bb = alpha_bbox(L["rgba"], thr=0)
            if not bb:
                continue
            cbox = (float(L["x0"] + bb[0] - 20), float(L["y0"] + bb[1] - 20), float(L["x0"] + bb[2] + 20), float(L["y0"] + bb[3] + 20))
            rg = rect_grid(cbox, 2, 2)
            D[g] = {"parent": None, "rest": rg, "kfs": [rg], "box": cbox, "kind": "body_part", "bindings": []}

    # 1. Front Bangs 2-link pendulum (`ParamHairFront1` x `ParamHairFront2`)
    if "front_hair" in D:
        box_fh = _enclosing_box([D["front_hair"]], pad=28.0)
        rest_fh = rect_grid(box_fh, 4, 2)
        ys = rest_fh[:, :, 1]
        u = np.clip((ys - (f_top + 0.10 * fh)) / max(1.0, box_fh[3] - (f_top + 0.10 * fh)), 0.0, 1.0)
        w1 = u ** 1.3
        w2 = u ** 2.1
        amp_fh = 0.032 * fh
        kfs_fh = []
        for p2 in p_keys:
            for p1 in p_keys:
                g = rest_fh.copy()
                g[..., 0] += amp_fh * (0.62 * p1 * w1 + 0.38 * p2 * w2)
                kfs_fh.append(untangle_lattice_if_folded(g, rest_fh))
        D["Phys_FrontHair"] = {
            "parent": "HeadZ",
            "rest": rest_fh,
            "kfs": kfs_fh,
            "box": box_fh,
            "kind": "phys",
            "bindings": [("ParamHairFront1", p_keys), ("ParamHairFront2", p_keys)],
        }
        D["front_hair"]["parent"] = "Phys_FrontHair"
        active_phys.append("front_hair")

    # 2. Side Hair 2-link pendulum (`ParamHairSide1` x `ParamHairSide2`)
    sh_kids = [D[g] for g in ("side_hair_R", "side_hair_L") if g in D]
    if sh_kids:
        box_sh = _enclosing_box(sh_kids, pad=36.0)
        rest_sh = rect_grid(box_sh, 5, 2)
        ys = rest_sh[:, :, 1]
        u = np.clip((ys - (f_top + 0.32 * fh)) / max(1.0, box_sh[3] - (f_top + 0.32 * fh)), 0.0, 1.0)
        w1, w2 = u ** 1.25, u ** 2.15
        amp_sh = 0.072 * fh
        kfs_sh = []
        for p2 in p_keys:
            for p1 in p_keys:
                g = rest_sh.copy()
                g[..., 0] += amp_sh * (0.58 * p1 * w1 + 0.42 * p2 * w2)
                kfs_sh.append(untangle_lattice_if_folded(g, rest_sh))
        D["Phys_SideHair"] = {
            "parent": "HeadZ",
            "rest": rest_sh,
            "kfs": kfs_sh,
            "box": box_sh,
            "kind": "phys",
            "bindings": [("ParamHairSide1", p_keys), ("ParamHairSide2", p_keys)],
        }
        for g in ("side_hair_R", "side_hair_L"):
            if g in D:
                D[g]["parent"] = "Phys_SideHair"
        active_phys.append("side_hair")

    # 3. Ponytail 2-link pendulum (`ParamTailSwing1` x `ParamTailSwing2`)
    # `tail_parent="BodyRoot"` (animal cat-tail mode): parent under pelvis/BodyRoot and freeze the
    # inner THA4 head-lattice kfs to rest so head ParamAngleX/Y never drags the cat tail.
    from tail_axes import axes, swing
    cat_tail_body = (str(tail_parent) == "BodyRoot")
    for suffix in ('', '_R', '_L'):
        g,role='tail'+suffix,'ponytail'+suffix
        if g not in D or role not in by_role:continue
        if cat_tail_body:
            rest_g = np.asarray(D[g]["rest"], np.float64)
            D[g]["kfs"] = [rest_g.copy() for _ in D[g]["kfs"]]
            D[g]["box"] = (float(rest_g[0, 0, 0]), float(rest_g[0, 0, 1]), float(rest_g[-1, -1, 0]), float(rest_g[-1, -1, 1]))
        roots=axes(by_role[role],f_center,_extremal_axis_from_alpha)
        tag=suffix.lstrip('_'); name='Phys_Tail'+tag
        box_t=_enclosing_box([D[g]],pad=44.)
        rest_t=rect_grid(box_t,12,16 if len(roots)==2 else 6)
        kfs_t=[untangle_lattice_if_folded(swing(rest_t,roots,f_center[0],p1,p2,_rot2d),rest_t)
               for p2 in p_keys for p1 in p_keys]
        D[name]=dict(parent=('BodyRoot' if cat_tail_body else 'HeadZ'),rest=rest_t,kfs=kfs_t,box=box_t,kind='phys',
                     bindings=[(f'ParamTail{tag}Swing{i}',p_keys) for i in (1,2)])
        D[g]['parent']=name
        pivots[g+'_axes']=roots
        active_phys.append(role)

    if 'pendant' in D and 'pendant' in by_role:
        box=_enclosing_box([D['pendant']],pad=max(24., 0.08 * fh))
        rest=rect_grid(box,4,3)
        p_ld=by_role['pendant']
        pyy,pxx=np.nonzero(p_ld['rgba'][...,3]>32)
        if len(pxx)>=8:
            top_ord=np.argsort(pyy)[:max(4,int(0.10*len(pyy)))]
            anchor=(float(pxx[top_ord].mean()+p_ld['x0']),float(pyy[top_ord].mean()+p_ld['y0']))
        else:
            anchor,_=_extremal_axis_from_alpha(p_ld,f_center)
        D['Phys_Pendant']=dict(parent='UpperBody',rest=rest,box=box,kind='phys',
            kfs=[_rot2d(rest,anchor,10.*v) for v in p_keys],bindings=[('ParamPendantSwing',p_keys)])
        D['pendant']['parent']='Phys_Pendant'
        active_phys.append('pendant')

    # 4. Bilateral Ear Micro-Twitch (`ParamEarTwitchR` / `ParamEarTwitchL`)
    for s in ("R", "L"):
        ge = f"ear_{s}"
        if ge in D and ge in by_role:
            p_base, p_tip = _extremal_axis_from_alpha(by_role[ge], f_center)
            box_e = _enclosing_box([D[ge]], pad=30.0)
            rest_e = rect_grid(box_e, 3, 3)
            axis = np.array([p_tip[0] - p_base[0], p_tip[1] - p_base[1]], np.float64)
            alen2 = max(1e-4, float(np.dot(axis, axis)))
            rel = rest_e - np.array(p_base)[None, None, :]
            t_proj = np.clip((rel[..., 0] * axis[0] + rel[..., 1] * axis[1]) / alen2, 0.0, 1.0)
            w_e = (t_proj ** 1.7)[..., None]
            pid = f"ParamEarTwitch{s}"
            kfs_e = [untangle_lattice_if_folded(rest_e + (_rot2d(rest_e, p_base, 3.8 * v) - rest_e) * w_e, rest_e) for v in p_keys]
            D[f"Phys_Ear{s}"] = {"parent": "HeadZ", "rest": rest_e, "kfs": kfs_e, "box": box_e, "kind": "phys", "bindings": [(pid, p_keys)]}
            D[ge]["parent"] = f"Phys_Ear{s}"
            active_phys.append(ge)

    # 5. Full-body Garment Physics (Ribbon, CoatFlaps, Skirt)
    if "ribbon" in D:
        box_rb = _enclosing_box([D["ribbon"]], pad=24.0)
        rest_rb = rect_grid(box_rb, 3, 2)
        u = np.clip((rest_rb[..., 1] - box_rb[1]) / max(1.0, box_rb[3] - box_rb[1]), 0.0, 1.0)[..., None]
        amp_rb = 0.032 * fh
        kfs_rb = [untangle_lattice_if_folded(rest_rb + np.array([amp_rb * v, 0.0]) * (u ** 1.4), rest_rb) for v in p_keys]
        D["Phys_Ribbon"] = {"parent": "UpperBody", "rest": rest_rb, "kfs": kfs_rb, "box": box_rb, "kind": "phys", "bindings": [("ParamRibbonSwing", p_keys)]}
        D["ribbon"]["parent"] = "Phys_Ribbon"
        active_phys.append("ribbon")

    cf_kids = [D[g] for g in ("coat_flap_R", "coat_flap_L") if g in D]
    if cf_kids:
        box_cf = _enclosing_box(cf_kids, pad=28.0)
        rest_cf = rect_grid(box_cf, 4, 2)
        u = np.clip((rest_cf[..., 1] - box_cf[1]) / max(1.0, box_cf[3] - box_cf[1]), 0.0, 1.0)
        amp_cf = 0.045 * fh
        kfs_cf = []
        for p2 in p_keys:
            for p1 in p_keys:
                g = rest_cf.copy()
                g[..., 0] += amp_cf * (0.6 * p1 * (u ** 1.3) + 0.4 * p2 * (u ** 2.1))
                kfs_cf.append(untangle_lattice_if_folded(g, rest_cf))
        D["Phys_CoatFlap"] = {
            "parent": "UpperBody",
            "rest": rest_cf,
            "kfs": kfs_cf,
            "box": box_cf,
            "kind": "phys",
            "bindings": [("ParamCoatFlap1", p_keys), ("ParamCoatFlap2", p_keys)],
        }
        for g in ("coat_flap_R", "coat_flap_L"):
            if g in D:
                D[g]["parent"] = "Phys_CoatFlap"
        active_phys.append("coat_flap")

    skirt_flow_on = True if not flow_plan else bool(flow_plan.get("skirt_flow", {}).get("enabled", True))
    if "skirt" in D and skirt_flow_on:
        box_sk = _enclosing_box([D["skirt"]], pad=32.0)
        rest_sk = rect_grid(box_sk, 4, 3)
        u = np.clip((rest_sk[..., 1] - box_sk[1]) / max(1.0, box_sk[3] - box_sk[1]), 0.0, 1.0)
        amp_sk = 0.055 * fh
        kfs_sk = []
        for p2 in p_keys:
            for p1 in p_keys:
                g = rest_sk.copy()
                g[..., 0] += amp_sk * (0.58 * p1 * (u ** 1.3) + 0.42 * p2 * (u ** 2.1))
                kfs_sk.append(untangle_lattice_if_folded(g, rest_sk))
        D["Phys_Skirt"] = {
            "parent": "BodyRoot",
            "rest": rest_sk,
            "kfs": kfs_sk,
            "box": box_sk,
            "kind": "phys",
            "bindings": [("ParamSkirtSwing1", p_keys), ("ParamSkirtSwing2", p_keys)],
        }
        D["skirt"]["parent"] = "Phys_Skirt"
        active_phys.append("skirt")

    # 6. HeadZ rigid roll wrapper (`ParamAngleZ` +-15 deg around automatic jaw/neck-top pivot)
    non_head_roots = {
        "body", "neck", "shirt", "collar", "ornament", "pendant",
        "coat_back", "arm_R", "arm_L", "coat_flap_R", "coat_flap_L", "ribbon", "skirt", "leg_R", "leg_L",
        "Phys_Ribbon", "Phys_Pendant", "Phys_CoatFlap", "Phys_Skirt",
    }
    for n, d in list(D.items()):
        if d["parent"] is None and n not in non_head_roots and n != "HeadZ":
            d["parent"] = "HeadZ"

    head_kids = [d for d in D.values() if d["parent"] == "HeadZ"]
    az_keys = [-30.0, -15.0, 0.0, 15.0, 30.0]
    box_hz = _enclosing_box(head_kids, pad=64.0)
    rest_hz = rect_grid(box_hz, 16, 12)
    D["HeadZ"] = {
        "parent": "UpperBody",
        "rest": rest_hz,
        "kfs": [_rot2d(rest_hz, pivots["head_pivot"], (az / 30.0) * 15.0) for az in az_keys],
        "box": box_hz,
        "kind": "vts",
        "bindings": [("ParamAngleZ", az_keys)],
    }

    # 7. NeckZ Hermite bend wrapper (jaw-locked top -> collar-anchored bottom, 0 seam tear)
    if "neck" in D:
        box_nz = _enclosing_box([D["neck"]], pad=32.0)
        rest_nz = rect_grid(box_nz, 12, 2)
        ys_nz = rest_nz[:, 0, 1]
        u_nz = np.clip((pivots["collar_y"] - ys_nz) / max(12.0, pivots["collar_y"] - pivots["jaw_y"]), 0.0, 1.0)
        w_nz = (u_nz * u_nz * (3.0 - 2.0 * u_nz))[:, None, None]
        kfs_nz = [rest_nz + (_rot2d(rest_nz, pivots["head_pivot"], (az / 30.0) * 15.0) - rest_nz) * w_nz for az in az_keys]
        D["NeckZ"] = {"parent": "UpperBody", "rest": rest_nz, "kfs": kfs_nz, "box": box_nz, "kind": "vts", "bindings": [("ParamAngleZ", az_keys)]}
        D["neck"]["parent"] = "NeckZ"

    # 8. UpperBody wrapper (`ParamBodyAngleY` x `ParamBreath` chest expansion & shoulder lift)
    for g_ub in ("body", "shirt", "collar", "ornament", "pendant", "coat_back", "arm_R", "arm_L"):
        if g_ub in D and D[g_ub]["parent"] is None:
            D[g_ub]["parent"] = "UpperBody"
    ub_kids = [d for d in D.values() if d["parent"] == "UpperBody"]
    box_ub = _enclosing_box(ub_kids, pad=64.0)
    rest_ub = rect_grid(box_ub, 12, 8)
    by_keys = [-10.0, 0.0, 10.0]
    br_keys = [0.0, 1.0]
    kfs_ub = []
    for br in br_keys:
        for by in by_keys:
            g = rest_ub.copy()
            # Bottom row anchored at waist/collar, upper rows breathe & pitch slightly
            top_w = np.clip((box_ub[3] - g[..., 1]) / max(1.0, box_ub[3] - box_ub[1]), 0.0, 1.0)
            g[..., 0] = f_center[0] + (g[..., 0] - f_center[0]) * (1.0 + 0.008 * br * top_w)
            g[..., 1] += (-0.012 * fh * br - 0.018 * fh * (by / 10.0)) * top_w
            kfs_ub.append(untangle_lattice_if_folded(g, rest_ub))
    D["UpperBody"] = {
        "parent": "BodyRoot",
        "rest": rest_ub,
        "kfs": kfs_ub,
        "box": box_ub,
        "kind": "vts",
        "bindings": [("ParamBodyAngleY", by_keys), ("ParamBreath", br_keys)],
    }

    # 9. BodyRoot wrapper (`ParamBodyAngleX` x `ParamBodyAngleZ`, legs & non-swing trousers/shorts anchored under pelvis)
    for g_lower in ("skirt", "leg_R", "leg_L"):
        if g_lower in D and D[g_lower]["parent"] is None:
            D[g_lower]["parent"] = "BodyRoot"
    br_kids = [d for d in D.values() if d["parent"] == "BodyRoot"]
    box_br = _enclosing_box(br_kids, pad=96.0)
    rest_br = rect_grid(box_br, 2, 1) if tier == "fullbody" else rect_grid(box_br, 1, 1)
    bx_keys = [-10.0, 0.0, 10.0]
    bz_keys = [-10.0, 0.0, 10.0]
    kfs_br = []
    for bz in bz_keys:
        for bx in bx_keys:
            deg = (bz / 10.0) * 3.2
            rot = _rot2d(rest_br, pivots["waist_pivot"], deg)
            rot[..., 0] += (bx / 10.0) * (0.035 * fh)
            if tier == "fullbody":
                # Keep bottom row (feet/lower legs below waist) anchored smoothly
                above_w = np.clip((box_br[3] - rest_br[..., 1]) / max(1.0, box_br[3] - box_br[1]), 0.0, 1.0)[..., None]
                pts = rest_br + (rot - rest_br) * above_w
            else:
                pts = rot
            kfs_br.append(untangle_lattice_if_folded(pts, rest_br))
    D["BodyRoot"] = {
        "parent": None,
        "rest": rest_br,
        "kfs": kfs_br,
        "box": box_br,
        "kind": "vts",
        "bindings": [("ParamBodyAngleX", bx_keys), ("ParamBodyAngleZ", bz_keys)],
    }
    if tier=='fullbody':
        from body_binding import apply
        apply(D,raw_layers,layer_def,pivots,active_phys)
    return active_phys


# ============================================================================
# VTube Studio & Cubism Companion JSON Generators
# ============================================================================
ALL_MODEL_PARAMS = [
    ("ParamAngleX", -30.0, 30.0, 0.0, "角度 X (Yaw)"),
    ("ParamAngleY", -30.0, 30.0, 0.0, "角度 Y (Pitch)"),
    ("ParamAngleZ", -30.0, 30.0, 0.0, "角度 Z (Roll)"),
    ("ParamEyeROpen", 0.0, 1.0, 1.0, "右眼开合"),
    ("ParamEyeRSmile", 0.0, 1.0, 0.0, "右眼微笑"),
    ("ParamEyeLOpen", 0.0, 1.0, 1.0, "左眼开合"),
    ("ParamEyeLSmile", 0.0, 1.0, 0.0, "左眼微笑"),
    ("ParamEyeBallX", -1.0, 1.0, 0.0, "眼球 X"),
    ("ParamEyeBallY", -1.0, 1.0, 0.0, "眼球 Y"),
    ("ParamBrowRY", -1.0, 1.0, 0.0, "右眉上下"),
    ("ParamBrowRForm", -1.0, 1.0, 0.0, "右眉变形"),
    ("ParamBrowLY", -1.0, 1.0, 0.0, "左眉上下"),
    ("ParamBrowLForm", -1.0, 1.0, 0.0, "左眉变形"),
    ('ParamMouthForm',-1.,1.,0.,'嘴角弧度'),
    ('ParamBrowRAngle',-1.,1.,0.,'右眉角度'),('ParamBrowLAngle',-1.,1.,0.,'左眉角度'),
    ('ParamBowTipL',-1.,1.,0.,'领结末端'),('ParamSleeve1',-1.,1.,0.,'袖口跟随'),('ParamSleeve2',-1.,1.,0.,'袖口余摆'),
    ("ParamMouthOpenY", 0.0, 1.0, 0.0, "嘴巴开合"),
    ("ParamCheek", 0.0, 1.0, 1.0, "脸颊泛红"),
    ("ParamBodyAngleX", -10.0, 10.0, 0.0, "身体旋转 X"),
    ("ParamBodyAngleY", -10.0, 10.0, 0.0, "身体旋转 Y"),
    ("ParamBodyAngleZ", -10.0, 10.0, 0.0, "身体旋转 Z"),
    ("ParamBreath", 0.0, 1.0, 0.0, "呼吸"),
    ("ParamHairFront1", -1.0, 1.0, 0.0, "前发摇动 1"),
    ("ParamHairFront2", -1.0, 1.0, 0.0, "前发摇动 2"),
    ("ParamHairSide1", -1.0, 1.0, 0.0, "侧发摇动 1"),
    ("ParamHairSide2", -1.0, 1.0, 0.0, "侧发摇动 2"),
    ("ParamTailSwing1", -1.0, 1.0, 0.0, "马尾摇动 1"),
    ("ParamTailSwing2", -1.0, 1.0, 0.0, "马尾摇动 2"),
    *[(f'ParamTail{s}Swing{i}',-1.,1.,0.,f'马尾 {s} {i}') for s in 'RL' for i in (1,2)],
    ('ParamPendantSwing',-1.,1.,0.,'挂件摇动'),
    ("ParamEarTwitchR", -1.0, 1.0, 0.0, "右耳微动"),
    ("ParamEarTwitchL", -1.0, 1.0, 0.0, "左耳微动"),
    ("ParamRibbonSwing", -1.0, 1.0, 0.0, "领结摇动"),
    ("ParamCoatFlap1", -1.0, 1.0, 0.0, "衣摆翻领 1"),
    ("ParamCoatFlap2", -1.0, 1.0, 0.0, "衣摆翻领 2"),
    ("ParamSkirtSwing1", -1.0, 1.0, 0.0, "裙摆摇动 1"),
    ("ParamSkirtSwing2", -1.0, 1.0, 0.0, "裙摆摇动 2"),
    ("ParamRearNear", -1.0, 1.0, 0.0, "后发根段惯性"),
    ("ParamRearBridge", -1.0, 1.0, 0.0, "后发桥段惯性"),
    ("ParamRear1", -1.0, 1.0, 0.0, "后发中段惯性"),
    ("ParamRear2", -1.0, 1.0, 0.0, "后发末梢惯性"),
    ("ParamAhoge", -1.0, 1.0, 0.0, "呆毛弹跳"),
    ("ParamClothX", -1.0, 1.0, 0.0, "衣身横向弹性"),
    ("ParamClothY", -1.0, 1.0, 0.0, "衣身纵向弹性"),
    ("ParamJellyX", -1.0, 1.0, 0.0, "虹膜果冻横向"),
    ("ParamJellyYR", -1.0, 1.0, 0.0, "右虹膜果冻纵向"),
    ("ParamJellyYL", -1.0, 1.0, 0.0, "左虹膜果冻纵向"),
    ("ParamFlickR", -1.0, 1.0, 0.0, "右眼尾微颤"),
    ("ParamFlickL", -1.0, 1.0, 0.0, "左眼尾微颤"),
    ("ParamCurlSmile", 0.0, 1.0, 0.0, "呆毛微笑联动"),
    ("ParamA", 0.0, 1.0, 0.0, "Voice A"),
    ("ParamI", 0.0, 1.0, 0.0, "Voice I"),
    ("ParamU", 0.0, 1.0, 0.0, "Voice U"),
    ("ParamE", 0.0, 1.0, 0.0, "Voice E"),
    ("ParamO", 0.0, 1.0, 0.0, "Voice O"),
    ("ParamSilence", 0.0, 1.0, 1.0, "Voice Silence"),
]


def build_vtube_json(model_name: str, decoupled_smile: bool = False, vowel_lipsync: bool = True) -> Dict:
    smile_form_bind = (
        ("MouthSmile", "ParamMouthForm", 0.0, 0.90, round(-0.22 / 0.68, 6), 1.0)
        if decoupled_smile
        else ("MouthSmile", "ParamMouthForm", 0.30, 0.90, 0.0, 0.85)
    )
    bindings = [
        ("FaceAngleX", "ParamAngleX", -30, 30, -30, 30),
        ("FaceAngleY", "ParamAngleY", -20, 20, -30, 30),
        ("FaceAngleZ", "ParamAngleZ", -30, 30, -30, 30),
        ("FaceAngleX", "ParamBodyAngleX", -30, 30, -10, 10),
        ("FaceAngleY", "ParamBodyAngleY", -25, 25, -10, 10),
        ("FaceAngleZ", "ParamBodyAngleZ", -30, 30, -10, 10),
        ("EyeOpenRight", "ParamEyeROpen", 0.12, 0.58, 0.0, 1.0),
        ("EyeOpenLeft", "ParamEyeLOpen", 0.12, 0.58, 0.0, 1.0),
        ("MouthSmile", "ParamEyeRSmile", 0.35, 0.90, 0.0, 1.0),
        ("MouthSmile", "ParamEyeLSmile", 0.35, 0.90, 0.0, 1.0),
        smile_form_bind,
        ("MouthSmile", "ParamCurlSmile", 0.30, 0.90, 0.0, 0.85),
        ("BrowRightY", "ParamBrowRAngle", 0.0, 1.0, -0.80, 0.80),
        ("BrowLeftY", "ParamBrowLAngle", 0.0, 1.0, -0.80, 0.80),
        ("BrowRightY", "ParamBrowRForm", 0.0, 1.0, -0.85, 0.85),
        ("BrowLeftY", "ParamBrowLForm", 0.0, 1.0, -0.85, 0.85),
        ("EyeRightX", "ParamEyeBallX", -1.0, 1.0, 1.0, -1.0),
        ("EyeRightY", "ParamEyeBallY", -1.0, 1.0, -1.0, 1.0),
        ("BrowRightY", "ParamBrowRY", 0.0, 1.0, -1.0, 1.0),
        ("BrowLeftY", "ParamBrowLY", 0.0, 1.0, -1.0, 1.0),
        ("MouthOpen", "ParamMouthOpenY", 0.10, 0.68, 0.0, 1.0),
    ]
    if vowel_lipsync:
        for v in ("A", "I", "U", "E", "O", "Silence"):
            bindings.append((f"Voice{v}", f"Param{v}", 0.0, 1.0, 0.0, 1.0))
    return {
        "Version": 1,
        "Name": model_name,
        "ModelID": uuid.uuid4().hex,
        "FileReferences": {"Icon": "", "Model": f"{model_name}.model3.json"},
        "ModelPositionMovement": {
            "Use": True,
            "X": 6,
            "Y": 6,
            "Z": 8,
            "SmoothingX": 10,
            "SmoothingY": 10,
            "SmoothingZ": 10,
        },
        "PhysicsSettings": {"Use": True, "UseLegacyPhysics": False, "Live2DPhysicsFPS": 3, "PhysicsStrength": 72, "WindStrength": 0, "DraggingPhysicsStrength": 50},
        "ParameterSettings": [
            {
                "Folder": "",
                "Name": ("Voice" + out_p.removeprefix("Param")) if inp.startswith("Voice") else out_p.removeprefix("Param"),
                "Input": inp,
                "InputRangeLower": ilo,
                "InputRangeUpper": ihi,
                "OutputLive2D": out_p,
                "OutputRangeLower": olo,
                "OutputRangeUpper": ohi,
                "ClampInput": inp.startswith(("Mouth", "EyeOpen", "Voice")),
                "ClampOutput": not inp.startswith(("FaceAngle", "EyeRight")),
                "UseBlinking": False,
                "UseBreathing": False,
                "Smoothing": (
                    0 if (out_p.startswith("ParamMouth") or inp.startswith("Voice"))
                    else 18 if out_p.startswith("ParamBody")
                    else 20 if out_p == "ParamAngleZ"
                    else 15 if out_p.startswith("ParamAngle")
                    else 10 if out_p.endswith("Smile")
                    else 8 if out_p.startswith("ParamEye")
                    else 10 if out_p.endswith("Y")
                    else 12
                ),
            }
            for i, (inp, out_p, ilo, ihi, olo, ohi) in enumerate(bindings)
        ] + [
            {
                "Folder": "",
                "Name": "AutoBreath",
                "Input": "",
                "OutputLive2D": "ParamBreath",
                "OutputRangeLower": 0,
                "OutputRangeUpper": 1,
                "UseBreathing": True,
                "BreathingFrequency": 0.35,
            }
        ],
    }


# ============================================================================
# Core Model Compilation Pipeline
# ============================================================================
def compile_one_variant(
    name: str,
    psd_path: str,
    manifest: Dict,
    psd_layers_raw: List,
    rig: Dict,
    out_root: str,
    page_size: int,
    step_head: float = 10.0,
    step_expr: float = 3.0,
    transbrow: bool = False,
) -> Dict:
    t0 = time.time()
    W, H = manifest["canvas"]
    tier = manifest.get("tier", "head")
    aperture_set = set(rig["expressions"].get("aperture_masks", []))

    raw_layers = []
    for L, m in zip(psd_layers_raw, manifest["layers"]):
        bb = alpha_bbox(L.rgba, thr=0)
        if not bb:
            continue
        x0, y0, x1, y1 = bb
        crop = _clean_layer_alpha(L.rgba[y0:y1, x0:x1], m["role"])
        if m["role"] == "mouth_mask":
            a_dec = decode_mouth_mask_sqrt(crop[..., 3])
            crop[..., 3] = np.clip(np.round(a_dec * 255.0), 0, 255).astype(np.uint8)
            crop[crop[..., 3] == 0] = 0
        raw_layers.append({
            "name": L.name,
            "role": m["role"],
            "group": m["group"],
            "rgba": crop,
            "x0": x0,
            "y0": y0,
            "mask_only": (L.name in aperture_set) or (m["role"] in ("mouth_mask", "MouthGate")),
        })

    # Auto-upgrade page_size if any 4K layer island exceeds the requested page_size
    max_island = max((max(L["rgba"].shape[0], L["rgba"].shape[1]) + 8 for L in raw_layers), default=0)
    while max_island > page_size and page_size < 8192:
        page_size *= 2
    rects, pages, used_h = pack_atlas(raw_layers, page_size=page_size)

    # Build deformer dictionary D in canvas coordinates
    D: Dict[str, Dict] = {}
    px_keys = rig["head"]["param_x_keys"]
    py_keys = rig["head"]["param_y_keys"]
    # Cubism binding order: FIRST binding (`ParamAngleX`) varies fastest!
    asc_x = sorted(px_keys)
    asc_y = sorted(py_keys)
    ix_map = [px_keys.index(v) for v in asc_x]
    iy_map = [py_keys.index(v) for v in asc_y]

    for g, gd in rig["head"]["groups"].items():
        rest = np.asarray(gd["rest_points_canvas"], np.float64)
        kfs_grid = np.asarray(gd["keyform_points_canvas"], np.float64)  # [iy][ix]
        flat_kfs = [kfs_grid[iy][ix] for iy in iy_map for ix in ix_map]
        D[g] = {
            "parent": None,
            "rest": rest,
            "kfs": flat_kfs,
            "box": tuple(float(v) for v in gd["box_canvas"]),
            "kind": "head",
            "bindings": [("ParamAngleX", asc_x), ("ParamAngleY", asc_y)],
        }

    layer_def = {L["name"]: L["group"] for L in raw_layers}
    for dn, ed in rig["expressions"]["deformers"].items():
        params = [(p, [float(v) for v in ks]) for p, ks in ed["params"]]
        rest = np.asarray(ed["rest_points_canvas"], np.float64)
        R_, C_ = rest.shape[0] - 1, rest.shape[1] - 1
        kfs = []
        for idx_tup in product_keys(params):
            key = ",".join(f"{p}={ks[i]:g}" for (p, ks), i in zip(params, idx_tup))
            kfs.append(np.asarray(ed["keyform_points_canvas"][key], np.float64))
        D[dn] = {
            "parent": ed["parent"],
            "rest": rest,
            "kfs": kfs,
            "box": (float(rest[0, 0, 0]), float(rest[0, 0, 1]), float(rest[0, C_, 0]), float(rest[R_, 0, 1])),
            "kind": "expr",
            "bindings": params,
        }
        for ln in ed["layers"]:
            if ln in layer_def:
                layer_def[ln] = dn

    cal_settings = ((rig.get("calibration") or {}).get("settings") or {})
    expr_cfg = rig["expressions"]
    vowel_lipsync = bool(cal_settings.get("vowel_lipsync", manifest.get("vowel_lipsync", True)))
    mouth_anchor_form = float(expr_cfg.get("mouth_anchor_form", 0.0))
    decoupled_smile = bool(expr_cfg.get("mouth_decoupled_smile", False))
    jaw_cfg = expr_cfg.get("jaw_binding")
    vowel_cfg = expr_cfg.get("mouth_vowels") or {}
    vowel_binds = [(f"Param{v}", [0.0, 1.0]) for v in ("A", "I", "U", "E", "O", "Silence")]

    if vowel_lipsync and vowel_cfg:
        v_mid_x = float(vowel_cfg["mid_x"])
        v_wide = np.asarray(vowel_cfg["wide"], dtype=np.float64)
        v_height = np.asarray(vowel_cfg["height"], dtype=np.float64)
        for dn, d in D.items():
            if dn.startswith("UV_") and d["bindings"] and d["bindings"][0][0] == "ParamMouthOpenY":
                keys_o = np.asarray(d["bindings"][0][1], dtype=np.float64)
                m_o = len(keys_o)
                orig_kfs = d["kfs"]
                n_kf = len(orig_kfs)
                n_f = n_kf // m_o
                exp_kfs = []
                for code in range(64):
                    if code >= 32:
                        exp_kfs.extend(orig_kfs)
                    else:
                        mask = np.array([(code >> q) & 1 for q in range(5)], dtype=bool)
                        o_eff = float(v_height[mask].mean()) if code else 0.0
                        sc = float(v_wide[mask].mean()) if code else 1.0
                        l_idx = min(m_o - 2, max(0, int(np.searchsorted(keys_o, o_eff)) - 1))
                        denom = max(1e-9, float(keys_o[l_idx + 1] - keys_o[l_idx]))
                        t_val = float(np.clip((o_eff - keys_o[l_idx]) / denom, 0.0, 1.0))
                        for fi in range(n_f):
                            z0 = fi * m_o + l_idx
                            xy = (orig_kfs[z0] * (1.0 - t_val) + orig_kfs[z0 + 1] * t_val).copy()
                            xy[..., 0] = v_mid_x + (xy[..., 0] - v_mid_x) * sc
                            exp_kfs.extend([xy] * m_o)
                d["bindings"] = list(d["bindings"]) + vowel_binds
                d["kfs"] = exp_kfs

    from flow_physics import (
        apply_mesh_flow_bindings,
        bind_rear_flow_hierarchy,
        inspect_flow_features,
        mesh_padding_for_deformer,
    )
    pivots = derive_character_pivots(raw_layers, (W, H), tier=tier)
    eff_collar_y = cal_settings.get("collar_y", manifest.get("collar_y"))
    if eff_collar_y is not None:
        pivots["measured_collar_y"] = float(eff_collar_y)
    raw_flow_cfg = cal_settings.get("flow_physics", manifest.get("flow_physics", True))
    flow_overrides = {"enabled": False} if raw_flow_cfg is False else (raw_flow_cfg if isinstance(raw_flow_cfg, dict) else None)
    flow_plan = inspect_flow_features(raw_layers, pivots, (W, H), overrides=flow_overrides)

    # Bottom-up deformer boundary extension BEFORE wrapping analytic VTS/physics grids
    p2_topo = []
    while len(p2_topo) < len(D):
        for n, d in D.items():
            if n not in p2_topo and (d["parent"] is None or d["parent"] in p2_topo):
                p2_topo.append(n)
    for n in reversed(p2_topo):
        need = [np.inf, np.inf, -np.inf, -np.inf]
        for li, L in enumerate(raw_layers):
            if rects[li] is not None and layer_def.get(L["name"]) == n:
                _, _, _, cx0, cy0, w, h = rects[li]
                need = [min(need[0], cx0), min(need[1], cy0), max(need[2], cx0 + w), max(need[3], cy0 + h)]
        extra_pad = mesh_padding_for_deformer(n, raw_layers, layer_def, rects, flow_plan)
        if extra_pad is not None:
            need = [min(need[0], extra_pad[0]), min(need[1], extra_pad[1]), max(need[2], extra_pad[2]), max(need[3], extra_pad[3])]
        if n == "face" and jaw_cfg and np.isfinite(need[3]):
            max_jaw_px = float(max(jaw_cfg.get("jaw_px") or [0.0]))
            if max_jaw_px > 0.0:
                need[3] += max_jaw_px + 6.0
        for cn, cd in D.items():
            if cd["parent"] == n:
                uniq_c = list({id(k): k for k in cd["kfs"]}.values())
                P = np.concatenate([np.asarray(k).reshape(-1, 2) for k in uniq_c], axis=0)
                need = [min(need[0], P[:, 0].min()), min(need[1], P[:, 1].min()), max(need[2], P[:, 0].max()), max(need[3], P[:, 1].max())]
        if np.isfinite(need[0]):
            D[n] = extend_deformer(D[n], need)

    tail_parent_cfg = str(os.environ.get("P3_TAIL_PARENT") or manifest.get("tail_parent") or "HeadZ")
    active_phys = wrap_kinematics_and_2link_physics(
        D, raw_layers, layer_def, pivots, tier=tier, flow_plan=flow_plan, tail_parent=tail_parent_cfg
    )
    has_spatial = bool(rig["head"].get("spatial"))
    if has_spatial:
        from spatial_teacher import bind as bind_spatial
        bind_spatial(D, rig["head"]["spatial"], pivots)
    active_phys.extend(bind_rear_flow_hierarchy(D, flow_plan, pivots, has_spatial_teacher=has_spatial))

    # Second bottom-up extension to guarantee outer wrappers enclose all inner grids cleanly
    full_topo = []
    while len(full_topo) < len(D):
        for n, d in D.items():
            if n not in full_topo and (d["parent"] is None or d["parent"] in full_topo):
                full_topo.append(n)
    for n in reversed(full_topo):
        kids = [cd for cd in D.values() if cd["parent"] == n]
        if kids:
            eb = _enclosing_box(kids, pad=8.0)
            D[n] = extend_deformer(D[n], eb)

    # Emit Moc3
    B = MocBuilder(W, H, ppu=W, origin=(W / 2.0, H / 2.0))
    B.add_part("PartRoot")
    unique_groups = sorted({L["group"] for L in raw_layers})
    for g in unique_groups:
        B.add_part(f"Part_{g}", "PartRoot")
    if transbrow:
        B.add_part("Part_transbrow", "PartRoot")
    for pid, lo, hi, de, _ in ALL_MODEL_PARAMS:
        B.add_param(pid, lo, hi, mouth_anchor_form if pid == "ParamMouthForm" else de)

    defs_emitted = {}
    warnings_list = []
    for n in full_topo:
        d = D[n]
        R_, C_ = d["rest"].shape[0] - 1, d["rest"].shape[1] - 1
        part_id = f"Part_{n}" if n in unique_groups else "PartRoot"
        if d["parent"] is None:
            unit_cache: Dict[int, np.ndarray] = {}
            kfs = []
            for k in d["kfs"]:
                oid = id(k)
                uk = unit_cache.get(oid)
                if uk is None:
                    uk = B.px_to_unit(np.asarray(k).reshape(-1, 2))
                    unit_cache[oid] = uk
                kfs.append(uk)
        else:
            pbox = D[d["parent"]]["box"]
            uv_cache: Dict[int, np.ndarray] = {}
            kfs = []
            lo_uv, hi_uv = np.inf, -np.inf
            for k in d["kfs"]:
                oid = id(k)
                uk = uv_cache.get(oid)
                if uk is None:
                    uk = to_uv(np.asarray(k).reshape(-1, 2), pbox)
                    uv_cache[oid] = uk
                    lo_uv = min(lo_uv, float(uk.min()))
                    hi_uv = max(hi_uv, float(uk.max()))
                kfs.append(uk)
            if lo_uv < -1e-3 or hi_uv > 1.001:
                warnings_list.append(f"Deformer {n} slightly outside parent {d['parent']}: [{lo_uv:.3f}, {hi_uv:.3f}]")
        did = f"Warp_{n}"
        B.add_warp(did, part_id, defs_emitted[d["parent"]]["id"] if d["parent"] else None, R_, C_, d["bindings"], kfs)
        defs_emitted[n] = {"id": did, "part": part_id}

    opac_map = rig["expressions"].get("opacity", {})
    clip_map = rig["expressions"].get("clip", {})
    # Bind blush layers to ParamCheek (0 -> 0 opacity, 1 -> 1 opacity)
    for L in raw_layers:
        if L["role"] == "cheek_blush" and L["name"] not in opac_map:
            opac_map[L["name"]] = {"params": [["ParamCheek", [0.0, 1.0]]], "values": [0.0, 1.0]}

    mesh_ids = {L["name"]: f"ArtMesh_{i:02d}" for i, L in enumerate(raw_layers) if rects[i] is not None}
    total_verts = 0
    brow_overlays = []

    for i, L in enumerate(raw_layers):
        if rects[i] is None:
            continue
        dn = layer_def[L["name"]]
        dd, dbox = defs_emitted[dn], D[dn]["box"]
        R_, C_ = D[dn]["rest"].shape[0] - 1, D[dn]["rest"].shape[1] - 1
        st = step_expr if D[dn]["kind"] == "expr" else step_head
        grid_cfg = (dbox[0], dbox[1], (dbox[2] - dbox[0]) / C_, (dbox[3] - dbox[1]) / R_)
        # In v9 every hair layer already shares a dense lattice. Sampling an
        # extra vertex halfway between opposite tangents creates float32 noise
        # near standstill. Use the teacher lattice itself as mesh topology.
        if rig['rig_source'].startswith('tha4_v9') and D[dn]['kind']=='head' and ('hair' in dn or dn.startswith(('tail','long_lock','ear_'))):
            st=max(grid_cfg[2:])
        V, tris, uvs = grid_mesh(L, rects[i], st, grid=grid_cfg, page_size=page_size)
        # Bound single-mesh vertex (<32,768 int16) and index (<65,000 / 65,535) counts for 4K/8K layers without downsampling texture
        for _ in range(8):
            if len(V) < 30000 and len(tris) * 3 < 65000:
                break
            ratio = max(len(V) / 28000.0, (len(tris) * 3) / 60000.0)
            st *= max(1.2, float(np.sqrt(max(1.0, ratio))))
            V, tris, uvs = grid_mesh(L, rects[i], st, grid=grid_cfg, page_size=page_size)
        if len(V) >= 32768 or len(tris) * 3 >= 65535:
            raise ValueError(f"Excessive ArtMesh count (verts={len(V)}, idx={len(tris) * 3}) on {L['name']}")
        vuv = to_uv(V, dbox)
        page_idx = rects[i][0]

        # Verify lossless native pigment & alpha placement inside allocated atlas island
        if not L["mask_only"]:
            pg_i, ax_i, ay_i, _, _, ww_i, hh_i = rects[i]
            atlas_crop = pages[pg_i][ay_i + 4:ay_i + hh_i - 4, ax_i + 4:ax_i + ww_i - 4]
            src_crop = L["rgba"]
            if atlas_crop.shape != src_crop.shape or not np.array_equal(atlas_crop[..., 3], src_crop[..., 3]) or not np.array_equal(atlas_crop[src_crop[..., 3] > 0], src_crop[src_crop[..., 3] > 0]):
                raise ValueError(f"Atlas placement altered native pixels on {L['name']}")

        if L["name"] in opac_map:
            o = opac_map[L["name"]]
            params = [(p, [float(x) for x in ks]) for p, ks in o["params"]]
            vals = o["values"]
            ops = [float(vals[k]) for k in range(len(vals))]
            bind, kfs = params, [vuv] * len(ops)
        else:
            bind, kfs, ops = [], [vuv], None

        if L["mask_only"]:
            ops = [0.0] * len(kfs)
        else:
            if L["role"] == "face_base" and jaw_cfg and not bind:
                j_keys = [float(v) for v in jaw_cfg["keys"]]
                j_vals = [float(v) for v in jaw_cfg["jaw_px"]]
                fcx, fw = float(jaw_cfg["face_cx"]), max(32.0, float(jaw_cfg["face_w"]))
                y_top, y_ramp = float(jaw_cfg["y_top"]), max(8.0, float(jaw_cfg["y_ramp"]))
                u_y = np.clip((V[:, 1] - y_top) / y_ramp, 0.0, 1.0)
                u_x = np.clip((0.32 * fw - np.abs(V[:, 0] - fcx)) / (0.195 * fw), 0.0, 1.0)
                w_jaw = (u_y * u_y * (3.0 - 2.0 * u_y)) * (u_x * u_x * (3.0 - 2.0 * u_x))
                dbox_h = max(1e-6, float(dbox[3] - dbox[1]))
                bind = [("ParamMouthOpenY", j_keys)]
                kfs = []
                for j_px in j_vals:
                    v_j = vuv.copy()
                    v_j[:, 1] += w_jaw * (j_px / dbox_h)
                    kfs.append(v_j)
                ops = None

            bind, kfs, ops, extra_chs = apply_mesh_flow_bindings(L, V, dbox, bind, kfs, ops, flow_plan)
            active_phys.extend(extra_chs)

            if vowel_lipsync and vowel_cfg and bind and bind[0][0] == "ParamMouthOpenY":
                v_height = np.asarray(vowel_cfg["height"], dtype=np.float64)
                keys_o = np.asarray(bind[0][1], dtype=np.float64)
                m_o = len(keys_o)
                n_kf = len(kfs)
                if L["role"] == "face_base":
                    orig_kfs = kfs
                    exp_kfs = []
                    for code in range(64):
                        if code >= 32:
                            exp_kfs.extend(orig_kfs)
                        else:
                            mask = np.array([(code >> q) & 1 for q in range(5)], dtype=bool)
                            o_eff = float(v_height[mask].mean()) if code else 0.0
                            l_idx = min(m_o - 2, max(0, int(np.searchsorted(keys_o, o_eff)) - 1))
                            denom = max(1e-9, float(keys_o[l_idx + 1] - keys_o[l_idx]))
                            t_val = float(np.clip((o_eff - keys_o[l_idx]) / denom, 0.0, 1.0))
                            kf_v = orig_kfs[l_idx] * (1.0 - t_val) + orig_kfs[l_idx + 1] * t_val
                            exp_kfs.extend([kf_v] * m_o)
                    bind = list(bind) + vowel_binds
                    kfs = exp_kfs
                    ops = None
                elif L["role"] == "mouth_inner":
                    orig_ops = list(ops) if ops is not None else [1.0] * n_kf
                    base_vuv = kfs[0]
                    closed_voice_op = float(round(0.82 * orig_ops[-1], 4))
                    exp_ops = []
                    for code in range(64):
                        if code >= 32:
                            exp_ops.extend(orig_ops)
                        else:
                            mask = np.array([(code >> q) & 1 for q in range(5)], dtype=bool)
                            o_eff = float(v_height[mask].mean()) if code else 0.0
                            a_val = float(np.interp(o_eff, keys_o, orig_ops)) if code else closed_voice_op
                            exp_ops.extend([a_val] * n_kf)
                    bind = list(bind) + vowel_binds
                    kfs = [base_vuv] * len(exp_ops)
                    ops = exp_ops
                elif L["role"].startswith("mouth_"):
                    orig_ops = list(ops) if ops is not None else [1.0] * n_kf
                    base_vuv = kfs[0]
                    bind = list(bind) + [("ParamSilence", [0.0, 1.0])]
                    ops = [float(orig_ops[-1])] * n_kf + orig_ops
                    kfs = [base_vuv] * len(ops)

        masks = [mesh_ids[clip_map[L["name"]]]] if L["name"] in clip_map and clip_map[L["name"]] in mesh_ids else []
        mid = mesh_ids[L["name"]]
        B.add_mesh(mid, f"Part_{L['group']}", dd["id"], page_idx, uvs, tris, bind, kfs, opacities=ops, masks=masks)
        total_verts += len(V)

        if transbrow and L["role"] in ("brow_R", "brow_L"):
            brow_overlays.append((f"{mid}_trans", dd["id"], page_idx, uvs, tris, vuv))

    # Append anime see-through eyebrows on top of FrontBangs at opacity=0.35 (zero texture duplication!)
    for t_mid, p_did, p_idx, uvs, tris, vuv in brow_overlays:
        B.add_mesh(t_mid, "Part_transbrow", p_did, p_idx, uvs, tris, [], [vuv], opacities=[0.35])
        total_verts += len(uvs)

    moc_bytes = B.build(version=2)

    # Write VTS-ready directory bundle
    model_dir = os.path.join(out_root, f"model_{name}")
    tex_dir = os.path.join(model_dir, f"{name}.{page_size}")
    os.makedirs(tex_dir, exist_ok=True)

    moc_fn = f"{name}.moc3"
    moc_path = os.path.join(model_dir, moc_fn)
    with open(moc_path, "wb") as f:
        f.write(moc_bytes)

    tex_rel_paths = []
    for pi, pg in enumerate(pages):
        tfn = f"texture_{pi:02d}.png"
        target=os.path.join(tex_dir,tfn)
        Image.fromarray(pg).save(target)
        with Image.open(target) as check:
            if not np.array_equal(np.asarray(check.convert('RGBA')),pg):
                raise ValueError('PNG roundtrip changed atlas pigment or coverage: '+target)
        tex_rel_paths.append(f"{name}.{page_size}/{tfn}")

    physics3, phys_report = build_and_calibrate_physics3(active_phys, tail_parent=tail_parent_cfg)
    phys_fn = f"{name}.physics3.json"
    with open(os.path.join(model_dir, phys_fn), "w", encoding="utf-8") as f:
        json.dump(physics3, f, ensure_ascii=False, indent=2)

    cdi_fn = f"{name}.cdi3.json"
    cdi3 = {
        "Version": 3,
        "Parameters": [{"Id": pid, "GroupId": "", "Name": disp} for pid, _, _, _, disp in ALL_MODEL_PARAMS],
        "ParameterGroups": [],
        "Parts": [{"Id": p["id"], "Name": p["id"]} for p in B.parts],
        "CombinedParameters": [["ParamAngleX", "ParamAngleY"], ["ParamEyeBallX", "ParamEyeBallY"]],
    }
    with open(os.path.join(model_dir, cdi_fn), "w", encoding="utf-8") as f:
        json.dump(cdi3, f, ensure_ascii=False, indent=2)

    groups_m3 = [
        {"Target": "Parameter", "Name": "EyeBlink", "Ids": ["ParamEyeLOpen", "ParamEyeROpen"]},
        {"Target": "Parameter", "Name": "LipSync", "Ids": ["ParamMouthOpenY"]},
    ]
    for suffix, include_phys in (("", True), ("_nophys", False)):
        refs = {"Moc": moc_fn, "Textures": tex_rel_paths, "DisplayInfo": cdi_fn}
        if include_phys:
            refs["Physics"] = phys_fn
        with open(os.path.join(model_dir, f"{name}{suffix}.model3.json"), "w", encoding="utf-8") as f:
            json.dump({"Version": 3, "FileReferences": refs, "Groups": groups_m3}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(model_dir, f"{name}.vtube.json"), "w", encoding="utf-8") as f:
        json.dump(build_vtube_json(name, decoupled_smile=decoupled_smile, vowel_lipsync=vowel_lipsync), f, ensure_ascii=False, indent=2)

    # Optional .cmo3 export if `moc2cmo` CLI is available on PATH
    cmo3_path = None
    moc2cmo_bin = shutil.which("moc2cmo")
    if moc2cmo_bin:
        try:
            subprocess.run([moc2cmo_bin, moc_path, model_dir], check=True, capture_output=True, timeout=60)
            cand_cmo = os.path.join(model_dir, f"{name}.cmo3")
            if os.path.exists(cand_cmo):
                cmo3_path = cand_cmo
        except Exception as e:
            warnings_list.append(f"moc2cmo optional conversion skipped: {e}")

    roles={mesh_ids[L['name']]:L['role'] for L in raw_layers if L['name'] in mesh_ids}
    for mid,*_ in brow_overlays:roles[mid]=roles[mid[:-6]]+'_trans'
    with open(os.path.join(model_dir,'roles.json'),'w',encoding='utf8') as mf:json.dump(roles,mf,ensure_ascii=False,indent=2)
    summary = {
        'rig_source':rig['rig_source'],'preview_only':rig['preview_only'],'mouth_mode':rig['expressions']['mouth_mode'],
        'source_sha256':rig['geometry']['source_sha256'],'calibration':rig.get('calibration'),'rig_sha256':rig['input_digest'],
        'workflow':'8.6','teacher_reliable':{k:bool(v.get('reliable')) for k,v in rig['expressions'].get('teacher',{}).items()},
        'visual_review':'required',
        'atlas_filter':{'format':'straight_rgba','island_bleed_px':3,'png_roundtrip':True},
        'edge_stage':(manifest.get('meta') or {}).get('edge_stage'),
        "name": name,
        "model_dir": model_dir,
        "moc3_path": moc_path,
        "cmo3_path": cmo3_path,
        "moc3_bytes": len(moc_bytes),
        "atlas_pages": len(pages),
        "atlas_page_size": page_size,
        "atlas_used_height": used_h,
        "deformers_count": len(B.defs),
        "meshes_count": len(B.meshes),
        "total_vertices": total_verts,
        "pivots_auto_derived": pivots,
        "mouth_anchor_form": mouth_anchor_form,
        "vowel_lipsync": vowel_lipsync,
        "tail_parent": tail_parent_cfg,
        "flow_physics": flow_plan,
        "physics_verification": phys_report,
        "warnings": warnings_list,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(model_dir, "build_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_p3_compile(
    psd_path: str,
    manifest_path: str,
    out_dir: str,
    name: str,
    rig_path: Optional[str] = None,
    page_size: Optional[int] = None,
    emit_transbrow: str = "auto",
    materials: Optional[str] = None,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    psd_layers, _ = read_psd_layers(psd_path)

    if rig_path and not os.path.isfile(rig_path):raise FileNotFoundError(rig_path)
    if rig_path:
        rig = json.load(open(rig_path, encoding="utf-8"))
    else:
        auto_rig_p = os.path.join(out_dir, f"{name}_auto_rig_bundle.json")
        rig = run_p2_distill(psd_path=psd_path, manifest_path=manifest_path, out_json=auto_rig_p, mode="auto")
        if not rig.get("preview_only", True) and str(rig.get("rig_source", "")).startswith("tha4") and "calibration" not in rig:
            from pathlib import Path as _P
            from postfit import fit as _postfit
            cal_cfg = {
                "source_sha256": rig["geometry"]["source_sha256"],
                "shoulder_extrapolate": True,
                "spatial_regularize": True,
                "match_tangents": True,
                "mouth_open_floor": True,
            }
            rig = _postfit(_P(auto_rig_p), cal_cfg)
            with open(auto_rig_p, "w", encoding="utf-8") as _cf:
                json.dump(rig, _cf, ensure_ascii=False, allow_nan=False)

    from face_binding import prepare
    from facial_geometry import sha
    from pathlib import Path
    if rig.get('schema_version')!='8.4' or rig['geometry']['source_sha256']!={'psd':sha(Path(psd_path)),'manifest':sha(Path(manifest_path))}:
        raise ValueError('Old or mismatched rig: rebuild P2 with the current PSD and Manifest')
    if not rig.get('preview_only',True):
        teacher=rig['expressions'].get('teacher',{})
        if not rig['rig_source'].startswith('tha4') or not all(teacher.get(k,{}).get('reliable') is True for k in ('mouth','eye_wink_R','eye_wink_L','eye_happy_wink_R','eye_happy_wink_L')):
            raise ValueError('reliable THA4 teacher required; do not silently fall back')
    rig['input_digest']=sha(Path(rig_path or auto_rig_p))
    psd_layers,manifest=prepare(psd_layers,manifest,rig)
    if materials:
        from materials import apply
        apply(materials,psd_layers,manifest,rig)
    tier = manifest.get('tier') or ('fullbody' if any(m['role'] in ('leg_R','skirt','shirt') for m in manifest['layers']) else 'head')
    manifest['tier']=tier
    if page_size is None:
        W_c, H_c = manifest["canvas"]
        page_size = 4096 if (tier == "fullbody" or max(W_c, H_c) >= 2048) else 2048

    std_rep = compile_one_variant(
        name=name,
        psd_path=psd_path,
        manifest=manifest,
        psd_layers_raw=psd_layers,
        rig=rig,
        out_root=out_dir,
        page_size=page_size,
        transbrow=False,
    )

    want_tb = (emit_transbrow == "yes") or (emit_transbrow == "auto" and bool((manifest.get("meta") or {}).get("transbrow_recommended", True)))
    tb_rep = None
    if want_tb:
        tb_rep = compile_one_variant(
            name=f"{name}_transbrow",
            psd_path=psd_path,
            manifest=manifest,
            psd_layers_raw=psd_layers,
            rig=rig,
            out_root=out_dir,
            page_size=page_size,
            transbrow=True,
        )

    return {"standard": std_rep, "transbrow": tb_rep}


def main() -> None:
    ap = argparse.ArgumentParser(description="Character-Agnostic P3 Live2D Cubism .moc3 & VTS Model Compiler")
    ap.add_argument("--psd", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rig", default=None, help="P2 rig_bundle.json (auto-generated if omitted)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--page-size", type=int, default=None, choices=[2048, 4096, 8192])
    ap.add_argument('--materials',help='optional source-bound clean leg, skirt shadow and collar material JSON')
    ap.add_argument("--transbrow", choices=["auto", "yes", "no"], default="auto")
    args = ap.parse_args()

    res = run_p3_compile(
        psd_path=args.psd,
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        name=args.name,
        rig_path=args.rig,
        page_size=args.page_size,
        emit_transbrow=args.transbrow, materials=args.materials,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
