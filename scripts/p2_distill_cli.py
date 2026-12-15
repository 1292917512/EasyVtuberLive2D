"""THA4 5x5 head and geometry-driven expression distillation. Analytic mode is preview only."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from env_doctor import find_tha4_root
from p1_core_ops import alpha_bbox, pm_over_pm, pm_resize_pm, to_pm
from psd_packager import PSDLayer, composite_ps, read_psd_layers

HEAD_GROUP_LATTICE_N: Dict[str, int] = {
    "body": 6,
    "neck": 5,
    "face": 8,
    "back_hair": 6,
    "tail": 5, "tail_R": 5, "tail_L": 5,
    "ear_R": 4,
    "ear_L": 4,
    "eye_R": 4,
    "eye_L": 4,
    "brow_R": 3,
    "brow_L": 3,
    "side_hair_R": 5,
    "side_hair_L": 5,
    "front_hair": 8,
}

KEY_VALS_5 = [-1.0, -0.5, 0.0, 0.5, 1.0]
LIVE2D_PARAM_X = [30.0, 15.0, 0.0, -15.0, -30.0]
LIVE2D_PARAM_Y = [-30.0, -15.0, 0.0, 15.0, 30.0]
SMOOTH_9_KEYS = [round(k / 8.0, 4) for k in range(9)]


# ============================================================================
# Geometry & Grid Helpers
# ============================================================================
def rect_grid(box: Sequence[float], rows: int, cols: int) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in box]
    xs = np.linspace(x0, x1, cols + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, rows + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx, gy], axis=-1)


def quad_min_area(pts: np.ndarray) -> float:
    area = 0.5 * (
        (pts[:-1, 1:, 0] - pts[:-1, :-1, 0]) * (pts[1:, :-1, 1] - pts[:-1, :-1, 1])
        - (pts[:-1, 1:, 1] - pts[:-1, :-1, 1]) * (pts[1:, :-1, 0] - pts[:-1, :-1, 0])
    )
    return float(area.min())


def untangle_lattice_if_folded(pts: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """Guarantee strictly positive cell Jacobian area (>0) via damped relaxation toward rest if needed."""
    if quad_min_area(pts) > 1e-2:
        return pts
    cur = pts.copy()
    for alpha in (0.85, 0.70, 0.50, 0.25, 0.0):
        cand = rest + alpha * (cur - rest)
        if quad_min_area(cand) > 1e-2:
            return cand
    return rest.copy()


def calibrate_c1_zero_crossing(kfs_5x5: np.ndarray, eta_inner: float = 0.20, rho_max: float = 0.05) -> np.ndarray:
    """Smooth the +-0.5 inner ring of a 5x5 keyform grid so 0-degree velocity slope ratio stays < 1.30."""
    out = kfs_5x5.copy()  # [5, 5, R+1, C+1, 2]
    rest = out[2, 2]
    # Calibrate X axis inner ring (ix=1 for -0.5, ix=3 for +0.5) at each iy
    for iy in range(5):
        p_neg1, p_pos1, p_0 = out[iy, 0], out[iy, 4], out[iy, 2]
        odd = 0.25 * (p_pos1 - p_neg1)
        even = 0.25 * (p_pos1 + p_neg1 - 2.0 * p_0)
        odd_mag = np.linalg.norm(odd, axis=-1, keepdims=True)
        even_mag = np.linalg.norm(even, axis=-1, keepdims=True)
        scale_e = np.minimum(eta_inner, rho_max * odd_mag / np.maximum(even_mag, 1e-6))
        out[iy, 1] = p_0 - odd + scale_e * even
        out[iy, 3] = p_0 + odd + scale_e * even

    # Calibrate Y axis inner ring (iy=1, iy=3) at each ix
    for ix in range(5):
        p_neg1, p_pos1, p_0 = out[0, ix], out[4, ix], out[2, ix]
        odd = 0.25 * (p_pos1 - p_neg1)
        even = 0.25 * (p_pos1 + p_neg1 - 2.0 * p_0)
        odd_mag = np.linalg.norm(odd, axis=-1, keepdims=True)
        even_mag = np.linalg.norm(even, axis=-1, keepdims=True)
        scale_e = np.minimum(eta_inner, rho_max * odd_mag / np.maximum(even_mag, 1e-6))
        out[1, ix] = p_0 - odd + scale_e * even
        out[3, ix] = p_0 + odd + scale_e * even

    out[2, 2] = rest
    for iy in range(5):
        for ix in range(5):
            out[iy, ix] = untangle_lattice_if_folded(out[iy, ix], rest)
    return out


# ============================================================================
# Automatic Head Viewport Framing & Tight Group Bounding Boxes
# ============================================================================
def compute_head_framing_and_boxes(layers: List[PSDLayer], manifest: Dict) -> Tuple[Dict, Dict[str, List[float]]]:
    W, H = manifest["canvas"]
    role_to_layers: Dict[str, List[PSDLayer]] = {}
    group_to_layers: Dict[str, List[PSDLayer]] = {}
    for L, m in zip(layers, manifest["layers"]):
        role_to_layers.setdefault(m["role"], []).append(L)
        if m["group"] in HEAD_GROUP_LATTICE_N:
            group_to_layers.setdefault(m["group"], []).append(L)

    def _union_bb(ls: Sequence[PSDLayer], thr: int = 16) -> Optional[List[int]]:
        bbs = [alpha_bbox(l.rgba, thr=thr) for l in ls]
        bbs = [b for b in bbs if b is not None]
        if not bbs:
            return None
        return [min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs)]

    hair_ls = role_to_layers.get("front_hair", []) + role_to_layers.get("back_hair", []) + role_to_layers.get("side_hair_R", []) + role_to_layers.get("side_hair_L", [])
    face_ls = role_to_layers.get("face_base", [])
    h_bb = _union_bb(hair_ls) or [W // 4, H // 10, 3 * W // 4, H // 2]
    f_bb = _union_bb(face_ls) or [W // 3, H // 6, 2 * W // 3, H // 2]

    hair_top_y = float(h_bb[1])
    chin_y = float(f_bb[3])
    face_cx = 0.5 * (f_bb[0] + f_bb[2])
    head_h = max(64.0, chin_y - hair_top_y)

    # THA4 standard 512 framing: hair_top -> y=64, chin -> y=198 (134 px head height), face_cx -> x=256
    S = 134.0 / head_h
    TX = 256.0 - S * face_cx
    TY = 64.0 - S * hair_top_y

    group_boxes: Dict[str, List[float]] = {}
    pad_base = max(16.0, 0.04 * head_h)
    for g, ls in group_to_layers.items():
        bb = _union_bb(ls, thr=0)
        if bb is None:
            continue
        p = pad_base * (1.5 if g in ("front_hair", "back_hair", "face") else 1.0)
        group_boxes[g] = [float(bb[0] - p), float(bb[1] - p), float(bb[2] + p), float(bb[3] + p)]

    framing = {
        "S": S,
        "TX": TX,
        "TY": TY,
        "hair_top_y": hair_top_y,
        "chin_y": chin_y,
        "face_cx": face_cx,
        "head_h": head_h,
        "face_bbox": [float(v) for v in f_bb],
    }
    return framing, group_boxes


# ============================================================================
# Solver A: dual-pass THA4
from v9_head_distiller import distill_v9, NORM_KEYS_9, FG_SHELL_GROUPS as FG_HAIR_GROUPS

def warp_to_512(arr: np.ndarray, S: float, TX: float, TY: float) -> np.ndarray:
    """True box-filtered area downsampling followed by subpixel translation."""
    h0, w0 = arr.shape[:2]
    src, kx, ky = arr, 1.0, 1.0
    if S < 0.99:
        sw, sh = max(1, int(round(w0 * S))), max(1, int(round(h0 * S)))
        src = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
        kx, ky = w0 / sw, h0 / sh
    M = np.float32([
        [S * kx, 0.0, TX + 0.5 * S * kx - 0.5],
        [0.0, S * ky, TY + 0.5 * S * ky - 0.5],
    ])
    return cv2.warpAffine(src, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def render_512(items: List[Dict], framing: Dict, exclude_groups: set | None = None) -> np.ndarray:
    S, TX, TY = framing["S"], framing["TX"], framing["TY"]
    sub = []
    for it in items:
        vis = it["visible"] and (exclude_groups is None or it["group"] not in exclude_groups)
        sub.append(PSDLayer(name=it["name"], rgba=it["rgba"], visible=vis, opacity=it["opacity"], clipping=it["clipping"]))
    # Same premultiplied source-over as composite_ps, but skip fully transparent pixels.
    # This avoids two full-canvas float composites per layer on large artwork.
    acc=np.zeros((*sub[0].rgba.shape[:2],4),np.float32)
    base=None
    for layer in sub:
        if not layer.clipping:base=layer if layer.visible else None
        if not layer.visible or base is None:continue
        box=alpha_bbox(layer.rgba,thr=0)
        if not box:continue
        l,t,r,b=box;sl=np.s_[t:b,l:r];rgba=layer.rgba[sl].astype(np.float32)/255.
        a=rgba[...,3:4]*(float(layer.opacity)/255.)
        if layer.clipping:a*=base.rgba[sl][...,3:4].astype(np.float32)/255.*(float(base.opacity)/255.)
        rgba[...,:3]*=a;rgba[...,3:4]=a;acc[sl]=rgba+acc[sl]*(1.-a)
    acc[...,:3]/=np.maximum(1.e-6,acc[...,3:4])
    pm=to_pm(np.uint8(np.clip(np.rint(acc*255.),0,255)))
    pm512 = warp_to_512(pm, S, TX, TY)
    return np.clip(pm512, 0.0, 1.0)


def to_tha_tensor(pm512: np.ndarray, dev: torch.device) -> torch.Tensor:
    import torch
    t = torch.from_numpy(pm512.transpose(2, 0, 1)).float()
    a = t[3:4].clamp(0, 1)
    rgb = torch.where(a > 1e-5, t[:3] / a.clamp_min(1e-5), torch.zeros_like(t[:3]))
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) * a
    return (torch.cat([lin, a], dim=0) * 2.0 - 1.0).unsqueeze(0).to(dev)


def tha_out_to_pm512(t_4hw: torch.Tensor) -> np.ndarray:
    out = t_4hw.detach().cpu().permute(1, 2, 0).numpy()
    a = np.clip((out[..., 3:4] + 1.0) * 0.5, 0.0, 1.0)
    lin = np.clip((out[..., :3] + 1.0) * 0.5 / np.maximum(1e-6, a), 0.0, 1.0)
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.concatenate([rgb * a, a], axis=-1).astype(np.float32)


def build_group_visibility_512(items: List[Dict], framing: Dict) -> Dict:
    """Compute per-group 512 alpha AND unoccluded visibility in Pass2 (full) and Pass1 (hair-peeled)."""
    S, TX, TY = framing["S"], framing["TX"], framing["TY"]
    M = np.float32([[S, 0.0, TX], [0.0, S, TY]])

    # Collect non-clipping visible layers bottom-to-top (composite_ps order: check how composite_ps orders layers!)

    group_alpha: Dict[str, np.ndarray] = {}
    layer_a512: List[Tuple[str, np.ndarray]] = []
    for it in items:
        if not it["visible"] or it["clipping"]:
            continue
        g = it["group"]
        a_full = (it["rgba"][..., 3].astype(np.float32) / 255.0) * (float(it["opacity"]) / 255.0)
        a512 = warp_to_512(a_full, S, TX, TY)
        a512 = np.clip(a512, 0.0, 1.0)
        layer_a512.append((g, a512))
        if g in HEAD_GROUP_LATTICE_N:
            group_alpha[g] = np.maximum(group_alpha.get(g, np.zeros((512, 512), np.float32)), a512)

    # composite_ps iterates bottom-to-top (index 0 is bottom, index -1 is top)
    # So transmittance from top down: T_above starts at 1.0 at top (-1) and multiplies by (1 - a) going down!
    vis_p2: Dict[str, np.ndarray] = {g: np.zeros((512, 512), np.float32) for g in group_alpha}
    T_p2 = np.ones((512, 512), np.float32)
    for g, a512 in reversed(layer_a512):
        contrib = T_p2 * a512
        if g in vis_p2:
            vis_p2[g] += contrib
        T_p2 *= (1.0 - a512)

    vis_p1: Dict[str, np.ndarray] = {g: np.zeros((512, 512), np.float32) for g in group_alpha}
    T_p1 = np.ones((512, 512), np.float32)
    for g, a512 in reversed(layer_a512):
        if g in FG_HAIR_GROUPS:
            continue
        contrib = T_p1 * a512
        if g in vis_p1:
            vis_p1[g] += contrib
        T_p1 *= (1.0 - a512)

    return {"group_alpha": group_alpha, "vis_p2": vis_p2, "vis_p1": vis_p1}


def distill_head_tha4(
    layers: List[PSDLayer],
    manifest: Dict,
    framing: Dict,
    group_boxes: Dict[str, List[float]],
    tha4_root: str,
    out_json: str,
    gpu_fraction: float = 0.25,
) -> Tuple[Dict[str, Dict], Dict]:
    import torch
    sys.path.insert(0, os.path.join(tha4_root, "src"))
    import tha4.poser.modes.mode_07 as mode_07
    from tha4.poser.modes.pose_parameters import get_pose_parameters

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda" and 0.05 <= gpu_fraction < 1.0:
        try:
            torch.cuda.set_per_process_memory_fraction(float(gpu_fraction))
        except Exception:
            pass

    w_dir = os.path.join(tha4_root, "data", "tha4")
    if not os.path.isdir(w_dir):
        w_dir = os.path.join(tha4_root, "data", "models", "mode_07")
    part_names = ["eyebrow_decomposer", "eyebrow_morphing_combiner", "face_morpher", "body_morpher", "upscaler"]
    poser = mode_07.create_poser(dev, {k: os.path.join(w_dir, f"{k}.pt") for k in part_names})
    pp = get_pose_parameters()
    n_params = pp.get_parameter_count()
    from pathlib import Path
    from teacher_probe import probe
    print('THA4 mode_07', dev, 'gpu_fraction', gpu_fraction, flush=True)
    items = [dict(name=l.name, rgba=l.rgba, visible=l.visible, opacity=l.opacity,
                  clipping=l.clipping, group=m['group']) for l,m in zip(layers,manifest['layers'])]
    vis = build_group_visibility_512(items, framing)
    boxes = {}
    collars = [alpha_bbox(l.rgba,thr=0) for l,m in zip(layers,manifest['layers']) if m['role']=='collar']
    framing['collar_y']=float(manifest.get('collar_y',min((b[1] for b in collars if b),default=framing['chin_y']+.1*framing['head_h'])))
    for g in group_boxes.keys() - {'body'}:
        bbs = [alpha_bbox(i['rgba'],thr=0) for i in items if i['visible'] and not i['clipping'] and i['group']==g]
        bbs = [b for b in bbs if b is not None]
        if bbs: boxes[g] = [op(b[j] for b in bbs) for j,op in enumerate((min,min,max,max))]
    boxes = dict(sorted(boxes.items()))
    full = to_tha_tensor(render_512(items,framing),dev)
    peeled = to_tha_tensor(render_512(items,framing,FG_HAIR_GROUPS),dev)
    info = dict(framing_json=json.dumps(framing),canvas_wh=np.array(manifest['canvas']))
    anchors = dict(info)
    for prefix,which in [('ga','group_alpha'),('vp1','vis_p1'),('vp2','vis_p2')]:
        info.update({prefix+'_'+g:v for g,v in vis[which].items()})
    with torch.no_grad():
        teacher = probe(poser,peeled,pp,framing,layers,manifest)
        for name,img in [('p1',peeled),('p2',full)]:
            disp = info['disp_'+name] = np.empty((9,9,2,512,512),np.float32)
            for iy,ay in enumerate(NORM_KEYS_9):
                for ix,ax in enumerate(NORM_KEYS_9):
                    pose = torch.zeros((1,n_params), device=dev)
                    pose[0,pp.get_parameter_index('head_y')] = ax
                    pose[0,pp.get_parameter_index('head_x')] = ay
                    out = poser.get_posing_outputs(img,pose)
                    disp[iy,ix] = out[3][0].cpu().numpy()*256.
                    if name=='p2' and not (iy%4 or ix%4):
                        for label,j in [('merged',0),('warped',2)]:
                            anchors[f'{label}_{iy//2}_{ix//2}'] = tha_out_to_pm512(out[j][0])
    from spatial_teacher import capture
    with torch.no_grad():
        spatial=capture(poser,full,pp,framing,info['disp_p2'][4,4])
    del poser, out, img, full, peeled, pose
    if dev.type=='cuda': torch.cuda.empty_cache()
    np.savez_compressed(Path(out_json).with_name('tha4_anchors.npz'), **anchors)
    head,_ = distill_v9(info,boxes)
    head['spatial']=spatial
    face=head['groups']['face']
    u=np.array(face['keyform_points_canvas'])-np.array(face['rest_points_canvas'])
    sx,sy=[float(np.percentile(abs(v),75)) for v in (u[4,[0,8],...,0],u[[0,8],4,...,1])]
    scales=dict(teacher=teacher,iris_dx_px=.32*sx,iris_dy_px=.22*sy,brow_dy_px=.30*sy)
    if teacher.get('observed'):
        obs=list(teacher['observed'].values());scale=framing['S']
        for key,axis,j in [('iris_dx_px','iris_rotation_y',0),('iris_dy_px','iris_rotation_x',1)]:
            values=np.array([abs(p[j]) for row in obs for p in row['iris'][axis]])
            if values.min()>.3:scales[key]=float(np.mean(values)/scale)
        scales['brow_dy_px']=float(np.median([abs(v) for row in obs for v in row['brow'].values()])/scale)
        teacher['mouth']['pixels_per_canvas']=scale
    return head,scales


# Solver B: Zero-GPU Analytic 2.5D Ellipsoid Head Rig (1-Second Fallback)
# ============================================================================
def distill_head_analytic(framing: Dict, group_boxes: Dict[str, List[float]]) -> Tuple[Dict[str, Dict], Dict]:
    cx, hair_top, chin = framing["face_cx"], framing["hair_top_y"], framing["chin_y"]
    cy = 0.5 * (hair_top + chin)
    hh = framing["head_h"]
    yaw_amp = 0.11 * hh
    pitch_amp = 0.085 * hh

    depth_weight = {
        "front_hair": (1.08, 1.05),
        "eye_R": (1.05, 1.04),
        "eye_L": (1.05, 1.04),
        "brow_R": (1.05, 1.04),
        "brow_L": (1.05, 1.04),
        "face": (1.00, 1.00),
        "side_hair_R": (0.92, 0.96),
        "side_hair_L": (0.92, 0.96),
        "ear_R": (1.08, 1.05),
        "ear_L": (1.08, 1.05),
        "back_hair": (-0.62, 0.72),
        "tail": (-0.72, 0.70), "tail_R": (-0.72, 0.70), "tail_L": (-0.72, 0.70),
        "neck": (0.28, 0.25),
        "body": (0.06, 0.05),
    }

    out_groups = {}
    for g, box in group_boxes.items():
        N = HEAD_GROUP_LATTICE_N[g]
        rest = rect_grid(box, N, N)
        wx, wy = depth_weight.get(g, (0.8, 0.8))
        kfs = np.zeros((5, 5, N + 1, N + 1, 2), np.float64)

        rel_x = (rest[..., 0] - cx) / max(1.0, 0.5 * hh)
        rel_y = (rest[..., 1] - cy) / max(1.0, 0.5 * hh)
        # Spherical foreshortening falloff away from head center
        sphere = np.clip(1.15 - 0.22 * (rel_x * rel_x + 0.6 * rel_y * rel_y), 0.45, 1.15)
        if g == "neck":
            # Anchor collar bottom, move top under jaw
            ny = (box[3] - rest[..., 1]) / max(1.0, box[3] - box[1])
            sphere = np.clip(ny, 0.0, 1.0) ** 1.4

        for iy, ay in enumerate(KEY_VALS_5):
            for ix, ax in enumerate(KEY_VALS_5):
                # ix=0 corresponds to ParamAngleX=+30 (look viewer-right -> +x); iy=0 -> ParamAngleY=-30 (look down -> +y)
                lx = -ax  # KEY_VALS_5=[-1..1] mapped to LIVE2D_PARAM_X=[+30..-30]
                ly = -ay  # LIVE2D_PARAM_Y=[-30..+30], looking up (+30, iy=4, ay=1 -> ly=-1 -> -y up)
                dx = lx * yaw_amp * wx * sphere * (1.0 - 0.12 * lx * rel_x)
                dy = ly * pitch_amp * wy * sphere + 0.02 * hh * abs(lx) * rel_x * np.sign(lx) * 0.2
                pts = np.stack([rest[..., 0] + dx, rest[..., 1] + dy], axis=-1)
                kfs[iy, ix] = untangle_lattice_if_folded(pts, rest)

        kfs = calibrate_c1_zero_crossing(kfs, eta_inner=0.18, rho_max=0.04)
        out_groups[g] = {
            "N": N,
            "box_canvas": [round(v, 3) for v in box],
            "rest_points_canvas": np.round(rest, 3).tolist(),
            "keyform_points_canvas": np.round(kfs, 3).tolist(),
        }
    return out_groups, {"iris_dx_px": 0.032 * hh, "iris_dy_px": 0.022 * hh, "brow_dy_px": 0.03 * hh}




# ============================================================================
# Lossless Portrait -> Full-Body Rig Bundle Translator
# ============================================================================
def translate_rig_bundle(src_bundle: Dict, dx: float, dy: float, target_canvas: Tuple[int, int]) -> Dict:
    out = copy.deepcopy(src_bundle)
    out["canvas"] = [int(target_canvas[0]), int(target_canvas[1])]
    shift = np.array([float(dx), float(dy)], np.float64)

    if not float(dx).is_integer() or not float(dy).is_integer(): raise ValueError('integer translation required')
    if 'geometry' in out:
        g=out['geometry'];g['canvas_wh']=out['canvas']
        for part in [*g['eyes'].values(),g['mouth']]: part['origin_xy']=(np.asarray(part['origin_xy'])+shift).tolist()
        out['translation']=[dx,dy]
        f=out['framing']; f['TX']-=f['S']*dx;f['TY']-=f['S']*dy;f['face_cx']+=dx
        for key in ('hair_top_y','chin_y'):f[key]+=dy
        f['face_bbox']=(np.asarray(f['face_bbox'])+np.tile(shift,2)).tolist()
    for g, gd in out["head"]["groups"].items():
        bx = gd["box_canvas"]
        gd["box_canvas"] = [round(bx[0] + dx, 3), round(bx[1] + dy, 3), round(bx[2] + dx, 3), round(bx[3] + dy, 3)]
        gd["rest_points_canvas"] = np.round(np.asarray(gd["rest_points_canvas"], np.float64) + shift, 3).tolist()
        gd["keyform_points_canvas"] = np.round(np.asarray(gd["keyform_points_canvas"], np.float64) + shift, 3).tolist()

    for dn, dd in out["expressions"]["deformers"].items():
        dd["rest_points_canvas"] = np.round(np.asarray(dd["rest_points_canvas"], np.float64) + shift, 3).tolist()
        for k, pts in dd["keyform_points_canvas"].items():
            dd["keyform_points_canvas"][k] = np.round(np.asarray(pts, np.float64) + shift, 3).tolist()
    return out


# ============================================================================
# CLI Entrypoint
# ============================================================================
def run_p2_distill(
    psd_path: str,
    manifest_path: str,
    out_json: str,
    mode: str = "auto",
    tha4_root: Optional[str] = None,
    gpu_fraction: float = 0.25,
) -> Dict:
    t0 = time.time()
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    layers, (W, H) = read_psd_layers(psd_path)
    framing, group_boxes = compute_head_framing_and_boxes(layers, manifest)

    resolved_tha = tha4_root or find_tha4_root()
    use_tha = False
    if mode == "tha4":
        if not resolved_tha:
            raise RuntimeError("THA4 weights not found; pass --tha4-root, set THA4_ROOT, or use --mode analytic / Colab bridge")
        use_tha = True
    elif mode == "auto" and resolved_tha:
        try:
            import torch
            use_tha = bool(torch.cuda.is_available() or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()))
        except ImportError:
            use_tha = False

    if not use_tha and mode != 'analytic':
        raise RuntimeError('No usable THA4 GPU; use the remote bridge, stop at PSD, or explicitly request --mode analytic for preview only.')
    from facial_geometry import load_layers, measure, sha, dump
    from pathlib import Path
    from face_binding import bind
    if len(layers)!=len(manifest['layers']) or any(l.name!=m['name'] for l,m in zip(layers,manifest['layers'])):
        raise ValueError('PSD and manifest layer order/name mismatch')
    g_imgs,g_names,g_tilt=load_layers(Path(psd_path),Path(manifest_path))
    geom=measure(g_imgs,g_names,g_tilt)
    geom['source_sha256']={'psd':sha(Path(psd_path)),'manifest':sha(Path(manifest_path))}
    Path(out_json).parent.mkdir(parents=True,exist_ok=True)
    dump(Path(out_json).with_name('geometry.json'),geom)
    if use_tha:
        head, flow_scales = distill_head_tha4(layers, manifest, framing, group_boxes, resolved_tha, out_json, gpu_fraction=gpu_fraction)
        rig_source = head["solver"]
        head_groups = head["groups"]
    else:
        head_groups, flow_scales = distill_head_analytic(framing, group_boxes)
        rig_source = "analytic_25d"

    expr = bind(layers, manifest, geom, flow_scales)
    head_groups.pop('body',None)
    if not use_tha:head_groups.pop('neck',None)
    bundle = {
        'geometry':geom, 'preview_only':not use_tha,
        "schema_version": "8.4",
        "rig_source": rig_source,
        "elapsed_sec": round(time.time() - t0, 2),
        "canvas": [W, H],
        "head_tilt_deg": float(manifest.get("head_tilt_deg", 0.0)),
        "framing": framing,
        "flow_scales": {k:v for k,v in flow_scales.items() if k != "teacher"},
        "head": head if use_tha else {
            "param_x_keys": LIVE2D_PARAM_X,
            "param_y_keys": LIVE2D_PARAM_Y,
            "groups": head_groups,
        },
        "expressions": expr,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False,allow_nan=False)
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser(description="Character-Agnostic P2 2.5D Head & Expression Rig Distiller")
    ap.add_argument("--psd", help="Input layered PSD")
    ap.add_argument("--manifest", help="Input layers_manifest.json")
    ap.add_argument("--out", required=True, help="Output rig_bundle.json path")
    ap.add_argument("--mode", choices=["auto", "tha4", "analytic"], default="auto")
    ap.add_argument("--tha4-root", default=None)
    ap.add_argument("--gpu-fraction", type=float, default=0.25)
    ap.add_argument("--translate-from", default=None, help="Translate an existing portrait rig_bundle.json to full-body canvas")
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=0.0)
    args = ap.parse_args()

    if args.translate_from:
        src = json.load(open(args.translate_from, encoding="utf-8"))
        man = json.load(open(args.manifest, encoding="utf-8"))
        out = translate_rig_bundle(src, args.dx, args.dy, tuple(man["canvas"]))
        if not args.psd:ap.error('translation requires target --psd and --manifest')
        from pathlib import Path
        from facial_geometry import extract
        actual,_=extract(Path(args.psd),Path(args.manifest),Path(args.out).parent)
        for k in ('eyes','mouth','basis','layer_names'):
            if actual[k]!=out['geometry'][k]:raise ValueError('Target facial geometry is not a pure translation: '+k)
        out['geometry']=actual
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(json.dumps({"status": "translated", "canvas": out["canvas"], "out": args.out}, ensure_ascii=False))
        return

    if not args.psd or not args.manifest:
        ap.error("--psd and --manifest are required unless --translate-from is used")

    bundle = run_p2_distill(
        psd_path=args.psd,
        manifest_path=args.manifest,
        out_json=args.out,
        mode=args.mode,
        tha4_root=args.tha4_root,
        gpu_fraction=args.gpu_fraction,
    )
    print(json.dumps({
        "status": "ok",
        "rig_source": bundle["rig_source"],
        "elapsed_sec": bundle["elapsed_sec"],
        "head_groups": list(bundle["head"]["groups"].keys()),
        "expr_deformers": len(bundle["expressions"]["deformers"]),
        "out": args.out,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
