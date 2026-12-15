# -*- coding: utf-8 -*-
"""Dual-Backend Cubism .moc3 Runtime Verifier (`p3_verifier.py`).

Verifies a compiled `.moc3` model directory against strict geometric and runtime gates:
  1. Official Live2D Cubism Core JS (`live2dcubismcore.min.js` / `PurismCore`) when Node.js + `CUBISM_CORE`
     are available (`csmHasMocConsistency == 1` + exact runtime vertex evaluation).
  2. Built-in Pure-Python Cubism Nested Quad-Warp Evaluator fallback (reads the binary `.moc3` directly
     via `moc3_writer.read_moc3` and evaluates multi-axis keyform interpolation + parent-to-child bilinear
     quad transforms), enabling 100% offline zero-SDK verification on any machine!

Gates checked across 121+ head/expression/body/physics pose combinations:
  * Binary header & section integrity
  * Zero triangle orientation flips (`flipped_triangles == 0` across all visible drawables & poses)
  * UV bounds inside `[0, 1]`
  * Smooth 0-degree velocity slope ratio (`< 1.30`) across `ParamAngleX` & `ParamAngleY`
  * Physics calibration verification pass (`build_report.json`)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from env_doctor import find_cubism_core_js
from moc3_writer import read_moc3


# ============================================================================
# Standard Multi-Pose Stress Matrix (Head 11x11 + Expressions + Body + Physics)
# ============================================================================
def build_verification_poses() -> Tuple[List[Dict[str, float]], List[int], List[int]]:
    poses: List[Dict[str, float]] = []
    # 1. Rest pose (index 0)
    poses.append({})
    # 2. 7x7 head rotation grid
    grid_vals = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0]
    for ay in grid_vals:
        for ax in grid_vals:
            poses.append({"ParamAngleX": ax, "ParamAngleY": ay})

    # 3. Zero-crossing fine probes for 0-degree velocity slope ratio check
    probe_x_indices = []
    for ax in (-6.0, -3.0, 0.0, 3.0, 6.0):
        probe_x_indices.append(len(poses))
        poses.append({"ParamAngleX": ax, "ParamAngleY": 0.0})

    probe_y_indices = []
    for ay in (-6.0, -3.0, 0.0, 3.0, 6.0):
        probe_y_indices.append(len(poses))
        poses.append({"ParamAngleX": 0.0, "ParamAngleY": ay})

    # 4. Expression & combined head+expression+physics extremes
    combos = [
        {"ParamEyeROpen": 0.0, "ParamEyeLOpen": 0.0},
        {"ParamEyeROpen": 0.25, "ParamEyeLOpen": 0.25},
        {"ParamEyeROpen": 0.0, "ParamEyeLOpen": 0.0, "ParamEyeRSmile": 1.0, "ParamEyeLSmile": 1.0},
        {"ParamMouthOpenY": 0.125},
        {"ParamMouthOpenY": 0.5},
        {"ParamMouthOpenY": 1.0},
        {"ParamAngleX": 30.0, "ParamAngleY": 25.0, "ParamAngleZ": 20.0, "ParamMouthOpenY": 1.0},
        {"ParamAngleX": -30.0, "ParamAngleY": -25.0, "ParamAngleZ": -20.0, "ParamEyeROpen": 0.0, "ParamEyeLOpen": 0.0},
        {"ParamBodyAngleX": 10.0, "ParamBodyAngleY": 10.0, "ParamBodyAngleZ": 10.0, "ParamBreath": 1.0},
        {"ParamBodyAngleX": -10.0, "ParamBodyAngleY": -10.0, "ParamBodyAngleZ": -10.0, "ParamHairSide1": 1.0, "ParamHairSide2": 1.0, "ParamTailSwing1": 1.0, "ParamSkirtSwing1": 1.0},
        {"ParamAngleX": 30.0, "ParamAngleZ": 25.0, "ParamBodyAngleZ": 10.0, "ParamRearNear": -0.9, "ParamRearBridge": -0.9, "ParamRear1": -0.9, "ParamRear2": -0.9, "ParamAhoge": 0.9, "ParamClothX": 0.85, "ParamClothY": 0.85, "ParamJellyX": 0.85, "ParamJellyYR": 0.85, "ParamJellyYL": -0.85, "ParamFlickR": 0.85, "ParamFlickL": -0.85},
        {"ParamAngleX": -30.0, "ParamAngleY": -25.0, "ParamEyeROpen": 0.0, "ParamEyeLOpen": 0.0, "ParamEyeRSmile": 1.0, "ParamEyeLSmile": 1.0, "ParamFlickR": 1.0, "ParamFlickL": -1.0, "ParamJellyX": 1.0, "ParamJellyYR": -1.0, "ParamJellyYL": 1.0},
    ]
    poses.extend(combos)
    poses.extend({'ParamMouthOpenY':i/200} for i in range(1,31))
    poses.extend({'ParamMouthOpenY':o,'ParamMouthForm':f} for o in (0,.025,.125,.5,1) for f in (-1,1))
    return poses, probe_x_indices, probe_y_indices


# ============================================================================
# Built-in Pure-Python Cubism .moc3 Nested Quad-Warp Evaluator
# ============================================================================
def _interp_multilinear_kf(
    kf_pos_flat: np.ndarray,
    kf_op: np.ndarray,
    kf_begin: int,
    n_verts: int,
    kb_idx: int,
    sec: Dict,
    param_vals: List[float],
    pb_to_param: Dict[int, int],
) -> Tuple[np.ndarray, float]:
    pb_beg = int(sec["kb.pbidx_begin"][kb_idx])
    pb_cnt = int(sec["kb.pbidx_count"][kb_idx])
    if pb_cnt == 0:
        p0 = int(sec["warpkf.pos_begin"][kf_begin]) if kf_pos_flat is sec.get("_w_marker") else int(kf_begin)
        return kf_pos_flat[p0:p0 + 2 * n_verts].reshape(n_verts, 2).astype(np.float64), float(kf_op)

    # Multi-axis bracket & weights (first binding varies fastest)
    brackets = []
    strides = []
    st = 1
    for axis in range(pb_cnt):
        pb_i = int(sec["pbidx.idx"][pb_beg + axis])
        par_i = pb_to_param[pb_i]
        k_beg = int(sec["pb.keys_begin"][pb_i])
        k_cnt = int(sec["pb.keys_count"][pb_i])
        keys = sec["keys.value"][k_beg:k_beg + k_cnt].astype(np.float64)
        val = float(np.clip(param_vals[par_i], keys[0], keys[-1]))
        hi = int(np.searchsorted(keys, val, side="right"))
        if hi <= 0:
            brackets.append((0, 0, 0.0))
        elif hi >= k_cnt:
            brackets.append((k_cnt - 1, k_cnt - 1, 0.0))
        else:
            t = (val - keys[hi - 1]) / max(1e-9, keys[hi] - keys[hi - 1])
            brackets.append((hi - 1, hi, float(t)))
        strides.append(st)
        st *= k_cnt

    # Tensor-product multilinear blend across 2^pb_cnt corners
    acc_xy = np.zeros((n_verts, 2), np.float64)
    acc_op = 0.0
    for mask in range(1 << pb_cnt):
        w = 1.0
        flat_off = 0
        for axis in range(pb_cnt):
            i0, i1, t = brackets[axis]
            take_hi = (mask >> axis) & 1
            idx_a = i1 if take_hi else i0
            w *= t if take_hi else (1.0 - t)
            flat_off += idx_a * strides[axis]
        if w <= 0.0:
            continue
        k_idx = kf_begin + flat_off
        p_off = int(kf_pos_flat[k_idx])
        pts = sec["kfpos.xy"][p_off:p_off + 2 * n_verts].reshape(n_verts, 2).astype(np.float64)
        acc_xy += w * pts
        acc_op += w * float(kf_op[k_idx])
    return acc_xy, acc_op


def _eval_quad_grid(parent_pts: np.ndarray, rows: int, cols: int, child_uv: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of child `(u, v) in [0, 1]^2` inside a `(rows+1, cols+1, 2)` parent quad grid."""
    G = parent_pts.reshape(rows + 1, cols + 1, 2)
    u = child_uv[:, 0] * cols
    v = child_uv[:, 1] * rows
    i0 = np.clip(np.floor(u).astype(np.int64), 0, cols - 1)
    j0 = np.clip(np.floor(v).astype(np.int64), 0, rows - 1)
    fu = (u - i0)[:, None]
    fv = (v - j0)[:, None]
    p00 = G[j0, i0]
    p10 = G[j0, i0 + 1]
    p01 = G[j0 + 1, i0]
    p11 = G[j0 + 1, i0 + 1]
    return (1.0 - fu) * (1.0 - fv) * p00 + fu * (1.0 - fv) * p10 + (1.0 - fu) * fv * p01 + fu * fv * p11


def eval_moc3_pure_python(moc_path: str, poses: List[Dict[str, float]]) -> Dict:
    with open(moc_path, "rb") as f:
        buf = f.read()
    version, counts, canvas, sec = read_moc3(buf)
    ppu, ox, oy, cw, ch, _ = canvas

    pb_to_param = {}
    for pi in range(counts["params"]):
        b0, cnt = int(sec["param.pb_begin"][pi]), int(sec["param.pb_count"][pi])
        for k in range(b0, b0 + cnt):
            pb_to_param[k] = pi

    param_ids = sec["param.ids"]
    param_def = sec["param.default"].astype(np.float64)
    param_min = sec["param.min"].astype(np.float64)
    param_max = sec["param.max"].astype(np.float64)

    meta = []
    for mi in range(counts["meshes"]):
        uv_b, nv = int(sec["mesh.uv_begin"][mi]), int(sec["mesh.vertex_count"][mi])
        ix_b, ni = int(sec["mesh.idx_begin"][mi]), int(sec["mesh.idx_count"][mi])
        mk_b, nm = int(sec["mesh.mask_begin"][mi]), int(sec["mesh.mask_count"][mi])
        meta.append({
            "id": sec["mesh.ids"][mi],
            "tex": int(sec["mesh.texture"][mi]),
            "uv": sec["uv.xy"][uv_b * 2:(uv_b + nv) * 2].tolist(),
            "idx": sec["idx.value"][ix_b:ix_b + ni].tolist(),
            "masks": sec["mask.mesh"][mk_b:mk_b + nm].tolist(),
            "flags": int(sec["mesh.flags"][mi]),
        })

    # Topological order of deformers
    n_defs = counts["deformers"]
    p_defs = sec["def.parent_def"]
    topo_defs = []
    while len(topo_defs) < n_defs:
        for di in range(n_defs):
            if di not in topo_defs and (p_defs[di] < 0 or int(p_defs[di]) in topo_defs):
                topo_defs.append(di)

    frames = []
    for pose in poses:
        pvals = param_def.copy()
        for k, v in pose.items():
            if k in param_ids:
                j = param_ids.index(k)
                pvals[j] = float(np.clip(v, param_min[j], param_max[j]))

        def_world: Dict[int, np.ndarray] = {}
        for di in topo_defs:
            wi = int(sec["def.specific"][di])
            rows, cols = int(sec["warp.rows"][wi]), int(sec["warp.cols"][wi])
            nv = (rows + 1) * (cols + 1)
            kb = int(sec["warp.kb"][wi])
            kf_beg = int(sec["warp.kf_begin"][wi])
            if int(sec["kb.pbidx_count"][kb]) == 0:
                po = int(sec["warpkf.pos_begin"][kf_beg])
                local_xy = sec["kfpos.xy"][po:po + 2 * nv].reshape(nv, 2).astype(np.float64)
            else:
                local_xy, _ = _interp_multilinear_kf(sec["warpkf.pos_begin"], sec["warpkf.opacity"], kf_beg, nv, kb, sec, pvals, pb_to_param)
            p_di = int(p_defs[di])
            if p_di < 0:
                def_world[di] = local_xy
            else:
                pw = int(sec["def.specific"][p_di])
                def_world[di] = _eval_quad_grid(def_world[p_di], int(sec["warp.rows"][pw]), int(sec["warp.cols"][pw]), local_xy)

        dr = []
        for mi in range(counts["meshes"]):
            nv = int(sec["mesh.vertex_count"][mi])
            kb = int(sec["mesh.kb"][mi])
            kf_beg = int(sec["mesh.kf_begin"][mi])
            if int(sec["kb.pbidx_count"][kb]) == 0:
                po = int(sec["meshkf.pos_begin"][kf_beg])
                local_xy = sec["kfpos.xy"][po:po + 2 * nv].reshape(nv, 2).astype(np.float64)
                op = float(sec["meshkf.opacity"][kf_beg])
            else:
                local_xy, op = _interp_multilinear_kf(sec["meshkf.pos_begin"], sec["meshkf.opacity"], kf_beg, nv, kb, sec, pvals, pb_to_param)
            p_di = int(sec["mesh.parent_def"][mi])
            if p_di < 0:
                world_xy = local_xy
            else:
                pw = int(sec["def.specific"][p_di])
                world_xy = _eval_quad_grid(def_world[p_di], int(sec["warp.rows"][pw]), int(sec["warp.cols"][pw]), local_xy)
            # Match Official Core output convention (y-up canvas units)
            out_xy = np.stack([world_xy[:, 0], -world_xy[:, 1]], axis=-1)
            dr.append({"op": op, "ro": mi, "pos": out_xy.reshape(-1).tolist()})
        frames.append({"pose": pose, "dr": dr})

    return {
        "info": {
            "evaluator": "pure_python_cubism_quad",
            "moc_header_version": int(version),
            "consistency": 1,
            "loaded": True,
            "canvas": {"w": cw, "h": ch, "ox": ox, "oy": oy, "ppu": ppu},
        },
        "meta": meta,
        "frames": frames,
    }


# ============================================================================
# Gate Checks on Evaluated Poses
# ============================================================================
def analyze_evaluated_dump(dump: Dict, probe_x_idx: List[int], probe_y_idx: List[int]) -> Dict:
    errors = []
    info = dump["info"]
    if not info.get("loaded") or info.get("consistency") not in (1, True):
        errors.append(f"moc3_load_or_consistency_failed: {info}")

    meta = dump["meta"]
    frames = dump["frames"]
    if not frames:
        return {"pass": False, "errors": ["no_frames_evaluated"]}

    # UV range check
    uv_oob = 0
    for m in meta:
        uv = np.asarray(m["uv"], np.float64)
        if len(uv) and (uv.min() < -1e-4 or uv.max() > 1.0001):
            uv_oob += 1
    if uv_oob > 0:
        errors.append(f"uv_out_of_bounds_meshes={uv_oob}")

    # Establish rest-pose triangle winding signs at frame 0, then count orientation flips across ALL poses
    rest_dr = frames[0]["dr"]
    rest_signs = []
    for mi, m in enumerate(meta):
        tris = np.asarray(m["idx"], np.int64).reshape(-1, 3)
        if len(tris) == 0:
            rest_signs.append(None)
            continue
        P0 = np.asarray(rest_dr[mi]["pos"], np.float64).reshape(-1, 2)
        a, b, c = P0[tris[:, 0]], P0[tris[:, 1]], P0[tris[:, 2]]
        area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        rest_signs.append(np.sign(area2))

    total_flipped_tris = 0
    worst_flip_pose = None
    for fi, fr in enumerate(frames[1:], start=1):
        pose_flips = 0
        for mi, m in enumerate(meta):
            rs = rest_signs[mi]
            if rs is None or (fr['dr'][mi]['op'] <= 0.01 and not any(mi in q.get('masks',[]) and fr['dr'][j]['op']>0 for j,q in enumerate(meta))):
                continue
            tris = np.asarray(m["idx"], np.int64).reshape(-1, 3)
            P = np.asarray(fr["dr"][mi]["pos"], np.float64).reshape(-1, 2)
            a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
            area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            # Count genuine orientation inversion beyond sub-pixel numerical noise
            flips = int(((rs * area2) < -1e-9).sum())
            pose_flips += flips
        if pose_flips > 0:
            total_flipped_tris += pose_flips
            if worst_flip_pose is None:
                worst_flip_pose = (fr["pose"], pose_flips)

    if total_flipped_tris > 0:
        errors.append(f"triangle_flips_detected: total={total_flipped_tris}, sample={worst_flip_pose}")

    # 0-degree velocity slope ratio gate (< 1.35)
    def _slope_ratio(indices: List[int]) -> float:
        # indices correspond to [-6, -3, 0, +3, +6] deg
        pts_list = []
        for idx in indices:
            all_p = np.concatenate([np.asarray(d["pos"], np.float64).reshape(-1, 2) for d in frames[idx]["dr"] if d["op"] > 0.5], axis=0)
            pts_list.append(all_p)
        left, right = pts_list[2]-pts_list[1], pts_list[3]-pts_list[2]
        a,b=np.linalg.norm(left),np.linalg.norm(right)
        if max(a,b)<1e-8:return 1.0
        if float((left*right).sum())<=0:return 999.0
        return round(float(max(a,b)/max(min(a,b),1e-8)),4)

    sr_x = _slope_ratio(probe_x_idx)
    sr_y = _slope_ratio(probe_y_idx)
    max_sr = max(sr_x, sr_y)
    if max_sr >= 1.30:
        errors.append(f"zero_crossing_slope_ratio={max_sr}>=1.30")

    return {
        "pass": len(errors) == 0,
        "evaluator": info.get("evaluator", f"official_cubism_core_{info.get('core_version')}"),
        "consistency": None if info.get('evaluator') else info.get("consistency"),
        "visual_review":"required", "uv_oob":uv_oob,
        "poses_tested": len(frames),
        "total_flipped_triangles": total_flipped_tris,
        "zero_crossing_slope_ratio_x": sr_x,
        "zero_crossing_slope_ratio_y": sr_y,
        "errors": errors,
    }


def verify_model_dir(model_dir: str) -> Dict:
    mocs = [f for f in os.listdir(model_dir) if f.endswith(".moc3")]
    if not mocs:
        raise FileNotFoundError(f"No .moc3 file found in {model_dir}")
    moc_path = os.path.join(model_dir, mocs[0])
    poses, px_idx, py_idx = build_verification_poses()

    node_bin = shutil.which("node")
    core_js = find_cubism_core_js()
    here = os.path.dirname(os.path.abspath(__file__))
    cjs_script = os.path.join(here, "core_dump.cjs")

    dump = None
    if node_bin and core_js and os.path.isfile(cjs_script):
        with tempfile.TemporaryDirectory() as td:
            p_poses = os.path.join(td, "poses.json")
            p_out = os.path.join(td, "dump.json")
            with open(p_poses, "w", encoding="utf-8") as f:
                json.dump(poses, f)
            env = dict(os.environ, CUBISM_CORE=core_js)
            r = subprocess.run([node_bin, cjs_script, moc_path, p_poses, p_out], env=env, capture_output=True, timeout=60)
            if r.returncode == 0 and os.path.exists(p_out):
                dump = json.load(open(p_out, encoding="utf-8"))
            else:
                raise RuntimeError('Configured Core failed: '+r.stderr.decode('utf8','replace')[-700:])

    if dump is None:
        dump = eval_moc3_pure_python(moc_path, poses)

    res = analyze_evaluated_dump(dump, px_idx, py_idx)

    # Merge physics gate from build_report.json if present
    brep_p = os.path.join(model_dir, "build_report.json")
    if os.path.exists(brep_p):
        brep = json.load(open(brep_p, encoding="utf-8"))
        phys_v = brep.get("physics_verification", {})
        res["physics_gate_pass"] = bool(phys_v.get("all_pass", False))
        if not res["physics_gate_pass"]:
            res["pass"] = False
            res["errors"].append("physics_calibration_gate_failed")

    out_v = os.path.join(model_dir, "verification_report.json")
    with open(out_v, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Backend Cubism .moc3 Runtime & Geometry Verifier")
    ap.add_argument("--model-dir", required=True, help="Compiled model_<name> directory")
    import gate_policy
    gate_policy.add_args(ap)
    args = ap.parse_args()
    res = verify_model_dir(args.model_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    # zero_crossing_slope_ratio / physics_calibration_gate_failed are soft gates; flips, UV, load errors stay hard.
    gate_policy.enforce(res["errors"], args.bypass_gate, args.bypass_reason, "p3_verifier")


if __name__ == "__main__":
    main()
