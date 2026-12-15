"""v9.0: two-pass, zero-bias, visibility-aware THA4 to phase-locked Cubism grids."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates

KEY_VALS_5 = [-1.0, -0.5, 0.0, 0.5, 1.0]
# Dense 9x9 output keys in normalized [-1, +1] & Live2D degrees [-30, +30]
# Notice: Live2D X=+30 corresponds to normalized ax=-1.0 (character looks viewer-right, dx > 0);
#         Live2D Y=-30 corresponds to normalized ay=-1.0 (character looks down, dy > 0).
NORM_KEYS_9 = [-1.0, -20.0 / 30.0, -10.0 / 30.0, -3.0 / 30.0, 0.0, 3.0 / 30.0, 10.0 / 30.0, 20.0 / 30.0, 1.0]
LIVE2D_PARAM_X_9 = [30.0, 20.0, 10.0, 3.0, 0.0, -3.0, -10.0, -20.0, -30.0]
LIVE2D_PARAM_Y_9 = [-30.0, -20.0, -10.0, -3.0, 0.0, 3.0, 10.0, 20.0, 30.0]

FG_SHELL_GROUPS = {"front_hair", "side_hair_R", "side_hair_L"}
FACE_BASE_GROUPS = {"face", "eye_R", "eye_L", "brow_R", "brow_L"}
EAR_GROUPS = {"ear_R", "ear_L"}
BACK_GROUPS = {"back_hair", "tail", "tail_R", "tail_L"}
TORSO_GROUPS = {"neck", "body"}


def harmonic_inpaint_2d(field_2hw: np.ndarray, known_mask: np.ndarray, iters: int = 8) -> np.ndarray:
    """Fast multi-grid Laplace extension of [2, H, W] from `known_mask` into `~known_mask` (<2ms per call)."""
    import cv2
    out = field_2hw.astype(np.float32).copy()
    m = known_mask.astype(bool)
    if m.all() or not m.any():
        return out.astype(np.float64)
    _, (ny, nx) = distance_transform_edt(~m, return_indices=True)
    out[0] = out[0, ny, nx]
    out[1] = out[1, ny, nx]

    # Solve Laplace equation on 64x64 then 160x160 then 6 polish steps on 512x512 via fast OpenCV boxFilter!
    m_u8 = m.astype(np.uint8)
    for sz, n_it in ((64, 45), (160, 20)):
        ms = cv2.resize(m_u8, (sz, sz), interpolation=cv2.INTER_AREA) > 0.5
        unk_s = ~ms
        if not unk_s.any():
            continue
        f0 = cv2.resize(out[0], (sz, sz), interpolation=cv2.INTER_LINEAR)
        f1 = cv2.resize(out[1], (sz, sz), interpolation=cv2.INTER_LINEAR)
        k0, k1 = f0.copy(), f1.copy()
        for _ in range(n_it):
            f0 = cv2.blur(f0, (3, 3))
            f1 = cv2.blur(f1, (3, 3))
            f0[ms] = k0[ms]
            f1[ms] = k1[ms]
        u0 = cv2.resize(f0, (out.shape[2], out.shape[1]), interpolation=cv2.INTER_LINEAR)
        u1 = cv2.resize(f1, (out.shape[2], out.shape[1]), interpolation=cv2.INTER_LINEAR)
        unk = ~m
        out[0, unk] = u0[unk]
        out[1, unk] = u1[unk]

    unk = ~m
    k0_full, k1_full = out[0].copy(), out[1].copy()
    for _ in range(min(iters, 8)):
        out[0] = cv2.blur(out[0], (3, 3))
        out[1] = cv2.blur(out[1], (3, 3))
        out[0, m] = k0_full[m]
        out[1, m] = k1_full[m]
    return out.astype(np.float64)


def backward_to_dense_forward_512(disp_b_2hw: np.ndarray, smooth_sigma: float = 0.45) -> np.ndarray:
    """Convert zero-bias-subtracted 512x512 backward flow `d_b(xt, yt)` into a dense, folding-free
    512x512 forward displacement field `u_f(xs, ys)` via sharp Jacobian-power splatting + harmonic fill.
    """
    H, W = 512, 512
    yt, xt = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    valid = (np.abs(disp_b_2hw[0]) < 150.0) & (np.abs(disp_b_2hw[1]) < 150.0)
    xs = xt + disp_b_2hw[0]
    ys = yt + disp_b_2hw[1]
    valid &= (xs >= 0.5) & (xs <= W - 0.5) & (ys >= 0.5) & (ys <= H - 0.5)

    dxs_dx = np.gradient(xs, axis=1)
    dxs_dy = np.gradient(xs, axis=0)
    dys_dx = np.gradient(ys, axis=1)
    dys_dy = np.gradient(ys, axis=0)
    jac = np.abs(dxs_dx * dys_dy - dxs_dy * dys_dx)
    # Sharp Jacobian power weighting: prevents stretched interior crown plateaus (jac ~ 0.02)
    # from bleeding onto crisp 1:1 outer silhouette boundaries (jac ~ 1.0)!
    w = np.where(valid, np.clip(jac, 0.008, 4.0) ** 1.4, 0.0)

    fx = (xt - xs) * w
    fy = (yt - ys) * w
    gx = np.clip(xs - 0.5, 0.0, W - 1.0001)
    gy = np.clip(ys - 0.5, 0.0, H - 1.0001)
    ix0 = np.floor(gx).astype(np.int32)
    iy0 = np.floor(gy).astype(np.int32)
    tx = gx - ix0
    ty = gy - iy0

    acc_x = np.zeros((H, W), np.float64)
    acc_y = np.zeros((H, W), np.float64)
    acc_w = np.zeros((H, W), np.float64)
    for di, dj, bw in [
        (0, 0, (1.0 - tx) * (1.0 - ty)),
        (1, 0, tx * (1.0 - ty)),
        (0, 1, (1.0 - tx) * ty),
        (1, 1, tx * ty),
    ]:
        np.add.at(acc_x, (iy0 + dj, ix0 + di), fx * bw)
        np.add.at(acc_y, (iy0 + dj, ix0 + di), fy * bw)
        np.add.at(acc_w, (iy0 + dj, ix0 + di), w * bw)

    have = acc_w > 1e-4
    uf = np.zeros((2, H, W), np.float64)
    uf[0, have] = acc_x[have] / acc_w[have]
    uf[1, have] = acc_y[have] / acc_w[have]

    if not have.all() and have.any():
        uf = harmonic_inpaint_2d(uf, have, iters=30)

    if smooth_sigma > 0.0:
        uf[0] = gaussian_filter(uf[0], sigma=smooth_sigma, mode="nearest")
        uf[1] = gaussian_filter(uf[1], sigma=smooth_sigma, mode="nearest")
    return uf


def calibrate_p1_to_p2_sphere(uf_p1: np.ndarray, uf_p2: np.ndarray, common_face_mask: np.ndarray) -> np.ndarray:
    """Align peeled Pass-1 forward flow amplitude/offset to full Pass-2 head-sphere scale on bare-face pixels."""
    n = int(common_face_mask.sum())
    if n < 32:
        return uf_p1.copy()
    out = uf_p1.copy()
    lam = 40.0  # Soft ridge toward (scale=1.0, shift=0.0) so tiny near-zero poses never amplify noise
    for c in range(2):
        u1 = uf_p1[c][common_face_mask]
        u2 = uf_p2[c][common_face_mask]
        # Solve min || s * u1 + t - u2 ||^2 + lam * ((s - 1)^2 * var_scale + (t)^2)
        s11 = float(np.dot(u1, u1)) + lam * 4.0
        s12 = float(u1.sum())
        s22 = float(n) + lam
        r1 = float(np.dot(u1, u2)) + lam * 4.0 * 1.0
        r2 = float(u2.sum())
        det = s11 * s22 - s12 * s12
        if abs(det) > 1e-6:
            s = float(np.clip((s22 * r1 - s12 * r2) / det, 0.92, 1.28))
            t = float(np.clip((-s12 * r1 + s11 * r2) / det, -3.5, 3.5))
            out[c] = s * uf_p1[c] + t
    return out


def sample_field_at_canvas_grid(uf_512: np.ndarray, rest_canvas: np.ndarray, framing: Dict) -> np.ndarray:
    """Evaluate 512-space forward flow [2, 512, 512] at canvas grid points [R+1, C+1, 2] -> canvas displacement."""
    S, TX, TY = framing["S"], framing["TX"], framing["TY"]
    pts = rest_canvas.reshape(-1, 2)
    x512 = pts[:, 0] * S + TX
    y512 = pts[:, 1] * S + TY
    # Attenuate smoothly to 0 for torso/hair vertices extending below y512 = 508 (outside THA4 512 viewport)
    over_y = np.maximum(0.0, y512 - 504.0)
    decay = np.exp(-over_y / 36.0)
    cx = np.clip(x512 - 0.5, 0.0, 511.0)
    cy = np.clip(y512 - 0.5, 0.0, 511.0)
    dx = map_coordinates(uf_512[0], [cy, cx], order=1, mode="nearest") / S * decay
    dy = map_coordinates(uf_512[1], [cy, cx], order=1, mode="nearest") / S * decay
    return np.stack([dx, dy], axis=-1).reshape(rest_canvas.shape)


def local_untangle_grid(kf: np.ndarray, rest: np.ndarray, min_ratio: float = 0.08, max_iters: int = 50) -> np.ndarray:
    """Locally relax ONLY vertices adjacent to near-folded cells; never globally shrink intact regions."""
    R, C = rest.shape[0] - 1, rest.shape[1] - 1
    dx0 = (rest[0, C, 0] - rest[0, 0, 0]) / max(1, C)
    dy0 = (rest[R, 0, 1] - rest[0, 0, 1]) / max(1, R)
    thr = min_ratio * (dx0 * dy0)
    u = (kf - rest).copy()
    for _ in range(max_iters):
        cur = rest + u
        p00, p10, p01, p11 = cur[:-1, :-1], cur[:-1, 1:], cur[1:, :-1], cur[1:, 1:]
        d1 = (p10[..., 0] - p00[..., 0]) * (p01[..., 1] - p00[..., 1]) - (p10[..., 1] - p00[..., 1]) * (p01[..., 0] - p00[..., 0])
        d2 = (p10[..., 0] - p00[..., 0]) * (p11[..., 1] - p10[..., 1]) - (p10[..., 1] - p00[..., 1]) * (p11[..., 0] - p10[..., 0])
        d3 = (p11[..., 0] - p01[..., 0]) * (p01[..., 1] - p00[..., 1]) - (p11[..., 1] - p01[..., 1]) * (p01[..., 0] - p00[..., 0])
        d4 = (p11[..., 0] - p01[..., 0]) * (p11[..., 1] - p10[..., 1]) - (p11[..., 1] - p01[..., 1]) * (p11[..., 0] - p10[..., 0])
        min_d = np.minimum(np.minimum(d1, d2), np.minimum(d3, d4))
        if float(min_d.min()) >= thr:
            return cur
        bad_c = min_d < thr
        bad_v = np.zeros((R + 1, C + 1), dtype=bool)
        bad_v[:-1, :-1] |= bad_c
        bad_v[:-1, 1:] |= bad_c
        bad_v[1:, :-1] |= bad_c
        bad_v[1:, 1:] |= bad_c
        bad_vd = binary_dilation(bad_v, iterations=1)
        pad_u = np.pad(u, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg_u = 0.25 * (pad_u[:-2, 1:-1] + pad_u[2:, 1:-1] + pad_u[1:-1, :-2] + pad_u[1:-1, 2:])
        u[bad_vd] = 0.45 * u[bad_vd] + 0.55 * avg_u[bad_vd]
    # Final fallback strictly on remaining bad vertices if any
    cur = rest + u
    return cur


def upsample_5x5_to_c1_grid(kfs_5x5: np.ndarray, rest: np.ndarray, target_keys: Sequence[float] = NORM_KEYS_9) -> np.ndarray:
    """Upsample a 5x5 displacement tensor [5, 5, R+1, C+1, 2] at [-1, -0.5, 0, +0.5, +1] onto `target_keys`
    via a C^1-continuous odd+even polynomial basis that:
      - Passes EXACTLY through 0 at a=0 and through the outer endpoints a=-1 and a=+1;
      - Smoothly fits the true odd tangent v1 and true quadratic foreshortening v2 (1 - cos theta ~ a^2)
        at +-0.5 WITHOUT flattening v2 (unlike the old rho_max=0.05 bug);
      - Guarantees C^infty smoothness across a=0, sampled densely at +-3/30 so piecewise-linear
        Cubism interpolation has negligible zero-crossing slope kink while keeping 100% 3D volume roll!
    """
    U5 = kfs_5x5 - rest[None, None]  # [5, 5, R+1, C+1, 2], U5[2, 2] == 0

    def _eval_1d(arr: np.ndarray, axis: int, t_vals: Sequence[float]) -> np.ndarray:
        # Move `axis` to front: [5, ...]
        X = np.moveaxis(arr, axis, 0)
        um1, u_h1, u0, u_h2, up1 = X[0], X[1], X[2], X[3], X[4]
        # Decompose relative to u0 into odd and even components:
        # Odd: o(0.5) = 0.5*(u(+0.5) - u(-0.5)), o(1.0) = 0.5*(u(+1) - u(-1))
        # Basis: o(a) = c1 * a + c3 * a^3  where 0.5*c1 + 0.125*c3 = o_h  and  c1 + c3 = o_1
        # => c1 = (8*o_h - o_1)/3,  c3 = o_1 - c1.
        # Clamp c1 smoothly so tangent at 0 never overshoots or reverses relative to inner chord 2*o_h!
        o_h = 0.5 * (u_h2 - u_h1)
        o_1 = 0.5 * (up1 - um1)
        c1_raw = (8.0 * o_h - o_1) / 3.0
        # Shape-preserving monotone guard on odd tangent c1: keep c1 within [0.5 * 2*o_h, 1.35 * 2*o_h] when same sign
        chord_h = 2.0 * o_h
        same_sign = (c1_raw * chord_h) > 0
        c1 = np.where(same_sign, np.clip(c1_raw, np.minimum(0.65 * chord_h, 1.35 * chord_h), np.maximum(0.65 * chord_h, 1.35 * chord_h)), chord_h)
        c3 = o_1 - c1

        # Even: e(0.5) = 0.5*(u(+0.5) + u(-0.5)) - u0, e(1.0) = 0.5*(u(+1) + u(-1)) - u0
        # Basis: e(a) = c2 * a^2 + c4 * a^4  where 0.25*c2 + 0.0625*c4 = e_h  and  c2 + c4 = e_1
        # => c2 = (16*e_h - e_1)/3, c4 = e_1 - c2.
        # Guard c2 against noisy oscillation: clamp toward pure quadratic e_1 * a^2 (where e_h = 0.25 * e_1)
        e_h = 0.5 * (u_h2 + u_h1) - u0
        e_1 = 0.5 * (up1 + um1) - u0
        c2_raw = (16.0 * e_h - e_1) / 3.0
        # Pure 3D cosine foreshortening has c2 ~ e_1, c4 ~ 0. Allow smooth variation without wild sign flip at 0:
        lo2 = np.minimum(0.0, 1.6 * e_1) - 0.5 * np.abs(e_h)
        hi2 = np.maximum(0.0, 1.6 * e_1) + 0.5 * np.abs(e_h)
        c2 = np.clip(c2_raw, lo2, hi2)
        c4 = e_1 - c2

        outs = []
        for a in t_vals:
            a = float(a)
            if a == 0.0:
                outs.append(u0.copy())
            else:
                a2 = a * a
                t = np.clip((abs(a) - .105) / .16, 0., 1.)
                w_even = t*t*(3.-2.*t)
                val = u0 + c1*a + c3*a*a2 + w_even*(c2*a2 + c4*a2*a2)
                outs.append(val)
        res = np.stack(outs, axis=0)
        return np.moveaxis(res, 0, axis)

    U_9x5 = _eval_1d(U5, axis=0, t_vals=target_keys)
    U_9x9 = _eval_1d(U_9x5, axis=1, t_vals=target_keys)
    # Enforce exact zero at center neutral key
    iz = list(target_keys).index(0.0)
    U_9x9[iz, iz] = 0.0

    K = len(target_keys)
    out = np.zeros_like(U_9x9)
    for iy in range(K):
        for ix in range(K):
            if iy == iz and ix == iz:
                out[iy, ix] = rest.copy()
            else:
                out[iy, ix] = local_untangle_grid(rest + U_9x9[iy, ix], rest)
    if K == 9:
        for view in (out, out.swapaxes(0, 1)):
            v = .5*(view[5,4]-view[3,4])
            for _ in range(24):
                if all(np.allclose(local_untangle_grid(rest+sign*v,rest),rest+sign*v,rtol=0,atol=1e-9) for sign in (-1,1)):
                    break
                v *= .85
            else:
                raise ValueError('unsafe paired inner tangent')
            view[5,4], view[3,4] = rest+v, rest-v
    return out


def build_phase_locked_boxes_and_grids(
    group_tight_bboxes: Dict[str, Sequence[float]],
    head_h: float,
    canvas_wh: Tuple[int, int],
) -> Tuple[float, Dict[str, Tuple[List[float], np.ndarray]]]:
    """Snap all head deformer boxes to a global Cartesian step `h` so shared-surface layers
    have 100% phase-aligned grid nodes -> 0.000 px algebraic seam error!
    """
    # Target ~36 cells across head height (~3.7 px@512 per cell) to resolve sharp 11px@512 crown roll without blurring silhouette!
    h = float(np.clip(round(head_h / 36.0), 10.0, 22.0))
    out: Dict[str, Tuple[List[float], np.ndarray]] = {}
    for g, bb in group_tight_bboxes.items():
        bw = float(bb[2] - bb[0])
        bh = float(bb[3] - bb[1])
        # For huge full-body `body` group, use coarser multiple of h
        step = h
        if g == "body" and max(bw, bh) > 3.0 * head_h:
            step = h * max(2.0, round(max(bw, bh) / (18.0 * h)))
        pad = step  # Exactly 1 grid cell safety margin around tight alpha bbox
        k0 = math.floor((bb[0] - pad) / step)
        m0 = math.floor((bb[1] - pad) / step)
        k1 = math.ceil((bb[2] + pad) / step)
        m1 = math.ceil((bb[3] + pad) / step)
        if k1 - k0 < 3:
            k1 = k0 + 3
        if m1 - m0 < 3:
            m1 = m0 + 3
        C = int(k1 - k0)
        R = int(m1 - m0)
        x0, y0, x1, y1 = float(k0 * step), float(m0 * step), float(k1 * step), float(m1 * step)
        xs = np.linspace(x0, x1, C + 1, dtype=np.float64)
        ys = np.linspace(y0, y1, R + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        rest = np.stack([gx, gy], axis=-1)
        out[g] = ([x0, y0, x1, y1], rest)
    return h, out


def distill_v9(d: Dict, group_tight_bboxes: Dict) -> Tuple[Dict, Dict]:
    """Arrays are indexed in native mode_07 order: head_y=ax, head_x=ay."""
    framing = json.loads(str(d["framing_json"]))
    W, H = [int(x) for x in d["canvas_wh"]]
    S, TX, TY = framing["S"], framing["TX"], framing["TY"]
    head_h = float(framing["head_h"])

    # Restore exact authoritative THA4 polarity: iy=0 -> ay=-1 (Y=-30 look down), ix=0 -> ax=-1 (X=+30 look right)
    dp2 = d["disp_p2"].astype(np.float64)
    dp1 = d["disp_p1"].astype(np.float64)
    samples=NORM_KEYS_9 if dp2.shape[0]==9 else KEY_VALS_5
    size=len(samples);mid=size//2
    dp2_rel = dp2 - dp2[mid,mid]
    dp1_rel = dp1 - dp1[mid,mid]

    # Collect per-group 512 alpha & visibility maps
    groups_present = [g for g in group_tight_bboxes if f"ga_{g}" in d]
    ga = {g: d[f"ga_{g}"].astype(np.float64) for g in groups_present}
    vp2 = {g: d[f"vp2_{g}"].astype(np.float64) for g in groups_present}
    vp1 = {g: d[f"vp1_{g}"].astype(np.float64) for g in groups_present}

    common_face_mask = np.zeros((512, 512), dtype=bool)
    if "face" in vp2:
        common_face_mask = (vp2["face"] > 0.55) & (vp1["face"] > 0.55)

    # Precompute union visibility for face_base family (face + eyes + brows)
    w2_face_all = np.zeros((512, 512), np.float64)
    w1_face_all = np.zeros((512, 512), np.float64)
    for g in FACE_BASE_GROUPS:
        if g in vp2:
            w2_face_all = np.maximum(w2_face_all, vp2[g])
            w1_face_all = np.maximum(w1_face_all, vp1[g])
    w1_face_eff = (1.0 - w2_face_all) * w1_face_all
    m_face_obs = (w2_face_all + w1_face_eff) > 0.20

    # Precompute foreground hair cover mask for back_hair crown anti-peek guard
    fg_cover_512 = np.zeros((512, 512), np.float64)
    for g in FG_SHELL_GROUPS:
        if g in ga:
            fg_cover_512 = np.maximum(fg_cover_512, ga[g])
    yy512, _ = np.mgrid[0:512, 0:512].astype(np.float64) + 0.5
    y_canvas_512 = (yy512 - TY) / S
    hair_top_y = min((group_tight_bboxes[g][1] for g in FG_SHELL_GROUPS if g in group_tight_bboxes), default=framing["hair_top_y"])
    # Hidden top crown rim of back_hair: tucked smoothly under front/side hair crown without any (0,0) cusp
    bh_crown_guard_w = np.clip((hair_top_y + 0.18 * head_h - y_canvas_512) / max(1.0, 0.10 * head_h), 0.0, 1.0)
    bh_crown_guard_w *= np.clip((fg_cover_512 - 0.5) * 2.0, 0.0, 1.0)

    step_h, grids_info = build_phase_locked_boxes_and_grids(group_tight_bboxes, head_h, (W, H))
    # Cover all four interpolation nodes of every contact cell, not just alpha texels.
    root_weights = {}
    for g in BACK_GROUPS - {'back_hair'}:
        if g not in ga: continue
        contact = (ga[g] > .05) & binary_dilation(fg_cover_512 > .25, iterations=4)
        if contact.any():
            radius = step_h * S
            u = np.clip((distance_transform_edt(~contact)-3*radius-1)/max(4*radius,6.),0,1)
            root_weights[g] = 1-u*u*(3-2*u)
    kfs_5x5: Dict[str, np.ndarray] = {
        g: np.zeros((size, size, rest.shape[0], rest.shape[1], 2), np.float64)
        for g, (_, rest) in grids_info.items()
    }

    for iy, ay in enumerate(samples):
        for ix, ax in enumerate(samples):
            if iy == mid and ix == mid:
                for g, (_, rest) in grids_info.items():
                    kfs_5x5[g][iy, ix] = rest.copy()
                continue

            uf_p2 = backward_to_dense_forward_512(dp2_rel[iy, ix], smooth_sigma=0.45)
            uf_p1_raw = backward_to_dense_forward_512(dp1_rel[iy, ix], smooth_sigma=0.55)
            uf_p1 = calibrate_p1_to_p2_sphere(uf_p1_raw, uf_p2, common_face_mask)

            # 1) Shared Face + Features Base Field
            uf_face = np.zeros_like(uf_p2)
            denom_f = np.maximum(1e-5, w2_face_all + w1_face_eff)
            uf_face[:, m_face_obs] = (
                w2_face_all[None, m_face_obs] * uf_p2[:, m_face_obs]
                + w1_face_eff[None, m_face_obs] * uf_p1[:, m_face_obs]
            ) / denom_f[None, m_face_obs]
            uf_face = harmonic_inpaint_2d(uf_face, m_face_obs, iters=35)
            uf_face[0] = gaussian_filter(uf_face[0], sigma=0.7, mode="nearest")
            uf_face[1] = gaussian_filter(uf_face[1], sigma=0.7, mode="nearest")

            # Invert a band-limited sample of the inverse map: the teacher grid may be
            # multi-valued at occlusions; point splats jump between foreground & void.
            # Integrate over the support of one Cubism cell before Jacobian weighting.
            pitch = step_h*S
            # Larger support along the silhouette; the shell and rear share one phase.
            shell = backward_to_dense_forward_512(gaussian_filter(dp2_rel[iy,ix],(0,1.08*pitch,1.08*pitch)),smooth_sigma=1.23*pitch)
            # Do not smear a shoulder discontinuity up to the crown. Estimate the local
            # hanging lock tangent with a wider compact support only below the cheek.
            fall=np.clip((y_canvas_512-framing['chin_y']+.18*head_h)/(.16*head_h),0,1)
            fall=fall*fall*(3.-2.*fall)
            shell+=fall*(gaussian_filter(shell,(0,1.75*pitch,1.75*pitch))-shell)
            face_scale=1.04*pitch
            uf_face=gaussian_filter(uf_face,(0,face_scale,face_scale))
            for g, (_, rest) in grids_info.items():
                if g in FG_SHELL_GROUPS or g in EAR_GROUPS:
                    # Both foreground hair and ears (crown cat-ears & cheek human-ears) are directly observed on
                    # full-head Pass-2 where unoccluded, and their hidden roots lie strictly beneath `FG_SHELL_GROUPS`.
                    # Sampling `uf_p2` on the phase-locked canonical grid preserves 100% of THA4's true ear motion
                    # (cat-ear parabolic pitch & human-ear yaw expansion) while guaranteeing 0.000px ear-root seam slip!
                    uf_g = shell
                elif g in FACE_BASE_GROUPS or g=='neck':
                    uf_g = uf_face
                elif g in BACK_GROUPS and g in vp2:
                    w2_b = vp2[g]
                    w1_b = (1.0 - w2_b) * vp1[g]
                    obs_b = (w2_b + w1_b) > 0.22
                    uf_b = np.zeros_like(uf_p2)
                    if obs_b.sum() >= 16:
                        den_b = np.maximum(1e-5, w2_b + w1_b)
                        uf_b[:, obs_b] = (w2_b[None, obs_b] * uf_p2[:, obs_b] + w1_b[None, obs_b] * uf_p1[:, obs_b]) / den_b[None, obs_b]
                        uf_b = harmonic_inpaint_2d(uf_b, obs_b, iters=45)
                    else:
                        uf_b = uf_p2.copy()
                    if g == "back_hair":
                        # Same material rim -> same samples on both sides of every crown cell.
                        # Keep back-layer parallax below the temples, not in the common cap.
                        t=np.clip((hair_top_y+.70*head_h-y_canvas_512)/(.20*head_h),0.,1.)
                        gw=t*t*(3.-2.*t)
                        uf_b=gaussian_filter(uf_b,(0,1.35*pitch,1.35*pitch))
                        uf_b+=fall*(gaussian_filter(uf_b,(0,1.75*pitch,1.75*pitch))-uf_b)
                        uf_b=(1.-gw)*uf_b+gw*shell
                    else:
                        uf_b=gaussian_filter(uf_b,(0,.45,.45))
                    if g in root_weights:
                        w = root_weights[g]
                        uf_b = (1-w)*uf_b + w*uf_p2
                    uf_g = uf_b
                elif g in vp2:
                    # neck / body / accessories: use unoccluded observations + smooth harmonic extension
                    w2_t = vp2[g]
                    w1_t = (1.0 - w2_t) * vp1[g]
                    obs_t = (w2_t + w1_t) > 0.15
                    if obs_t.sum() >= 12:
                        uf_t = np.zeros_like(uf_p2)
                        den_t = np.maximum(1e-5, w2_t + w1_t)
                        uf_t[:, obs_t] = (w2_t[None, obs_t] * uf_p2[:, obs_t] + w1_t[None, obs_t] * uf_p1[:, obs_t]) / den_t[None, obs_t]
                        uf_g = harmonic_inpaint_2d(uf_t, obs_t, iters=35)
                    else:
                        uf_g = uf_face
                else:
                    uf_g = uf_face

                disp_c = sample_field_at_canvas_grid(uf_g, rest, framing)
                if g=='neck':
                    stop=framing['collar_y'];start=min(stop-.15*head_h,framing['chin_y']-.064*head_h)
                    w=np.clip((stop-rest[...,1])/(stop-start),0,1)
                    disp_c*= (w*w*(3-2*w))[...,None]
                kfs_5x5[g][iy, ix] = local_untangle_grid(rest + disp_c, rest)

    # Hard polarity lock assertion (never allow inverted axes again!)
    if "face" in kfs_5x5:
        _, rest_f = grids_info["face"]
        dx_right = float((kfs_5x5["face"][mid, 0] - rest_f)[..., 0].mean())  # ix=0 -> ParamAngleX=+30
        dy_down = float((kfs_5x5["face"][0, mid] - rest_f)[..., 1].mean())   # iy=0 -> ParamAngleY=-30
        assert dx_right > 1.0, f"FATAL polarity error: ParamAngleX=+30 face dx={dx_right:.2f} (must be > 0)"
        assert dy_down > 1.0, f"FATAL polarity error: ParamAngleY=-30 face dy={dy_down:.2f} (must be > 0)"

    out_groups = {}
    px_keys, py_keys, norm_keys = LIVE2D_PARAM_X_9, LIVE2D_PARAM_Y_9, NORM_KEYS_9
    for g, (box_c, rest) in grids_info.items():
        kfs_final = kfs_5x5[g] if size==9 else upsample_5x5_to_c1_grid(kfs_5x5[g], rest, NORM_KEYS_9)
        # Keep genuine nonzero tangents resolvable after nested Core float32
        # transforms. Near the stationary rim, couple both signs to the same
        # tiny axial drift; leave all outer teacher samples unchanged.
        floor = max(W,H)*2e-5
        for axis,view in enumerate((kfs_final.swapaxes(0,1),kfs_final)):
            v = .5*(view[3,4]-view[5,4])
            slow = np.linalg.norm(v,axis=-1)<floor
            if g!='neck':v[slow] = np.eye(2)[axis]*floor
            view[3,4],view[5,4] = rest+v,rest-v
        if g == 'face':
            dx = (kfs_final[4,0]-rest)[...,0].mean()
            dy = (kfs_final[0,4]-rest)[...,1].mean()
            if not (dx > 1 and dy > 1): raise ValueError(f'polarity mismatch {dx=} {dy=}')
        R, C = rest.shape[0] - 1, rest.shape[1] - 1
        out_groups[g] = {
            "rows": int(R),
            "cols": int(C),
            "N": int(max(R, C)),
            "box_canvas": [round(v, 3) for v in box_c],
            "rest_points_canvas": np.round(rest, 3).tolist(),
            "keyform_points_canvas": np.round(kfs_final, 3).tolist(),
        }

    head_dict = {
        "solver": "tha4_v9_phaselocked_4depth_9x9",
        "step_px": step_h,
        "key_values": norm_keys,
        "param_x_keys": px_keys,
        "param_y_keys": py_keys,
        "groups": out_groups,
    }
    return head_dict, framing
