# -*- coding: utf-8 -*-
"""P0 Matte & Defringe Solver (`p0_matte_defringe.py`).

Supports both solid white/light backdrops and high-chroma green-screen backdrops (recommended
for silver/white hair & white outfits):
  1. Bottom-border 16px guard pad + crop-back so bust/waist-up portraits touching the bottom
     frame edge never fail border uniformity or block flood-fill around the torso.
  2. Automatic chroma-screen (`#00FF00` / green backdrop) ridge-opposed foreground & subpixel
     light-fiber coverage recovery (`run_shiro_v92/key.py`).
  3. Enclosed inter-strand narrow background slit opening + 4-direction luminance ridge unmixing
     (`run_kohaku_v92/matte92.py`), preserving 100% of enclosed sclera / white clothing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def _estimate_border_bg(rgb: np.ndarray) -> Tuple[np.ndarray, float, bool]:
    """Estimate uniform backdrop color, allowing the bottom edge to be crossed by a bust torso."""
    h, w = rgb.shape[:2]
    all_edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    bg_all = np.median(all_edge, axis=0)
    noise_all = float(np.percentile(np.abs(all_edge - bg_all).max(axis=1), 95))
    if noise_all <= 28.0:
        return bg_all, noise_all, False

    # Bust/waist-up portraits routinely cross the bottom border; check top + upper 70% side margins
    u_h = max(4, int(0.70 * h))
    top_sides = np.concatenate((rgb[0], rgb[:u_h, 0], rgb[:u_h, -1]), axis=0)
    bg_ts = np.median(top_sides, axis=0)
    noise_ts = float(np.percentile(np.abs(top_sides - bg_ts).max(axis=1), 95))
    if noise_ts <= 28.0:
        return bg_ts, noise_ts, True
    raise ValueError("nonuniform border: review or supply an authored matte")


def unmix_edge(rgb: np.ndarray, bg: np.ndarray, outer: np.ndarray, tol: float) -> np.ndarray:
    delta = rgb - bg
    dist = np.linalg.norm(delta, axis=-1)
    depth = distance_transform_edt(~outer)
    if depth.max() < 2:
        raise ValueError("no supported foreground")
    band = (depth > 0) & (depth <= 2.5)
    y, x = np.where(band)
    a = (~outer).astype(np.float32)
    best = np.zeros(len(y), dtype=np.float32)
    fg = delta[y, x].copy()
    h, w = depth.shape
    for j in range(-2, 3):
        for i in range(-2, 3):
            r = float(np.hypot(i, j))
            if r > 2.5 or not r:
                continue
            v, u = (y + j).clip(0, h - 1), (x + i).clip(0, w - 1)
            score = dist[v, u] / (1.0 + 0.09 * r) * (depth[v, u] > depth[y, x])
            use = score > best
            fg[use] = delta[v[use], u[use]]
            best = np.maximum(best, score)
    dot = (delta[y, x] * fg).sum(1)
    mag = (fg * fg).sum(1)
    coverage = np.clip(dot / np.maximum(1.0, mag), 0.0, 1.0)
    residual = np.linalg.norm(delta[y, x] - coverage[:, None] * fg, axis=1)
    valid = (best > tol) & (residual < np.maximum(16.0, 0.30 * dist[y, x]))
    a[y[valid], x[valid]] = coverage[valid]
    weak = (dist[y, x] < 2.0 * tol) & (~valid)
    a[y[weak], x[weak]] = np.clip((dist[y[weak], x[weak]] - tol) / tol, 0.0, 1.0)
    a[a < 0.045] = 0.0
    unmix = np.clip(bg + delta / np.maximum(0.08, a[..., None]), 0.0, 255.0)
    rgba = np.rint(np.dstack([unmix, a * 255.0])).astype(np.uint8)
    rgba[rgba[..., 3] == 0] = 0
    return rgba


def _matte_chroma_green(rgb_u8: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Opposed-ridge green-screen solver preserving subpixel silver/white hair strands (`key.py`)."""
    h, w = rgb_u8.shape[:2]
    c = rgb_u8.astype(np.float32)
    r, g, b = c.transpose(2, 0, 1)
    excess = g - 0.5 * (r + b)
    key = float(bg[1] - 0.5 * (bg[0] + bg[2]))
    k = np.clip(excess / max(1.0, key), 0.0, 1.0)
    dist = np.linalg.norm(c - bg, axis=-1)

    mask = (k > 0.035) & (dist > 9.0)
    yy, xx = np.where(mask)
    out = np.dstack((rgb_u8, np.full((h, w), 255, np.uint8)))
    if len(xx) > 0:
        C = c[yy, xx]
        K = k[yy, xx]
        score = np.full(len(xx), 1e5, np.float32)
        F = C.copy()
        A = 1.0 - K
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for step in (1, 2, 3, 5, 8):
                ny = [np.clip(yy + s * dy * step, 0, h - 1) for s in (-1, 1)]
                nx = [np.clip(xx + s * dx * step, 0, w - 1) for s in (-1, 1)]
                pair = [c[y, x] for y, x in zip(ny, nx)]
                km, kp = [k[y, x] for y, x in zip(ny, nx)]
                for f_cand, q_cand in zip(pair + [0.5 * (pair[0] + pair[1])], [km, kp, np.maximum(km, kp)]):
                    v = f_cand - bg
                    a = np.clip(((C - bg) * v).sum(1) / np.maximum(1.0, (v * v).sum(1)), 0.0, 1.0)
                    err = np.linalg.norm(C - bg - a[:, None] * v, axis=1)
                    cost = err + step * 1.1 + q_cand * 120.0
                    take = (cost < score) & (q_cand < 0.035) & (err < 15.0)
                    score[take] = cost[take]
                    A[take] = a[take]
                    F[take] = f_cand[take]

        thin = score > 100.0
        denom_r = max(16.0, abs(255.0 - float(bg[0])))
        A[thin] = np.maximum(A[thin], np.clip((C[thin, 0] - bg[0]) / denom_r, 0.0, 1.0))
        rec = np.clip(bg + (C - bg) / np.maximum(A[:, None], 0.055), 0.0, 255.0)
        rec[thin, 1] = 0.5 * (rec[thin, 0] + rec[thin, 2])
        soft = np.where(thin, 1.0, np.clip(A, 0.05, 0.95))
        rec = soft[:, None] * rec + (1.0 - soft[:, None]) * F
        A *= np.clip((dist[yy, xx] - 11.0) / 25.0, 0.0, 1.0)
        out[yy, xx, :3] = np.rint(np.clip(rec, 0.0, 255.0)).astype(np.uint8)
        out[yy, xx, 3] = np.rint(np.clip(255.0 * A, 0.0, 255.0)).astype(np.uint8)

    out[(dist <= 9.0) | (out[..., 3] < 5)] = 0
    ncc, lab, st, _ = cv2.connectedComponentsWithStats((out[..., 3] > 0).astype(np.uint8))
    if ncc > 1:
        drop = (st[:, 4] < 8)
        drop[0] = False
        out[drop[lab]] = 0
    out[out[..., 3] == 0] = 0
    return out


def _solve_slits_and_ridges(rgb_u8: np.ndarray, bg: np.ndarray, outer: np.ndarray, art: np.ndarray) -> np.ndarray:
    """Open enclosed inter-strand/inter-limb white negative spaces & unmix 1px luminance ridges."""
    h, w = rgb_u8.shape[:2]
    bg_f = bg.astype(np.float32)
    bg_u8 = np.rint(np.clip(bg, 0, 255)).astype(np.uint8)
    dist_max = cv2.absdiff(rgb_u8, np.broadcast_to(bg_u8, rgb_u8.shape).copy()).max(2)
    dist_l2 = np.linalg.norm(rgb_u8.astype(np.float32) - bg_f, axis=-1)
    lum = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    sat = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)[:, :, 1]

    slit_opened = False
    outer_new = outer.copy()

    # Pass A: saturated hair narrow slits (`matte92.py`)
    near = (dist_max < 10).astype(np.uint8)
    ncc, lab, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    if ncc > 1:
        for i in np.argsort(-stats[1:, 4]) + 1:
            x, y, a, d, m = map(int, stats[i])
            if m < 10 or x == 0 or y == 0 or x + a >= w or y + d >= h or d < a * 1.25:
                continue
            sl = np.s_[max(0, y - 18):min(h, y + d + 18), max(0, x - 18):min(w, x + a + 18)]
            island = (lab[sl] == i).astype(np.uint8)
            delta = cv2.distanceTransform(1 - island, cv2.DIST_L2, 5)
            ring = (delta > 4) & (delta < 17)
            rim = (delta > 0) & (delta < 6)
            if not ring.any() or not rim.any():
                continue
            score = float(np.mean(sat[sl][ring] > 100))
            dark = float(np.mean(lum[sl][rim] < 145))
            edge = float(np.mean(outer_new[sl][ring]))
            if (
                score > 0.37
                and dark > 0.18
                and (np.mean(dist_max[sl][island > 0] < 4) > 0.65 or (score > 0.8 and m > 120))
                and (edge > 0.02 or d > 3 * a or (score > 0.8 and dark > 0.35 and d > 2 * a))
            ):
                outer_new[sl][island > 0] = True
                slit_opened = True

    # Pass B: low-saturation dark-hair / waist-arm / finger-web / inter-leg enclosed pure-backdrop cavities.
    # Vertical elongation (`d >= 1.65 * a`) + pure backdrop core (`dist_l2 < 5` >= 55%) + dark ink rim
    # strictly excludes horizontal/round sclera, eye highlights, and off-white/shaded blouse fabric.
    near_low = ((~outer_new) & (dist_l2 <= 17.0)).astype(np.uint8)
    ncc2, lab2, stats2, _ = cv2.connectedComponentsWithStats(near_low, connectivity=4)
    min_cavity_px = max(120, int(0.00008 * h * w))
    if ncc2 > 1:
        for i in range(1, ncc2):
            x, y, a, d, m = map(int, stats2[i])
            if m < 40 or x == 0 or y == 0 or x + a >= w or y + d >= h or d < 1.65 * a:
                continue
            sl = np.s_[max(0, y - 16):min(h, y + d + 16), max(0, x - 16):min(w, x + a + 16)]
            island = (lab2[sl] == i).astype(np.uint8)
            core_pure = float(np.mean(dist_l2[sl][island > 0] < 5.0))
            if core_pure < 0.55:
                continue
            delta = cv2.distanceTransform(1 - island, cv2.DIST_L2, 5)
            rim = (delta > 0) & (delta < 6)
            ring = (delta > 4) & (delta < 17)
            if not rim.any():
                continue
            dark = float(np.mean(lum[sl][rim] < 145))
            edge = float(np.mean(outer_new[sl][ring])) if ring.any() else 0.0
            if dark >= 0.32 and (m >= min_cavity_px or edge > 0.02):
                outer_new[sl][island > 0] = True
                slit_opened = True

    if slit_opened:
        _, comps = cv2.connectedComponents((dist_max < 38).astype(np.uint8), connectivity=4)
        ids = np.unique(comps[outer_new])
        outer_new |= np.isin(comps, ids[ids > 0])
        art = unmix_edge(rgb_u8.astype(np.float32), bg, outer_new, 12.0)

    # 4-direction 1px bright ridge unmixing strictly inside paired dark strand corridors
    if float(bg.mean()) > 200.0:
        Y = lum.astype(np.float32)
        best = np.zeros_like(Y)
        dirs = [(1, 0), (0, 1), (1, 1), (1, -1)]
        axis = np.zeros_like(lum)
        for k, (dx, dy) in enumerate(dirs):
            left = np.roll(Y, (dy, dx), (0, 1))
            right = np.roll(Y, (-dy, -dx), (0, 1))
            v = Y - np.maximum(left, right)
            axis[v > best] = k
            best = np.maximum(best, v)
        depth = cv2.distanceTransform((~outer_new).astype(np.uint8), cv2.DIST_L2, 5)
        peak = (best > 1.0) & (Y > 148.0) & (sat < 55) & (depth > 0) & (depth < 4.0) & (Y < 254.0)
        yy, xx = np.where(peak)
        if len(xx) > 0:
            linked = cv2.dilate(outer_new.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
            dy, dx = np.array(dirs)[axis[yy, xx]].T[::-1]

            def _sample(j):
                return rgb_u8[(yy + j * dy).clip(0, h - 1), (xx + j * dx).clip(0, w - 1)].astype(np.float32)

            def _bank(sign):
                stack = np.stack([_sample(sign * s) for s in range(1, 7)])
                return stack[stack.mean(2).argmin(0), np.arange(len(xx))]

            f_b, g_b = _bank(-1), _bank(1)
            C = _sample(0)
            s1, sm1 = _sample(1), _sample(-1)
            offset = ((s1 - sm1).mean(1) / np.maximum(2.0, 2.0 * (2.0 * C - s1 - sm1).mean(1))).clip(-0.5, 0.5)
            F = 0.5 * (f_b + g_b) + 0.5 * (g_b - f_b) * offset[:, None]
            v = bg - F
            A = (((bg - C) * v).sum(1) / np.maximum(1.0, (v * v).sum(1))).clip(0.0, 1.0)
            res = np.linalg.norm(C - bg + v * A[:, None], axis=1)
            ok = (
                (np.maximum(f_b.mean(1), g_b.mean(1)) < 139.0)
                & (res < 18.0)
                & (A > 0.015)
                & (A < 0.96)
                & linked[yy, xx]
                & ((np.minimum(np.ptp(f_b, axis=1), np.ptp(g_b, axis=1)) > 42.0) | (np.maximum(f_b.mean(1), g_b.mean(1)) < 95.0))
            )
            if ok.any():
                y_ok, x_ok = yy[ok], xx[ok]
                art = art.copy()
                art[y_ok, x_ok, :3] = np.rint(np.clip(F[ok], 0.0, 255.0)).astype(np.uint8)
                art[y_ok, x_ok, 3] = np.rint(np.clip(A[ok] * 255.0, 0.0, 255.0)).astype(np.uint8)
                art[art[..., 3] == 0] = 0
    return art


def matte(im, mode: str = "auto") -> Tuple[np.ndarray, np.ndarray]:
    rgb_orig = np.asarray(im, dtype=np.float32)[..., :3]
    h, w = rgb_orig.shape[:2]
    bg, noise, pad_bottom = _estimate_border_bg(rgb_orig)

    # Pad 16px backdrop at bottom on real portraits or when torso crosses bottom frame
    use_pad = pad_bottom or (max(h, w) >= 512)
    if use_pad:
        pad_block = np.broadcast_to(bg[None, None, :], (16, w, 3))
        rgb = np.concatenate([rgb_orig, pad_block], axis=0)
    else:
        rgb = rgb_orig

    is_green_key = (mode == "chroma") or (mode == "auto" and float(bg[1] - 0.5 * (bg[0] + bg[2])) > 65.0)
    if is_green_key:
        rgba = _matte_chroma_green(np.rint(np.clip(rgb, 0, 255)).astype(np.uint8), bg)
        return rgba[:h], bg

    delta = rgb - bg
    dist = np.linalg.norm(delta, axis=-1)
    tol = max(17.0, 2.0 * noise + 2.0)
    flood = np.pad((dist <= tol).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(flood, None, (0, 0), 2, flags=4)
    outer = flood[1:-1, 1:-1] == 2
    n, lab, st, _ = cv2.connectedComponentsWithStats((~outer).astype(np.uint8))
    peak = np.zeros(n)
    np.maximum.at(peak, lab.ravel(), dist.ravel())
    outer |= ((peak < 2.0 * tol) & (st[:, 4] < 64))[lab]
    rgba = unmix_edge(rgb, bg, outer, tol)
    if max(h, w) >= 512 and mode in ("auto", "white"):
        rgba = _solve_slits_and_ridges(np.rint(np.clip(rgb, 0, 255)).astype(np.uint8), bg, outer, rgba)
    return rgba[:h], bg


def preview(art: Image.Image) -> Image.Image:
    sheet = Image.new("RGB", (art.width * 3, art.height))
    for i, color in enumerate(((20, 23, 34), (36, 178, 146), (247, 245, 241))):
        tile = Image.new("RGB", art.size, color)
        tile.paste(art, mask=art.getchannel("A"))
        sheet.paste(tile, (i * art.width, 0))
    return sheet


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("input", "out", "preview"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--mode", choices=["auto", "white", "chroma", "basic"], default="auto")
    a = p.parse_args()
    im = Image.open(a.input).convert("RGB")
    rgba, bg = matte(im, mode=a.mode)
    for f in (a.out, a.preview):
        f.parent.mkdir(parents=True, exist_ok=True)
    art = Image.fromarray(rgba)
    art.save(a.out)
    preview(art).save(a.preview)
    print(json.dumps({"bg_rgb": [round(float(v), 2) for v in bg], "bbox": art.getbbox()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
