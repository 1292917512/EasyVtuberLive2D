# -*- coding: utf-8 -*-
"""Flat 8-bit RGBA PSD & Manifest packager for Live2D Cubism pipelines (head & fullbody).

Zero external hardcoding:
  * Pure-Python binary PSD writer (`write_psd`) and native binary reader fallback (`_read_psd_binary`),
    plus automatic `psd_tools` detection (standard pip package or `PSD_TOOLS_VENDOR` env path).
  * Supports both portrait (`head`, ~36 layers) and full-body (`fullbody`, ~48+ layers) role/group schemas,
    as well as lossless integer-offset head-to-fullbody translation (`translate_package_to_canvas`).
  * Exact Photoshop vs Cubism dual-clipping MouthMask sqrt alpha codec:
      encode: b = 1 - sqrt(clip(1 - a_shape, 0, 1))
      decode: a_shape = 1 - (1 - b)^2
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import struct
import sys
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from p1_core_ops import alpha_bbox, pm_shift

HEAD_GROUPS = {
    "back_hair", "tail", "tail_R", "tail_L", "long_lock_R", "long_lock_L",
    "ear_R", "ear_L", "body", "neck", "face",
    "eye_R", "eye_L", "brow_R", "brow_L", "side_hair_R", "side_hair_L", "front_hair",
}
FULLBODY_EXTRA_GROUPS = {
    "coat_back", "leg_R", "leg_L", "skirt", "shirt", "collar", "ribbon",
    "arm_R", "arm_L", "coat_flap_R", "coat_flap_L", "accessory", "pendant", "ornament",
}
GROUPS = HEAD_GROUPS | FULLBODY_EXTRA_GROUPS

SOFT_ROLES = {
    "cheek_blush", "hair_shadow", "eye_open_shading_R", "eye_open_shading_L",
    "lower_eyelid_skin_R", "lower_eyelid_skin_L", "eye_white_R", "eye_white_L", "mouth_mask",
}

HEAD_ROLES = {
    "back_hair", "ear_R", "ear_L", "ponytail", "ponytail_R", "ponytail_L",
    "long_lock_R", "long_lock_L", "body", "collar", "ornament", "neck", "face_base", "cheek_blush",
    "eye_white_R", "eye_white_L", "iris_R", "iris_L", "lower_eyelid_skin_R", "lower_eyelid_skin_L",
    "eye_lower_lash_R", "eye_lower_lash_L", "outer_corner_hook_R", "outer_corner_hook_L",
    "eye_upper_lash_R", "eye_upper_lash_L",
    "eye_open_shading_R", "eye_open_shading_L", "eye_closed_R", "eye_closed_L", "eye_smile_R", "eye_smile_L",
    "mouth_closed", "mouth_closed_alt", "mouth_mask", "mouth_inner", "mouth_teeth", "mouth_lower_lip", "mouth_upper_lip",
    "brow_R", "brow_L", "hair_shadow", "side_hair_R", "side_hair_L", "front_hair", "ahoge", "hair_accessory",
}
FULLBODY_ROLES = {
    "coat_back", "leg_R", "leg_L", "skirt", "shirt", "collar", "ribbon",
    "arm_R", "arm_L", "forearm_R", "forearm_L", "hand_R", "hand_L",
    "coat_flap_R", "coat_flap_L", "accessory", "pendant", "ornament",
}
ROLES = HEAD_ROLES | FULLBODY_ROLES

# Default state must strictly represent "eyes open + mouth closed" (required by THA4 teacher & rest pose)
DEFAULT_VISIBLE_TRUE = {
    "eye_white_R", "eye_white_L", "iris_R", "iris_L",
    "eye_upper_lash_R", "eye_upper_lash_L", "outer_corner_hook_R", "outer_corner_hook_L",
    "eye_lower_lash_R", "eye_lower_lash_L",
    "mouth_closed",
}
DEFAULT_VISIBLE_FALSE = {
    "eye_closed_R", "eye_closed_L", "eye_smile_R", "eye_smile_L", "mouth_closed_alt",
    "mouth_mask", "mouth_inner", "mouth_teeth", "mouth_lower_lip", "mouth_upper_lip",
}


@dataclass
class PSDLayer:
    name: str
    rgba: np.ndarray          # uint8 [H, W, 4] full canvas
    visible: bool = True
    opacity: int = 255
    clipping: bool = False


def english_name(name: str) -> str:
    return name.rsplit("_", 1)[-1] if "_" in name else name


def layer_side(role: str, name: str, all_names: Optional[Sequence[str]] = None) -> Optional[str]:
    if role.endswith("_R"):
        return "R"
    if role.endswith("_L"):
        return "L"
    en = english_name(name)
    if en and en[-1] in "RL" and all_names is not None:
        mirror = name[:-1] + ("L" if en[-1] == "R" else "R")
        if mirror in all_names:
            return en[-1]
    return None


# ============================================================================
# MouthMask Dual-Clipping Codec
# ============================================================================
def encode_mouth_mask_sqrt(a_shape: np.ndarray, fill_rgb: Sequence[int]) -> np.ndarray:
    a = np.clip(np.asarray(a_shape, np.float64), 0.0, 1.0)
    b = 1.0 - np.sqrt(np.clip(1.0 - a, 0.0, 1.0))
    h, w = a.shape
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = np.asarray(fill_rgb, np.uint8)[None, None, :3]
    out[..., 3] = np.clip(np.round(b * 255.0), 0, 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out


def decode_mouth_mask_sqrt(b) -> np.ndarray:
    b = np.asarray(b)
    bf = b.astype(np.float64) / 255.0 if b.dtype == np.uint8 else b.astype(np.float64)
    return 1.0 - (1.0 - np.clip(bf, 0.0, 1.0)) ** 2


# ============================================================================
# Photoshop Clipping Compositor
# ============================================================================
def composite_ps(
    layers: List[PSDLayer],
    visible_overrides: Optional[Dict[str, bool]] = None,
    offsets: Optional[Dict[str, Tuple[int, int]]] = None,
    return_pm: bool = False,
) -> np.ndarray:
    if not layers:
        raise ValueError("composite_ps received empty layer list")
    H, W = layers[0].rgba.shape[:2]
    acc = np.zeros((H, W, 4), np.float32)
    base_box: Optional[Tuple[int, int, int, int]] = None
    base_a_crop: Optional[np.ndarray] = None
    base_vis = True
    ux0, uy0, ux1, uy1 = W, H, 0, 0

    for L in layers:
        vis = L.visible
        if visible_overrides and L.name in visible_overrides:
            vis = bool(visible_overrides[L.name])
        op = float(L.opacity) / 255.0
        dx, dy = (int(offsets[L.name][0]), int(offsets[L.name][1])) if (offsets and L.name in offsets) else (0, 0)

        if not L.clipping:
            base_vis = vis
            if not vis or op <= 0.0:
                base_box = None
                base_a_crop = None
                continue
            bb = alpha_bbox(L.rgba, thr=0)
            if bb is None:
                base_box = None
                base_a_crop = None
                continue
            x0, y0, x1, y1 = bb
            dx0, dy0 = max(0, x0 + dx), max(0, y0 + dy)
            dx1, dy1 = min(W, x1 + dx), min(H, y1 + dy)
            if dx1 <= dx0 or dy1 <= dy0:
                base_box = None
                base_a_crop = None
                continue
            src = L.rgba[dy0 - dy:dy1 - dy, dx0 - dx:dx1 - dx]
            a = (src[..., 3:4].astype(np.float32) / 255.0) * op
            base_box = (dx0, dy0, dx1, dy1)
            base_a_crop = a
            fg_pm = np.concatenate([src[..., :3].astype(np.float32) / 255.0 * a, a], -1)
            sub = acc[dy0:dy1, dx0:dx1]
            sub[:] = fg_pm + sub * (1.0 - a)
            ux0, uy0, ux1, uy1 = min(ux0, dx0), min(uy0, dy0), max(ux1, dx1), max(uy1, dy1)
        else:
            if not base_vis or not vis or op <= 0.0 or base_box is None or base_a_crop is None:
                continue
            bb = alpha_bbox(L.rgba, thr=0)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            bx0, by0, bx1, by1 = base_box
            ix0, iy0 = max(0, x0 + dx, bx0), max(0, y0 + dy, by0)
            ix1, iy1 = min(W, x1 + dx, bx1), min(H, y1 + dy, by1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            src = L.rgba[iy0 - dy:iy1 - dy, ix0 - dx:ix1 - dx]
            b_a = base_a_crop[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
            a = (src[..., 3:4].astype(np.float32) / 255.0) * op * b_a
            fg_pm = np.concatenate([src[..., :3].astype(np.float32) / 255.0 * a, a], -1)
            sub = acc[iy0:iy1, ix0:ix1]
            sub[:] = fg_pm + sub * (1.0 - a)

    if ux1 <= ux0 or uy1 <= uy0:
        return acc if return_pm else np.zeros((H, W, 4), np.uint8)
    roi = acc[uy0:uy1, ux0:ux1]
    roi[..., 3] = np.clip(roi[..., 3], 0.0, 1.0)
    roi[..., :3] = np.clip(roi[..., :3], 0.0, roi[..., 3:4])
    if return_pm:
        return acc
    u8 = np.zeros((H, W, 4), np.uint8)
    rgb = np.where(roi[..., 3:4] > 1e-6, roi[..., :3] / np.maximum(roi[..., 3:4], 1e-6), 0.0)
    out = np.concatenate([np.clip(rgb, 0.0, 1.0), roi[..., 3:4]], -1)
    roi_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    roi_u8[roi_u8[..., 3] == 0] = 0
    u8[uy0:uy1, ux0:ux1] = roi_u8
    return u8


# ============================================================================
# PSD Binary Writer & Self-Contained Reader
# ============================================================================
def _pascal(s: str) -> bytes:
    raw = s.encode("ascii", errors="replace")[:255]
    buf = struct.pack("B", len(raw)) + raw
    if len(buf) % 4:
        buf += b"\x00" * (4 - len(buf) % 4)
    return buf


def _luni(name: str) -> bytes:
    u = name.encode("utf-16-be")
    data = struct.pack(">I", len(name)) + u
    if len(data) % 4:
        data += b"\x00" * (4 - len(data) % 4)
    return b"8BIMluni" + struct.pack(">I", len(data)) + data


def write_psd(path: str, layers: List[PSDLayer]) -> None:
    """Write a flat 8-bit RGBA PSD with tight non-zero bounding boxes and UTF-16BE `luni` layer names."""
    if not layers:
        raise ValueError("write_psd requires at least one layer")
    H, W = layers[0].rgba.shape[:2]
    header = struct.pack(">4sH6xHIIHH", b"8BPS", 1, 4, H, W, 8, 3)

    recs = bytearray()
    chans = bytearray()
    for L in layers:
        bb = alpha_bbox(L.rgba, thr=0) or [0, 0, 1, 1]
        x0, y0, x1, y1 = bb
        crop = L.rgba[y0:y1, x0:x1].copy()
        crop[crop[..., 3] == 0] = 0

        rec = bytearray(struct.pack(">iiiiH", y0, x0, y1, x1, 4))
        for cid, ch_idx in ((-1, 3), (0, 0), (1, 1), (2, 2)):
            plane = np.ascontiguousarray(crop[..., ch_idx]).tobytes()
            cdata = struct.pack(">H", 0) + plane
            rec += struct.pack(">hI", cid, len(cdata))
            chans += cdata

        flags = 0 if L.visible else 2
        rec += struct.pack(">4s4sBBBB", b"8BIM", b"norm", int(L.opacity), 1 if L.clipping else 0, flags, 0)
        extra = bytearray(struct.pack(">I", 0)) + struct.pack(">I", 0) + _pascal(L.name) + _luni(L.name)
        rec += struct.pack(">I", len(extra)) + extra
        recs += rec

    body = bytearray(struct.pack(">h", -len(layers))) + recs + chans
    if len(body) % 2:
        body += b"\x00"
    lm = bytearray(struct.pack(">I", len(body))) + body + struct.pack(">I", 0)

    merged = composite_ps(layers)
    img = bytearray(struct.pack(">H", 0))
    for c in range(4):
        img += np.ascontiguousarray(merged[..., c]).tobytes()

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + struct.pack(">I", 0) + struct.pack(">I", 0) + struct.pack(">I", len(lm)) + lm + img)


def _decode_rle_plane(buf: bytes, pos: int, h: int, w: int) -> Tuple[np.ndarray, int]:
    row_lens = struct.unpack_from(f">{h}H", buf, pos)
    pos += 2 * h
    out = bytearray()
    for rlen in row_lens:
        end = pos + rlen
        while pos < end:
            n = struct.unpack_from("b", buf, pos)[0]
            pos += 1
            if n >= 0:
                cnt = n + 1
                out += buf[pos:pos + cnt]
                pos += cnt
            elif n != -128:
                cnt = 1 - n
                out += buf[pos:pos + 1] * cnt
                pos += 1
    return np.frombuffer(bytes(out[:h * w]), dtype=np.uint8).reshape(h, w).copy(), pos


def _read_psd_binary(path: str) -> Tuple[List[PSDLayer], Tuple[int, int]]:
    """Zero-dependency pure-Python PSD reader supporting raw (0) and PackBits RLE (1) 8-bit layers."""
    with open(path, "rb") as f:
        buf = f.read()
    sig, ver, nch_hdr, H, W, depth, mode = struct.unpack_from(">4sH6xHIIHH", buf, 0)
    if sig != b"8BPS" or ver != 1 or depth != 8:
        raise ValueError(f"Unsupported PSD header in {path}: sig={sig}, ver={ver}, depth={depth}")
    pos = 26
    color_len = struct.unpack_from(">I", buf, pos)[0]; pos += 4 + color_len
    res_len = struct.unpack_from(">I", buf, pos)[0]; pos += 4 + res_len
    lm_len = struct.unpack_from(">I", buf, pos)[0]; pos += 4
    layer_info_len = struct.unpack_from(">I", buf, pos)[0]; pos += 4
    layer_count = abs(struct.unpack_from(">h", buf, pos)[0]); pos += 2

    metas = []
    for _ in range(layer_count):
        y0, x0, y1, x1, n_ch = struct.unpack_from(">iiiiH", buf, pos); pos += 18
        ch_specs = []
        for _ in range(n_ch):
            cid, clen = struct.unpack_from(">hI", buf, pos); pos += 6
            ch_specs.append((cid, clen))
        _, _, opacity, clipping, flags, _ = struct.unpack_from(">4s4sBBBB", buf, pos); pos += 12
        extra_len = struct.unpack_from(">I", buf, pos)[0]; pos += 4
        extra_end = pos + extra_len
        mask_len = struct.unpack_from(">I", buf, pos)[0]; pos += 4 + mask_len
        blend_len = struct.unpack_from(">I", buf, pos)[0]; pos += 4 + blend_len
        plen = buf[pos]
        name = buf[pos + 1:pos + 1 + plen].decode("latin1", errors="replace")
        p_pad = ((1 + plen + 3) // 4) * 4
        pos += p_pad
        while pos + 12 <= extra_end:
            asig, akey, alen = struct.unpack_from(">4s4sI", buf, pos); pos += 12
            if asig in (b"8BIM", b"8B64") and akey == b"luni" and alen >= 4:
                ulen = struct.unpack_from(">I", buf, pos)[0]
                name = buf[pos + 4:pos + 4 + ulen * 2].decode("utf-16-be", errors="replace")
            pos += ((alen + 1) // 2) * 2 if alen % 2 else alen
        pos = extra_end
        metas.append((name, y0, x0, y1, x1, ch_specs, opacity, bool(clipping), not bool(flags & 2)))

    out = []
    for name, y0, x0, y1, x1, ch_specs, opacity, clipping, visible in metas:
        h, w = max(0, y1 - y0), max(0, x1 - x0)
        planes: Dict[int, np.ndarray] = {}
        for cid, clen in ch_specs:
            c_end = pos + clen
            if h > 0 and w > 0 and clen >= 2:
                comp = struct.unpack_from(">H", buf, pos)[0]
                if comp == 0:
                    planes[cid] = np.frombuffer(buf, dtype=np.uint8, count=h * w, offset=pos + 2).reshape(h, w).copy()
                elif comp == 1:
                    planes[cid], _ = _decode_rle_plane(buf, pos + 2, h, w)
                else:
                    raise ValueError(f"Unsupported PSD compression {comp} in layer {name}; install psd-tools")
            pos = c_end
        canvas = np.zeros((H, W, 4), np.uint8)
        if h > 0 and w > 0 and (0 in planes):
            crop = np.zeros((h, w, 4), np.uint8)
            crop[..., 0] = planes.get(0, 0)
            crop[..., 1] = planes.get(1, crop[..., 0])
            crop[..., 2] = planes.get(2, crop[..., 0])
            crop[..., 3] = planes.get(-1, 255)
            crop[crop[..., 3] == 0] = 0
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(W, x1), min(H, y1)
            if sx1 > sx0 and sy1 > sy0:
                canvas[sy0:sy1, sx0:sx1] = crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        out.append(PSDLayer(name=name, rgba=canvas, visible=visible, opacity=opacity, clipping=clipping))
    return out, (int(W), int(H))


def read_psd_layers(path: str) -> Tuple[List[PSDLayer], Tuple[int, int]]:
    """Read PSD layers back to full-canvas RGBA arrays (tries psd_tools first, falls back to built-in binary reader)."""
    vendor = os.environ.get("PSD_TOOLS_VENDOR", "").strip()
    if vendor and os.path.isdir(vendor) and vendor not in sys.path:
        sys.path.insert(0, vendor)
    try:
        from psd_tools import PSDImage
        psd = PSDImage.open(path)
        W, H = psd.size
        out = []
        for l in psd:
            if l.is_group():
                warnings.warn(f"read_psd_layers: skipping group {l.name}")
                continue
            canvas = np.zeros((H, W, 4), np.uint8)
            x0, y0, x1, y1 = l.bbox
            if x1 > x0 and y1 > y0:
                arr = np.clip(np.round(l.numpy() * 255.0), 0, 255).astype(np.uint8)
                if arr.shape[2] == 3:
                    arr = np.concatenate([arr, np.full(arr.shape[:2] + (1,), 255, np.uint8)], -1)
                arr[arr[..., 3] == 0] = 0
                sx0, sy0 = max(0, x0), max(0, y0)
                sx1, sy1 = min(W, x1), min(H, y1)
                if sx1 > sx0 and sy1 > sy0:
                    canvas[sy0:sy1, sx0:sx1] = arr[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
            out.append(PSDLayer(name=l.name, rgba=canvas, visible=bool(l.visible), opacity=int(l.opacity), clipping=bool(l.clipping)))
        return out, (int(W), int(H))
    except ImportError:
        return _read_psd_binary(path)


# ============================================================================
# Manifest Builder, Validator & Lossless Canvas Translator
# ============================================================================
def build_standard_states(layer_specs: List[Dict]) -> Dict:
    role_to_names: Dict[str, List[str]] = {}
    for s in layer_specs:
        role_to_names.setdefault(s["role"], []).append(s["name"])

    eye_open_names = []
    for r in ("eye_white", "iris", "lower_eyelid_skin", "eye_lower_lash", "outer_corner_hook", "eye_upper_lash", "eye_open_shading"):
        for side in ("R", "L"):
            eye_open_names += role_to_names.get(f"{r}_{side}", [])

    ov_closed = {n: False for n in eye_open_names}
    for n in role_to_names.get("eye_closed_R", []) + role_to_names.get("eye_closed_L", []):
        ov_closed[n] = True

    ov_smile = {n: False for n in eye_open_names}
    for n in role_to_names.get("eye_smile_R", []) + role_to_names.get("eye_smile_L", []):
        ov_smile[n] = True

    ov_mouth = {n: False for n in role_to_names.get("mouth_closed", [])}
    for r in ("mouth_mask", "mouth_inner", "mouth_teeth", "mouth_lower_lip", "mouth_upper_lip"):
        for n in role_to_names.get(r, []):
            ov_mouth[n] = True

    return {
        "default_eye_open_mouth_closed": {"visible_overrides": {}},
        "eye_closed": {"visible_overrides": ov_closed},
        "eye_smile": {"visible_overrides": ov_smile},
        "mouth_open": {"visible_overrides": ov_mouth},
    }


def validate_manifest(manifest: Dict, layers: Optional[List[PSDLayer]] = None, strict_roles: bool = True) -> List[str]:
    errs = []
    W, H = manifest.get("canvas", [0, 0])
    if W <= 0 or H <= 0:
        errs.append(f"Invalid canvas dimensions: {manifest.get('canvas')}")
    m_layers = manifest.get("layers", [])
    names = [m["name"] for m in m_layers]
    if len(names) != len(set(names)):
        errs.append("Duplicate layer names in manifest")

    for i, m in enumerate(m_layers):
        role, grp = m.get("role"), m.get("group")
        if strict_roles and role not in ROLES:
            errs.append(f"Unknown role '{role}' on layer {m['name']}")
        if strict_roles and grp not in GROUPS:
            errs.append(f"Unknown group '{grp}' on layer {m['name']}")
        vis = bool(m.get("visible_default", True))
        if role in DEFAULT_VISIBLE_TRUE and not vis:
            errs.append(f"Default state violation: {m['name']} ({role}) must be visible_default=True")
        if role in DEFAULT_VISIBLE_FALSE and vis:
            errs.append(f"Default state violation: {m['name']} ({role}) must be visible_default=False")
        ct = m.get("clip_to")
        if ct is not None and ct not in names[:i]:
            errs.append(f"Layer {m['name']} clip_to '{ct}' does not precede it in bottom-up stack")

    if layers is not None:
        if len(layers) != len(m_layers):
            errs.append(f"Layer count mismatch: PSD={len(layers)} vs manifest={len(m_layers)}")
        else:
            centroids_x: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
            for L, m in zip(layers, m_layers):
                if L.name != m["name"]:
                    errs.append(f"Order mismatch: PSD '{L.name}' vs manifest '{m['name']}'")
                bb = alpha_bbox(L.rgba, thr=0) or [0, 0, 1, 1]
                if list(m.get("bbox_xyxy", [])) != bb:
                    errs.append(f"BBox mismatch on {L.name}: manifest={m.get('bbox_xyxy')} vs actual={bb}")
                side = layer_side(m["role"], L.name, names)
                if side in ("R", "L") and (L.rgba[..., 3] > 16).any():
                    base_key = m["role"][:-2] if m["role"].endswith(("_R", "_L")) else L.name[:-1]
                    xs = np.nonzero((L.rgba[..., 3] > 16).any(0))[0]
                    cx = float(xs.mean())
                    cur_r, cur_l = centroids_x.get(base_key, (None, None))
                    centroids_x[base_key] = (cx if side == "R" else cur_r, cx if side == "L" else cur_l)
            for key, (xr, xl) in centroids_x.items():
                if xr is not None and xl is not None and xr >= xl:
                    errs.append(f"Anatomical R/L swap on '{key}': R centroid x={xr:.1f} >= L centroid x={xl:.1f}")
    return errs


def write_package(
    out_dir: str,
    tag: str,
    layers: List[PSDLayer],
    layer_metas: List[Dict],
    head_tilt_deg: float = 0.0,
    tier: str = "head",
    extra_meta: Optional[Dict] = None,
    collar_y: Optional[float] = None,
) -> Dict[str, str]:
    """Write `<tag>.psd`, `layers_manifest_<tag>.json`, and `<tag>_closed_mouth_composite.png`."""
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    H, W = layers[0].rgba.shape[:2]
    psd_fn = f"{tag}.psd"
    psd_path = os.path.join(out_dir, psd_fn)
    man_path = os.path.join(out_dir, f"layers_manifest_{tag}.json")
    comp_path = os.path.join(out_dir, f"{tag}_closed_mouth_composite.png")

    entries = []
    for L, meta in zip(layers, layer_metas):
        L.rgba[L.rgba[..., 3] == 0] = 0
        bb = alpha_bbox(L.rgba, thr=0) or [0, 0, 1, 1]
        entry = {
            "name": L.name,
            "role": meta["role"],
            "group": meta["group"],
            "visible_default": bool(L.visible),
            "clip_to": meta.get("clip_to"),
            "source": meta.get("source", "nb3_pipeline"),
            "bbox_xyxy": bb,
        }
        if meta.get("whitelist_max_cc"):
            entry["whitelist_max_cc"] = int(meta["whitelist_max_cc"])
        entries.append(entry)

    manifest = {
        "psd": psd_fn,
        "tier": tier,
        "canvas": [int(W), int(H)],
        "head_tilt_deg": round(float(head_tilt_deg), 3),
        "clipping_semantics": "photoshop_base_drawn_mouthmask_sqrt_encoded",
        "layers": entries,
        "states": build_standard_states(entries),
    }
    if extra_meta:
        manifest["meta"] = extra_meta
    if collar_y is not None:
        manifest["collar_y"] = round(float(collar_y), 2)

    errs = validate_manifest(manifest, layers=layers)
    if errs:
        raise ValueError("Manifest validation failed:\n  - " + "\n  - ".join(errs))

    write_psd(psd_path, layers)
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    comp = composite_ps(layers)
    Image.fromarray(comp).save(comp_path)
    return {"psd": psd_path, "manifest": man_path, "composite": comp_path}


def translate_layers_to_canvas(
    layers: List[PSDLayer],
    dx: int,
    dy: int,
    target_wh: Tuple[int, int],
    exclude_roles: Optional[ set ] = None,
    layer_metas: Optional[List[Dict]] = None,
) -> Tuple[List[PSDLayer], List[Dict]]:
    """Zero-resampling integer shift of portrait layers onto a larger full-body canvas."""
    W_dst, H_dst = int(target_wh[0]), int(target_wh[1])
    dx, dy = int(dx), int(dy)
    out_layers, out_metas = [], []
    metas = layer_metas or [{} for _ in layers]
    for L, m in zip(layers, metas):
        if exclude_roles and m.get("role") in exclude_roles:
            continue
        H_src, W_src = L.rgba.shape[:2]
        canvas = np.zeros((H_dst, W_dst, 4), np.uint8)
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        cw = min(W_src - sx0, W_dst - dx0)
        ch = min(H_src - sy0, H_dst - dy0)
        if cw > 0 and ch > 0:
            canvas[dy0:dy0 + ch, dx0:dx0 + cw] = L.rgba[sy0:sy0 + ch, sx0:sx0 + cw]
        out_layers.append(PSDLayer(name=L.name, rgba=canvas, visible=L.visible, opacity=L.opacity, clipping=L.clipping))
        out_metas.append(dict(m))
    return out_layers, out_metas
