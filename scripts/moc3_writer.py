# -*- coding: utf-8 -*-
"""Clean-room Cubism 3.3 (.moc3 v2) Binary Writer/Reader, Skyline Atlas Packer & Deformer Mesh Utilities.

Zero proprietary SDK dependencies. Emits standard struct-of-arrays `.moc3` binaries compatible with
Live2D Cubism Core 3.3–5.x, VTube Studio, and open-source runtimes.
"""
from __future__ import annotations

import itertools
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SECTIONS_V30 = [
    ("part.rt0", "rt", "parts"), ("part.ids", "id", "parts"), ("part.kb", "i32", "parts"),
    ("part.kf_begin", "i32", "parts"), ("part.kf_count", "i32", "parts"), ("part.visible", "b32", "parts"),
    ("part.enabled", "b32", "parts"), ("part.parent_part", "i32", "parts"),
    ("def.rt0", "rt", "deformers"), ("def.ids", "id", "deformers"), ("def.kb", "i32", "deformers"),
    ("def.visible", "b32", "deformers"), ("def.enabled", "b32", "deformers"),
    ("def.parent_part", "i32", "deformers"), ("def.parent_def", "i32", "deformers"),
    ("def.type", "i32", "deformers"), ("def.specific", "i32", "deformers"),
    ("warp.kb", "i32", "warps"), ("warp.kf_begin", "i32", "warps"), ("warp.kf_count", "i32", "warps"),
    ("warp.vertex_count", "i32", "warps"), ("warp.rows", "u32", "warps"), ("warp.cols", "u32", "warps"),
    ("rot.kb", "i32", "rots"), ("rot.kf_begin", "i32", "rots"), ("rot.kf_count", "i32", "rots"),
    ("rot.base_angle", "f32", "rots"),
    ("mesh.rt0", "rt", "meshes"), ("mesh.rt1", "rt", "meshes"), ("mesh.rt2", "rt", "meshes"),
    ("mesh.rt3", "rt", "meshes"), ("mesh.ids", "id", "meshes"), ("mesh.kb", "i32", "meshes"),
    ("mesh.kf_begin", "i32", "meshes"), ("mesh.kf_count", "i32", "meshes"), ("mesh.visible", "b32", "meshes"),
    ("mesh.enabled", "b32", "meshes"), ("mesh.parent_part", "i32", "meshes"), ("mesh.parent_def", "i32", "meshes"),
    ("mesh.texture", "u32", "meshes"), ("mesh.flags", "u8", "meshes"), ("mesh.vertex_count", "i32", "meshes"),
    ("mesh.uv_begin", "i32", "meshes"), ("mesh.idx_begin", "i32", "meshes"), ("mesh.idx_count", "i32", "meshes"),
    ("mesh.mask_begin", "i32", "meshes"), ("mesh.mask_count", "i32", "meshes"),
    ("param.rt0", "rt", "params"), ("param.ids", "id", "params"), ("param.max", "f32", "params"),
    ("param.min", "f32", "params"), ("param.default", "f32", "params"), ("param.repeat", "b32", "params"),
    ("param.decimals", "u32", "params"), ("param.pb_begin", "i32", "params"), ("param.pb_count", "i32", "params"),
    ("partkf.draw_order", "f32", "part_kfs"),
    ("warpkf.opacity", "f32", "warp_kfs"), ("warpkf.pos_begin", "i32", "warp_kfs"),
    ("rotkf.opacity", "f32", "rot_kfs"), ("rotkf.angle", "f32", "rot_kfs"), ("rotkf.ox", "f32", "rot_kfs"),
    ("rotkf.oy", "f32", "rot_kfs"), ("rotkf.scale", "f32", "rot_kfs"), ("rotkf.rx", "b32", "rot_kfs"),
    ("rotkf.ry", "b32", "rot_kfs"),
    ("meshkf.opacity", "f32", "mesh_kfs"), ("meshkf.draw_order", "f32", "mesh_kfs"),
    ("meshkf.pos_begin", "i32", "mesh_kfs"),
    ("kfpos.xy", "f32", "kf_positions"),
    ("pbidx.idx", "i32", "pb_indices"),
    ("kb.pbidx_begin", "i32", "kbs"), ("kb.pbidx_count", "i32", "kbs"),
    ("pb.keys_begin", "i32", "pbs"), ("pb.keys_count", "i32", "pbs"),
    ("keys.value", "f32", "keys"),
    ("uv.xy", "f32", "uvs"),
    ("idx.value", "i16", "indices"),
    ("mask.mesh", "i32", "masks"),
    ("dog.obj_begin", "i32", "dogs"), ("dog.obj_count", "i32", "dogs"), ("dog.obj_total", "i32", "dogs"),
    ("dog.max_order", "u32", "dogs"), ("dog.min_order", "u32", "dogs"),
    ("dogo.type", "u32", "dog_objs"), ("dogo.index", "i32", "dog_objs"), ("dogo.self", "i32", "dog_objs"),
    ("glue.rt0", "rt", "glues"), ("glue.ids", "id", "glues"), ("glue.kb", "i32", "glues"),
    ("glue.kf_begin", "i32", "glues"), ("glue.kf_count", "i32", "glues"), ("glue.mesh_a", "i32", "glues"),
    ("glue.mesh_b", "i32", "glues"), ("glue.info_begin", "i32", "glues"), ("glue.info_count", "i32", "glues"),
    ("glueinfo.weight", "f32", "glue_infos"), ("glueinfo.pos_idx", "i16", "glue_infos"),
    ("gluekf.intensity", "f32", "glue_kfs"),
]
SECTIONS_V33 = [("warp.quad", "b32", "warps")]
COUNT_KEYS = [
    "parts", "deformers", "warps", "rots", "meshes", "params", "part_kfs", "warp_kfs", "rot_kfs",
    "mesh_kfs", "kf_positions", "pb_indices", "kbs", "pbs", "keys", "uvs", "indices", "masks", "dogs",
    "dog_objs", "glues", "glue_infos", "glue_kfs",
]
DT = {"i32": "<i4", "u32": "<u4", "f32": "<f4", "b32": "<u4", "u8": "u1", "i16": "<i2"}
BODY_OFFSET = 0x7C0
ATLAS_PAD = 4
MESH_MARGIN = 2


def _align(n: int, a: int = 64) -> int:
    return (n + a - 1) // a * a


def _pad16(a) -> List[float]:
    lst = list(np.asarray(a, np.float32).reshape(-1))
    return lst + [0.0] * ((-len(lst)) % 16)


def layout(version: int = 2):
    return SECTIONS_V30 + (SECTIONS_V33 if version >= 2 else [])


def write_moc3(sec: Dict, counts: Dict, canvas: Tuple, version: int = 2) -> bytes:
    body = bytearray()
    offs = []
    offs.append(BODY_OFFSET + len(body))
    body += struct.pack("<23I", *[counts[k] for k in COUNT_KEYS]) + bytes(128 - 23 * 4)
    offs.append(BODY_OFFSET + len(body))
    body += struct.pack("<5fB", *canvas[:5], canvas[5]) + bytes(64 - 21)

    for name, dt, ck in layout(version):
        if dt != "id":
            body += bytes(_align(len(body)) - len(body))
        offs.append(BODY_OFFSET + len(body))
        n = counts[ck]
        if dt == "rt":
            body += bytes(8 * n)
        elif dt == "id":
            for s in sec[name]:
                b = s.encode("utf-8")[:63]
                body += b + bytes(64 - len(b))
        else:
            arr = np.asarray(sec[name], dtype=DT[dt]).reshape(-1)
            assert arr.size == n, (name, arr.size, n)
            body += arr.tobytes()

    body += bytes(_align(len(body)) - len(body))
    hdr = b"MOC3" + bytes([version, 0]) + bytes(58)
    sot = struct.pack("<160I", *(offs + [0] * (160 - len(offs))))
    out = hdr + sot
    out += bytes(BODY_OFFSET - len(out))
    return bytes(out + body)


def read_moc3(buf: bytes):
    version = buf[4]
    offs = struct.unpack_from("<160I", buf, 0x40)
    counts = dict(zip(COUNT_KEYS, struct.unpack_from("<23I", buf, offs[0])))
    canvas = struct.unpack_from("<5fB", buf, offs[1])
    sec = {}
    for i, (name, dt, ck) in enumerate(layout(version)):
        o, n = offs[2 + i], counts[ck]
        if dt == "rt":
            continue
        if dt == "id":
            sec[name] = [buf[o + 64 * k:o + 64 * k + 64].split(b"\0")[0].decode("utf-8") for k in range(n)]
        else:
            sec[name] = np.frombuffer(buf, DT[dt], n, o).copy() if n else np.zeros(0, DT[dt])
    return version, counts, canvas, sec


class MocBuilder:
    def __init__(self, width: float, height: float, ppu: Optional[float] = None, origin: Optional[Tuple[float, float]] = None):
        self.W, self.H = float(width), float(height)
        self.ppu = float(ppu or width)
        self.ox, self.oy = origin if origin else (self.W / 2.0, self.H / 2.0)
        self.parts, self.params, self.defs, self.meshes = [], [], [], []

    def px_to_unit(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, np.float64)
        return np.stack([(xy[..., 0] - self.ox) / self.ppu, (xy[..., 1] - self.oy) / self.ppu], -1)

    def add_part(self, pid: str, parent: Optional[str] = None) -> str:
        self.parts.append({"id": pid[:63], "parent": parent[:63] if parent else None})
        return pid[:63]

    def add_param(self, pid: str, lo: float, hi: float, default: float) -> str:
        self.params.append({"id": pid[:63], "min": float(lo), "max": float(hi), "default": float(default)})
        return pid[:63]

    def add_warp(self, did: str, part: str, parent: Optional[str], rows: int, cols: int, bindings: List, keyforms: List, opacities=None, quad: bool = True) -> str:
        nk = int(np.prod([len(k) for _, k in bindings])) if bindings else 1
        assert len(keyforms) == nk, (did, len(keyforms), nk)
        self.defs.append({
            "id": did[:63], "part": part[:63], "parent": parent[:63] if parent else None,
            "rows": int(rows), "cols": int(cols), "bindings": bindings,
            "keyforms": keyforms, "opacities": opacities or [1.0] * nk, "quad": quad,
        })
        return did[:63]

    def add_mesh(self, mid: str, part: str, parent: Optional[str], texture: int, uvs: np.ndarray, tris: np.ndarray, bindings: List, keyforms: List, opacities=None, draw_orders=None, masks=(), flags: int = 4) -> str:
        nk = int(np.prod([len(k) for _, k in bindings])) if bindings else 1
        nv = len(uvs)
        assert len(keyforms) == nk and nv < 32768, (mid, nv, len(keyforms), nk)
        self.meshes.append({
            "id": mid[:63], "part": part[:63], "parent": parent[:63] if parent else None,
            "tex": int(texture), "uvs": np.asarray(uvs, np.float32), "tris": np.asarray(tris, np.int16),
            "bindings": bindings, "keyforms": keyforms, "opacities": opacities or [1.0] * nk,
            "draw_orders": draw_orders or [500.0] * nk, "masks": list(masks), "flags": int(flags),
        })
        return mid[:63]

    def build(self, version: int = 2) -> bytes:
        S = {k: [] for k, _, _ in layout(version)}
        part_idx = {p["id"]: i for i, p in enumerate(self.parts)}
        def_idx = {d["id"]: i for i, d in enumerate(self.defs)}
        mesh_idx = {m["id"]: i for i, m in enumerate(self.meshes)}

        all_b = [b for o in self.defs + self.meshes for b in o["bindings"]]
        per_param = {p["id"]: [] for p in self.params}
        for pid, keys in all_b:
            kt = tuple(float(k) for k in keys)
            if kt not in per_param[pid]:
                per_param[pid].append(kt)
        pb_index = {}
        for p in self.params:
            S["param.pb_begin"].append(len(S["pb.keys_begin"]))
            S["param.pb_count"].append(len(per_param[p["id"]]))
            for kt in per_param[p["id"]]:
                pb_index[(p["id"], kt)] = len(S["pb.keys_begin"])
                S["pb.keys_begin"].append(len(S["keys.value"]))
                S["pb.keys_count"].append(len(kt))
                S["keys.value"] += list(kt)

        bands = {}

        def _band(bindings):
            key = tuple(pb_index[(pid, tuple(float(k) for k in keys))] for pid, keys in bindings)
            if key not in bands:
                bands[key] = len(S["kb.pbidx_begin"])
                S["kb.pbidx_begin"].append(len(S["pbidx.idx"]))
                S["kb.pbidx_count"].append(len(key))
                S["pbidx.idx"] += list(key)
            return bands[key]

        _band([])
        for p in self.params:
            S["param.ids"].append(p["id"]); S["param.max"].append(p["max"]); S["param.min"].append(p["min"])
            S["param.default"].append(p["default"]); S["param.repeat"].append(0); S["param.decimals"].append(3)
        for p in self.parts:
            S["part.ids"].append(p["id"]); S["part.kb"].append(0)
            S["part.kf_begin"].append(len(S["partkf.draw_order"])); S["part.kf_count"].append(1)
            S["partkf.draw_order"].append(500.0)
            S["part.visible"].append(1); S["part.enabled"].append(1)
            S["part.parent_part"].append(part_idx[p["parent"]] if p["parent"] else -1)
        kfpos_chunks: List[np.ndarray] = []
        kfpos_len = 0
        kfpos_id_cache: Dict[int, int] = {}
        kfpos_bytes_cache: Dict[Tuple[int, bytes], int] = {}

        def _intern_kf(kf) -> int:
            nonlocal kfpos_len
            oid = id(kf)
            pos = kfpos_id_cache.get(oid)
            if pos is not None:
                return pos
            if isinstance(kf, np.ndarray) and kf.dtype == np.float32 and kf.ndim == 1 and (kf.size % 16 == 0):
                arr = kf
            else:
                arr = np.asarray(_pad16(kf), dtype=np.float32)
            bkey = (int(arr.size), arr.tobytes())
            pos = kfpos_bytes_cache.get(bkey)
            if pos is None:
                pos = kfpos_len
                kfpos_bytes_cache[bkey] = pos
                kfpos_chunks.append(arr)
                kfpos_len += int(arr.size)
            kfpos_id_cache[oid] = pos
            return pos

        for i, d in enumerate(self.defs):
            b = _band(d["bindings"])
            S["def.ids"].append(d["id"]); S["def.kb"].append(b); S["def.visible"].append(1); S["def.enabled"].append(1)
            S["def.parent_part"].append(part_idx[d["part"]])
            S["def.parent_def"].append(def_idx[d["parent"]] if d["parent"] else -1)
            S["def.type"].append(0); S["def.specific"].append(i)
            S["warp.kb"].append(b); S["warp.kf_begin"].append(len(S["warpkf.opacity"]))
            S["warp.kf_count"].append(len(d["keyforms"]))
            S["warp.vertex_count"].append((d["rows"] + 1) * (d["cols"] + 1))
            S["warp.rows"].append(d["rows"]); S["warp.cols"].append(d["cols"]); S["warp.quad"].append(1 if d["quad"] else 0)
            for kf, op in zip(d["keyforms"], d["opacities"]):
                S["warpkf.opacity"].append(op); S["warpkf.pos_begin"].append(_intern_kf(kf))
        for m in self.meshes:
            b = _band(m["bindings"])
            S["mesh.ids"].append(m["id"]); S["mesh.kb"].append(b)
            S["mesh.kf_begin"].append(len(S["meshkf.opacity"])); S["mesh.kf_count"].append(len(m["keyforms"]))
            S["mesh.visible"].append(1); S["mesh.enabled"].append(1)
            S["mesh.parent_part"].append(part_idx[m["part"]])
            S["mesh.parent_def"].append(def_idx[m["parent"]] if m["parent"] else -1)
            S["mesh.texture"].append(m["tex"]); S["mesh.flags"].append(m["flags"])
            S["mesh.vertex_count"].append(len(m["uvs"]))
            S["mesh.uv_begin"].append(len(S["uv.xy"])); S["uv.xy"] += list(m["uvs"].reshape(-1))
            S["mesh.idx_begin"].append(len(S["idx.value"])); S["mesh.idx_count"].append(m["tris"].size)
            S["idx.value"] += list(m["tris"].reshape(-1))
            S["mesh.mask_begin"].append(len(S["mask.mesh"])); S["mesh.mask_count"].append(len(m["masks"]))
            S["mask.mesh"] += [mesh_idx[x] for x in m["masks"]]
            for kf, op, do in zip(m["keyforms"], m["opacities"], m["draw_orders"]):
                S["meshkf.opacity"].append(op); S["meshkf.draw_order"].append(do)
                S["meshkf.pos_begin"].append(_intern_kf(kf))
        S["kfpos.xy"] = np.concatenate(kfpos_chunks) if kfpos_chunks else np.zeros(0, dtype=np.float32)

        n = len(self.meshes)
        S["dog.obj_begin"] = [0]; S["dog.obj_count"] = [n]; S["dog.obj_total"] = [n]
        S["dog.max_order"] = [1000]; S["dog.min_order"] = [0]
        S["dogo.type"] = [0] * n; S["dogo.index"] = list(range(n)); S["dogo.self"] = [-1] * n
        counts = dict(
            parts=len(self.parts), deformers=len(self.defs), warps=len(self.defs), rots=0,
            meshes=n, params=len(self.params), part_kfs=len(S["partkf.draw_order"]),
            warp_kfs=len(S["warpkf.opacity"]), rot_kfs=0, mesh_kfs=len(S["meshkf.opacity"]),
            kf_positions=kfpos_len, pb_indices=len(S["pbidx.idx"]), kbs=len(S["kb.pbidx_begin"]),
            pbs=len(S["pb.keys_begin"]), keys=len(S["keys.value"]), uvs=len(S["uv.xy"]),
            indices=len(S["idx.value"]), masks=len(S["mask.mesh"]), dogs=1, dog_objs=n,
            glues=0, glue_infos=0, glue_kfs=0,
        )
        return write_moc3(S, counts, (self.ppu, self.ox, self.oy, self.W, self.H, 0), version)


# ============================================================================
# Atlas Packing, Deformer Extension & Cell-Aligned ArtMesh Triangulation
# ============================================================================
def product_keys(params: Sequence[Tuple[str, Sequence[float]]]) -> List[Tuple[int, ...]]:
    """Cubism keyform ordering: FIRST parameter varies fastest!"""
    if not params:
        return [()]
    ranges = [range(len(k)) for _, k in params]
    return [tuple(rev[::-1]) for rev in itertools.product(*reversed(ranges))]


def to_uv(xy: np.ndarray, box: Sequence[float]) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in box]
    xy = np.asarray(xy, np.float64)
    return np.stack([(xy[..., 0] - x0) / max(1e-6, x1 - x0), (xy[..., 1] - y0) / max(1e-6, y1 - y0)], -1)


def extend_deformer(d: Dict, need_box: Sequence[float]) -> Dict:
    """Linearly extrapolate a rectilinear rest deformer & its keyforms by whole outer cells so all child vertices lie strictly inside (0, 1)."""
    rest = np.asarray(d["rest"], np.float64)
    R, C = rest.shape[0] - 1, rest.shape[1] - 1
    x0, y0, x1, y1 = float(rest[0, 0, 0]), float(rest[0, 0, 1]), float(rest[0, C, 0]), float(rest[R, 0, 1])
    cw, ch = (x1 - x0) / C, (y1 - y0) / R
    nl = max(0, int(np.ceil((x0 - (need_box[0] - 2.0)) / max(1e-6, cw))))
    nr = max(0, int(np.ceil(((need_box[2] + 2.0) - x1) / max(1e-6, cw))))
    nt = max(0, int(np.ceil((y0 - (need_box[1] - 2.0)) / max(1e-6, ch))))
    nb = max(0, int(np.ceil(((need_box[3] + 2.0) - y1) / max(1e-6, ch))))
    if (nl + nr + nt + nb) == 0:
        return d

    def _ext_grid(G: np.ndarray) -> np.ndarray:
        out = G.copy()
        for _ in range(nl):
            col = 2.0 * out[:, 0:1] - out[:, 1:2]
            out = np.concatenate([col, out], axis=1)
        for _ in range(nr):
            col = 2.0 * out[:, -1:] - out[:, -2:-1]
            out = np.concatenate([out, col], axis=1)
        for _ in range(nt):
            row = 2.0 * out[0:1, :] - out[1:2, :]
            out = np.concatenate([row, out], axis=0)
        for _ in range(nb):
            row = 2.0 * out[-1:, :] - out[-2:-1, :]
            out = np.concatenate([out, row], axis=0)
        return out

    new_rest = _ext_grid(rest)
    ext_cache: Dict[int, np.ndarray] = {}
    new_kfs = []
    for k in d["kfs"]:
        oid = id(k)
        ek = ext_cache.get(oid)
        if ek is None:
            ek = _ext_grid(np.asarray(k, np.float64))
            ext_cache[oid] = ek
        new_kfs.append(ek)
    nR, nC = new_rest.shape[0] - 1, new_rest.shape[1] - 1
    out_d = dict(d)
    out_d["rest"] = new_rest
    out_d["kfs"] = new_kfs
    out_d["box"] = (float(new_rest[0, 0, 0]), float(new_rest[0, 0, 1]), float(new_rest[0, nC, 0]), float(new_rest[nR, 0, 1]))
    out_d["ext"] = (nl, nr, nt, nb)
    return out_d


def pack_atlas(layers: List[Dict], page_size: int = 2048) -> Tuple[List, List[np.ndarray], int]:
    """Shelf/skyline lossless texture packer (zero downsampling)."""
    items = []
    for i, L in enumerate(layers):
        a = L["rgba"][..., 3] > 0
        ys, xs = np.nonzero(a)
        if len(xs) == 0:
            items.append(None)
            continue
        cx0, cy0 = int(L["x0"] + xs.min() - ATLAS_PAD), int(L["y0"] + ys.min() - ATLAS_PAD)
        cx1, cy1 = int(L["x0"] + xs.max() + 1 + ATLAS_PAD), int(L["y0"] + ys.max() + 1 + ATLAS_PAD)
        items.append((i, cx0, cy0, cx1 - cx0, cy1 - cy0))

    order = sorted([it for it in items if it is not None], key=lambda it: -it[4])
    rects = [None] * len(layers)
    pages = [np.zeros((page_size, page_size, 4), np.uint8)]
    x = y = shelf_h = 0
    for i, cx0, cy0, w, h in order:
        if w > page_size or h > page_size:
            raise ValueError(f"Layer {layers[i]['name']} ({w}x{h}) exceeds texture page_size={page_size}; use --page-size 4096")
        if x + w > page_size:
            x, y, shelf_h = 0, y + shelf_h, 0
        if y + h > page_size:
            pages.append(np.zeros((page_size, page_size, 4), np.uint8))
            x = y = shelf_h = 0
        rects[i] = (len(pages) - 1, x, y, cx0, cy0, w, h)
        x += w
        shelf_h = max(shelf_h, h)

    from p15_edges import bleed_cell
    for i, r in enumerate(rects):
        if r is None:
            continue
        p, ax, ay, cx0, cy0, w, h = r
        L = layers[i]
        sx0, sy0 = cx0 - L["x0"], cy0 - L["y0"]
        src = L["rgba"]
        dx0, dy0 = max(0, -sx0), max(0, -sy0)
        ex, ey = min(w, src.shape[1] - sx0), min(h, src.shape[0] - sy0)
        if ex > dx0 and ey > dy0:
            pages[p][ay + dy0:ay + ey, ax + dx0:ax + ex] = src[sy0 + dy0:sy0 + ey, sx0 + dx0:sx0 + ex]
            # Only this island, never nearest colour across a neighbouring UV rectangle.
            bleed_cell(pages[p][ay:ay+h,ax:ax+w],radius=min(3,ATLAS_PAD))
    used_h = max((r[2] + r[6] for r in rects if r), default=0)
    return rects, pages, used_h


def _axis_lines(lo: float, hi: float, g0: float, cell: float, step: float) -> np.ndarray:
    eff_step = max(1.0, float(step))
    if eff_step <= cell + 1e-9:
        k = max(1, int(np.ceil(cell / eff_step - 1e-9)))
        d = cell / k
    else:
        m = max(1, int(np.ceil(eff_step / max(1e-6, cell) - 1e-9)))
        d = cell * m
    i0, i1 = int(np.floor((lo - g0) / d)), int(np.ceil((hi - g0) / d))
    xs = np.unique(np.round(np.clip(g0 + d * np.arange(i0, i1 + 1), lo, hi), 5))
    if len(xs) < 2:
        return np.array([lo, hi], np.float64)
    keep = [xs[0]]
    for x in xs[1:]:
        if x - keep[-1] > 0.25:
            keep.append(x)
        else:
            keep[-1] = x if x == xs[-1] else keep[-1]
    if len(keep) < 2:
        keep = [lo, hi]
    return np.array(keep, np.float64)


def grid_mesh(L: Dict, rect: Tuple, step: float, grid: Optional[Tuple[float, float, float, float]] = None, page_size: int = 2048):
    """Build deformer-cell-aligned triangle mesh over non-empty alpha blocks.
    Note: Cubism texture V coordinate is flipped (`v_tex = 1.0 - y_atlas / page_size`).
    """
    p, ax, ay, cx0, cy0, w, h = rect
    x0, y0 = cx0 + ATLAS_PAD - MESH_MARGIN, cy0 + ATLAS_PAD - MESH_MARGIN
    x1, y1 = cx0 + w - ATLAS_PAD + MESH_MARGIN, cy0 + h - ATLAS_PAD + MESH_MARGIN
    if grid is None:
        grid = (float(x0), float(y0), float(step), float(step))
    xs = _axis_lines(x0, x1, grid[0], grid[2], step)
    ys = _axis_lines(y0, y1, grid[1], grid[3], step)
    nx, ny = len(xs) - 1, len(ys) - 1

    A = np.zeros((int(y1 - y0) + 2, int(x1 - x0) + 2), bool)
    yy, xx = np.nonzero(L["rgba"][..., 3] > 0)
    oy, ox = L["y0"] - y0, L["x0"] - x0
    vy = np.clip(yy + oy, 0, A.shape[0] - 1)
    vx = np.clip(xx + ox, 0, A.shape[1] - 1)
    A[vy, vx] = True
    S = np.pad(A.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    vid = -np.ones((ny + 1, nx + 1), np.int64)
    verts, tris = [], []

    def _v(j: int, i: int) -> int:
        if vid[j, i] < 0:
            vid[j, i] = len(verts)
            verts.append((xs[i], ys[j]))
        return int(vid[j, i])

    for j in range(ny):
        sy0 = max(int(np.floor(ys[j] - y0)) - MESH_MARGIN, 0)
        sy1 = min(int(np.ceil(ys[j + 1] - y0)) + MESH_MARGIN, A.shape[0])
        for i in range(nx):
            sx0 = max(int(np.floor(xs[i] - x0)) - MESH_MARGIN, 0)
            sx1 = min(int(np.ceil(xs[i + 1] - x0)) + MESH_MARGIN, A.shape[1])
            if (S[sy1, sx1] - S[sy0, sx1] - S[sy1, sx0] + S[sy0, sx0]) > 0:
                a_, b_, c_, d_ = _v(j, i), _v(j, i + 1), _v(j + 1, i), _v(j + 1, i + 1)
                tris += [(a_, b_, c_), (b_, d_, c_)]

    if not verts:
        verts = [(x0, y0), (x1, y0), (x0, y1)]
        tris = [(0, 1, 2)]
    V = np.array(verts, np.float64)
    u_tex = (V[:, 0] - cx0 + ax) / float(page_size)
    # moc3 stores UVs y-down (texture row / page_size); Cubism Core / renderers apply the GL v-flip themselves.
    v_tex = (V[:, 1] - cy0 + ay) / float(page_size)
    uvs = np.stack([u_tex, v_tex], axis=-1)
    return V, np.array(tris, np.int64), uvs
