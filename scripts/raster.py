"""CPU rasterizer for Cubism Core output (drawables dumped by core_dump.cjs).

This plays the role of the Cubism *Framework* renderer (which is just textured triangles):
 * textures are premultiplied at load and sampled bilinearly (like the official WebGL/Unity renderers),
 * per-pixel UV is interpolated linearly inside each triangle (affine, exactly like the GPU),
 * drawables are composited back-to-front by Core render order with premultiplied "over",
 * clipping masks: the drawable is multiplied by the (max of the) mask drawables' texture alpha
   (mask opacity is ignored, as in the official renderer; inverted masks supported).
"""
import cv2
import numpy as np


class Atlas:
    def __init__(self, pages_rgba_u8, straight=False):
        self.straight = straight
        self.pages = []
        for p in pages_rgba_u8:
            f = p.astype(np.float32) / 255.0
            if not straight:
                f[..., :3] *= f[..., 3:4]
            self.pages.append(f)


def _verts_px(pos_units, canvas, sp):
    ppu, ox, oy = canvas["ppu"], canvas["ox"], canvas["oy"]
    P = np.asarray(pos_units, np.float64).reshape(-1, 2)
    X = ox + P[:, 0] * ppu
    Y = oy - P[:, 1] * ppu  # Core output is y-up
    return np.stack([sp.s * X + sp.tx, sp.s * Y + sp.ty], -1)


def raster_mesh(meta_i, pos_units, canvas, sp, atlas):
    """-> (rgba premult (h,w,4) float32 or None, bbox (x0,y0,x1,y1))."""
    V = _verts_px(pos_units, canvas, sp)
    tris = np.asarray(meta_i["idx"], np.int64).reshape(-1, 3)
    if len(tris) == 0:
        return None, None
    x0 = max(int(np.floor(V[:, 0].min())) - 1, 0); x1 = min(int(np.ceil(V[:, 0].max())) + 1, sp.w)
    y0 = max(int(np.floor(V[:, 1].min())) - 1, 0); y1 = min(int(np.ceil(V[:, 1].max())) + 1, sp.h)
    if x1 <= x0 or y1 <= y0:
        return None, None
    H, W = y1 - y0, x1 - x0
    ids = np.full((H, W), -1, np.int32)
    # OpenCV pixel centres are integers, ours are i+0.5
    Q = np.round((V - [x0 + 0.5, y0 + 0.5]) * 16).astype(np.int32)
    T = Q[tris]
    for k in range(len(tris)):
        cv2.fillConvexPoly(ids, T[k], int(k), lineType=cv2.LINE_8, shift=4)
    yy, xx = np.nonzero(ids >= 0)
    if len(yy) == 0:
        return None, None
    t = ids[yy, xx]
    px = xx + x0 + 0.5; py = yy + y0 + 0.5
    a, b, c = V[tris[t, 0]], V[tris[t, 1]], V[tris[t, 2]]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    l0 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / den
    l1 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / den
    l2 = 1 - l0 - l1
    UV = np.asarray(meta_i["uv"], np.float64).reshape(-1, 2)
    page = atlas.pages[meta_i["tex"]]
    AH, AW = page.shape[:2]
    u = l0 * UV[tris[t, 0], 0] + l1 * UV[tris[t, 1], 0] + l2 * UV[tris[t, 2], 0]
    v = l0 * UV[tris[t, 0], 1] + l1 * UV[tris[t, 1], 1] + l2 * UV[tris[t, 2], 1]
    mx = np.full((H, W), -10.0, np.float32); my = np.full((H, W), -10.0, np.float32)
    mx[yy, xx] = u * AW - 0.5
    my[yy, xx] = (1 - v) * AH - 0.5
    out = cv2.remap(page, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if getattr(atlas,'straight',False):
        out[...,:3] *= out[...,3:]
    return out, (x0, y0, x1, y1)


def render(dump, frame_idx, sp, atlas, only=None):
    """Composite one frame of a core_dump.cjs dump into Space sp -> premult RGBA (h,w,4)."""
    meta, fr = dump["meta"], dump["frames"][frame_idx]["dr"]
    canvas = dump["info"]["canvas"]
    out = np.zeros((sp.h, sp.w, 4), np.float32)
    cache = {}

    def get(i):
        if i not in cache:
            cache[i] = raster_mesh(meta[i], fr[i]["pos"], canvas, sp, atlas)
        return cache[i]

    order = sorted(range(len(meta)), key=lambda i: fr[i]["ro"])
    for i in order:
        if only is not None and i not in only:
            continue
        op = fr[i]["op"]
        if op <= 0:
            continue
        img, bb = get(i)
        if img is None:
            continue
        x0, y0, x1, y1 = bb
        c = img * op
        if meta[i]["masks"]:
            m = np.zeros((y1 - y0, x1 - x0), np.float32)
            for j in meta[i]["masks"]:
                mi, mb = get(j)
                if mi is None:
                    continue
                # paste mask alpha into this drawable's bbox
                ax0, ay0, ax1, ay1 = max(x0, mb[0]), max(y0, mb[1]), min(x1, mb[2]), min(y1, mb[3])
                if ax1 > ax0 and ay1 > ay0:
                    m[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = np.maximum(
                        m[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0], mi[ay0 - mb[1]:ay1 - mb[1], ax0 - mb[0]:ax1 - mb[0], 3])
            if meta[i]["flags"] & 8:
                m = 1 - m
            c = c * m[..., None]
        dst = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = c + dst * (1 - c[..., 3:4])
    return out
