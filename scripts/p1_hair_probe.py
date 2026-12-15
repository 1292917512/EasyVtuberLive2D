"""Read-only, advisory PSD probe for double-drawn locks and strands in fringe gaps.

No rig, reference art, manifest or network required. Coordinates are native PSD xy,
rectangles are half open. Evidence is for review, never for editing layer ownership.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

HAIR = r'hair|bangs?|fringe|ponytail|twintail|ahoge|braid|刘海|瀏海|[头前后侧短长碎呆鬓]发|[頭前後側短長呆鬢]髮|髪|马尾|馬尾|鬓角|もみあげ'
EXCLUDE = r'shadow|shade|glow|highlight|mask|accessor|clip|pin|band|ribbon|bow|阴影|投影|髪飾|高光|遮罩|发饰|发夹|发圈'
FACE = r'脸|臉|顔|(?:^|_)face(?:_?base)?$'
BG = (32, 148, 148)
ZERO = (0, 0)


@dataclass
class Layer:
    idx: int
    name: str
    x: int
    y: int
    rgba: Image.Image  # tight crop, effective opacity

    @property
    def box(self):
        return self.x, self.y, self.x + self.rgba.width, self.y + self.rgba.height

    def crop(self, box, delta=ZERO):
        x, y = self.x + delta[0], self.y + delta[1]
        l, t, r, b = box
        return self.rgba.crop((l-x, t-y, r-x, b-y))


def intersect(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def pad(box, n):
    return box[0]-n, box[1]-n, box[2]+n, box[3]+n


def valid(box):
    return box[0] < box[2] and box[1] < box[3]


def _load_pure_python_psd(path):
    import struct
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from psd_packager import _read_psd_binary
    buf = Path(path).read_bytes()
    if len(buf) < 26:
        raise ValueError('Expected an 8-bit RGB layered PSD')
    sig, ver, _, H, W, depth, mode = struct.unpack_from('>4sH6xHIIHH', buf, 0)
    if sig != b'8BPS' or ver != 1 or depth != 8 or mode != 3:
        raise ValueError('Expected an 8-bit RGB layered PSD')
    pos = 26
    pos += 4 + struct.unpack_from('>I', buf, pos)[0]
    pos += 4 + struct.unpack_from('>I', buf, pos)[0]
    pos += 8
    layer_count = abs(struct.unpack_from('>h', buf, pos)[0])
    pos += 2
    for _ in range(layer_count):
        _, _, _, _, n_ch = struct.unpack_from('>iiiiH', buf, pos)
        pos += 18 + 6 * n_ch
        _, blend_key, opacity, _, flags, _ = struct.unpack_from('>4s4sBBBB', buf, pos)
        pos += 12
        extra_len = struct.unpack_from('>I', buf, pos)[0]
        pos += 4
        extra_end = pos + extra_len
        mask_len = struct.unpack_from('>I', buf, pos)[0]
        pos += 4 + mask_len
        blend_len = struct.unpack_from('>I', buf, pos)[0]
        pos += 4 + blend_len
        plen = buf[pos]
        name = buf[pos + 1:pos + 1 + plen].decode('latin1', errors='replace')
        pos += ((1 + plen + 3) // 4) * 4
        is_group = False
        while pos + 12 <= extra_end:
            asig, akey, alen = struct.unpack_from('>4s4sI', buf, pos)
            pos += 12
            if asig in (b'8BIM', b'8B64') and akey == b'luni' and alen >= 4:
                ulen = struct.unpack_from('>I', buf, pos)[0]
                name = buf[pos + 4:pos + 4 + ulen * 2].decode('utf-16-be', errors='replace')
            elif asig in (b'8BIM', b'8B64') and akey in (b'lsct', b'lsdk'):
                is_group = True
            pos += ((alen + 1) // 2) * 2 if alen % 2 else alen
        pos = extra_end
        visible = not bool(flags & 2)
        if visible and opacity and (is_group or mask_len > 0 or blend_key != b'norm'):
            raise ValueError(f'{name}: export as normal, ungrouped raster layers with masks applied')

    raw_layers, (W, H) = _read_psd_binary(str(path))
    canvas = (0, 0, W, H)
    stack, warnings = [], []
    base = None
    for i, src in enumerate(raw_layers):
        if not src.clipping:
            base = None
        if not src.visible or not src.opacity or (src.clipping and base is None):
            continue
        ys, xs = np.nonzero(src.rgba[..., 3] > 0)
        if not len(xs):
            continue
        box = intersect(canvas, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        if not valid(box):
            continue
        pil = Image.fromarray(src.rgba[box[1]:box[3], box[0]:box[2]]).convert('RGBA')
        layer = Layer(i, src.name, box[0], box[1], pil)
        alpha = np.asarray(layer.rgba.getchannel('A'), np.float32) * (src.opacity / 255.)
        if src.clipping:
            alpha *= np.asarray(base.crop(box).getchannel('A'), np.float32) / 255.
        layer.rgba.putalpha(Image.fromarray(np.rint(alpha).astype(np.uint8)))
        if not src.clipping:
            base = layer
        stack.append(layer)
    return canvas, stack, warnings


def load(path):
    if (vendor := os.environ.get('PSD_TOOLS_VENDOR')) and os.path.isdir(vendor) and vendor not in sys.path:
        sys.path.insert(0, vendor)
    try:
        from psd_tools import PSDImage
        from psd_tools.constants import BlendMode, ColorMode
    except ImportError:
        return _load_pure_python_psd(path)
    psd = PSDImage.open(path)
    if psd.depth != 8 or psd.color_mode != ColorMode.RGB:
        raise ValueError('Expected an 8-bit RGB layered PSD')
    canvas = (0, 0, *psd.size)
    stack, warnings = [], []
    base = None
    for i, src in enumerate(psd):  # psd-tools: bottom first
        if not src.clipping:
            base = None
        if not src.visible or not src.opacity or (src.clipping and base is None):
            continue
        if src.kind != 'pixel' or src.has_mask() or src.has_vector_mask() or src.blend_mode != BlendMode.NORMAL:
            raise ValueError(f'{src.name}: export as normal, ungrouped raster layers with masks applied')
        box = intersect(canvas, src.bbox)
        if not valid(box):
            continue
        raw = Layer(i, src.name, *src.bbox[:2], src.topil().convert('RGBA'))
        layer = Layer(i, src.name, *box[:2], raw.crop(box))
        alpha = np.asarray(layer.rgba.getchannel('A'), np.float32) * (src.opacity / 255.)
        if src.clipping:
            alpha *= np.asarray(base.crop(box).getchannel('A'), np.float32) / 255.
        layer.rgba.putalpha(Image.fromarray(np.rint(alpha).astype(np.uint8)))
        if not src.clipping:
            base = layer
        stack.append(layer)
    return canvas, stack, warnings


def render(layers, box, moved=None, delta=ZERO):
    """Integer offsets, source-over on an opaque diagnostic background."""
    l, t, r, b = box
    out = Image.new('RGBA', (r-l, b-t), (*BG, 255))
    for layer in layers:
        dx, dy = delta if moved is layer else ZERO
        x, y, u, v = layer.box
        roi = intersect(box, (x+dx, y+dy, u+dx, v+dy))
        if valid(roi):
            out.alpha_composite(layer.crop(roi, (dx, dy)), (roi[0]-l, roi[1]-t))
    return out.convert('RGB')


def transmission(layers, box):
    """Available visibility after all stationary occluders above a layer."""
    l, t, r, b = box
    out = np.ones((b-t, r-l), np.float32)
    for layer in layers:
        roi = intersect(box, layer.box)
        if valid(roi):
            x, y, u, v = roi
            a = np.asarray(layer.crop(roi).getchannel('A'), np.float32)
            out[y-t:v-t, x-l:u-l] *= 1. - a/255.
    return out


def scale_for(layers, selected, override):
    if override:
        return override, 'manual'
    for layer in reversed(layers):
        if re.search(FACE, layer.name, re.I):
            a = np.asarray(layer.rgba.getchannel('A'))
            _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(a > 128))
            if len(stats) > 1:
                return int(stats[1+stats[1:, 4].argmax(), 2]), layer.name
    # Use a head-local scale even on tall full-body PSDs.
    span = max((l.rgba.width for l in selected), default=0)
    return max(32, round(span * .72)), 'estimated from widest selected layer'


def get_xy(mask):
    return np.column_stack(np.nonzero(mask)[::-1]).astype(np.int32)


def at(img, points):
    return img[points[:, 1], points[:, 0]]


def edge_samples(img, d):
    """Alpha boundary and signed normal; also RGB edges strictly inside opaque paint."""
    a = img[:, :, 3]
    core = np.uint8(a >= 128)
    rim = core - cv2.erode(core, np.ones((3, 3), np.uint8))
    lum = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    interior = cv2.erode(np.uint8(a >= 205), np.ones((5, 5), np.uint8))
    ink = cv2.Canny(lum, 42, 96, L2gradient=True) & interior
    out = []
    sigma = max(.8, d*.0017)
    # Ignore RGB stored under transparency, even near a narrow cut line.
    weight = a.astype(np.float32) / 255.
    coverage = cv2.GaussianBlur(weight, (0, 0), sigma)
    light = cv2.GaussianBlur(weight * lum, (0, 0), sigma) / np.maximum(coverage, 1.e-6)
    for smooth, mask in ((coverage, rim), (light, ink)):
        xy = get_xy(mask)
        g = np.column_stack([at(cv2.Sobel(smooth, cv2.CV_32F, i, 1-i), xy) for i in (1, 0)])
        g /= np.maximum(1.e-5, np.linalg.norm(g, axis=1, keepdims=True))
        out.append((xy, g))
    return out


def matches(first, second, radius):
    """Pair nearby edges with similar direction AND polarity. Exclude butt joints."""
    a, na = first
    b, nb = second
    if not len(a) or not len(b):
        return np.empty((0, 2), np.int32), np.empty((0, 2), np.int32)
    dist, ix = cKDTree(b).query(a, k=8, distance_upper_bound=radius+.01)
    ix = np.minimum(ix, len(b)-1)
    agreement = np.einsum('ij,ikj->ik', na, nb[ix])
    good = (agreement >= .83) & np.isfinite(dist)
    keep = good.any(axis=1)
    return a[keep], b[ix[keep, good.argmax(axis=1)[keep]]]


def groups(points, shape, radius):
    """Join short interruptions in evidence, never expand the counted pixels."""
    if not len(points):
        return
    mask = np.zeros(shape, np.uint8)
    mask[points[:, 1], points[:, 0]] = 1
    _, labels = cv2.connectedComponents(cv2.dilate(mask, np.ones((2*radius+1,)*2, np.uint8)))
    ids = at(labels, points)
    order = np.argsort(ids)
    yield from np.split(order, np.flatnonzero(np.diff(ids[order]))+1)


def bounded_gaps(a, radius):
    """Empty pixels flanked by this same upper layer on two opposing sides."""
    core = np.uint8(a >= 195)
    out = np.zeros_like(core)
    k = np.ones((1, radius+1), np.uint8)
    for m, dst in ((core, out), (core.T, out.T)):
        dst |= cv2.dilate(m, k, anchor=(0, 0)) & cv2.dilate(m, k, anchor=(radius, 0))
    return (out > 0) & (a < 100)


class Pair:
    """One fixed upper layer A and a lower layer B translated relative to the stack."""
    def __init__(self, layers, upper, lower, box, d, shift, canvas):
        self.upper, self.lower, self.box, self.d = upper, lower, box, d
        self.a, self.b = (np.asarray(l.crop(box)) for l in (upper, lower))
        self.aa, self.ba = self.a[:, :, 3], self.b[:, :, 3]
        self.ta = transmission((l for l in layers if l.idx > upper.idx), box)
        self.tb = transmission((l for l in layers if l.idx > lower.idx), box)
        # Off-canvas paint is not an observable contribution.
        x, y, u, v = intersect(box, canvas)
        self.tb[:y-box[1]] = self.tb[v-box[1]:] = 0
        self.tb[:, :x-box[0]] = self.tb[:, u-box[0]:] = 0
        self.under = np.asarray(render((l for l in layers if l.idx < lower.idx), box))
        self.moves = [ZERO] + [(u*shift, v*shift) for u in (-1, 0, 1) for v in (-1, 0, 1) if u or v]
        self.shift = shift
        self.events = []

    def add(self, kind, xy, lower_xy, strength, extra=None, preferred=None):
        """Test actual contribution: B-on minus B-off at the very same pose."""
        h, w = self.aa.shape
        safe = ((lower_xy >= self.shift) & (lower_xy < [w-self.shift, h-self.shift])).all(1)
        xy, lower_xy = xy[safe], lower_xy[safe]
        if len(xy) < 3:
            return
        rgb = at(self.b, lower_xy)[:, :3].astype(np.float32)
        alpha = at(self.ba, lower_xy) / 255.
        values = []
        for delta in self.moves:
            dest = lower_xy + delta
            contrast = np.max(np.abs(rgb-at(self.under, dest)), axis=1)
            values.append(alpha * at(self.tb, dest) * contrast)
        # Count only samples changing at least one visible channel by >= 8/255.
        changed = np.stack(values) >= 8
        counts = changed.sum(1)
        newly = (changed & ~changed[0]).sum(1)
        best = 1 + int(np.argmax((counts + newly)[1:]))
        if preferred is not None and preferred != ZERO:
            best = self.moves.index(preferred)
        if max(counts[0], counts[best]) < max(3, len(xy)*.12):
            return
        # Two already visible parallel edges are not evidence of a buried duplicate.
        if kind in ('contour', 'ink', 'notch_shift') and newly[best] < max(4, len(xy)*.18):
            return
        if kind == 'notch' and counts[0] < max(3, len(xy)*.2):
            return
        if kind in ('contour', 'ink'):
            strength *= .6 + .4 * newly[best]/len(xy)
        origin = np.array(self.box[:2])
        points = xy + origin
        box = cv2.boundingRect(points.astype(np.int32))
        x, y, w, h = box
        self.events.append(dict(kind=kind, upper=self.upper.idx, lower=self.lower.idx,
                                box=[x, y, x+w, y+h], samples=len(xy),
                                visible_rest=int(counts[0]), visible_shift=int(counts[best]),
                                newly_visible=int(newly[best]),
                                shift=list(self.moves[best]), priority=round(float(strength), 3),
                                points=points, **(extra or {})))

    def aligned(self):
        d = self.d
        radius = max(1.6, d*.005)
        ae, ai = edge_samples(self.a, d)
        be, bi = edge_samples(self.b, d)
        for kind, u, v, r in [('contour', ae, be, radius), ('ink', ai, bi, 1.45)]:
            pa, pb = matches(u, v, r)
            diff = np.abs(at(self.a, pa)[:, :3].astype(np.int16) - at(self.b, pb)[:, :3]).max(1)
            ok = at(self.ta, pa) > .45
            if kind == 'ink':
                ok &= diff < 32
            pa, pb, diff = pa[ok], pb[ok], diff[ok]
            for ids in groups(pa, self.aa.shape, max(2, round(d*.004))):
                x, y = pa[ids], pb[ids]
                span = np.ptp(x, axis=0).max()
                if len(x) < max(9, d*.032) or span < d*.022:
                    continue
                # Disallow isolated crossings, even if dense in one tiny patch.
                if len(x) < .46*span:
                    continue
                similar = float((diff[ids] < 40).mean())
                distance = float(np.median(np.linalg.norm(x-y, axis=1)))
                score = (.55 + .45*similar) * min(1., len(x)/(.16*d)) * (1-.35*distance/r)
                self.add(kind, x, y, score, {'similar_rgb_fraction': round(similar, 3),
                                             'median_distance_px': round(distance, 2)})

    def fragments(self):
        # Small disconnected lower components following the upper antialias fringe.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(self.ba > 0))
        if n < 3:
            return
        small = stats[:, 4] <= max(48, (.016*self.d)**2)
        small[0] = False
        band = cv2.morphologyEx(np.uint8(self.aa > 125), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        p = get_xy(small[labels] & (band > 0) & (self.ta > .5))
        for ids in groups(p, self.aa.shape, max(3, round(self.d*.008))):
            xy = p[ids]
            components = len(np.unique(at(labels, xy)))
            if components >= 4 and len(xy) >= max(10, .024*self.d):
                self.add('fragments', xy, xy, min(1., components/16), {'components': components})

    def notches(self):
        # A tiny island of B can poke out between two prongs of A even when the
        # shapes/ink are quite different. Keep rest and simulated reveals distinct.
        d = self.d
        gaps = bounded_gaps(self.aa, max(5, round(.105*d))) & (self.ta > .5)
        if not gaps.any():
            return
        h, w = gaps.shape
        uncovered = (1-self.aa.astype(np.float32)/255.) / 255.
        for dx, dy in self.moves:
            a = cv2.warpAffine(self.ba, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_NEAREST)
            exposed = a.astype(np.float32) * uncovered
            n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(exposed > .12))
            for k in range(1, n):
                x, y, u, v, area = map(int, stats[k])
                if area < max(6, (.005*d)**2) or not .012*d < max(u, v) < .26*d:
                    continue
                if min(x, y, w-x-u, h-y-v) <= self.shift:
                    continue
                sl = np.s_[y:y+v, x:x+u]
                m = labels[sl] == k
                if (m & gaps[sl]).sum() < .38*area or (m & (a[sl] >= 140)).sum() < .18*area:
                    continue
                # A uniform backing plate filling the whole notch is not a tuft.
                edge = cv2.morphologyEx(np.uint8(a[max(0,y-1):y+v+1, x-1:x+u+1]>=128),
                                        cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
                if (m & gaps[sl] & (edge > 0)).sum() < max(3, .07*max(u, v)):
                    continue
                dest = get_xy(m) + [x, y]
                mass = float(exposed[sl][m].sum())
                static = not dx and not dy
                # Larger regions may just be intentional backing between locks.
                score = (.95 if static else .45) * min(1., mass/(.00014*d*d), .10*d/max(u, v))
                self.add('notch' if static else 'notch_shift', dest, dest-[dx, dy], score,
                         {'exposed_alpha_px': round(mass, 2)}, (dx, dy))

    def run(self):
        if self.ba.max() < 8 or self.aa.max() < 128:
            return []
        self.aligned()
        self.fragments()
        self.notches()
        # Several shifts can expose the same tip. Prefer the direct PSD observation.
        result = []
        for ev in sorted(self.events, key=lambda e: (e['kind']=='notch_shift', -e['priority'])):
            if ev['kind'] == 'notch_shift' and any(
                    old['kind'].startswith('notch') and valid(intersect(pad(old['box'], self.shift), ev['box']))
                    for old in result):
                continue
            result.append(ev)
        return result


def analyze(psd, pattern=None, face_width=None, shift=None):
    canvas, stack, warnings = load(psd)
    selected = [l for l in stack if re.search(pattern or HAIR, l.name, re.I)
                and (pattern or not re.search(EXCLUDE, l.name, re.I))]
    d, source = scale_for(stack, selected, face_width)
    shift = shift or max(4, round(d*.02))
    if len(selected) < 2:
        warnings.append('Fewer than two candidate layers: no pairs scanned. Check layer names or pass --layers.')
    if source.startswith('estimated'):
        warnings.append('No face layer identified. Verify scale_px or set --face-width.')
    events, pairs = [], []
    for lower, upper in combinations(selected, 2):
        region = intersect(pad(lower.box, 2*shift), pad(upper.box, 2*shift))
        if not valid(region):
            continue
        pair = Pair(stack, upper, lower, region, d, shift, canvas)
        hits = pair.run()
        pairs.append(dict(upper=upper.idx, lower=lower.idx, hits=len(hits)))
        events.extend(hits)
        del pair
    events.sort(key=lambda e: -e['priority'])
    for i, ev in enumerate(events, 1):
        ev['id'] = i
    return stack, dict(psd=str(psd), canvas=list(canvas[2:]), advisory_only=True, warnings=warnings,
                       scale_px=d, scale_source=source, shift_px=shift, layers={l.idx:l.name for l in stack},
                       selected=[l.idx for l in selected], pairs=pairs, candidates=events)


def center(ev):
    x, y, r, b = ev['box']
    return np.array([(x+r)//2, (y+b)//2])


def review_groups(report):
    """Co-located evidence on the same layer pair shares one review crop."""
    d = report['scale_px']
    rows = []
    for ev in report['candidates']:
        for row in rows:
            a = row[0]
            if (a['upper'], a['lower']) != (ev['upper'], ev['lower']):
                continue
            if np.linalg.norm(center(a)-center(ev)) < .115*d:
                row.append(ev)
                break
        else:
            rows.append([ev])

    def order(row):
        kinds = {ev['kind'] for ev in row}
        # Prioritize broken AA traces and long, newly revealed, inked contours.
        bonus = .15 * (len(kinds)-1) + .12 * ('fragments' in kinds)
        if 'ink' in kinds and any(e['kind']=='contour' and e['newly_visible'] > .15*d for e in row):
            bonus += .25
        return row[0]['priority'] + bonus
    return sorted(rows, key=order, reverse=True)


def font(size):
    for name in ('msyh.ttc', 'NotoSansCJK-Regular.ttc', 'PingFang.ttc'):
        try:
            return ImageFont.truetype(name, size), True
        except OSError:
            pass
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size), False
    except OSError:
        return ImageFont.load_default(), False


TILE = 258
HEADER = 35
WIDTH = (TILE+3)*6
DARK = (18, 30, 45)
GOLD = (255, 206, 106)
KINDS = dict(contour='同向轮廓', ink='内部线稿', fragments='断续残线', notch='发缝露尖', notch_shift='位移后露尖')


def sheet(nrows):
    im = Image.new('RGB', (WIDTH, HEADER+(TILE+HEADER)*nrows), DARK)
    draw = ImageDraw.Draw(im)
    f, cn = font(18)
    titles = (['A   上层单独', 'B   下层单独', '证据位置  /  洋红', '静止合成', '仅平移 B', '隐藏 B 对照'] if cn else
              ['A   upper', 'B   lower', 'Evidence in pink', 'Rest', 'Shift B only', 'B off'])
    for i, t in enumerate(titles):
        draw.text((i*(TILE+3)+10, 5), t, font=f, fill='white')
    return im


def paint_row(im, y, idx, stack, row, d):
    first = row[0]
    layers = {l.idx:l for l in stack}
    a, b = layers[first['upper']], layers[first['lower']]
    # Choose the stress pose exposing the most matched points; store its event id.
    probe = max(row, key=lambda e: e['newly_visible'])
    delta = tuple(probe['shift'])
    # Always mark material in rest coordinates, even when several different
    # translations exposed islands within one crop. Event boxes retain pose xy.
    pts = np.vstack([ev['points'] - ev['shift'] if ev['kind']=='notch_shift' else ev['points'] for ev in row])
    cx, cy = ((pts.min(0)+pts.max(0))//2).tolist()
    margin = max(int(.075*d), max(abs(v) for v in delta)+3)
    half = max(32, int(.157*d), int(np.ptp(pts, axis=0).max()/2 + margin))
    box = (cx-half, cy-half, cx+half, cy+half)
    rest = render(stack, box)
    marked = np.asarray(rest, dtype=np.float32) * .68
    mask = np.zeros((2*half, 2*half), np.uint8)
    mask[pts[:, 1]-box[1], pts[:, 0]-box[0]] = 1
    radius = int(half/86)
    mark = cv2.dilate(mask, np.ones((2*radius+1,)*2, np.uint8))
    marked[mark > 0] = (255, 50, 156)
    panels = [render([a], box), render([b], box), Image.fromarray(marked.astype(np.uint8)), rest,
              render(stack, box, b, delta), render((l for l in stack if l is not b), box)]
    for i, panel in enumerate(panels):
        filt = Image.Resampling.NEAREST if panel.width < TILE else Image.Resampling.LANCZOS
        im.paste(panel.resize((TILE, TILE), filt), (i*(TILE+3), y+HEADER))
    f, cn = font(17)
    def name(layer):
        return layer.name if cn else layer.name.encode('ascii', 'ignore').decode() or f'#{layer.idx}'
    kinds = dict.fromkeys(e['kind'] for e in row)
    code = ' + '.join(KINDS[k] if cn else k for k in kinds)
    txt = f'#{idx:02}    {code}      A: {name(a)}     B: {name(b)}      xy ({cx}, {cy})      B {delta} px'
    ImageDraw.Draw(im).text((10, y+5), txt, font=f, fill=GOLD)
    return dict(row=idx, events=[ev['id'] for ev in row], shift_event=probe['id'], crop=list(box))


def overview(stack, report, out):
    """A second line visible in one isolated layer isn't necessarily a duplicate."""
    hair = [l for l in reversed(stack) if l.idx in report['selected']]
    if not hair:
        return
    bounds = np.array([l.box for l in hair])
    box = (*bounds[:, :2].min(axis=0).tolist(), *bounds[:, 2:].max(axis=0).tolist())
    box = pad(box, max(3, report['scale_px']//25))
    side = 510
    cols = min(3, len(hair)+1)
    rows = (len(hair)+cols)//cols
    im = Image.new('RGB', (cols*side, rows*(side+HEADER)), DARK)
    draw = ImageDraw.Draw(im)
    f, cn = font(18)
    for i, layer in enumerate([None]+hair):
        x, y = (i % cols)*side, (i//cols)*(side+HEADER)
        text = '静止合成' if cn else 'Rest'
        if layer is not None:
            title = layer.name if cn else layer.name.encode('ascii', 'ignore').decode()
            text = f'#{layer.idx}   {title}'
        draw.text((x+10, y+5), text, fill=GOLD, font=f)
        tile = render(stack if layer is None else [layer], box)
        tile.thumbnail((side-3, side), Image.Resampling.LANCZOS)
        im.paste(tile, (x+(side-tile.width)//2, y+HEADER+(side-tile.height)//2))
    im.save(out/'layers.png')


def save_review(stack, report, out):
    out.mkdir(parents=True, exist_ok=True)
    overview(stack, report, out)
    rows = review_groups(report)
    d = report['scale_px']
    report['review'] = []
    for start in range(0, len(rows), 4):
        page = rows[start:start+4]
        name = 'review.png' if start == 0 else f'review_{start//4+1:02}.png'
        im = sheet(len(page))
        for i, row in enumerate(page):
            item = paint_row(im, HEADER+i*(TILE+HEADER), start+i+1, stack, row, d)
            report['review'].append(dict(page=name, **item))
        im.save(out/name)
    events = [{k: v for k, v in e.items() if k != 'points'} for e in report['candidates']]
    text = json.dumps(dict(report, candidates=events), ensure_ascii=False, indent=2)
    (out/'report.json').write_text(text, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--psd', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New review directory')
    parser.add_argument('--layers', help='Override hair name detection with a case-insensitive regex')
    parser.add_argument('--face-width', type=int, help='Override head scale in native pixels')
    parser.add_argument('--shift', type=int, help='Per-axis stress distance in pixels (default: 2%% of face width)')
    args = parser.parse_args()
    if any(n is not None and n <= 0 for n in (args.face_width, args.shift)):
        parser.error('Scale and shift must be positive')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Use a new output directory to avoid stale review sheets')
    stack, report = analyze(args.psd, args.layers, args.face_width, args.shift)
    save_review(stack, report, args.out)
    for note in report['warnings']:
        print('NOTE:', note)
    print(f"Advisory: {len(report['selected'])} layers, {len(report['pairs'])} pairs, "
          f"{len(report['review'])} review crops. See {args.out/'report.json'}")


if __name__ == '__main__':
    main()
