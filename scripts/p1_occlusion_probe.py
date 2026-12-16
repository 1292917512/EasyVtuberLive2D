"""Objective unmarked separation and offset-reveal plates for P1 rear-hair, neckline, torso and limb review.

Never guesses pixel ownership, never paints heuristic dots and never auto-approves layers.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from p1_core_ops import alpha_bbox
from psd_packager import composite_ps, read_psd_layers, validate_manifest

REAR_HAIR = {'back_hair', 'ponytail', 'ponytail_R', 'ponytail_L'}
BASE_TORSO = {'body', 'shirt'}
OUTER_GARMENT = {'collar', 'coat_back', 'coat_flap_R', 'coat_flap_L'}
ISOLATED_PARTS = {'collar', 'arm_R', 'arm_L', 'leg_R', 'leg_L'}
LIMBS_LOWER = {'arm_R', 'arm_L', 'skirt', 'leg_R', 'leg_L'}
ORNAMENT = {'pendant', 'ribbon', 'ornament'}
ALL_BODY = BASE_TORSO | OUTER_GARMENT | LIMBS_LOWER | {'neck'}


def on_color(image: np.ndarray, background: tuple[int, int, int] = (36, 178, 146)) -> Image.Image:
    im = Image.fromarray(image)
    plate = Image.new('RGB', im.size, background)
    plate.paste(im, mask=im.getchannel('A'))
    return plate


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _union_box(boxes: list[list[int] | None]) -> list[int] | None:
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    return [
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        max(b[2] for b in valid),
        max(b[3] for b in valid),
    ]


def inspect(psd: Path, manifest: Path, orig: Path, out: Path) -> dict:
    meta = json.loads(manifest.read_text(encoding='utf-8-sig'))
    layers, wh = read_psd_layers(str(psd))
    errors = validate_manifest(meta, layers)
    if errors or list(wh) != meta['canvas']:
        raise ValueError(errors or 'canvas mismatch')
    w, h = wh
    with Image.open(orig) as im:
        if im.size != (w, h) or 'A' not in im.getbands():
            raise ValueError('Use the same normalized RGBA P0 canvas as P1; do not stretch or guess alignment')
        source = np.asarray(im.convert('RGBA'))

    roles = {m['name']: m['role'] for m in meta['layers']}
    tracked = REAR_HAIR | ALL_BODY | ORNAMENT | {'face_base'}
    boxes_by_role: dict[str, list[int] | None] = {}
    for l in layers:
        r = roles[l.name]
        if r in tracked:
            bb = alpha_bbox(l.rgba, thr=16)
            boxes_by_role[r] = _union_box([boxes_by_role.get(r), bb])

    torso = boxes_by_role.get('shirt') or boxes_by_role.get('body')
    if not torso or not any(boxes_by_role.get(r) for r in REAR_HAIR):
        raise ValueError('Requires at least one rear hair layer (back_hair/ponytail) and a shirt/body layer')

    out.mkdir(parents=True, exist_ok=True)
    face = boxes_by_role.get('face_base') or torso
    unit = max(32, face[2] - face[0])
    shift = max(2, round(0.13 * unit))
    arm_out_dx = max(2, round(0.08 * unit))
    pad = max(shift, round(0.45 * unit))

    body_extent = _union_box([boxes_by_role.get(r) for r in ALL_BODY | ORNAMENT]) or torso
    x0 = max(0, body_extent[0] - pad)
    y0 = max(0, body_extent[1] - shift)
    x1 = min(w, body_extent[2] + pad)
    y1 = min(h, body_extent[3] + min(pad, round(0.25 * unit)))
    roi = np.s_[y0:y1, x0:x1]
    sub = [replace(l, rgba=l.rgba[roi]) for l in layers]

    # 01: Full-canvas rear hair + ponytail(s), unmodified resolution from crown to lowest tip
    rear_vis = {l.name: (l.visible and roles[l.name] in REAR_HAIR) for l in layers}
    rear_full = composite_ps(layers, visible_overrides=rear_vis)
    on_color(rear_full).save(out / '01_rear_hair_only.png')

    # 02: Normalized P0 reference over the exact same body ROI
    on_color(source[roi]).save(out / '02_p0_roi.png')

    def render_sub(keep: set[str], role_offsets: dict[str, tuple[int, int]] | None = None) -> np.ndarray:
        vis = {l.name: (l.visible and roles[l.name] in keep) for l in sub}
        offs = {}
        if role_offsets:
            for l in sub:
                r = roles[l.name]
                if r in role_offsets:
                    offs[l.name] = role_offsets[r]
        return composite_ps(sub, visible_overrides=vis, offsets=offs)

    # 03: Pure base torso (`body`/`shirt`) with collar, ornaments, coat flaps, arms and skirt removed
    on_color(render_sub(BASE_TORSO)).save(out / '03_base_torso_backing.png')

    # 04: Spatially separated collar + arms + legs (exposes collar window, shoulder caps and upper thighs)
    on_color(render_sub(ISOLATED_PARTS)).save(out / '04_collar_and_limbs_only.png')

    # 05: Assembled body without hair or movable ornaments
    on_color(render_sub(ALL_BODY)).save(out / '05_body_no_hair_or_ornament.png')

    # 06 & 07: Counter-offset reveal plates (rear hair vs torso/ornaments/outward arms)
    for direction, stem in ((-1, '06_offset_reveal_left'), (1, '07_offset_reveal_right')):
        left = x0 - direction * shift
        moved_rear = Image.fromarray(rear_full).crop((left, y0, left + (x1 - x0), y1))
        fg_offsets: dict[str, tuple[int, int]] = {r: (-direction * shift, 0) for r in ORNAMENT}
        fg_offsets['arm_R'] = (-arm_out_dx, 0)
        fg_offsets['arm_L'] = (arm_out_dx, 0)
        if boxes_by_role.get('leg_R') or boxes_by_role.get('leg_L'):
            fg_offsets['skirt'] = (0, -max(2, shift // 3))
        over = Image.fromarray(render_sub(ALL_BODY | ORNAMENT, role_offsets=fg_offsets))
        on_color(np.asarray(Image.alpha_composite(moved_rear, over))).save(out / f'{stem}.png')

    present_roles = sorted({roles[l.name] for l in layers if l.visible and (l.rgba[..., 3] > 16).any()})
    plates = {
        'rear_hair_only': '01_rear_hair_only.png',
        'p0_roi': '02_p0_roi.png',
        'base_torso_backing': '03_base_torso_backing.png',
        'collar_and_limbs_only': '04_collar_and_limbs_only.png',
        'body_no_hair_or_ornament': '05_body_no_hair_or_ornament.png',
        'offset_reveal_left': '06_offset_reveal_left.png',
        'offset_reveal_right': '07_offset_reveal_right.png',
    }
    report = {
        'psd_sha256': digest(psd),
        'manifest_sha256': digest(manifest),
        'p0_sha256': digest(orig),
        'crop_xyxy': [x0, y0, x1, y1],
        'shift_px': shift,
        'arm_outward_dx_px': arm_out_dx,
        'present_roles': present_roles,
        'plates': plates,
        'review_required': True,
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('psd', 'manifest', 'orig', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    print(json.dumps(inspect(**vars(parser.parse_args())), indent=2))
