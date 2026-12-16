"""Apply Agent-reviewed ownership, material descriptions, optional job skips and layer ordering to the normalized canvas. No network."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from p1_parse_color_id import COLOR_ID_PALETTE, load_rgba, save_rgba, render_color_id_overlay, compute_scene_plan
from facial_geometry import sha

SKIPPABLE_JOBS = {
    'w1_neck', 'w1_ears', 'w1_ponytail',
    'w1_collar', 'w1_ribbon', 'w1_pendant',
    'w1_arm_R', 'w1_arm_L', 'w1_coat_flap', 'w1_skirt', 'w1_leg',
    'w1_front_hair', 'w1_side_hair_R', 'w1_side_hair_L',
}

ALL_JOB_TAGS = {
    'w1_hair_m0', 'w1_face_base', 'w1_neck', 'w1_ears', 'w1_ponytail', 'w1_back_hair',
    'w1_body', 'w1_shirt', 'w1_collar', 'w1_ribbon', 'w1_pendant',
    'w1_arm_R', 'w1_arm_L', 'w1_coat_flap', 'w1_skirt', 'w1_leg',
    'w1_front_hair', 'w1_side_hair_R', 'w1_side_hair_L',
    'w2_mouth_closed', 'w2_mouth_upper', 'w2_mouth_lower', 'w2_mouth_inner',
    *(f'w2_brow_{s}' for s in 'RL'),
    *(f'w2_eye_{s}_{k}' for s in 'RL' for k in ('white', 'iris', 'upper', 'hook', 'lower', 'closed', 'smile')),
}

REORDERABLE_ROLES = {
    'ponytail', 'ponytail_R', 'ponytail_L', 'ear_R', 'ear_L',
    'leg_R', 'leg_L', 'skirt', 'shirt', 'body', 'neck', 'collar',
    'ribbon', 'pendant', 'arm_R', 'arm_L', 'coat_flap_R', 'coat_flap_L',
}

LABELABLE_ROLES = REORDERABLE_ROLES | {'front_hair', 'side_hair_R', 'side_hair_L', 'back_hair'}

ALLOWED_KEYS = {
    'input_sha256', 'canvas_wh', 'reviewed', 'replace', 'transbrow',
    'masks', 'masks_sha256',
    'skip_jobs', 'part_prompts', 'part_notes', 'place_below',
    'layer_labels', 'selected_candidates',
    'collar_y', 'eyeliner_hook_split', 'back_hair_crop',
}


def _check_acyclic_order(edges: dict) -> None:
    visiting, visited = set(), set()

    def dfs(u: str) -> None:
        if u in visiting:
            raise ValueError(f'cycle in place_below involving {u!r}')
        if u in visited or u not in edges:
            return
        visiting.add(u)
        dfs(edges[u])
        visiting.remove(u)
        visited.add(u)

    for node in edges:
        dfs(node)


def apply(work: Path, cfg: dict, base_dir: Path | None = None) -> dict:
    path = work / 'scene_plan.json'
    plan = json.loads(path.read_text('utf8'))
    art = load_rgba(plan['paths']['orig_normalized'])
    if cfg.get('input_sha256') != plan['input_sha256'] or cfg.get('canvas_wh') != plan['canvas_wh']:
        raise ValueError('stale ownership')
    if cfg.get('reviewed') is not True:
        raise ValueError('review ownership first')
    if sha(Path(plan['paths']['orig_normalized'])) != plan.get('orig_sha256'):
        raise ValueError('changed normalized art')
    unknown = set(cfg) - ALLOWED_KEYS
    if unknown:
        raise ValueError(f'unknown ownership option: {sorted(unknown)}')

    skip_raw = cfg.get('skip_jobs', [])
    if not isinstance(skip_raw, list) or any(not isinstance(x, str) for x in skip_raw):
        raise ValueError('skip_jobs must be a list of job tag strings')
    bad_skip = sorted(set(skip_raw) - SKIPPABLE_JOBS)
    if bad_skip:
        raise ValueError(f'job(s) cannot be skipped via skip_jobs: {bad_skip}; skippable={sorted(SKIPPABLE_JOBS)}')
    if 'w1_front_hair' in skip_raw and not ({'w1_side_hair_R', 'w1_side_hair_L'} <= set(skip_raw)):
        raise ValueError('w1_front_hair can only be skipped (reusing M0 directly) when both w1_side_hair_R and w1_side_hair_L are also skipped')

    collar_y_val = cfg.get('collar_y')
    if collar_y_val is not None:
        if isinstance(collar_y_val, bool) or not isinstance(collar_y_val, (int, float)):
            raise ValueError('collar_y must be a numeric canvas Y coordinate')
        collar_y_val = float(collar_y_val)
        if not (0.0 < collar_y_val < float(plan['canvas_wh'][1])):
            raise ValueError(f'collar_y={collar_y_val} outside canvas height {plan["canvas_wh"][1]}')

    hook_split_val = cfg.get('eyeliner_hook_split')
    if hook_split_val is not None and not isinstance(hook_split_val, bool):
        raise ValueError('eyeliner_hook_split must be boolean')

    bh_crop_val = cfg.get('back_hair_crop', 'auto')
    if bh_crop_val not in ('auto', 'head', 'full'):
        raise ValueError("back_hair_crop must be one of ('auto', 'head', 'full')")

    part_prompts_raw = cfg.get('part_prompts', {})
    if not isinstance(part_prompts_raw, dict):
        raise ValueError('part_prompts must be an object mapping job_tag -> prompt string')
    part_prompts = {}
    for k, v in part_prompts_raw.items():
        if k not in ALL_JOB_TAGS:
            raise ValueError(f'unknown job_tag in part_prompts: {k!r}')
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f'part_prompts[{k!r}] must be a non-empty string')
        part_prompts[k] = v.strip()

    part_notes_raw = cfg.get('part_notes', {})
    if not isinstance(part_notes_raw, dict):
        raise ValueError('part_notes must be an object mapping job_tag -> note string')
    part_notes = {}
    for k, v in part_notes_raw.items():
        if k not in ALL_JOB_TAGS:
            raise ValueError(f'unknown job_tag in part_notes: {k!r}')
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f'part_notes[{k!r}] must be a non-empty string')
        part_notes[k] = v.strip()

    place_below_raw = cfg.get('place_below', {})
    if not isinstance(place_below_raw, dict):
        raise ValueError('place_below must be an object mapping mover_role -> target_role')
    place_below = {}
    for mover, target in place_below_raw.items():
        if mover not in REORDERABLE_ROLES or target not in REORDERABLE_ROLES or mover == target:
            raise ValueError(f'invalid place_below {mover!r} -> {target!r}; allowed roles={sorted(REORDERABLE_ROLES)}')
        place_below[mover] = target
    _check_acyclic_order(place_below)

    labels_raw = cfg.get('layer_labels', {})
    if not isinstance(labels_raw, dict):
        raise ValueError('layer_labels must be an object mapping role -> PSD layer name')
    layer_labels = {}
    for role, lbl in labels_raw.items():
        if role not in LABELABLE_ROLES:
            raise ValueError(f'layer_labels role {role!r} not in {sorted(LABELABLE_ROLES)}')
        if not isinstance(lbl, str) or not lbl.strip() or any(ch in lbl for ch in ('/', '\\', '\0')):
            raise ValueError(f'invalid layer label for {role!r}')
        layer_labels[role] = lbl.strip()
    if len(set(layer_labels.values())) != len(layer_labels):
        raise ValueError('duplicate target names in layer_labels')

    cands_raw = cfg.get('selected_candidates', {})
    if not isinstance(cands_raw, dict):
        raise ValueError('selected_candidates must be an object mapping job_tag -> candidate PNG path')
    selected_candidates = {}
    for k, fn in cands_raw.items():
        if k not in ALL_JOB_TAGS:
            raise ValueError(f'unknown job_tag in selected_candidates: {k!r}')
        if not isinstance(fn, str) or not fn.strip():
            raise ValueError(f'selected_candidates[{k!r}] must be a path string')
        p_cand = Path(fn)
        if not p_cand.is_absolute() and base_dir is not None and (base_dir / p_cand).is_file():
            p_cand = base_dir / p_cand
        if not p_cand.is_file():
            raise ValueError(f'selected_candidates[{k!r}] file not found: {fn}')
        selected_candidates[k] = str(p_cand.resolve())

    mpath = Path(plan['paths']['masks_npz'])
    fg = art[..., 3] > 24
    with np.load(mpath) as z:
        m = {k: z[k].astype(bool) for k in COLOR_ID_PALETTE if k in z}
    if 'masks' in cfg:
        source = Path(cfg['masks'])
        if not source.is_absolute() and base_dir is not None and (base_dir / source).is_file():
            source = base_dir / source
        if sha(source) != cfg['masks_sha256']:
            raise ValueError('mask checksum mismatch')
        with np.load(source) as z:
            for k in m:
                if k not in z:
                    raise ValueError('missing ownership ' + k)
                m[k] = z[k].astype(bool)
                if m[k].shape != fg.shape or (m[k] & ~fg).any():
                    raise ValueError('outside silhouette: ' + k)
    for role, fn in cfg.get('replace', {}).items():
        if role not in m:
            raise ValueError('unknown role ' + role)
        p_rep = Path(fn)
        if not p_rep.is_absolute() and base_dir is not None and (base_dir / p_rep).is_file():
            p_rep = base_dir / p_rep
        with Image.open(p_rep) as image:
            if 'A' not in image.getbands():
                raise ValueError('replacement needs an explicit alpha mask')
        a = load_rgba(str(p_rep))[..., 3]
        if a.shape != fg.shape:
            raise ValueError('canvas mismatch')
        m[role] = (a > 128) & fg
    for role in ('eye', 'face', 'mouth'):
        if not m[role].any():
            raise ValueError('missing reference ' + role)

    plan.update(compute_scene_plan(art, m, plan['normalization'], plan['tier']))
    if not all(m['eye_' + s].any() for s in 'RL'):
        raise ValueError('missing eye')
    if 'transbrow' in cfg:
        if not isinstance(cfg['transbrow'], bool):
            raise ValueError('transbrow must be boolean')
        plan['transbrow_recommended'] = cfg['transbrow']

    # Clean up any legacy garment-specific flags and record declarative Agent decisions
    plan.pop('separate_collar_skin', None)
    plan.pop('arms_behind_shirt', None)
    plan['skip_jobs'] = list(dict.fromkeys(skip_raw))
    plan['part_prompts'] = part_prompts
    plan['part_notes'] = part_notes
    plan['place_below'] = place_below
    plan['layer_labels'] = layer_labels
    plan['selected_candidates'] = selected_candidates
    if collar_y_val is not None:
        plan['collar_y'] = round(collar_y_val, 2)
    else:
        plan.pop('collar_y', None)
    if hook_split_val is not None:
        plan['eyeliner_hook_split'] = hook_split_val
    else:
        plan.pop('eyeliner_hook_split', None)
    plan['back_hair_crop'] = bh_crop_val
    plan['ownership_reviewed'] = True

    if not (work / 'initial_plan.json').exists():
        (work / 'initial_plan.json').write_bytes(path.read_bytes())
        (work / 'initial_masks.npz').write_bytes(mpath.read_bytes())
    np.savez_compressed(mpath, **{k: v.astype('uint8') for k, v in m.items()})
    plan['ownership_sha256'] = sha(mpath)
    save_rgba(plan['paths']['overlay_preview'], render_color_id_overlay(art, m))
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), 'utf8')
    return plan


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('config', type=Path)
    a = p.parse_args()
    print(apply(a.work, json.loads(a.config.read_text('utf8')), base_dir=a.config.resolve().parent)['macro_boxes_16x9'])
