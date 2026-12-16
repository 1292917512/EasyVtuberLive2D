# -*- coding: utf-8 -*-
"""High-Concurrency DAG Wave Pipeline for Live2D P1 Layer Decomposition (`p1_pipeline.py`, v9.3).

Executes portrait/bust (`head`) or waist-up/full-body (`fullbody`) decomposition using v9.3 standards:
  * Wave 0  : 1-call Color-ID semantic segmentation & automatic 16:9 macro box / tilt `gamma` planning
              (used for coordinate anchors & QC only — never feeds Color-ID torn fragments to NB3!).
  * Wave 1a : Parallel unmodified-master structural parts (`M0` complete front-hair assembly, shadow-clean
              `FaceBase` with convex forehead dome & ear removal, `16:9` relit `Neck` extending past V-tip,
              4-piece neckline sandwich `Body/Shirt + FrontCollar + Ornament`, inner-concave `BackHair`,
              optional `Ears`, `Ponytail`, and full-body limbs/garments).
  * Wave 1b : Parallel second-hop hair split from verified `M0` alone -> `FrontBangs` (full continuous crown
              dome/part/ahoge/inner cheek wisps) + `SideHairR` & `SideHairL` (uninked 35-50px crown-underlap
              root tongue, 0 duplicate inner cheek hooks, warm translucent tip protection).
  * Wave 2  : Parallel 16:9 macro facial features (`EyeWhite`, full elliptical `Iris`, 3-way `C+` decoupled
              `UpperLash + OuterCornerHook + LowerLash`, dual-reference zero-`restroke` native `Brow`,
              contract-routed `EyeClosed / EyeSmile / MouthClosed`, and native brush `MouthUpper / MouthLower /
              MouthInner` cels passed directly to P3 `.moc3` atlas).
  * Wave 3  : Zero-API smooth fields (`BlushR/L`, `HairShadow`, `LowerEyelidMask`), PSD + Manifest packaging,
              and P1.5 256-state simple-point topological edge refinement + separated-state QC gates.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from contract_dispatch import route_line_contract
from nb3_runner import NB3Job, NB3Runner, load_rgba, macro_crop, macro_place, save_rgba, snap_box_aspect
from feature_guard import hair_guard
from p1_core_ops import (
    align_photometric_stack,
    alpha_bbox,
    bbox_of,
    build_safe_skin_mask,
    clean_soft,
    disk,
    fit_smooth_alpha_field,
    keep_single_main_component,
    pm_over,
    project_alpha_on_known_bg,
    r_safe_for,
    split_lr_by_line,
)
from p1_parse_color_id import _nearest_aspect_for_canvas, run_semantic_parse
from p15_edges import refine_package, lower_strip
from p1_qc_gate import check_single_layer
from psd_packager import PSDLayer, encode_mouth_mask_sqrt, write_package


# ============================================================================
# v9.3 Production Prompt Contract Blocks (cfbd9fb2 Standard)
# ============================================================================
HAIR_LOCK = (
    "Output ONE lossless RGBA PNG with true 8-bit alpha. Outside the requested hair alpha is zero. "
    "No checkerboard, solid background, matte, cast shadow, border or label. "
    "Preserve the exact framing, scale, pixel coordinates and blank margins of the supplied image. "
    "Do not crop, zoom, rotate or recenter."
)
HAIR_COMMON = (
    "Edit this illustration in place. Trace each visible ink stroke down from its root to its own point "
    "and back up from that point. Preserve the original cel colors, exact line weight, little split ends "
    "and open transparent wedges between tips. Erase only superimposed brow and lash strokes and foreign cast shadows, "
    "restoring the hair underneath. Keep the natural soft warm translucent hue of the hair tips, never solid pieces of skin. "
    "Remove all face, eyes, ears including animal ears, person, clothing, rear hair and background."
)

BF_LOCK = (
    "CANVAS LOCK — edit image 1 in place. Keep its exact {aspect} frame, margins, camera, orientation, visible landmarks, "
    "scale and pixel coordinates. No crop, zoom, translation, rotation, recentering or new composition. "
    "Use the same cel shading, palette, line weight and local detail. Preserve visible contours of the REQUESTED material, "
    "not holes left by occluders. Return just one registered Live2D layer."
)
BF_RGBA = (
    "Output one lossless native RGBA PNG with a true 8-bit alpha channel. Outside this layer alpha is exactly zero. "
    "Keep clean antialiasing only where appropriate. No painted backdrop, transparency grid, text, guides, other islands, "
    "frame, halo or drop shadow. No contact sheet."
)

FEAT_LOCK = (
    "[CANVAS LOCK / 16:9] 保留参考画布四边留白、原比例和位置。坐标均为整张微距图左上(0,0)右下(1000,1000)，向右向下为正；"
    "数值只作定位，不得画点、字、参考线。禁止居中、补对侧、旋转、裁切、拼图或放大。只交一个图层。"
)
FEAT_RGBA = (
    "只输出目标笔触本色，原生无损 RGBA PNG；其余像素 alpha=0。抗锯齿用真实覆盖率，半透明边的 RGB 仍是笔触颜色；"
    "禁预混白色、黑色、发色或肤色。无背景、光晕、贴纸白边、格子、投影。"
)


def _describe_hair_shade(hair_rgb: Sequence[float]) -> Tuple[str, str]:
    """Derive generic color descriptor and inner-concave nape shadow hue from calibrated hair RGB."""
    r, g, b = [float(v) for v in hair_rgb[:3]]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum >= 195.0:
        return "pale light-toned", "cool lavender-grey nape shadow"
    if r - b >= 35.0 and lum >= 95.0:
        return "warm-toned", "warm amber-brown inner nape shadow"
    if b - r >= 18.0 or lum < 85.0:
        return "deep dark-toned", "deep indigo-charcoal inner nape shadow"
    return "original character-colored", "muted darker local inner nape shadow"


def _norm1000_pt(x_px: float, y_px: float, box: Sequence[int]) -> Tuple[int, int]:
    bw = max(1.0, float(box[2] - box[0]))
    bh = max(1.0, float(box[3] - box[1]))
    nx = int(np.clip(round((x_px - box[0]) * 1000.0 / bw), 0, 1000))
    ny = int(np.clip(round((y_px - box[1]) * 1000.0 / bh), 0, 1000))
    return (nx, ny)


def _norm1000_box(sub_bb: Sequence[int], box: Sequence[int]) -> List[int]:
    p0 = _norm1000_pt(sub_bb[0], sub_bb[1], box)
    p1 = _norm1000_pt(sub_bb[2], sub_bb[3], box)
    return [p0[0], p0[1], p1[0], p1[1]]


def _cands_for(quality: str, is_heavy: bool = False) -> int:
    if quality == "eco":
        return 1
    if quality == "balanced":
        return 2 if is_heavy else 1
    return 3 if is_heavy else 2


def _keep_regions(rgba: np.ndarray, keep_mask: np.ndarray, dilate_px: int = 3) -> np.ndarray:
    out = rgba.copy()
    m = cv2.dilate((np.asarray(keep_mask) > 0).astype(np.uint8), disk(dilate_px)).astype(bool)
    out[~m] = 0
    return out


def _prepare_part_crop(
    rgba_masked: np.ndarray,
    roi_bbox: Sequence[int],
    work_dir: str,
    tag: str,
    aspect: Optional[str] = None,
    pad: int = 28,
    target_long_edge: int = 1360,
) -> Tuple[str, List[int], str]:
    H, W = rgba_masked.shape[:2]
    if aspect is None:
        bw, bh = max(1, roi_bbox[2] - roi_bbox[0]), max(1, roi_bbox[3] - roi_bbox[1])
        aspect = _nearest_aspect_for_canvas(bw, bh)
    box = snap_box_aspect(roi_bbox, aspect=aspect, pad=pad, min_short_px=120, canvas_wh=(W, H), keep_inside=False)
    crop = macro_crop(rgba_masked, box, aspect=aspect, target_long_edge=target_long_edge)
    in_path = os.path.join(work_dir, f"{tag}_in.png")
    save_rgba(in_path, crop)
    return in_path, box, aspect


def _pick_best_candidate_with_path(
    cand_paths: Sequence[str],
    box: Sequence[int],
    canvas_wh: Tuple[int, int],
    orig_rgba: np.ndarray,
    visible_ref_mask: np.ndarray,
    role: str,
    max_cc: int = 1,
    palette: Optional[Dict] = None,
    forbid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """Score NB3 candidates by micro-gate pass status + visible photometric MSE + cross-layer intrusion penalty."""
    best_rgba = None
    best_path = None
    best_score = (1, 1e12)
    orig_for_gate = orig_rgba if role == "back_hair" else None
    ref_denom = max(64.0, float(visible_ref_mask.sum()))
    for p in cand_paths:
        placed = macro_place(load_rgba(p), box, canvas_wh)
        placed = keep_single_main_component(placed, max_components=max_cc)
        gate = check_single_layer(placed, role=role, max_cc=max_cc, palette=palette, original=orig_for_gate)
        vis = visible_ref_mask & (placed[..., 3] >= 200) & (orig_rgba[..., 3] >= 200)
        if int(vis.sum()) >= 32:
            diff = (placed[..., :3].astype(np.float32) - orig_rgba[..., :3].astype(np.float32))[vis]
            mse = float((diff * diff).mean())
        else:
            mse = 500.0 if (placed[..., 3] > 32).any() else 1e9
        if forbid_mask is not None:
            intrude_px = int(((placed[..., 3] >= 96) & forbid_mask).sum())
            mse += 900.0 * (intrude_px / ref_denom)
        score = (0 if gate["pass"] else 1, mse)
        if score < best_score:
            best_score = score
            best_rgba = placed
            best_path = p
    if best_rgba is None:
        return np.zeros((canvas_wh[1], canvas_wh[0], 4), np.uint8), None
    return best_rgba, best_path


def _pick_best_candidate(
    cand_paths: Sequence[str],
    box: Sequence[int],
    canvas_wh: Tuple[int, int],
    orig_rgba: np.ndarray,
    visible_ref_mask: np.ndarray,
    role: str,
    max_cc: int = 1,
    palette: Optional[Dict] = None,
    forbid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    rgba, _ = _pick_best_candidate_with_path(
        cand_paths, box, canvas_wh, orig_rgba, visible_ref_mask, role,
        max_cc=max_cc, palette=palette, forbid_mask=forbid_mask,
    )
    return rgba


def _measure_brow_quality(brow_rgba: np.ndarray, skin_rgb: Sequence[float]) -> Dict:
    bb = alpha_bbox(brow_rgba, thr=16)
    if not bb:
        return {"fwhm_px": 0.0, "p90_contrast": 0.0, "valid": False}
    crop = brow_rgba[bb[1]:bb[3], bb[0]:bb[2]]
    contrast = np.linalg.norm(crop[..., :3].astype(np.float64) - np.asarray(skin_rgb, np.float64)[None, None, :3], axis=2) * (
        crop[..., 3].astype(np.float64) / 255.0
    )
    ct = contrast.max(axis=0)
    ink = (contrast >= 0.5 * np.maximum(ct, 1.0)).sum(axis=0)
    w = len(ink)
    mid_slice = ink[int(0.28 * w):max(int(0.28 * w) + 1, int(0.72 * w))]
    fwhm = float(np.median(mid_slice)) if len(mid_slice) else 0.0
    p90 = float(np.quantile(ct, 0.90)) if len(ct) else 0.0
    return {"fwhm_px": round(fwhm, 3), "p90_contrast": round(p90, 3), "valid": bool(fwhm >= 1.0 and p90 >= 12.0)}


HAIR_JOB_TAGS = {
    "w1_hair_m0", "w1_ponytail", "w1_back_hair",
    "w1_front_hair", "w1_side_hair_R", "w1_side_hair_L",
}


def _apply_plan_prompt_overrides(jobs: List[NB3Job], plan: Dict) -> None:
    """Apply declarative Agent prompt replacements (`part_prompts`) and local notes (`part_notes`)."""
    part_prompts = plan.get("part_prompts") or {}
    part_notes = plan.get("part_notes") or {}
    if not part_prompts and not part_notes:
        return
    for job in jobs:
        if job.tag in part_prompts:
            custom = str(part_prompts[job.tag]).strip()
            if custom.startswith(("CANVAS LOCK", "Output ONE lossless RGBA", "[CANVAS LOCK")):
                job.prompt = custom
            elif job.tag in HAIR_JOB_TAGS:
                job.prompt = f"{HAIR_LOCK} {custom}"
            elif job.tag.startswith("w2_"):
                job.prompt = "\n".join([FEAT_LOCK, custom, FEAT_RGBA])
            else:
                job.prompt = f"{BF_LOCK.format(aspect=job.aspect)} {custom} {BF_RGBA}"
        if job.tag in part_notes:
            note = str(part_notes[job.tag]).strip()
            if job.prompt.endswith(BF_RGBA):
                job.prompt = job.prompt[:-len(BF_RGBA)].rstrip() + f" Additional artwork-specific constraint: {note} {BF_RGBA}"
            elif job.prompt.endswith(FEAT_RGBA):
                job.prompt = job.prompt[:-len(FEAT_RGBA)].rstrip("\n") + f"\n补充原画约束：{note}\n{FEAT_RGBA}"
            else:
                job.prompt = job.prompt.rstrip() + f" Additional artwork-specific constraint: {note}"


def _route_candidates_or_raise(
    cand_paths: Sequence[str],
    box: Sequence[int],
    canvas_wh: Tuple[int, int],
    face_base: np.ndarray,
    anchor_mask: np.ndarray,
    role: str,
    side_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict]:
    last_info: Dict = {"ok": False, "reason": "no candidates"}
    fallback_pair: Optional[Tuple[np.ndarray, Dict]] = None
    for p in cand_paths:
        placed = macro_place(load_rgba(p), box, canvas_wh)
        line, info = route_line_contract(placed, face_base, anchor_mask, role=role, contract="auto", box=box)
        info = dict(info, selected_path=p)
        last_info = info
        if line is not None:
            if side_mask is not None:
                line = line.copy()
                line[~side_mask] = 0
            line = keep_single_main_component(line)
            if info.get("ok"):
                return line, info
            if fallback_pair is None and (line[..., 3] > 24).any():
                fallback_pair = (line, info)
    if fallback_pair is not None:
        line, info = fallback_pair
        info = dict(info, review_warning="bbox_near_limit_manual_check_required")
        return line, info
    raise ValueError(f"{role} contract routing failed across {len(cand_paths)} candidate(s): {last_info}")


# ============================================================================
# Main Concurrent Pipeline Runner (v9.3)
# ============================================================================
def run_p1_pipeline(
    input_image: str,
    out_dir: str,
    tag: str,
    tier: str = "head",
    quality: str = "balanced",
    concurrency: int = 5,
    short_edge: int = 4096,
    backend: Optional[str] = None,
    only_roles: Optional[List[str]] = None,
    eyeliner_hook_split: bool = True,
    model: Optional[str] = None,
    stop_after: Optional[str] = None,
    m0_candidate: Optional[str] = None,
) -> Dict:
    t_start = time.time()
    work_dir = os.path.join(out_dir, "work")
    nb3_dir = os.path.join(out_dir, "nb3_cache")
    os.makedirs(work_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Wave 0: Semantic Color-ID Parse & Scene Plan (1 NB3 call, cached)
    # ------------------------------------------------------------------
    plan_path = os.path.join(work_dir, "scene_plan.json")
    if os.path.exists(plan_path) and os.path.exists(os.path.join(work_dir, "color_id_masks.npz")):
        plan = json.load(open(plan_path, encoding="utf-8"))
        from pathlib import Path
        import hashlib
        if (plan.get("tier") != tier or plan.get("target_short_edge") != short_edge or
                plan.get("input_sha256") != hashlib.sha256(Path(input_image).read_bytes()).hexdigest()):
            raise ValueError("Source, tier or resolution changed, or unversioned scene plan. Use a NEW output directory.")
    elif only_roles:
        raise ValueError("--only requires an existing matching scene plan")
    else:
        plan = run_semantic_parse(
            input_image=input_image,
            work_dir=work_dir,
            tier=tier,
            target_short_edge=short_edge,
            backend=backend,
            model=model,
        )

    from pathlib import Path
    from facial_geometry import sha
    if plan.get("ownership_reviewed") is not True or plan.get("ownership_sha256") != sha(Path(plan["paths"]["masks_npz"])):
        raise ValueError("W1/W2 blocked: inspect Color-ID and run review_plan.py with a reviewed profile")
    if plan.get("orig_sha256") != sha(Path(plan["paths"]["orig_normalized"])):
        raise ValueError("normalized artwork changed")

    orig = load_rgba(plan["paths"]["orig_normalized"])
    H, W = orig.shape[:2]
    rs = r_safe_for(W, H)
    img_sz = "4K" if short_edge >= 2048 else "2K"
    part_long_edge = 4096 if short_edge >= 2048 else 1360
    macro_long_edge = 2720 if short_edge >= 2048 else 1360

    masks_npz = np.load(plan["paths"]["masks_npz"])
    M: Dict[str, np.ndarray] = {k: masks_npz[k].astype(bool) for k in masks_npz.files}
    hair_guard(M)
    palette = {
        "skin_rgb": np.array(plan["palette"]["skin_rgb"], np.float32),
        "hair_rgb": np.array(plan["palette"]["hair_rgb"], np.float32),
    }
    hair_color_desc, nape_shade_desc = _describe_hair_shade(palette["hair_rgb"])
    gamma = float(plan["head_tilt_deg"])
    face_cx = float(plan["face_center_x"])
    face_bb = plan["face_bbox"]
    face_h = max(64.0, float(face_bb[3] - face_bb[1]))
    mboxes = plan["macro_boxes_16x9"]

    runner = NB3Runner(cache_dir=nb3_dir, backend=backend, model=model)
    skip_set = set(plan.get("skip_jobs") or [])
    if plan.get("eyeliner_hook_split") is not None:
        eyeliner_hook_split = bool(eyeliner_hook_split) and bool(plan["eyeliner_hook_split"])
    selected_overrides: Dict[str, str] = dict(plan.get("selected_candidates") or {})
    place_below: Dict[str, str] = dict(plan.get("place_below") or {})
    layer_labels: Dict[str, str] = dict(plan.get("layer_labels") or {})
    diagnostics = {
        "stage": "v9.3_unmodified_master_two_step_hair_and_native_features",
        "review_required": True,
        "references": {},
        "brows": {},
        "candidates": {},
    }

    def _pick_job(
        job_tag: str,
        cands: Sequence[str],
        box: Sequence[int],
        ref_mask: np.ndarray,
        role: str,
        max_cc: int = 1,
        pal: Optional[Dict] = None,
        forbid_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if job_tag in selected_overrides:
            ov = os.path.abspath(selected_overrides[job_tag])
            if not os.path.isfile(ov):
                raise FileNotFoundError(f"selected_candidates[{job_tag!r}] not found: {ov}")
            pool = [ov]
        else:
            pool = list(cands)
        rgba, best_p = _pick_best_candidate_with_path(
            pool, box, (W, H), orig, ref_mask, role, max_cc=max_cc, palette=pal, forbid_mask=forbid_mask
        )
        diagnostics["candidates"][job_tag] = {
            "all": list(cands),
            "selected": best_p,
            "explicit_override": (job_tag in selected_overrides),
        }
        return rgba

    def _route_job(
        job_tag: str,
        cands: Sequence[str],
        box: Sequence[int],
        fbase: np.ndarray,
        anchor_mask: np.ndarray,
        role: str,
        side_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict]:
        if job_tag in selected_overrides:
            ov = os.path.abspath(selected_overrides[job_tag])
            if not os.path.isfile(ov):
                raise FileNotFoundError(f"selected_candidates[{job_tag!r}] not found: {ov}")
            pool = [ov]
        else:
            pool = list(cands)
        line, info = _route_candidates_or_raise(pool, box, (W, H), fbase, anchor_mask, role, side_mask=side_mask)
        diagnostics["candidates"][job_tag] = {
            "all": list(cands),
            "selected": info.get("selected_path"),
            "explicit_override": (job_tag in selected_overrides),
        }
        return line, info

    only_set = set(only_roles) if only_roles else None
    if only_set and "w1_face_base" in only_set and stop_after != "wave1a":
        raise ValueError("FaceBase changes the macro inputs; use --stop-after wave1a first or run a normal cached pass.")

    # ------------------------------------------------------------------
    # Wave 1a: Unmodified-Master Structural Layers + First-Hop Hair M0
    # ------------------------------------------------------------------
    w1a_jobs: List[NB3Job] = []
    w1_boxes: Dict[str, List[int]] = {}

    full_bb = bbox_of(orig[..., 3] > 16) or [0, 0, W, H]
    head_union = M["front_hair"] | M["side_hair"] | M["back_hair"] | M["face"] | M["ear"] | M["neck"]
    head_bb = bbox_of(head_union) or [0, 0, W, min(H, W)]
    front_side_bb = list(bbox_of(M["front_hair"] | M["side_hair"]) or head_bb)
    all_hair_bb = bbox_of(M["front_hair"] | M["side_hair"] | M["back_hair"])
    if all_hair_bb:
        front_side_bb[1] = min(front_side_bb[1], all_hair_bb[1])

    # 1a. Complete Front-Hair Assembly M0 (unmodified master input, English top lock, warm tip protection)
    p_m0_in, box_hair_fs, asp_hair_fs = _prepare_part_crop(
        orig, front_side_bb, work_dir, "w1_hair_m0", aspect="1:1", pad=32, target_long_edge=part_long_edge
    )
    w1_boxes["hair_m0"] = box_hair_fs
    w1_boxes["front_hair"] = box_hair_fs
    w1_boxes["side_hair"] = box_hair_fs
    w1a_jobs.append(NB3Job(
        tag="w1_hair_m0",
        prompt=(
            f"{HAIR_LOCK} Isolate the entire {hair_color_desc} FRONT hair as one finished cel: "
            "the unbroken continuous upper crown dome across the top of the head, center or side part, ahoge if present, "
            "all forehead bangs and short inner cheek wisps near the eyes, and on EACH side the ear-front hanging side locks "
            "down to their lowest tips. The center face area below the fringe is empty. "
            "Keep any small hair clip attached to the front bangs in this assembly; exclude animal/human ears, ponytails, "
            f"ribbons, rear hair behind the ears/shoulders, face, neck and clothing. {HAIR_COMMON}"
        ),
        images=[p_m0_in],
        aspect=asp_hair_fs,
        image_size=img_sz,
        num_candidates=_cands_for(quality, is_heavy=True),
        contract="raw",
    ))

    # 1b. Shadow-Clean Bare FaceBase (unmodified master input — NO face_seed_clean pre-painted blob!)
    p_face_in, box_face, asp_face = _prepare_part_crop(
        orig, head_bb, work_dir, "w1_face_base", aspect="1:1", pad=24, target_long_edge=part_long_edge
    )
    w1_boxes["face_base"] = box_face
    w1a_jobs.append(NB3Job(
        tag="w1_face_base",
        prompt=(
            f"{BF_LOCK.format(aspect=asp_face)} "
            "FACE BASE ONLY. Imagine all hair lifted completely off the face and ALL ears (both human ears and animal cat/fox ears) "
            "completely removed. Restore the whole continuous forehead, temples and smooth lateral cheek edges behind the bangs and side locks. "
            "The top of the forehead is one gently convex, full skin dome inside the original cranium, comfortably above the highest brow, "
            "NEVER a U-shaped bite, V-notch, flat horizontal cut, spikes or a trace around individual hair locks. "
            "Keep the original jaw, chin tip, cheek width and any tiny original nose-tip mark or facial beauty mole at their exact source positions. "
            "Continue the original dark jaw stroke as one smooth uninterrupted arc, with ZERO human ear silhouettes protruding on either side. "
            "Everything beyond the jaw, including the neck skin under the chin, is fully transparent. "
            "REMOVE all hair, human ears, animal ears, headphones, accessories, eyelids, lashes, eye sockets, irises, eyes, brows, mouth, lip highlights, neck and clothing. "
            "RELIGHT ONLY the face as if lit frontally by a broad diffuse source: replace all shadows cast by bangs and side hair on the forehead, "
            "brow ridge, outer eye corners, temples and cheeks with the same clean softly lit skin as adjacent clear areas. "
            f"CHEEKS: remove rosy blush and cosmetic cheek highlights so adjacent unflushed skin continues smoothly across both cheeks. {BF_RGBA}"
        ),
        images=[p_face_in],
        aspect=asp_face,
        image_size=img_sz,
        num_candidates=_cands_for(quality, is_heavy=False),
        contract="raw",
    ))

    # 1c. Continuous Relit Neck Column (16:9 unmodified crop, extending behind jaw AND past V-tip under collar)
    box_jnc = mboxes["jaw_neck_collar"]
    p_neck_in = os.path.join(work_dir, "w1_neck_in.png")
    save_rgba(p_neck_in, macro_crop(orig, box_jnc, aspect="16:9", target_long_edge=macro_long_edge))
    w1_boxes["neck"] = box_jnc
    jnc_h = max(1, box_jnc[3] - box_jnc[1])
    jaw_norm_y = int(np.clip(round((face_bb[3] - box_jnc[1]) * 100.0 / jnc_h), 15, 75))
    neck_mask_bb = bbox_of(M["neck"])
    v_tip_norm_y = int(np.clip(round(((neck_mask_bb[3] if neck_mask_bb else face_bb[3]) - box_jnc[1]) * 100.0 / jnc_h), jaw_norm_y, 90))
    top_cap_pct = max(4, jaw_norm_y - 18)
    bot_lap_pct = min(96, max(jaw_norm_y + 34, v_tip_norm_y + 12))
    reserve_en = (
        f"Extend the upper neck cap smoothly upward to approximately {top_cap_pct}% from the top edge of this 16:9 frame "
        f"(well behind the jaw), and extend the broad lower overlap down to approximately {bot_lap_pct}% from the top edge "
        "(comfortably past the collar V-tip)."
    )
    if "w1_neck" not in skip_set:
        w1a_jobs.append(NB3Job(
            tag="w1_neck",
            prompt=(
                f"{BF_LOCK.format(aspect='16:9')} "
                "NECK ONLY. Reconstruct one continuous column of skin with the exposed clavicle plane. "
                "Match both original lateral neck contour lines and continue them smoothly upward behind the jaw to a rounded hidden cap "
                "(NO dark jaw outline stroke at the top). "
                f"{reserve_en} "
                "Continue the lower skin UNDER the front collar into a broad rounded, solid overlap. Do not trace a pointed V, "
                "leave scalloped edges or outline the hidden ends. Retain the two vertical side strokes and subtle original clavicle modeling. "
                "Relight the entire column with even soft frontal fill: no hard chin cast shadow, dark triangular stamp, nested shadow band, "
                "V-shaped dark line, transverse line or abrupt color step. "
                f"Remove head, chin, ears, hair, torso fabric, jewelry, ribbons, collar, headphones, scarves and background completely. No shoulders beyond the overlap. {BF_RGBA}"
            ),
            images=[p_neck_in],
            aspect="16:9",
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=True),
            contract="raw",
        ))

    # 1d. Ears (if detected and not skipped)
    has_ears = bool(M["ear"].any()) and ("w1_ears" not in skip_set)
    if has_ears:
        p_ear_in, box_ear, asp_ear = _prepare_part_crop(orig, bbox_of(M["ear"]) or head_bb, work_dir, "w1_ears", target_long_edge=part_long_edge)
        w1_boxes["ear"] = box_ear
        w1a_jobs.append(NB3Job(
            tag="w1_ears",
            prompt=(
                f"{BF_LOCK.format(aspect=asp_ear)} "
                "EARS ONLY. Isolate ONLY the left and right ears (animal ears or human ears as shown in the artwork) at their exact positions. "
                "Extend their occluded inner/lower ear roots naturally inward behind where hair or cheek overlapped them into clean closed shapes, "
                f"preserving all inner-ear fluff, shading and ink weight. Remove all head, face, hair, clips, neck and clothing. {BF_RGBA}"
            ),
            images=[p_ear_in],
            aspect=asp_ear,
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=False),
            contract="raw",
        ))

    # 1e. Ponytail / Twin-Tails (if detected and not skipped)
    has_ponytail = bool(M["ponytail"].any()) and ("w1_ponytail" not in skip_set)
    if has_ponytail:
        p_pt_in, box_pt, asp_pt = _prepare_part_crop(orig, bbox_of(M["ponytail"]) or full_bb, work_dir, "w1_ponytail", target_long_edge=part_long_edge)
        w1_boxes["ponytail"] = box_pt
        w1a_jobs.append(NB3Job(
            tag="w1_ponytail",
            prompt=(
                f"{HAIR_LOCK} Isolate ONLY the complete ponytail or twin ponytails from their roots all the way down to their feathered tips. "
                "Fixed front camera: imagine the head, shoulders, arms and sleeves moved forward and away; reconstruct smooth uninterrupted flowing "
                "ponytail strands straight through where shoulders or sleeves overlapped them, with ZERO sleeve-shaped cutouts or steps. "
                "Keep the central head, crown, bangs, ear-front side locks, face, ears and clothing completely empty (alpha=0)."
            ),
            images=[p_pt_in],
            aspect=asp_pt,
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=True),
            contract="raw",
        ))

    # 1f. Inner-Concave Rear Hair (fixed front camera, adaptive nape shadow hue; cross-shoulder uses full length)
    bh_raw_bb = bbox_of(M["back_hair"]) or head_bb
    is_long_back_hair = (tier == "fullbody") or (bh_raw_bb[3] > face_bb[3] + int(0.35 * face_h))
    bh_crop_mode = plan.get("back_hair_crop", "auto")
    use_full_bh_crop = True if bh_crop_mode == "full" else (False if bh_crop_mode == "head" else is_long_back_hair)
    bh_target_bb = full_bb if use_full_bh_crop else [
        max(0, head_bb[0] - 16),
        max(0, head_bb[1] + 4),
        min(W, head_bb[2] + 16),
        min(H, max(head_bb[3], bh_raw_bb[3] + 20)),
    ]
    bh_aspect = "2:3" if (use_full_bh_crop and H > int(1.2 * W)) else None
    p_bh_in, box_bh, asp_bh = _prepare_part_crop(
        orig, bh_target_bb, work_dir, "w1_back_hair", aspect=bh_aspect, target_long_edge=part_long_edge
    )
    w1_boxes["back_hair"] = box_bh
    w1a_jobs.append(NB3Job(
        tag="w1_back_hair",
        prompt=(
            f"{HAIR_LOCK} Isolate the complete rear hair as ONE finished cel behind the character. "
            "Fixed front camera: imagine the entire character, ears, front bangs, ear-front side locks and clothes moved forward and away; "
            f"we see ONLY the dark INNER concave surface of the {hair_color_desc} rear hair shaded in {nape_shade_desc}, "
            "NEVER a back-of-head view, NEVER an exterior crown highlight halo band or center part. "
            "Keep the area behind the face, neck and upper torso solid and continuous with zero holes or sleeve cutouts, "
            "tracing each visible rear tuft downward from its root and upward from its tip until the strands meet smoothly behind the shoulders/arms. "
            "CRITICAL EXCLUSION: Do NOT include front bangs, ear-front side locks hanging beside the cheeks/collar, ears, clips, face or clothing. "
            "No shoulder or sleeve steps, horizontal ledges or flat gray curtain fill. Leave all space below the original rear hair tips transparent."
        ),
        images=[p_bh_in],
        aspect=asp_bh,
        image_size=img_sz,
        num_candidates=_cands_for(quality, is_heavy=True),
        contract="raw",
    ))

    # 1g. Neckline & Torso Sandwich (`Body/Shirt` + optional `FrontCollar` + movable `Ribbon` + separate `Pendant`) & Full-Body Limbs
    has_ribbon = bool(M["ribbon"].any()) and ("w1_ribbon" not in skip_set)
    pendant_m = M.get("pendant", np.zeros((H, W), bool))
    has_pendant = bool(pendant_m.any()) and ("w1_pendant" not in skip_set)
    if tier == "head":
        garment_bb = bbox_of(M["shirt"] | M["ribbon"] | pendant_m) or box_jnc
        p_body_in, box_body, asp_body = _prepare_part_crop(orig, garment_bb, work_dir, "w1_body", target_long_edge=part_long_edge)
        w1_boxes["body"] = box_body
        w1a_jobs.append(NB3Job(
            tag="w1_body",
            prompt=(
                f"{BF_LOCK.format(aspect=asp_body)} "
                "BASE GARMENT ONLY. Remove the head, hair, ears, eyes, all skin of neck and upper chest, "
                "the two front-facing inner collar leaves touching the neck skin, and any movable chest bow, ribbon, tie, scarf or pendant ornament. "
                "Complete the covered shoulders, rear collar, inner facing, under-shirt and chest fabric. "
                "Paint a real continuous opaque shaded textile backing across the ENTIRE neckline interior, from the back rim through the V tip, "
                "and under both front collar pieces. Beneath any removed chest ornament reconstruct uninterrupted folds, vertical placket, "
                "cloth color and trim all the way through its former silhouette. "
                "ZERO empty hole, negative-space cutout, transparent pinhole, residual ornament shadow or floating fragment above the shoulders. "
                f"Preserve existing external shoulder/sleeve contour and original bottom crop. {BF_RGBA}"
            ),
            images=[p_body_in],
            aspect=asp_body,
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=False),
            contract="raw",
        ))
        if "w1_collar" not in skip_set:
            w1_boxes["collar"] = box_body
            w1a_jobs.append(NB3Job(
                tag="w1_collar",
                prompt=(
                    f"{BF_LOCK.format(aspect=asp_body)} "
                    "FRONT COLLAR ONLY. Keep precisely the front-facing collar folds/lapels that lie OVER the neck and clavicles. "
                    "Own the entire sharp original skin-facing neckline ink stroke once. Keep original fold tips, seam positions, border weight, piping and cloth shading. "
                    "Reconstruct continuous collar cloth underneath where any chest bow/pendant or side hair locks crossed it. "
                    "Include enough actual cloth on the torso-facing side of the stroke to hide the neck overlap down past the V junction. "
                    f"Preserve the open central skin window between the collar leaves as real transparency. No back collar ring, shirt torso, skin, hair or movable ornament. {BF_RGBA}"
                ),
                images=[p_body_in],
                aspect=asp_body,
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                contract="raw",
            ))
        if has_ribbon:
            p_orn_in, box_orn, asp_orn = _prepare_part_crop(orig, bbox_of(M["ribbon"]) or garment_bb, work_dir, "w1_ribbon", target_long_edge=part_long_edge)
            w1_boxes["ribbon"] = box_orn
            w1a_jobs.append(NB3Job(
                tag="w1_ribbon",
                prompt=(
                    f"{BF_LOCK.format(aspect=asp_orn)} "
                    "MOVABLE ORNAMENT ONLY. Isolate ONLY the movable chest bow, ribbon, tie, scarf or pendant necklace at the throat/chest. "
                    "Keep original suspension point, visible silhouette, seams, highlights, outline and exact size. "
                    "Complete any edges slightly hidden by hair tips into intact closed shapes. Preserve real air gaps between independent loops or tails "
                    f"as true transparency, never copying shirt cloth or skin seen behind them. No collar, skin, chest fabric, hair or drop shadow. {BF_RGBA}"
                ),
                images=[p_orn_in],
                aspect=asp_orn,
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                contract="raw",
            ))
        if has_pendant:
            p_pd_in, box_pd, asp_pd = _prepare_part_crop(orig, bbox_of(pendant_m) or garment_bb, work_dir, "w1_pendant", target_long_edge=part_long_edge)
            w1_boxes["pendant"] = box_pd
            w1a_jobs.append(NB3Job(
                tag="w1_pendant",
                prompt=(
                    f"{BF_LOCK.format(aspect=asp_pd)} "
                    "MOVABLE HANGING WIDGET / PENDANT ONLY. Isolate ONLY the separate hanging small body widget, pocket watch, charm, badge, tassel or pendant (including its suspension pin/ring and chain). "
                    "Keep original top suspension hook, crisp silhouette, highlights, outline and exact size; complete any edge slightly hidden by hair tips into an intact closed shape. "
                    f"Preserve real open gaps inside chains or loops as true transparency. Exclude neck ribbon/bow, collar, skin, underlying garment fabric, hair and drop shadow. {BF_RGBA}"
                ),
                images=[p_pd_in],
                aspect=asp_pd,
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                contract="raw",
            ))
    else:
        p_sh_in, bx_sh, asp_sh = _prepare_part_crop(orig, bbox_of(M["shirt"]) or full_bb, work_dir, "w1_shirt", target_long_edge=part_long_edge)
        w1_boxes["shirt"] = bx_sh
        w1a_jobs.append(NB3Job(
            tag="w1_shirt",
            prompt=(
                f"{BF_LOCK.format(aspect=asp_sh)} "
                "BASE UPPER GARMENT TORSO ONLY. Remove head, hair, ears, neck/chest skin, arms/sleeves, lower skirt/pants, "
                "the front-facing collar leaves touching the neck, and any movable chest bow/ribbon/pendant ornament. "
                "Paint a real continuous opaque shaded textile backing across the ENTIRE neckline interior through the V tip, "
                "reconstruct uninterrupted folds and placket beneath any removed chest ornament with ZERO pinholes or cutouts, "
                f"and extend shoulder/waist cloth cleanly behind arms and skirt waist. {BF_RGBA}"
            ),
            images=[p_sh_in],
            aspect=asp_sh,
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=True),
            contract="raw",
        ))
        if "w1_collar" not in skip_set:
            w1_boxes["collar"] = bx_sh
            w1a_jobs.append(NB3Job(
                tag="w1_collar",
                prompt=(
                    f"{BF_LOCK.format(aspect=asp_sh)} "
                    "FRONT COLLAR ONLY. Keep precisely the front-facing collar folds that lie OVER the neck and clavicles, "
                    "owning the sharp skin-facing neckline ink stroke once with sufficient cloth past the V junction to hide the neck overlap. "
                    f"Preserve the central exposed skin window as transparency. No rear collar, torso, sleeves, skin, hair or ornament. {BF_RGBA}"
                ),
                images=[p_sh_in],
                aspect=asp_sh,
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                contract="raw",
            ))
        if has_ribbon:
            p_rb_in, bx_rb, asp_rb = _prepare_part_crop(orig, bbox_of(M["ribbon"]) or bx_sh, work_dir, "w1_ribbon", target_long_edge=part_long_edge)
            w1_boxes["ribbon"] = bx_rb
            w1a_jobs.append(NB3Job(
                tag="w1_ribbon",
                prompt=(
                    f"{BF_LOCK.format(aspect=asp_rb)} "
                    "MOVABLE ORNAMENT ONLY. Isolate ONLY the movable chest bow, ribbon, tie, scarf or pendant ornament. "
                    "Complete hair-occluded edges into intact closed shapes and preserve real air gaps between loops/tails as true transparency. "
                    f"No collar, skin, shirt cloth, hair or drop shadow. {BF_RGBA}"
                ),
                images=[p_rb_in],
                aspect=asp_rb,
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                contract="raw",
            ))

        fb_limb_specs = []
        if M.get("arm", np.zeros((1, 1), bool)).any():
            for s, vdir in (("R", "VIEWER LEFT (character right)"), ("L", "VIEWER RIGHT (character left)")):
                am = M[f"arm_{s}"]
                if am.any():
                    fb_limb_specs.append((
                        f"arm_{s}", am,
                        f"SINGLE ARM ONLY on {vdir} (including sleeve, forearm and hand). Reconstruct a smooth rounded shoulder cap and any sleeve area hidden behind hair or coat flaps. Exclude torso, opposite arm, skirt and hair."
                    ))
        if M.get("coat", np.zeros((1, 1), bool)).any():
            fb_limb_specs.append((
                "coat_flap", M["coat"],
                "OUTER COAT FLAPS / CAPELET ONLY. Complete hidden upper attachment edges and reconstruct uninterrupted cloth beneath any removed hanging pocket-watch/charm/pendant widget with zero pinholes; exclude inner shirt torso, arms, skirt, skin, hair and movable pendant widgets."
            ))
        if M.get("skirt", np.zeros((1, 1), bool)).any():
            fb_limb_specs.append((
                "skirt", M["skirt"],
                "LOWER SKIRT / SHORTS ONLY. Reconstruct continuous pleats and waist top hidden beneath upper shirt hem, hands, hair tips or any hanging waist charm/pendant widget with zero cutouts. Exclude shirt, arms, legs, hair and movable pendant widgets."
            ))
        if M.get("leg", np.zeros((1, 1), bool)).any():
            fb_limb_specs.append((
                "leg", M["leg"],
                "BOTH LEGS ONLY. Extend upper thighs smoothly upward ~80-100px behind the skirt hem with clean skin/stocking shading and zero baked skirt cast shadow; keep the gap between left and right legs transparent."
            ))
        for fb_key, own_m, en_desc in fb_limb_specs:
            if f"w1_{fb_key}" in skip_set:
                continue
            p_in, bx, asp = _prepare_part_crop(orig, bbox_of(own_m) or full_bb, work_dir, f"w1_{fb_key}", target_long_edge=part_long_edge)
            w1_boxes[fb_key] = bx
            w1a_jobs.append(NB3Job(
                tag=f"w1_{fb_key}",
                prompt=f"{BF_LOCK.format(aspect=asp)} {en_desc} {BF_RGBA}",
                images=[p_in],
                aspect=asp,
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=(fb_key == "skirt")),
                contract="raw",
            ))
        if has_pendant:
            p_pd_in, bx_pd, asp_pd = _prepare_part_crop(orig, bbox_of(pendant_m) or bx_sh, work_dir, "w1_pendant", target_long_edge=part_long_edge)
            w1_boxes["pendant"] = bx_pd
            w1a_jobs.append(NB3Job(
                tag="w1_pendant",
                prompt=(
                    f"{BF_LOCK.format(aspect=asp_pd)} "
                    "MOVABLE HANGING WIDGET / PENDANT ONLY. Isolate ONLY the separate hanging small body widget, pocket watch, charm, badge, tassel or waist/chest pendant (including its top suspension pin/ring and chain). "
                    "Complete any hair-occluded edge into an intact closed shape and preserve real open gaps inside chains or loops as true transparency. "
                    f"Exclude neck bow/ribbon, collar, coat, shirt, skirt, skin, hair and drop shadow. {BF_RGBA}"
                ),
                images=[p_pd_in],
                aspect=asp_pd,
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                contract="raw",
            ))

    _apply_plan_prompt_overrides(w1a_jobs, plan)
    w1b_tags = {"w1_front_hair", "w1_side_hair_R", "w1_side_hair_L"} - skip_set
    w2_expected = {"w2_mouth_closed", "w2_mouth_upper", "w2_mouth_lower", "w2_mouth_inner"}
    for s in "RL":
        w2_expected.add(f"w2_brow_{s}")
        w2_expected.update(f"w2_eye_{s}_{k}" for k in ("white", "iris", "upper", "lower", "closed", "smile"))
        if eyeliner_hook_split:
            w2_expected.add(f"w2_eye_{s}_hook")
    allowed = {j.tag for j in w1a_jobs} | w1b_tags | w2_expected
    if only_set and (only_set - allowed):
        raise ValueError("unknown jobs: " + str(only_set - allowed))

    w1a_only = (only_set & {j.tag for j in w1a_jobs}) if only_set else None
    w1a_out = runner.generate_batch(w1a_jobs, concurrency=concurrency, only=w1a_only)

    # ------------------------------------------------------------------
    # Wave 1b: Second-Hop Front/Side Hair Split from Verified M0 Assembly Alone
    # ------------------------------------------------------------------
    m0_explicit = m0_candidate or selected_overrides.get("w1_hair_m0")
    if m0_explicit:
        if not os.path.isfile(m0_explicit):
            raise FileNotFoundError(f"Explicit M0 candidate not found: {m0_explicit}")
        m0_ref_path = os.path.abspath(m0_explicit)
        m0_placed = macro_place(load_rgba(m0_ref_path), w1_boxes["hair_m0"], (W, H))
    else:
        m0_placed, m0_best_path = _pick_best_candidate_with_path(
            w1a_out["w1_hair_m0"],
            w1_boxes["hair_m0"],
            (W, H),
            orig,
            (M["front_hair"] | M["side_hair"]) & (~M["brow"]),
            "front_hair",
            palette=palette,
        )
        m0_ref_path = m0_best_path or w1a_out["w1_hair_m0"][0]
    diagnostics["candidates"]["w1_hair_m0"] = {
        "all": list(w1a_out["w1_hair_m0"]),
        "selected": m0_ref_path,
        "explicit_override": bool(m0_explicit),
    }

    m0_crop_rgba = load_rgba(m0_ref_path)
    m0_a = m0_crop_rgba[..., 3:4].astype(np.float32) / 255.0
    m0_rgb = m0_crop_rgba[..., :3].astype(np.float32)
    m0_dark = np.clip(m0_rgb * m0_a + np.array([24.0, 24.0, 28.0], np.float32) * (1.0 - m0_a), 0, 255).astype(np.uint8)
    m0_teal = np.clip(m0_rgb * m0_a + np.array([36.0, 178.0, 146.0], np.float32) * (1.0 - m0_a), 0, 255).astype(np.uint8)
    m0_dual = np.concatenate([np.hstack([m0_dark, m0_teal]), np.full((m0_crop_rgba.shape[0], m0_crop_rgba.shape[1] * 2, 1), 255, np.uint8)], axis=-1)
    m0_review_path = os.path.join(work_dir, "w1_hair_m0_review.png")
    m0_canvas_path = os.path.join(work_dir, "w1_hair_m0_selected_canvas.png")
    save_rgba(m0_review_path, m0_dual)
    save_rgba(m0_canvas_path, m0_placed)
    diagnostics["m0"] = {
        "candidates": list(w1a_out["w1_hair_m0"]),
        "selected": m0_ref_path,
        "explicit_override": bool(m0_candidate),
        "review_preview": m0_review_path,
        "selected_canvas": m0_canvas_path,
    }
    if stop_after == "wave1a":
        return {
            "status": "STOPPED_AFTER_WAVE1A",
            "m0_selected": m0_ref_path,
            "m0_candidates": list(w1a_out["w1_hair_m0"]),
            "m0_review_preview": m0_review_path,
            "m0_selected_canvas": m0_canvas_path,
            "wave1a_tags": [j.tag for j in w1a_jobs],
            "elapsed_sec": round(time.time() - t_start, 2),
            "next_step": (
                "Inspect m0_review_preview (left dark / right chroma teal) and m0_candidates. "
                "If M0 needs redraw, run with `--only w1_hair_m0 --stop-after wave1a`; "
                "once approved, re-run without `--stop-after` (optionally `--m0-candidate <png>`) to hit Wave 1a cache and continue Wave 1b/Wave 2/P1.5."
            ),
        }

    w1b_jobs: List[NB3Job] = []
    if "w1_front_hair" not in skip_set:
        w1b_jobs.append(NB3Job(
            tag="w1_front_hair",
            prompt=(
                f"{HAIR_LOCK} Keep ONLY the upper {hair_color_desc} crown cap and central forehead bangs from this front-hair assembly: "
                "the crown owns the entire continuous upper arc from temple to temple as one solid connected cap beneath the part "
                "(no slit or pinhole), including any ahoge, all forehead fringe strands, all short inner cheek wisps near the eyes, "
                "and any single hair clip on the bangs. Completely erase on BOTH sides the outer hanging ear-front side locks from temple/eye level all the way down. "
                f"{HAIR_COMMON}"
            ),
            images=[m0_ref_path],
            aspect=asp_hair_fs,
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=False),
            contract="raw",
        ))
    if "w1_side_hair_R" not in skip_set:
        w1b_jobs.append(NB3Job(
            tag="w1_side_hair_R",
            prompt=(
                f"{HAIR_LOCK} Isolate just ONE {hair_color_desc} side lock on the VIEWER LEFT: the outer hanging ear-front side bundle only. "
                "The opposite (viewer right) half stays completely empty. Start at the left temple and follow the long outer bundle ONLY; "
                "its inner face-facing edge is one long uninterrupted curve past the eye and cheek. "
                "No short inward spikes or duplicate lines: all short cheek hooks and forehead wedges belong to the removed bangs. "
                "Continue its upper root upward 35 to 50 pixels underneath the solid crown as a rounded opaque tongue of plain local hair color, "
                "with NO ink stroke on the hidden upper end, stopping well short of the center part. "
                f"Remove the whole top cap, ahoge, forehead fringe, opposite lock and any hair clips (restore pure hair beneath any clip). {HAIR_COMMON}"
            ),
            images=[m0_ref_path],
            aspect=asp_hair_fs,
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=True),
            contract="raw",
        ))
    if "w1_side_hair_L" not in skip_set:
        w1b_jobs.append(NB3Job(
            tag="w1_side_hair_L",
            prompt=(
                f"{HAIR_LOCK} Isolate just ONE {hair_color_desc} side lock on the VIEWER RIGHT: the outer hanging ear-front side bundle only. "
                "The opposite (viewer left) half stays completely empty. Start at the right temple and follow the long outer bundle ONLY; "
                "its inner face-facing edge is one long uninterrupted curve past the eye and cheek. "
                "No short inward spikes or duplicate lines: all short cheek hooks and forehead wedges belong to the removed bangs. "
                "Continue its upper root upward 35 to 50 pixels underneath the solid crown as a rounded opaque tongue of plain local hair color, "
                "with NO ink stroke on the hidden upper end, stopping well short of the center part. "
                f"Remove the whole top cap, ahoge, forehead fringe, opposite lock and any hair clips (restore pure hair beneath any clip). {HAIR_COMMON}"
            ),
            images=[m0_ref_path],
            aspect=asp_hair_fs,
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=True),
            contract="raw",
        ))
    _apply_plan_prompt_overrides(w1b_jobs, plan)
    w1b_only = (only_set & w1b_tags) if only_set else None
    w1b_out = runner.generate_batch(w1b_jobs, concurrency=concurrency, only=w1b_only) if w1b_jobs else {}
    w1_out = {**w1a_out, **w1b_out}

    # Reconstruct Wave 1 layers (NEVER stack M0 beneath F/R/L; when both side hairs & w1_front_hair are skipped, M0 is FrontBangs directly)
    if "w1_front_hair" in w1_out:
        front_hair = _pick_job(
            "w1_front_hair", w1_out["w1_front_hair"], w1_boxes["front_hair"], M["front_hair"] & (~M["brow"]), "front_hair", pal=palette
        )
    else:
        front_hair = keep_single_main_component(m0_placed.copy())

    face_cy = 0.5 * (face_bb[1] + face_bb[3])
    half_dummy = np.full((H, W, 4), 255, np.uint8)
    half_R_rgba, half_L_rgba = split_lr_by_line(half_dummy, (face_cx, face_cy), tilt_deg=gamma, gap_px=4.0)
    side_half_mask = {"R": half_R_rgba[..., 3] > 0, "L": half_L_rgba[..., 3] > 0}

    fh_x0 = int(face_bb[0] + 0.25 * (face_bb[2] - face_bb[0]))
    fh_x1 = int(face_bb[0] + 0.75 * (face_bb[2] - face_bb[0]))
    fh_y_cut = int(face_bb[1] + 0.45 * (face_bb[3] - face_bb[1]))
    yy_grid = np.arange(H)[:, None]
    side_pad_m = cv2.dilate(M["side_hair"].astype(np.uint8), disk(max(6, rs * 2))).astype(bool)
    side_forbid_bangs = ((M["front_hair"] | (front_hair[..., 3] >= 128) | M["face"]) & (~side_pad_m)) & (
        yy_grid >= int(face_bb[1] + 0.30 * face_h)
    )

    if "w1_side_hair_R" in w1_out:
        side_R = _pick_job(
            "w1_side_hair_R", w1_out["w1_side_hair_R"], w1_boxes["side_hair"], M["side_hair"] & side_half_mask["R"],
            "side_hair_R", pal=palette, forbid_mask=side_forbid_bangs,
        )
        side_R[~side_half_mask["R"]] = 0
        side_R[:fh_y_cut, fh_x0:fh_x1] = 0
        side_R = keep_single_main_component(side_R)
    else:
        side_R = np.zeros((H, W, 4), np.uint8)

    if "w1_side_hair_L" in w1_out:
        side_L = _pick_job(
            "w1_side_hair_L", w1_out["w1_side_hair_L"], w1_boxes["side_hair"], M["side_hair"] & side_half_mask["L"],
            "side_hair_L", pal=palette, forbid_mask=side_forbid_bangs,
        )
        side_L[~side_half_mask["L"]] = 0
        side_L[:fh_y_cut, fh_x0:fh_x1] = 0
        side_L = keep_single_main_component(side_L)
    else:
        side_L = np.zeros((H, W, 4), np.uint8)

    # FaceBase & Neck: keep NB3 shadow-relit forehead/chin surfaces clean without pasting dark cast hair shadows back!
    face_base = _pick_job(
        "w1_face_base",
        w1_out["w1_face_base"],
        w1_boxes["face_base"],
        M["face"] & (~(M["eye"] | M["brow"] | M["mouth"] | M["front_hair"] | M["side_hair"])),
        "face_base",
        pal=palette,
    )
    neck_layer = (
        _pick_job("w1_neck", w1_out["w1_neck"], w1_boxes["neck"], M["neck"], "neck", pal=palette)
        if "w1_neck" in w1_out else None
    )

    ear_R = ear_L = None
    if has_ears and "w1_ears" in w1_out:
        ear_nb3 = _pick_job("w1_ears", w1_out["w1_ears"], w1_boxes["ear"], M["ear"], "ear_R", max_cc=2)
        ear_R, ear_L = split_lr_by_line(ear_nb3, (face_cx, face_cy), tilt_deg=gamma, gap_px=8.0)
        ear_R, ear_L = keep_single_main_component(ear_R), keep_single_main_component(ear_L)

    ponytail_layer = None
    count_tails = 1
    if has_ponytail and "w1_ponytail" in w1_out:
        from tail_axes import twin_masks
        count_tails = 2 if twin_masks(M["ponytail"], face_cx) else 1
        ponytail_layer = _pick_job(
            "w1_ponytail", w1_out["w1_ponytail"], w1_boxes["ponytail"], M["ponytail"], "ponytail", max_cc=count_tails
        )

    back_raw = _pick_job(
        "w1_back_hair", w1_out["w1_back_hair"], w1_boxes["back_hair"], M["back_hair"], "back_hair", max_cc=2
    )

    # ------------------------------------------------------------------
    # Wave 2: 16:9 Macro Facial Features (C+ Eyeliner Split + Zero-restroke Brow + Native Mouth)
    # ------------------------------------------------------------------
    w2_jobs: List[NB3Job] = []
    clean_head_ref = pm_over(_keep_regions(orig, M["eye"] | M["brow"] | M["mouth"], dilate_px=3), face_base)

    for s in ("R", "L"):
        eb = mboxes[f"eye_{s}"]
        p_eye_ref = os.path.join(work_dir, f"w2_eye_{s}_ref.png")
        save_rgba(p_eye_ref, macro_crop(clean_head_ref, eb, aspect="16:9", target_long_edge=macro_long_edge))
        p_face_eb = os.path.join(work_dir, f"w2_face_eye_{s}.png")
        save_rgba(p_face_eb, macro_crop(face_base, eb, aspect="16:9", target_long_edge=macro_long_edge))

        eye_m = M[f"eye_{s}"]
        ebb = bbox_of(eye_m) or eb
        lp = _norm1000_pt(ebb[0], 0.5 * (ebb[1] + ebb[3]), eb)
        rp = _norm1000_pt(ebb[2], 0.5 * (ebb[1] + ebb[3]), eb)
        eb_h = max(1, eb[3] - eb[1])
        ov_norm = max(8, int(round(2.5 * 1000.0 / eb_h)))
        outer_dir = "左" if s == "R" else "右"
        pre_eye = f"图中单眼，外眼角在画面{outer_dir}边，眼白两端约{lp}、{rp}。"

        w2_jobs.extend([
            NB3Job(
                tag=f"w2_eye_{s}_white",
                prompt="\n".join([
                    FEAT_LOCK,
                    pre_eye + "仅输出完整实心巩膜 EyeWhite，填回瞳孔虹膜所占空间；形状严格服从原睑裂内缘和两眼角，不扩大为圆球。边界干净连续，不要睫毛、眉、虹膜、眼角毛发和眼窝阴影。",
                    FEAT_RGBA,
                ]),
                images=[p_eye_ref],
                aspect="16:9",
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                contract="raw",
            ),
            NB3Job(
                tag=f"w2_eye_{s}_iris",
                prompt="\n".join([
                    FEAT_LOCK,
                    pre_eye + "仅输出一个完整饱满椭圆虹膜 IrisFull。忽略上下眼睑遮挡，在原中心和横径上向上下补出完整饱满椭圆，不得平切。逐处保留原画瞳孔、虹膜套色、星光和高光点相对位置。不要眼白、睫毛、眼皮阴影、发丝和眉。",
                    FEAT_RGBA,
                ]),
                images=[p_eye_ref],
                aspect="16:9",
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=True),
                contract="raw",
            ),
        ])

        if eyeliner_hook_split:
            w2_jobs.extend([
                NB3Job(
                    tag=f"w2_eye_{s}_upper",
                    prompt="\n".join([
                        FEAT_LOCK,
                        pre_eye + "仅输出 UpperLash。沿原画从鼻侧跟到太阳穴，仅拿随上睑下落的上方主弧和外翘飞睫，保留厚实的墨腹、原有细睫、亮纹与变色尖梢。到外眦折点利落尖收；同一笔从这里转向下方再往鼻侧回卷的 C 形侧框回钩全部归另一独立小折片层，必须彻底擦空，严禁带下垂钩尖。不要下睫毛、眼球、双眼皮线、阴影、眉发或脸廓线。",
                        FEAT_RGBA,
                    ]),
                    images=[p_eye_ref],
                    aspect="16:9",
                    image_size=img_sz,
                    num_candidates=_cands_for(quality, is_heavy=False),
                    contract="raw",
                ),
                NB3Job(
                    tag=f"w2_eye_{s}_hook",
                    prompt="\n".join([
                        FEAT_LOCK,
                        pre_eye + f"只交 OuterCornerHook 外眦回钩小折片：仅取外眦折点以下转向下方并往鼻侧收拢的短弧形返笔，保持根粗尖细、原倾斜方向与原墨色。根部向上深入上睑主弧下缘约 {ov_norm}（归一化纵向单位，约母版 2–3 像素作无缝搭接）。严禁包含上睑横向主弧、外翘飞睫、下眼睑底边细线、眼球或肤色。小折片必须悬在画面外眼角原坐标处，绝不居中或放大。",
                        FEAT_RGBA,
                    ]),
                    images=[p_eye_ref],
                    aspect="16:9",
                    image_size=img_sz,
                    num_candidates=_cands_for(quality, is_heavy=False),
                    contract="raw",
                ),
                NB3Job(
                    tag=f"w2_eye_{s}_lower",
                    prompt="\n".join([
                        FEAT_LOCK,
                        pre_eye + "只交 LowerLash。仅取贴下眼睑底缘的细线和短小下睫毛点，忠实保留原本断续、淡墨色与收尖；外眦从上往下包框回勾的侧框属于独立小折片层，此处留空。不画眼球、眼白、上睫毛、泪痣或皮肤。",
                        FEAT_RGBA,
                    ]),
                    images=[p_eye_ref],
                    aspect="16:9",
                    image_size=img_sz,
                    num_candidates=_cands_for(quality, is_heavy=False),
                    contract="raw",
                ),
            ])
        else:
            w2_jobs.extend([
                NB3Job(
                    tag=f"w2_eye_{s}_upper",
                    prompt="\n".join([
                        FEAT_LOCK,
                        pre_eye + "仅输出 UpperLash。完整提取原画上眼睑主弧睫毛及外翘飞睫，保留厚实墨腹、高光色阶、细睫与柔和暖调尖梢。不要下眼睑细线、眼球虹膜、眼白、双眼皮线、眼窝阴影、眉毛或脸侧轮廓线。",
                        FEAT_RGBA,
                    ]),
                    images=[p_eye_ref],
                    aspect="16:9",
                    image_size=img_sz,
                    num_candidates=_cands_for(quality, is_heavy=False),
                    contract="raw",
                ),
                NB3Job(
                    tag=f"w2_eye_{s}_lower",
                    prompt="\n".join([
                        FEAT_LOCK,
                        pre_eye + "仅输出 LowerLash。仅取贴下眼睑底缘的细线与细小下睫毛笔触，忠实保留原本粗细浓淡与自然收尖。不要上睫毛、眼球、眼白、阴影或皮肤。",
                        FEAT_RGBA,
                    ]),
                    images=[p_eye_ref],
                    aspect="16:9",
                    image_size=img_sz,
                    num_candidates=_cands_for(quality, is_heavy=False),
                    contract="raw",
                ),
            ])

        closed_mid = _norm1000_pt(0.5 * (ebb[0] + ebb[2]), ebb[3], eb)
        smile_mid = _norm1000_pt(0.5 * (ebb[0] + ebb[2]), 0.5 * (ebb[1] + ebb[3]), eb)
        w2_jobs.extend([
            NB3Job(
                tag=f"w2_eye_{s}_closed",
                prompt="\n".join([
                    FEAT_LOCK,
                    f"图1同坐标素脸只提供位置参考；图2为原画睁眼决定两端与用笔。只输出独立一笔 ‿ 形自然下弯闭眼睫毛弧 EyeClosed：左端约{lp}、右端约{rp}，中段最低点锁定原下眼睑缘约{closed_mid}。两端不准向中央缩短或漂移。保持图2上睫毛主弧的厚实度、色阶与外翘短飞睫，不要向下回钩、眼白、虹膜、眉毛或皮肤底图。",
                    FEAT_RGBA,
                ]),
                images=[p_face_eb, p_eye_ref],
                aspect="16:9",
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                sanitize_alpha=False,
                contract="raw",
            ),
            NB3Job(
                tag=f"w2_eye_{s}_smile",
                prompt="\n".join([
                    FEAT_LOCK,
                    f"图1同坐标素脸只提供位置参考；图2为原画睁眼决定两端与用笔。只输出独立一笔 ∩ 形开心向上弯月牙笑眼睫毛弧 EyeSmile：左端约{lp}、右端约{rp}，中段最高点锁定原眼部中高位约{smile_mid}。保持图2上睫毛主弧的厚实度、色阶与柔和尖收，不要眼白、虹膜、眉毛或皮肤底图。",
                    FEAT_RGBA,
                ]),
                images=[p_face_eb, p_eye_ref],
                aspect="16:9",
                image_size=img_sz,
                num_candidates=_cands_for(quality, is_heavy=False),
                sanitize_alpha=False,
                contract="raw",
            ),
        ])

        # Dual-reference native Eyebrow ([brow_orig, bare_forehead], zero unconditional restroke!)
        bb_br = mboxes[f"brow_{s}"]
        p_br_orig = os.path.join(work_dir, f"w2_brow_{s}_orig.png")
        save_rgba(p_br_orig, macro_crop(orig, bb_br, aspect="16:9", target_long_edge=macro_long_edge))
        p_br_bare = os.path.join(work_dir, f"w2_brow_{s}_bare.png")
        save_rgba(p_br_bare, macro_crop(face_base, bb_br, aspect="16:9", target_long_edge=macro_long_edge))
        br_sub = bbox_of(M[f"brow_{s}"]) or bb_br
        b_box_norm = _norm1000_box(br_sub, bb_br)
        w2_jobs.append(NB3Job(
            tag=f"w2_brow_{s}",
            prompt="\n".join([
                FEAT_LOCK,
                f"图1为带刘海原画，图2为同坐标干净裸额头仅供识别底色（不是成品背景）。只输出图1约 {b_box_norm} 处的那一侧原生眉毛。"
                "逐段保留原眉的真实弧度、原画墨色浓淡、笔腹宽度、干湿渐变与眉梢眉头的柔和尖收；与发丝相交处按同一支眉笔自然连贯补齐。"
                "眉上下的刘海发丝、浅色发底、反光白晕、发夹配件、皮肤、投影与眼妆一概彻底清零。不要改为死板等宽粗黑线。",
                FEAT_RGBA,
            ]),
            images=[p_br_orig, p_br_bare],
            aspect="16:9",
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=True),
            contract="raw",
        ))

    # Dual-reference Native Mouth Closed & Open Suite (MouthClosed + MouthUpper + MouthLower + MouthInner)
    mb = mboxes["mouth"]
    p_face_mb = os.path.join(work_dir, "w2_face_mouth.png")
    save_rgba(p_face_mb, macro_crop(face_base, mb, aspect="16:9", target_long_edge=macro_long_edge))
    p_orig_mb = os.path.join(work_dir, "w2_orig_mouth.png")
    save_rgba(p_orig_mb, macro_crop(orig, mb, aspect="16:9", target_long_edge=macro_long_edge))

    m_sub = bbox_of(M["mouth"]) or mb
    m_cx_px = 0.5 * (m_sub[0] + m_sub[2])
    m_cy_px = 0.5 * (m_sub[1] + m_sub[3])
    m_w_px = max(12.0, float(m_sub[2] - m_sub[0]))
    t_rad = math.radians(gamma)
    cos_g, sin_g = math.cos(t_rad), math.sin(t_rad)
    m_center = _norm1000_pt(m_cx_px, m_cy_px, mb)
    lc_pt = _norm1000_pt(m_cx_px - 0.54 * m_w_px * cos_g, m_cy_px - 0.54 * m_w_px * sin_g, mb)
    rc_pt = _norm1000_pt(m_cx_px + 0.54 * m_w_px * cos_g, m_cy_px + 0.54 * m_w_px * sin_g, mb)
    up_mid = _norm1000_pt(m_cx_px + 0.045 * m_w_px * sin_g, m_cy_px - 0.045 * m_w_px * cos_g, mb)
    lo_mid = _norm1000_pt(m_cx_px - 0.20 * m_w_px * sin_g, m_cy_px + 0.20 * m_w_px * cos_g, mb)
    pad_norm = max(25, int(round(15.0 * 1000.0 / max(1, mb[3] - mb[1]))))
    pre_m = f"嘴中心{m_center}，横向覆盖 x=[{lc_pt[0]}, {rc_pt[0]}]，头部倾角 γ={gamma:+.3f}°（正为画面顺时针，以下唇中轴法线为对称轴）。"
    pre_open = pre_m + f"图1为同坐标素脸，图2决定原画画风与唇线墨色。自然开心张嘴时左右共用嘴角端点{lc_pt}、{rc_pt}，上唇中央峰约{up_mid}，下唇中央底约{lo_mid}。"

    w2_jobs.extend([
        NB3Job(
            tag="w2_mouth_closed",
            prompt="\n".join([
                FEAT_LOCK,
                pre_m + "图1同坐标干净素脸仅作位置参考，图2是原唇笔触。只提取或同画风原位净线输出微笑闭嘴线 MouthClosed。忠实保留原画唇线的细腻色泽、浓淡粗细过渡与两端柔和微翘尖收，连贯通透不拦腰断裂；严禁等粗死黑弧、开口、牙舌、皮肤白高光点、唇下粉红晕染、下巴轮廓线及任何肤色残边。",
                FEAT_RGBA,
            ]),
            images=[p_face_mb, p_orig_mb],
            aspect="16:9",
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=True),
            sanitize_alpha=False,
            contract="raw",
        ),
        NB3Job(
            tag="w2_mouth_upper",
            prompt="\n".join([
                FEAT_LOCK,
                pre_open + "只画张嘴时的独立上唇线 MouthUpper 一笔：沿共用两嘴角之间平滑拱起自然上唇峰，中央带克制微小的唇珠起伏，墨腹柔和略实，向两端嘴角渐细利落尖收。必须使用与图2闭嘴线完全一致的原画唇线墨色与线宽质感。不要下唇、口腔填色、牙、舌、皮肤或下巴线。",
                FEAT_RGBA,
            ]),
            images=[p_face_mb, p_orig_mb],
            aspect="16:9",
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=False),
            contract="raw",
        ),
        NB3Job(
            tag="w2_mouth_lower",
            prompt="\n".join([
                FEAT_LOCK,
                pre_open + "只画张嘴时的独立下唇线 MouthLower 一笔：从左右共用两嘴角向下圆润舒展成开心开口下唇弧，在底部中央柔和转弯，保持图2原画唇线墨色的清透浓淡变化，两头渐细尖收。比上唇略轻盈柔和，不要上唇、口腔内部填色、牙、舌、唇下高光或下巴轮廓线。",
                FEAT_RGBA,
            ]),
            images=[p_face_mb, p_orig_mb],
            aspect="16:9",
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=False),
            contract="raw",
        ),
        NB3Job(
            tag="w2_mouth_inner",
            prompt="\n".join([
                FEAT_LOCK,
                pre_open + f"只交张嘴口腔内部底材 MouthInner：覆盖左右嘴角与上下唇围成的开口并向四周各向外多延伸约 {pad_norm}（归一化单位）作为遮罩剪贴变形余量。采用完整实心、干净克制的二次元两色赛璐璐画风：上半部为柔和暗粉豆沙色口腔内底，下半部为沿头部倾角法线对称的浅粉圆拱舌头；边缘干净平滑，无白牙、无血红暗腔壁、无外描边唇线、无写实肌理、无皮肤底图。",
                FEAT_RGBA,
            ]),
            images=[p_face_mb, p_orig_mb],
            aspect="16:9",
            image_size=img_sz,
            num_candidates=_cands_for(quality, is_heavy=False),
            contract="raw",
        ),
    ])

    _apply_plan_prompt_overrides(w2_jobs, plan)
    w2_only = (only_set & w2_expected) if only_set else None
    w2_out = runner.generate_batch(w2_jobs, concurrency=concurrency, only=w2_only)

    # Reconstruct & photometrically register Wave 2 facial features
    hair_occ = cv2.dilate(((front_hair[..., 3] > 64) | (side_R[..., 3] > 64) | (side_L[..., 3] > 64)).astype(np.uint8), disk(2)).astype(bool)
    eyes_built: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
    brows_built: Dict[str, np.ndarray] = {}

    for s in ("R", "L"):
        eb = mboxes[f"eye_{s}"]
        s_mask = side_half_mask[s]
        roi_eye = np.zeros((H, W), bool)
        roi_eye[eb[1]:eb[3], eb[0]:eb[2]] = True
        roi_eye &= s_mask
        roi_unocc = roi_eye & (~hair_occ)

        def _clip_side(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            out[~s_mask] = 0
            return out

        white = _clip_side(_pick_job(f"w2_eye_{s}_white", w2_out[f"w2_eye_{s}_white"], eb, roi_unocc, f"eye_white_{s}"))
        white, _ = align_photometric_stack(white, face_base, orig, roi_unocc)

        iris = _clip_side(_pick_job(f"w2_eye_{s}_iris", w2_out[f"w2_eye_{s}_iris"], eb, roi_unocc, f"iris_{s}"))
        iris, _ = align_photometric_stack(iris, pm_over(white, face_base), orig, roi_unocc, clip_mask_alpha=white[..., 3])

        bg_wi = pm_over(
            np.concatenate([iris[..., :3], np.uint8(np.round(iris[..., 3].astype(np.float32) * (white[..., 3].astype(np.float32) / 255.0)))[..., None]], -1),
            pm_over(white, face_base),
        )
        lo = _clip_side(_pick_job(f"w2_eye_{s}_lower", w2_out[f"w2_eye_{s}_lower"], eb, roi_unocc, f"eye_lower_lash_{s}"))
        lo, _ = align_photometric_stack(lo, bg_wi, orig, roi_unocc)

        hook = None
        if eyeliner_hook_split and f"w2_eye_{s}_hook" in w2_out:
            hk_cand = _clip_side(_pick_job(f"w2_eye_{s}_hook", w2_out[f"w2_eye_{s}_hook"], eb, roi_unocc, f"outer_corner_hook_{s}"))
            if int((hk_cand[..., 3] > 24).sum()) >= 8:
                hook, _ = align_photometric_stack(hk_cand, pm_over(lo, bg_wi), orig, roi_unocc)
                hook = keep_single_main_component(_clip_side(hook))

        bg_pre_up = pm_over(hook, pm_over(lo, bg_wi)) if hook is not None else pm_over(lo, bg_wi)
        up = _clip_side(_pick_job(f"w2_eye_{s}_upper", w2_out[f"w2_eye_{s}_upper"], eb, roi_unocc, f"eye_upper_lash_{s}"))
        up, _ = align_photometric_stack(up, bg_pre_up, orig, roi_unocc)

        eye_closed, diagnostics["references"][f"eye_closed_{s}"] = _route_job(
            f"w2_eye_{s}_closed", w2_out[f"w2_eye_{s}_closed"], eb, face_base, M[f"eye_{s}"], f"eye_closed_{s}", side_mask=s_mask
        )
        eye_smile, diagnostics["references"][f"eye_smile_{s}"] = _route_job(
            f"w2_eye_{s}_smile", w2_out[f"w2_eye_{s}_smile"], eb, face_base, M[f"eye_{s}"], f"eye_smile_{s}", side_mask=s_mask
        )

        # EyeTopShadow: soft local crease shading just above upper lash
        up_bb = alpha_bbox(up, thr=32) or eb
        sh_zone = cv2.dilate((up[..., 3] > 64).astype(np.uint8), disk(6)).astype(bool) & (~(white[..., 3] > 32)) & s_mask
        yy = np.arange(H)[:, None]
        sh_zone &= (yy <= int(0.5 * (up_bb[1] + up_bb[3]))) & (face_base[..., 3] > 200)
        eye_sh = np.zeros((H, W, 4), np.uint8)
        if sh_zone.any():
            sh_a = cv2.GaussianBlur(sh_zone.astype(np.float32), (0, 0), 3.0) * 0.22 * s_mask
            eye_sh[..., :3] = np.uint8(np.clip(palette["skin_rgb"] * 0.72, 0, 255))
            eye_sh[..., 3] = np.clip(np.round(sh_a * 255.0), 0, 255).astype(np.uint8)
            eye_sh = keep_single_main_component(eye_sh)

        eyes_built[s] = {
            "white": white, "iris": iris, "lower": lo, "hook": hook, "upper": up,
            "closed": eye_closed, "smile": eye_smile, "shading": eye_sh,
        }

        # Native Eyebrow (preserve NB3 brush taper & multi-tone ink; zero procedural restroke!)
        bb_br = mboxes[f"brow_{s}"]
        br_raw = _clip_side(_pick_job(f"w2_brow_{s}", w2_out[f"w2_brow_{s}"], bb_br, M[f"brow_{s}"], f"brow_{s}", pal=palette))
        br_clean = keep_single_main_component(br_raw)
        brows_built[s] = br_clean
        diagnostics["brows"][s] = _measure_brow_quality(br_clean, palette["skin_rgb"])

    # Bilateral FWHM ratio guard: flag severely asymmetric ultra-thin brow (<35% of opposite width)
    if diagnostics["brows"]["R"]["valid"] and diagnostics["brows"]["L"]["valid"]:
        fw_r, fw_l = diagnostics["brows"]["R"]["fwhm_px"], diagnostics["brows"]["L"]["fwhm_px"]
        if fw_r >= 4.0 and fw_l < 0.35 * fw_r:
            diagnostics["brows"]["L"]["valid"] = False
            diagnostics["brows"]["L"]["thin_vs_opposite"] = True
        elif fw_l >= 4.0 and fw_r < 0.35 * fw_l:
            diagnostics["brows"]["R"]["valid"] = False
            diagnostics["brows"]["R"]["thin_vs_opposite"] = True

    # Symmetric mirror fallback ONLY if one brow drew critically faint while the opposite brow passed
    for s, opp in (("R", "L"), ("L", "R")):
        if not diagnostics["brows"][s]["valid"] and diagnostics["brows"][opp]["valid"]:
            opp_bb = alpha_bbox(brows_built[opp], thr=16)
            tgt_bb = bbox_of(M[f"brow_{s}"])
            if opp_bb and tgt_bb:
                mir = brows_built[opp][:, ::-1].copy()
                m_bb = alpha_bbox(mir, thr=16)
                if m_bb:
                    dx_m = int(round(0.5 * (tgt_bb[0] + tgt_bb[2]) - 0.5 * (m_bb[0] + m_bb[2])))
                    dy_m = int(round(0.5 * (tgt_bb[1] + tgt_bb[3]) - 0.5 * (m_bb[1] + m_bb[3])))
                    from p1_core_ops import pm_shift
                    brows_built[s] = keep_single_main_component(pm_shift(mir, dx_m, dy_m))
                    diagnostics["brows"][s]["mirrored_from_opposite"] = opp

    # Native Mouth 5-piece set (contract-routed MouthClosed + native MouthUpper/MouthLower/MouthInner + PS MouthMask)
    mouth_closed, mc_info = _route_job(
        "w2_mouth_closed", w2_out["w2_mouth_closed"], mb, face_base, M["mouth"], "mouth_closed"
    )
    diagnostics["references"]["mouth_closed"] = mc_info

    mouth_upper = keep_single_main_component(
        _pick_job("w2_mouth_upper", w2_out["w2_mouth_upper"], mb, M["mouth"], "mouth_upper_lip")
    )
    mouth_lower = keep_single_main_component(
        _pick_job("w2_mouth_lower", w2_out["w2_mouth_lower"], mb, M["mouth"], "mouth_lower_lip")
    )
    mouth_inner = keep_single_main_component(
        _pick_job("w2_mouth_inner", w2_out["w2_mouth_inner"], mb, M["mouth"], "mouth_inner")
    )

    # Derive PS-preview sqrt-encoded MouthMask strictly enclosed between native MouthUpper and MouthLower centerlines
    up_m = mouth_upper[..., 3] > 24
    lo_m = mouth_lower[..., 3] > 24
    a_shape = np.zeros((H, W), np.float32)
    xs_open = np.flatnonzero(up_m.any(0) & lo_m.any(0))
    for cx in xs_open:
        y_u = int(np.median(np.nonzero(up_m[:, cx])[0]))
        y_l = int(np.median(np.nonzero(lo_m[:, cx])[0]))
        if y_l > y_u:
            a_shape[y_u:y_l + 1, cx] = 1.0
    if not a_shape.any():
        a_shape = (mouth_inner[..., 3].astype(np.float32) / 255.0) * 0.6
    else:
        a_shape = cv2.GaussianBlur(a_shape, (0, 0), 0.85)
    cav_pixels = mouth_inner[..., 3] > 200
    cav_rgb = np.median(mouth_inner[..., :3][cav_pixels], axis=0).astype(np.uint8) if cav_pixels.any() else np.array([226, 132, 138], np.uint8)
    mouth_mask = keep_single_main_component(encode_mouth_mask_sqrt(a_shape, cav_rgb))

    # ------------------------------------------------------------------
    # Wave 3: Zero-API Mathematical Smooth Fields & PSD Packaging
    # ------------------------------------------------------------------
    blush_rgb = np.clip(palette["skin_rgb"] * np.array([1.02, 0.74, 0.74]), 0, 255)
    a_blush_raw, ortho_b = project_alpha_on_known_bg(orig, face_base, blush_rgb)
    forbid_feat = M["eye"] | M["brow"] | M["mouth"] | M["front_hair"] | M["side_hair"]
    safe_skin = build_safe_skin_mask(face_base, orig, forbid_feat, ortho_residual=ortho_b, r_feature=max(6, rs * 2))
    eye_top_y = min(mboxes["eye_R"][1], mboxes["eye_L"][1]) + 12
    anchor_b = np.zeros((H, W), bool)
    anchor_b[:eye_top_y, :] = True
    anchor_b[:, int(face_cx - 14):int(face_cx + 14)] = True
    blush_full, _ = fit_smooth_alpha_field(
        a_blush_raw,
        safe_skin,
        blush_rgb,
        anchor_mask=anchor_b,
        support=(face_base[..., 3].astype(np.float32) / 255.0),
        box=face_bb,
    )
    blush_R, blush_L = split_lr_by_line(blush_full, (face_cx, face_cy), tilt_deg=gamma, gap_px=16.0)
    blush_R = keep_single_main_component(blush_R) if (blush_R[..., 3] > 8).any() else blush_R
    blush_L = keep_single_main_component(blush_L) if (blush_L[..., 3] > 8).any() else blush_L

    skin = pm_over(blush_L, pm_over(blush_R, face_base))
    for eb_d in eyes_built.values():
        strip = lower_strip(eb_d["white"], eb_d["lower"], eb_d["upper"], skin, gamma)
        eb_d["lid_mask"] = keep_single_main_component(strip) if strip[..., 3].any() else strip
    del skin

    bangs_blur = cv2.GaussianBlur((front_hair[..., 3].astype(np.float32) / 255.0), (0, 0), 5.0)
    sh_shifted = np.zeros_like(bangs_blur)
    dy_sh = max(5, int(round(0.007 * min(W, H))))
    sh_shifted[dy_sh:, :] = bangs_blur[:-dy_sh, :]
    sh_alpha = np.clip(sh_shifted * (1.0 - 0.65 * (front_hair[..., 3].astype(np.float32) / 255.0)), 0.0, 1.0)
    sh_alpha *= (face_base[..., 3].astype(np.float32) / 255.0) * 0.24
    eye_keepout = cv2.dilate((M["eye"] | M["mouth"]).astype(np.uint8), disk(4)).astype(bool)
    sh_alpha[eye_keepout] = 0.0
    hair_shadow = np.zeros((H, W, 4), np.uint8)
    hair_shadow[..., :3] = np.uint8(np.clip(palette["skin_rgb"] * 0.68, 0, 255))
    hair_shadow[..., 3] = np.clip(np.round(sh_alpha * 255.0), 0, 255).astype(np.uint8)
    hair_shadow[hair_shadow[..., 3] <= 2] = 0
    if (hair_shadow[..., 3] > 2).any():
        hair_shadow = keep_single_main_component(
            hair_shadow, max_components=2, alpha_seed_thr=2, dilate_px=0, hard_floor=2
        )

    # ------------------------------------------------------------------
    # Assemble Bottom-to-Top Flat PSD Stack (4-Piece Neckline Sandwich + C+ Hook + Native Mouth)
    # ------------------------------------------------------------------
    stack: List[Tuple[PSDLayer, Dict]] = []

    def _push(name: str, role: str, group: str, rgba: Optional[np.ndarray], visible: bool = True, clip_to: Optional[str] = None, max_cc: int = 1):
        if rgba is not None:
            clean_soft(role, rgba)
        if rgba is None or int((rgba[..., 3] > 0).sum()) == 0:
            return
        final_name = layer_labels.get(role, name)
        meta = {"role": role, "group": group, "clip_to": clip_to}
        if max_cc > 1:
            meta["whitelist_max_cc"] = max_cc
        stack.append((PSDLayer(name=final_name, rgba=rgba, visible=visible, clipping=(clip_to is not None)), meta))

    def _apply_place_below(items: List[Tuple[PSDLayer, Dict]]) -> List[Tuple[PSDLayer, Dict]]:
        if not place_below:
            return items
        resolved: List[str] = []
        seen = set()

        def _visit(role: str, active: set) -> None:
            if role in seen or role not in place_below or role in active:
                return
            _visit(place_below[role], active | {role})
            seen.add(role)
            resolved.append(role)

        for mover in place_below:
            _visit(mover, set())
        out = list(items)
        for mover in resolved:
            tgt = place_below[mover]
            if not any(m["role"] == tgt for _, m in out):
                continue
            mov_items = [it for it in out if it[1]["role"] == mover]
            if not mov_items:
                continue
            out = [it for it in out if it[1]["role"] != mover]
            tgt_idx = next(i for i, (_, m) in enumerate(out) if m["role"] == tgt)
            out[tgt_idx:tgt_idx] = mov_items
        return out

    _push("后发_BackHair", "back_hair", "back_hair", back_raw, max_cc=2 if is_long_back_hair else 1)
    if has_ponytail and ponytail_layer is not None:
        if count_tails == 2:
            from tail_axes import twin_masks
            islands = twin_masks(ponytail_layer[..., 3] > 0, face_cx)
            if not islands:
                raise ValueError("two tails expected: review merged or missing island in w1_ponytail")
            for side, mask in islands.items():
                part = ponytail_layer.copy()
                part[~mask] = 0
                _push("马尾_Ponytail" + side, "ponytail_" + side, "tail_" + side, part)
        else:
            _push("马尾_Ponytail", "ponytail", "tail", ponytail_layer)
    if has_ears:
        ear_lbl = "猫耳" if plan["ear_kind"] == "animal_ear" else "耳"
        _push(f"右{ear_lbl}_EarR", "ear_R", "ear_R", ear_R)
        _push(f"左{ear_lbl}_EarL", "ear_L", "ear_L", ear_L)

    if tier == "head":
        body_layer = _pick_job("w1_body", w1_out["w1_body"], w1_boxes["body"], M["shirt"], "body")
        _push("衬衫身体_Body", "body", "body", body_layer)
        _push("脖子_Neck", "neck", "neck", neck_layer)
        if "w1_collar" in w1_out:
            col_nb3 = _pick_job("w1_collar", w1_out["w1_collar"], w1_boxes["collar"], M["shirt"], "collar", max_cc=2)
            if int((col_nb3[..., 3] > 32).sum()) >= 32:
                _push("前衣领_Collar", "collar", "body", col_nb3, max_cc=2)
        if "w1_ribbon" in w1_out:
            orn_nb3 = _pick_job("w1_ribbon", w1_out["w1_ribbon"], w1_boxes["ribbon"], M["ribbon"], "ribbon")
            _push("胸前挂饰_Ornament", "ribbon", "ribbon", orn_nb3)
        if "w1_pendant" in w1_out:
            pd_nb3 = _pick_job("w1_pendant", w1_out["w1_pendant"], w1_boxes["pendant"], pendant_m, "pendant")
            _push("独立挂件_Pendant", "pendant", "pendant", pd_nb3)
    else:
        if "w1_leg" in w1_out:
            leg_nb3 = _pick_job("w1_leg", w1_out["w1_leg"], w1_boxes["leg"], M["leg"], "leg_R", max_cc=2)
            leg_R, leg_L = split_lr_by_line(leg_nb3, (face_cx, 0.75 * H), tilt_deg=0.0, gap_px=4.0)
            _push("右腿_LegR", "leg_R", "leg_R", keep_single_main_component(leg_R))
            _push("左腿_LegL", "leg_L", "leg_L", keep_single_main_component(leg_L))
        if "w1_skirt" in w1_out:
            sk_l = _pick_job("w1_skirt", w1_out["w1_skirt"], w1_boxes["skirt"], M["skirt"], "skirt")
            _push("百褶裙_Skirt", "skirt", "skirt", sk_l)
        if "w1_shirt" in w1_out:
            sh_l = _pick_job("w1_shirt", w1_out["w1_shirt"], w1_boxes["shirt"], M["shirt"], "shirt")
            _push("衬衫躯干_Shirt", "shirt", "shirt", sh_l)
        _push("脖子_Neck", "neck", "neck", neck_layer)
        if "w1_collar" in w1_out:
            col_l = _pick_job("w1_collar", w1_out["w1_collar"], w1_boxes["collar"], M["shirt"], "collar", max_cc=2)
            if int((col_l[..., 3] > 32).sum()) >= 32:
                _push("前衣领_Collar", "collar", "shirt", col_l, max_cc=2)
        if "w1_ribbon" in w1_out:
            rb_l = _pick_job("w1_ribbon", w1_out["w1_ribbon"], w1_boxes["ribbon"], M["ribbon"], "ribbon")
            _push("领结_Ribbon", "ribbon", "ribbon", rb_l)
        for s, cn in (("R", "右"), ("L", "左")):
            if f"w1_arm_{s}" in w1_out:
                arm_pad_r = max(12, min(48, int(round(0.14 * face_h))))
                arm_allow = cv2.dilate(M[f"arm_{s}"].astype(np.uint8), disk(arm_pad_r)).astype(bool)
                arm_forbid = (M.get("coat", np.zeros((H, W), bool)) | M["shirt"]) & (~arm_allow)
                ar_l = _pick_job(
                    f"w1_arm_{s}", w1_out[f"w1_arm_{s}"], w1_boxes[f"arm_{s}"], M[f"arm_{s}"], f"arm_{s}",
                    forbid_mask=arm_forbid,
                )
                _push(f"{cn}臂_Arm{s}", f"arm_{s}", f"arm_{s}", ar_l)
        if "w1_coat_flap" in w1_out:
            cf_nb3 = _pick_job("w1_coat_flap", w1_out["w1_coat_flap"], w1_boxes["coat_flap"], M["coat"], "coat_flap_R", max_cc=2)
            cf_R, cf_L = split_lr_by_line(cf_nb3, (face_cx, 0.5 * H), tilt_deg=0.0, gap_px=8.0)
            _push("右外套翻领_CoatFlapR", "coat_flap_R", "coat_flap_R", keep_single_main_component(cf_R))
            _push("左外套翻领_CoatFlapL", "coat_flap_L", "coat_flap_L", keep_single_main_component(cf_L))
        if "w1_pendant" in w1_out:
            pd_l = _pick_job("w1_pendant", w1_out["w1_pendant"], w1_boxes["pendant"], pendant_m, "pendant")
            _push("独立挂件_Pendant", "pendant", "pendant", pd_l)

    stack = _apply_place_below(stack)

    _push("脸_Face", "face_base", "face", face_base)
    _push("右腮红_BlushR", "cheek_blush", "face", blush_R)
    _push("左腮红_BlushL", "cheek_blush", "face", blush_L)

    for s, cn in (("R", "右"), ("L", "左")):
        eb_d = eyes_built[s]
        w_name = f"{cn}眼白遮罩_EyeWhite{s}"
        _push(w_name, f"eye_white_{s}", f"eye_{s}", eb_d["white"])
        _push(f"{cn}完整虹膜_IrisFull{s}", f"iris_{s}", f"eye_{s}", eb_d["iris"], clip_to=w_name)
        _push(f"{cn}下眼睑遮罩_LowerEyelidMask{s}", f"lower_eyelid_skin_{s}", f"eye_{s}", eb_d["lid_mask"])
        _push(f"{cn}下眼线_EyelashLower{s}", f"eye_lower_lash_{s}", f"eye_{s}", eb_d["lower"])
        if eb_d.get("hook") is not None:
            _push(f"{cn}外眼角折片_OuterCornerHook{s}", f"outer_corner_hook_{s}", f"eye_{s}", eb_d["hook"])
        _push(f"{cn}上眼线睫毛_EyelashUpper{s}", f"eye_upper_lash_{s}", f"eye_{s}", eb_d["upper"])
        _push(f"{cn}眼窝阴影_EyeTopShadow{s}", f"eye_open_shading_{s}", f"eye_{s}", eb_d["shading"])
        _push(f"{cn}闭眼线_EyeClosed{s}", f"eye_closed_{s}", f"eye_{s}", eb_d["closed"], visible=False)
        _push(f"{cn}笑眼弧线_EyeSmile{s}", f"eye_smile_{s}", f"eye_{s}", eb_d["smile"], visible=False)

    _push("嘴_闭合_MouthClosed", "mouth_closed", "face", mouth_closed, visible=True)
    _push("嘴型遮罩_MouthMask", "mouth_mask", "face", mouth_mask, visible=False)
    _push("口腔内部_MouthInner", "mouth_inner", "face", mouth_inner, visible=False, clip_to="嘴型遮罩_MouthMask")
    _push("下唇线_MouthLower", "mouth_lower_lip", "face", mouth_lower, visible=False)
    _push("上唇线_MouthUpper", "mouth_upper_lip", "face", mouth_upper, visible=False)

    _push("右眉毛_EyebrowR", "brow_R", "brow_R", brows_built["R"])
    _push("左眉毛_EyebrowL", "brow_L", "brow_L", brows_built["L"])
    _push("刘海阴影_HairShadow", "hair_shadow", "front_hair", hair_shadow, max_cc=2)
    _push("右侧发_SideHairR", "side_hair_R", "side_hair_R", side_R)
    _push("左侧发_SideHairL", "side_hair_L", "side_hair_L", side_L)
    _push("前刘海_FrontBangs", "front_hair", "front_hair", front_hair)

    with open(os.path.join(out_dir, "p1_diagnostics.json"), "w", encoding="utf8") as f:
        json.dump(diagnostics, f, indent=2)

    psd_layers = [x[0] for x in stack]
    psd_metas = [x[1] for x in stack]
    pkg = write_package(
        out_dir=os.path.join(out_dir, "raw_p1"),
        tag=tag,
        layers=psd_layers,
        layer_metas=psd_metas,
        head_tilt_deg=gamma,
        tier=tier,
        extra_meta={
            "quality": quality,
            "pipeline_version": "9.3",
            "mouth_render": "native",
            "back_hair_style": "inner_strands",
            "skip_jobs": sorted(skip_set),
            "place_below": place_below,
            "eyeliner_hook_split": bool(eyeliner_hook_split),
            "transbrow_recommended": plan["transbrow_recommended"],
            "palette": plan["palette"],
        },
        collar_y=plan.get("collar_y"),
    )

    del psd_layers, stack
    polished = refine_package(
        pkg["psd"], pkg["manifest"], out_dir, tag, plan["paths"]["orig_normalized"], export_400=(quality != "eco")
    )
    return {
        **polished,
        "raw_package": pkg,
        "p15_sec": polished["polish_sec"],
        "elapsed_sec": round(time.time() - t_start, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="High-Concurrency v9.3 Live2D P1 Decomposition Pipeline")
    ap.add_argument("--input", required=True, help="Input character PNG (4K verified master)")
    ap.add_argument("--out-dir", required=True, help="Output package directory")
    ap.add_argument("--tag", required=True, help="Character build tag (e.g. char_v1)")
    ap.add_argument("--tier", choices=["head", "fullbody"], default="head")
    ap.add_argument("--quality", choices=["eco", "balanced", "strict"], default="balanced")
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--short-edge", type=int, default=4096)
    ap.add_argument("--backend", default=None, help="Explicit generation backend: cohub|gemini|openai|command|manual (or set NB3_BACKEND)")
    ap.add_argument("--model", default=None, help="Optional explicit generation model ID (or set NB3_MODEL)")
    ap.add_argument("--only", nargs="+", default=None, help="Re-generate only specific wave job tags")
    ap.add_argument("--stop-after", choices=["wave1a"], default=None, help="Stop after Wave 1a and write M0 review preview before Wave 1b")
    ap.add_argument("--m0-candidate", default=None, help="Explicit reviewed M0 candidate crop PNG to feed into Wave 1b")
    ap.add_argument("--no-hook-split", action="store_true", help="Disable 3-way C+ outer-corner eyeliner split")
    import gate_policy
    gate_policy.add_args(ap)
    args = ap.parse_args()
    gate_policy.validate(args.bypass_gate, args.bypass_reason)

    res = run_p1_pipeline(
        input_image=args.input,
        out_dir=args.out_dir,
        tag=args.tag,
        tier=args.tier,
        quality=args.quality,
        concurrency=args.concurrency,
        short_edge=args.short_edge,
        backend=args.backend,
        only_roles=args.only,
        eyeliner_hook_split=not args.no_hook_split,
        model=args.model,
        stop_after=args.stop_after,
        m0_candidate=args.m0_candidate,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res.get("status") == "STOPPED_AFTER_WAVE1A":
        return
    # Soft P1 gates block by default; bypass only after a fix attempt + side-by-side comparison with P0/THA.
    gate_policy.enforce(res.get("qc_errors") or ([] if res["qc_pass"] else ["qc_failed"]),
                        args.bypass_gate, args.bypass_reason, "p1_pipeline / P1 QC")


if __name__ == "__main__":
    main()
