# -*- coding: utf-8 -*-
"""1-Call Semantic Part Segmentation & Automatic Scene Planner (`p1_parse_color_id.py`).

Replaces manual ad-hoc geometric mask scripting (which historically cost ~45-60 min of LLM trial-and-error)
with a single flat Color-ID map request to Nano Banana 3 followed by <2s deterministic nearest-palette
assignment within the original artwork's alpha silhouette.

Outputs:
  * `<work_dir>/color_id_masks.npz`   : Clean non-overlapping boolean masks per semantic part (R/L split).
  * `<work_dir>/color_id_preview.png` : Visual overlay for quick inspection.
  * `<work_dir>/scene_plan.json`      : Canvas normalization metadata, measured head tilt angle `gamma`,
                                        dominant skin/hair RGB vectors, detected optional parts (ponytail,
                                        animal ears vs human ears, ribbon, coat, skirt, legs), and exact
                                        16:9 macro crop boxes for eyes, brows, mouth, and jaw-neck-collar.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from nb3_runner import NB3Runner, load_rgba, save_rgba, snap_box_aspect
from p1_core_ops import bbox_of, disk, normalize_canvas, pm_resize, sample_palette_clusters

# Maximally separated high-contrast flat RGB palette for NB3 Color-ID segmentation
COLOR_ID_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "front_hair": (255, 40, 40),     # Pure Red: central front bangs
    "side_hair": (30, 100, 255),     # Pure Blue: left & right hanging side hair locks
    "back_hair": (90, 30, 160),      # Deep Purple: visible back hair behind neck/shoulders
    "ponytail": (255, 0, 200),       # Magenta: ponytail / twintails / hair bun (if present)
    "ear": (255, 140, 0),            # Orange: visible human ears or animal ears (cat/fox ears)
    "face": (255, 235, 60),          # Bright Yellow: bare face skin & forehead
    "eye": (0, 230, 255),            # Cyan: eyes (sclera + iris + eyelashes)
    "brow": (120, 65, 20),           # Saddle Brown: eyebrows
    "mouth": (255, 120, 170),        # Pink: mouth / lips
    "neck": (210, 180, 120),         # Tan: neck & exposed upper chest skin
    "ribbon": (0, 210, 110),         # Emerald Green: neck ribbon / bow / tie (if present)
    "pendant": (160, 0, 80),         # Deep Crimson Wine: separate hanging body widget / pocket-watch / charm / badge / tassel (if present)
    "shirt": (240, 240, 240),        # Near-White: main shirt / upper torso + collar
    "coat": (40, 180, 170),          # Teal: outer jacket / coat sleeves / coat flaps (if present)
    "skirt": (40, 60, 140),          # Navy: skirt / shorts / lower garment (if present)
    "arm": (160, 235, 70),           # Lime: arms / sleeves / hands (if present)
    "leg": (180, 130, 230),          # Lavender: legs / stockings (if present)
}

BACKGROUND_SENTINEL = np.array([0.0, 0.0, 0.0], np.float32)


def build_color_id_prompt(tier: str = "head") -> str:
    lines = [
        "请将第一张二次元角色立绘转换为**严格同像素坐标的纯平涂语义分割色块图（Flat Color-ID Segmentation Map）**。",
        "严格遵守以下着色与渲染规则：",
        "1. **零阴影、零高光、零渐变、零黑色描边线**：原本的黑色轮廓线必须直接并入它所属的部件纯色块内，每个部件内部使用 100% 均匀的单一 RGB 纯色平涂；",
        "2. **角色剪影以外的背景保持 100% 纯黑 `(0, 0, 0)` 或纯透明**；",
        "3. 各部件必须严格使用以下指定 RGB 纯色区分：",
        "   - 前刘海（额头正前方的中央刘海发束）：纯红 `#FF2828` `(255, 40, 40)`",
        "   - 左右侧发（脸颊两侧垂下的鬓角与侧发束）：纯蓝 `#1E64FF` `(30, 100, 255)`",
        "   - 后发（脖子与肩膀后方露出的后层头发）：深紫 `#5A1EA0` `(90, 30, 160)`",
        "   - 马尾 / 双马尾 / 发髻（若存在）：品红 `#FF00C8` `(255, 0, 200)`",
        "   - 耳朵（露出的兽耳或人耳）：纯橙 `#FF8C00` `(255, 140, 0)`",
        "   - 脸部皮肤：亮黄 `#FFEB3C` `(255, 235, 60)`",
        "   - 双眼（含眼白、瞳孔与上下睫毛整块区域）：青色 `#00E6FF` `(0, 230, 255)`",
        "   - 左右眉毛（即使隔着刘海半透明可见也标出线条位置）：棕色 `#784114` `(120, 65, 20)`",
        "   - 嘴部（含上下唇与口腔）：粉红 `#FF78AA` `(255, 120, 170)`",
        "   - 脖子与领口露出的胸口皮肤：卡其色 `#D2B478` `(210, 180, 120)`",
        "   - 领口领结 / 蝴蝶结 / 领带（若存在）：翠绿 `#00D26E` `(0, 210, 110)`",
        "   - 身体上独立悬挂的可动小部件（如胸前/衣襟/腰间悬挂的怀表、吊坠、胸牌、流苏挂饰、铃铛等，若存在且与领口蝴蝶结分离）：深酒红 `#A00050` `(160, 0, 80)`",
        "   - 主躯干上衣（含衬衫、衣领及贴身马甲/背心主体）：浅灰白 `#F0F0F0` `(240, 240, 240)`",
    ]
    if tier == "fullbody":
        lines += [
            "   - 外层悬垂披肩 / 开襟外套左右翻领垂片（仅限躯干外侧独立悬垂的外披片，不含贴身马甲）：青绿 `#28B4AA` `(40, 180, 170)`",
            "   - 左右整条手臂与手部：黄绿 `#A0EB46` `(160, 235, 70)`",
            "   - 裙子 / 下装：藏青 `#283C8C` `(40, 60, 140)`",
            "   - 双腿：淡紫 `#B482E6` `(180, 130, 230)`",
        ]
    lines.append("{KEEP}")
    return "\n".join(lines)


def _nearest_aspect_for_canvas(w: int, h: int) -> str:
    ratio = w / float(h)
    best_k, best_d = "1:1", 1e9
    for k, (aw, ah) in (("1:1", (1, 1)), ("2:3", (2, 3)), ("3:4", (3, 4)), ("9:16", (9, 16)), ("4:3", (4, 3)), ("3:2", (3, 2)), ("16:9", (16, 9))):
        d = abs(ratio - (aw / float(ah)))
        if d < best_d:
            best_k, best_d = k, d
    return best_k


def classify_color_id_map(
    seg_rgba: np.ndarray,
    orig_rgba: np.ndarray,
    tier: str = "head",
) -> Dict[str, np.ndarray]:
    """Assign every foreground pixel of `orig_rgba` to its closest semantic palette class."""
    H, W = orig_rgba.shape[:2]
    if seg_rgba.shape[:2] != (H, W):
        seg_rgba = pm_resize(seg_rgba, W, H, cv2.INTER_NEAREST)

    active_keys = [
        "front_hair", "side_hair", "back_hair", "ponytail", "ear",
        "face", "eye", "brow", "mouth", "neck", "ribbon", "pendant", "shirt",
    ]
    if tier == "fullbody":
        active_keys += ["coat", "arm", "skirt", "leg"]

    pal_rgb = np.array([COLOR_ID_PALETTE[k] for k in active_keys], dtype=np.float32)  # [K, 3]
    fg = orig_rgba[..., 3] > 24

    # Median blur seg RGB slightly (3x3) to kill any 1px anti-aliased transition color between flat blocks
    seg_rgb = cv2.medianBlur(seg_rgba[..., :3], 3).astype(np.float32)
    seg_fg = (seg_rgba[..., 3] > 32) & (seg_rgb.max(axis=-1) > 18.0)

    # Nearest palette class on valid seg pixels
    dists = np.linalg.norm(seg_rgb[..., None, :] - pal_rgb[None, None, :, :], axis=-1)  # [H, W, K]
    cls_map = np.argmin(dists, axis=-1).astype(np.int32)

    # For foreground pixels in orig where seg accidentally left black/transparent gap, propagate nearest valid label
    valid = fg & seg_fg
    if valid.any() and (fg & (~valid)).any():
        _, (iy, ix) = ndi.distance_transform_edt(~valid, return_indices=True)
        cls_map = np.where(valid, cls_map, cls_map[iy, ix])

    masks: Dict[str, np.ndarray] = {}
    fg_area = max(1, int(fg.sum()))
    min_area = max(24, int(0.00015 * H * W))
    min_cc_base = max(32, int(0.00025 * fg_area))
    rel_cc_ratio = {
        "ribbon": 0.08, "pendant": 0.08, "shirt": 0.03, "skirt": 0.05,
        "neck": 0.05, "face": 0.05, "mouth": 0.12, "eye": 0.15,
        "arm": 0.05, "leg": 0.08, "coat": 0.03, "ear": 0.12,
        "front_hair": 0.01, "side_hair": 0.015, "back_hair": 0.008, "ponytail": 0.03,
    }
    for idx, key in enumerate(active_keys):
        m = fg & (cls_map == idx)
        # Morphological opening removes 1-2px color-quantization boundary speckles
        if key not in ("brow", "mouth", "eye"):
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(1)).astype(bool)
        if key == "leg" and int(m.sum()) < int(0.006 * fg_area):
            m[:] = False
        elif key == "ear" and int(m.sum()) < int(0.0008 * fg_area):
            m[:] = False
        elif int(m.sum()) < (10 if key in ("brow", "mouth") else min_area):
            m[:] = False
        elif key != "brow":
            ncc, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            if ncc > 1:
                max_a = int(st[1:, 4].max())
                thr = max(16 if key in ("mouth", "eye") else min_cc_base, int(rel_cc_ratio.get(key, 0.02) * max_a))
                keep_ids = np.flatnonzero(st[:, 4] >= thr)
                keep_ids = keep_ids[keep_ids > 0]
                m = np.isin(lab, keep_ids)
        masks[key] = m

    # Reassign pruned outlier speckles on `fg` to their nearest surviving semantic neighbor
    covered = np.zeros((H, W), bool)
    label_img = np.zeros((H, W), np.int32)
    for idx, key in enumerate(active_keys, 1):
        mk = masks[key]
        if mk.any():
            covered |= mk
            label_img[mk] = idx
    orphans = fg & (~covered)
    if covered.any() and orphans.any():
        _, (ry, rx) = ndi.distance_transform_edt(~covered, return_indices=True)
        reassigned = label_img[ry, rx]
        for idx, key in enumerate(active_keys, 1):
            if masks[key].any():
                masks[key] = masks[key] | (orphans & (reassigned == idx))
    return masks


def split_bilateral_masks(masks: Dict[str, np.ndarray], face_center_x: float) -> Dict[str, np.ndarray]:
    """Split symmetric parts (`eye`, `brow`, `side_hair`, `ear`, `arm`, `leg`) into anatomical R (x < mid) and L (x > mid)."""
    out = dict(masks)
    for key in ("eye", "brow", "side_hair", "ear", "arm", "leg"):
        if key not in masks:
            continue
        m = masks[key]
        H, W = m.shape
        xs = np.arange(W)[None, :]
        # Anatomical R = viewer left (x < face_center_x), Anatomical L = viewer right (x >= face_center_x)
        out[f"{key}_R"] = m & (xs < face_center_x)
        out[f"{key}_L"] = m & (xs >= face_center_x)
    if 'ponytail' in masks:
        from tail_axes import twin_masks
        for s,a in twin_masks(masks['ponytail'],face_center_x).items():out['ponytail_'+s]=a
    return out


def compute_scene_plan(orig_rgba: np.ndarray, masks: Dict[str, np.ndarray], norm_info: Dict, tier: str) -> Dict:
    """Derive head tilt `gamma`, anatomical R/L masks, dominant colors, and 16:9 macro boxes."""
    H, W = orig_rgba.shape[:2]
    face_bb = bbox_of(masks["face"] | masks["eye"] | masks["mouth"]) or [W // 4, H // 8, 3 * W // 4, 3 * H // 4]
    face_cx = 0.5 * (face_bb[0] + face_bb[2])

    from feature_guard import hair_guard
    hair_guard(masks)  # also covers review_plan replacements before bilateral splitting
    bilateral = split_bilateral_masks(masks, face_cx)
    masks.update(bilateral)

    # Measure head tilt angle gamma from eye centroids (anatomical R=left, L=right)
    gamma_deg = 0.0
    if masks["eye_R"].any() and masks["eye_L"].any():
        yr, xr = np.nonzero(masks["eye_R"])
        yl, xl = np.nonzero(masks["eye_L"])
        dx = float(xl.mean() - xr.mean())
        dy = float(yl.mean() - yr.mean())
        if dx > 20.0:
            gamma_deg = float(math.degrees(math.atan2(dy, dx)))

    # Decide animal ears (top of head) vs human ears (level with eyes/cheeks)
    ear_kind = "none"
    if masks["ear"].any():
        ye, _ = np.nonzero(masks["ear"])
        face_h = max(1, face_bb[3] - face_bb[1])
        ear_rel_y = (float(ye.mean()) - face_bb[1]) / float(face_h)
        ear_kind = "animal_ear" if ear_rel_y < 0.28 else "human_ear"

    hair_union = masks["front_hair"] | masks["side_hair"] | masks["back_hair"] | masks["ponytail"]
    skin_union = masks["face"] | masks["neck"]
    palette = sample_palette_clusters(orig_rgba, skin_mask=skin_union, hair_mask=hair_union)

    # 16:9 exact integer macro boxes for fine facial features & jaw-neck-collar junction
    def _macro_for(m: np.ndarray, default_box: List[int], pad: int = 28, min_short: int = 108) -> List[int]:
        bb = bbox_of(m) or default_box
        return snap_box_aspect(bb, aspect="16:9", pad=pad, min_short_px=min_short, canvas_wh=(W, H), keep_inside=True)

    fw, fh = face_bb[2] - face_bb[0], face_bb[3] - face_bb[1]
    eye_r_def = [int(face_bb[0] + 0.12 * fw), int(face_bb[1] + 0.35 * fh), int(face_bb[0] + 0.44 * fw), int(face_bb[1] + 0.58 * fh)]
    eye_l_def = [int(face_bb[0] + 0.56 * fw), int(face_bb[1] + 0.35 * fh), int(face_bb[0] + 0.88 * fw), int(face_bb[1] + 0.58 * fh)]
    mouth_def = [int(face_cx - 0.16 * fw), int(face_bb[1] + 0.68 * fh), int(face_cx + 0.16 * fw), int(face_bb[1] + 0.86 * fh)]
    jaw_neck_bb = bbox_of(masks["neck"]) or [int(face_cx - 0.25 * fw), int(face_bb[3] - 0.15 * fh), int(face_cx + 0.25 * fw), min(H, int(face_bb[3] + 0.30 * fh))]
    jaw_neck_bb = [
        min(jaw_neck_bb[0], int(face_bb[0] + 0.08 * fw)),
        min(jaw_neck_bb[1], int(face_bb[3] - 0.25 * fh)),
        max(jaw_neck_bb[2], int(face_bb[2] - 0.08 * fw)),
        max(jaw_neck_bb[3], min(H, int(face_bb[3] + 0.28 * fh))),
    ]

    macro_boxes = {
        "eye_R": _macro_for(masks["eye_R"], eye_r_def, pad=24, min_short=117),
        "eye_L": _macro_for(masks["eye_L"], eye_l_def, pad=24, min_short=117),
        "brow_R": _macro_for(masks["brow_R"] if masks["brow_R"].any() else masks["eye_R"], eye_r_def, pad=28, min_short=108),
        "brow_L": _macro_for(masks["brow_L"] if masks["brow_L"].any() else masks["eye_L"], eye_l_def, pad=28, min_short=108),
        "mouth": _macro_for(masks["mouth"], mouth_def, pad=28, min_short=108),
        "jaw_neck_collar": snap_box_aspect(jaw_neck_bb, aspect="16:9", pad=32, min_short_px=216, canvas_wh=(W, H), keep_inside=True),
    }

    # Check brow-under-bangs overlap (whether character uses anime see-through eyebrows)
    brow_union = masks["brow_R"] | masks["brow_L"]
    transbrow_recommended = bool(brow_union.any() and ((brow_union & masks["front_hair"]).sum() / max(1.0, float(brow_union.sum())) > 0.25))

    detected_parts = {k: int(v.sum()) for k, v in masks.items() if int(v.sum()) > 0}
    return {
        "tier": tier,
        "normalization": norm_info,
        "canvas_wh": [W, H],
        "face_bbox": face_bb,
        "face_center_x": round(face_cx, 2),
        "head_tilt_deg": round(gamma_deg, 3),
        "ear_kind": ear_kind,
        "transbrow_recommended": transbrow_recommended,
        "palette": {
            "skin_rgb": palette["skin_rgb"].round(1).tolist(),
            "hair_rgb": palette["hair_rgb"].round(1).tolist(),
        },
        "macro_boxes_16x9": macro_boxes,
        "detected_part_pixels": detected_parts,
    }


def render_color_id_overlay(orig_rgba: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:
    H, W = orig_rgba.shape[:2]
    vis = np.zeros((H, W, 3), np.float32)
    for key, col in COLOR_ID_PALETTE.items():
        if key in masks and masks[key].any():
            vis[masks[key]] = np.array(col, np.float32)
    orig_rgb = orig_rgba[..., :3].astype(np.float32)
    fg = orig_rgba[..., 3:4].astype(np.float32) / 255.0
    blend = np.clip((0.48 * orig_rgb + 0.52 * vis) * fg + 32.0 * (1.0 - fg), 0, 255).astype(np.uint8)
    return np.concatenate([blend, np.full((H, W, 1), 255, np.uint8)], -1)


def run_semantic_parse(
    input_image: str,
    work_dir: str,
    tier: str = "head",
    target_short_edge: int = 1024,
    backend: Optional[str] = None,
    color_id_image: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict:
    os.makedirs(work_dir, exist_ok=True)
    raw_orig = load_rgba(input_image)
    norm_orig, norm_info = normalize_canvas(raw_orig, target_short_edge=target_short_edge)
    norm_path = os.path.join(work_dir, "orig_normalized.png")
    save_rgba(norm_path, norm_orig)
    H, W = norm_orig.shape[:2]

    if color_id_image and not os.path.isfile(color_id_image):
        raise FileNotFoundError(color_id_image)
    if color_id_image:
        seg_rgba = load_rgba(color_id_image)
        if seg_rgba.shape[:2] != (H,W):raise ValueError('Color-ID must match the normalized canvas')
    else:
        aspect = _nearest_aspect_for_canvas(W, H)
        box = snap_box_aspect([0, 0, W, H], aspect=aspect, pad=0, canvas_wh=(W, H), keep_inside=False)
        crop_in = os.path.join(work_dir, "color_id_input.png")
        from p1_core_ops import pm_crop_resize
        aw, ah = [int(v) for v in aspect.split(":")]
        scale_k = max(1, int(round(1024.0 / min(aw, ah))))
        save_rgba(crop_in, pm_crop_resize(norm_orig, box, (aw * scale_k, ah * scale_k), cv2.INTER_LANCZOS4))

        runner = NB3Runner(cache_dir=os.path.join(work_dir, "nb3_cache"), backend=backend, model=model)
        pngs = runner.generate(
            tag="s1_color_id_map",
            prompt=build_color_id_prompt(tier=tier),
            images=[crop_in],
            aspect=aspect,
            image_size="1K",
            num_candidates=1,
            sanitize_alpha=False,
        )
        raw_seg = load_rgba(pngs[0])
        bx0, by0, bx1, by1 = [int(v) for v in box]
        rsz_seg = cv2.resize(raw_seg, (max(1, bx1 - bx0), max(1, by1 - by0)), interpolation=cv2.INTER_NEAREST)
        seg_rgba = np.zeros((H, W, 4), np.uint8)
        dx0, dy0, dx1, dy1 = max(0, bx0), max(0, by0), min(W, bx1), min(H, by1)
        if dx1 > dx0 and dy1 > dy0:
            seg_rgba[dy0:dy1, dx0:dx1] = rsz_seg[dy0 - by0:dy1 - by0, dx0 - bx0:dx1 - bx0]

    masks = classify_color_id_map(seg_rgba, norm_orig, tier=tier)
    from feature_guard import localize
    np.savez_compressed(os.path.join(work_dir, 'color_id_before_guard.npz'), **masks)
    guard = localize(masks)
    plan = compute_scene_plan(norm_orig, masks, norm_info, tier=tier)
    plan['feature_guard'] = guard
    plan['ownership_reviewed'] = False

    npz_path = os.path.join(work_dir, "color_id_masks.npz")
    np.savez_compressed(npz_path, **{k: v.astype(np.uint8) for k, v in masks.items()})
    ov_path = os.path.join(work_dir, "color_id_preview.png")
    save_rgba(ov_path, render_color_id_overlay(norm_orig, masks))
    plan_path = os.path.join(work_dir, "scene_plan.json")
    import hashlib
    from pathlib import Path
    plan["input_sha256"] = hashlib.sha256(Path(input_image).read_bytes()).hexdigest()
    plan["target_short_edge"] = target_short_edge
    plan['orig_sha256']=hashlib.sha256(Path(norm_path).read_bytes()).hexdigest()
    plan["paths"] = {"orig_normalized": norm_path, "masks_npz": npz_path, "overlay_preview": ov_path}
    review={
        'input_sha256':plan['input_sha256'],
        'canvas_wh':[W,H],
        'reviewed':False,
        'replace':{},
        'transbrow':plan['transbrow_recommended'],
        'skip_jobs':[],
        'part_prompts':{},
        'part_notes':{},
        'place_below':{},
        'layer_labels':{},
        'selected_candidates':{},
    }
    Path(work_dir,'ownership.template.json').write_text(json.dumps(review,indent=2),'utf8')
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    return plan


def main() -> None:
    ap = argparse.ArgumentParser(description="1-Call NB3 Color-ID Semantic Parser & Scene Planner")
    ap.add_argument("--input", required=True, help="Original character illustration PNG")
    ap.add_argument("--work-dir", required=True, help="Working directory for normalized canvas, masks, and scene_plan.json")
    ap.add_argument("--tier", choices=["head", "fullbody"], default="head")
    ap.add_argument("--short-edge", type=int, default=1024)
    ap.add_argument("--backend", default=None, help="Explicit generation backend: cohub|gemini|openai|command|manual (or set NB3_BACKEND)")
    ap.add_argument("--model", default=None, help="Optional explicit generation model ID (or set NB3_MODEL)")
    ap.add_argument("--color-id-image", default=None, help="Optional pre-generated Color-ID PNG")
    args = ap.parse_args()
    plan = run_semantic_parse(
        input_image=args.input,
        work_dir=args.work_dir,
        tier=args.tier,
        target_short_edge=args.short_edge,
        backend=args.backend,
        color_id_image=args.color_id_image,
        model=args.model,
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
