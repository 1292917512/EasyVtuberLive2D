# -*- coding: utf-8 -*-
"""Platform-agnostic, high-concurrency Nano Banana 3 runner & aspect-locked macro crop utilities.

Features:
  * Pluggable image backends (`--backend gemini|openai|cohub|aliyun|command|manual` or `NB3_BACKEND`):
      - `gemini`  : Direct REST call to Google Gemini API (`GEMINI_API_KEY` + explicit `NB3_MODEL`/`--model`).
      - `openai`  : OpenAI-compatible multimodal endpoint (`NB3_API_BASE` + `NB3_API_KEY` + explicit `NB3_MODEL`/`--model`).
      - `cohub`   : Cohub CLI adapter when `cohub` is installed and authenticated.
      - `aliyun`  : Aliyun DashScope native multimodal image API (`qwen-image-3.0-pro` default; ALIYUN_API_KEY / DASHSCOPE_API_KEY).
      - `command` : Custom shell template via `NB3_CMD_TEMPLATE`.
      - `manual`  : Exports input crops + prompts for offline generation and resumes once PNGs exist.
    (No implicit `auto` backend guessing — the executing Agent investigates the environment and selects explicitly.)
  * True parallel execution (`generate_batch(jobs, concurrency=5)`): flattens both independent parts
    and multiple candidates (`num_candidates`) across a `ThreadPoolExecutor` pool.
  * Dual Canvas-Lock framing (prepends `KEEP_HEAD` + appends `KEEP_TAIL`) to suppress recentering/zoom.
  * Automatic fake-transparency & solid-backdrop fallback (`sanitize_nb3_transparency`): detects opaque
    corners or rendered gray/white checkerboards (~5% NB3 edge case) and flood-keys the border cleanly.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import os
import random
import shutil
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image

from p1_core_ops import pm_crop_resize, pm_paste_box

class LocalCLIError(RuntimeError):
    """Preflight/argument failure, never retry as rate limiting."""



def find_git_bash() -> Optional[str]:
    """Resolve a real Git Bash (never WSL system32\\bash.exe which mangles C:/ paths)."""
    import shutil
    from pathlib import Path as _P
    candidates = []
    for env_k in ("GIT_BASH", "GIT_INSTALL_ROOT"):
        ev = os.environ.get(env_k)
        if ev:
            if env_k == "GIT_BASH":
                candidates.append(_P(ev))
            else:
                candidates.append(_P(ev) / "bin" / "bash.exe")
    candidates.append(_P(r"C:\Program Files\Git\bin\bash.exe"))
    candidates.append(_P(r"C:\Program Files (x86)\Git\bin\bash.exe"))
    for c in candidates:
        if c.is_file():
            return str(c)
    which_b = shutil.which("bash")
    if which_b and "system32" not in which_b.lower().replace("/", "\\"):
        return which_b
    return None

def cli_argv(binary, bash, prompt_file, args):
    from pathlib import Path
    exe = Path(binary)
    if exe.suffix.lower() in ('.cmd', '.bat'):
        shim = exe.with_suffix('')
        if not bash or not shim.is_file():
            raise LocalCLIError('Batch launcher cannot carry multiline prompts: need Git Bash and extensionless sibling or a native CLI')
        # Pass every value as a distinct argv entry, never interpolate shell text.
        # Append/remove a sentinel to retain trailing newlines. Fail before the CLI if read fails.
        return [bash, '-c', 'exe=$1; shift; text=$(cat "$0" && printf .) || exit 66; exec "$exe" generate "${text%.}" "$@"',
                Path(prompt_file).resolve().as_posix(), shim.resolve().as_posix(), *args]
    return [binary, 'generate', Path(prompt_file).read_text(encoding='utf8'), *args]


KEEP_HEAD = (
    "[CANVAS LOCK] Keep the EXACT same canvas aspect ratio, pixel scale, and pixel coordinates as the "
    "first reference image. Do NOT crop, zoom, pan, rotate, resize, or recenter the subject.\n"
)
KEEP_TAIL = (
    "严格保持与第一张输入图完全一致的画布比例、缩放和像素坐标（严禁移动、缩放、裁剪居中或重新构图），"
    "输出原生透明背景 PNG（非目标部件区域 100% 纯透明 alpha=0，严禁绘制灰白棋盘格背景），"
    "保持与原画完全一致的二次元赛璐璐线条粗细与上色画风。"
)
_KEEP_KEY = "严格保持与第一张输入图完全一致的画布比例"
_EXPLICIT_LOCK_MARKERS = (
    "[CANVAS LOCK]",
    "[CANVAS LOCK /",
    "CANVAS LOCK —",
    "Output ONE lossless RGBA PNG",
    "Output one lossless native RGBA PNG",
    "只输出目标笔触本色，原生无损 RGBA PNG",
)

SUPPORTED_ASPECTS: Dict[str, Tuple[int, int]] = {
    "1:1": (1, 1),
    "16:9": (16, 9),
    "9:16": (9, 16),
    "2:3": (2, 3),
    "3:2": (3, 2),
    "3:4": (3, 4),
    "4:3": (4, 3),
}
MACRO_16X9_WH = (1360, 765)


# ============================================================================
# Prompt Framing & Aspect-Locked Macro Boxes
# ============================================================================
def frame_canvas_locked_prompt(prompt: str, placeholder: str = "{KEEP}", contract: str = "rgba") -> str:
    """Frame prompt with canvas lock while respecting explicit output contracts (`rgba` | `face` | `white` | `raw`).

    Never append transparent `KEEP_TAIL` onto `face` or `white` contracts, or onto prompts that
    already carry a complete v9.3 self-contained contract block (prevents head/tail contradictions).
    """
    raw = prompt.strip()
    if contract == "raw" or (placeholder not in raw and any(m in raw for m in _EXPLICIT_LOCK_MARKERS)):
        return raw
    if contract in ("face", "white"):
        p = raw.replace(placeholder, "").strip()
        if not any(m in p for m in _EXPLICIT_LOCK_MARKERS):
            p = KEEP_HEAD + p
        return p
    p = raw.replace(placeholder, KEEP_TAIL).strip()
    if _KEEP_KEY not in p:
        p = p + "\n" + KEEP_TAIL
    if "[CANVAS LOCK]" not in p:
        p = KEEP_HEAD + p
    return p


def is_exact_aspect(w: int, h: int, aspect: str = "16:9") -> bool:
    aw, ah = SUPPORTED_ASPECTS[aspect]
    return int(w) * ah == int(h) * aw


def snap_box_aspect(
    bbox_xyxy: Sequence[int],
    aspect: str = "16:9",
    pad: int = 16,
    min_short_px: int = 90,
    canvas_wh: Tuple[int, int] = (1024, 1024),
    keep_inside: bool = True,
) -> List[int]:
    """Compute an exact integer-ratio crop box `[x0, y0, x1, y1]` covering `bbox_xyxy` + `pad`."""
    aw, ah = SUPPORTED_ASPECTS[aspect]
    x0, y0, x1, y1 = [int(v) for v in bbox_xyxy]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    need_w = max(1, (x1 - x0) + 2 * pad)
    need_h = max(1, (y1 - y0) + 2 * pad)
    k_min = int(math.ceil(min_short_px / min(aw, ah)))
    k = max(k_min, int(math.ceil(max(need_w / float(aw), need_h / float(ah)))))
    W, H = int(canvas_wh[0]), int(canvas_wh[1])
    while keep_inside and k > 1 and (aw * k > W or ah * k > H):
        k -= 1
    bw, bh = aw * k, ah * k
    bx0 = int(round(cx - bw / 2.0))
    by0 = int(round(cy - bh / 2.0))
    if keep_inside:
        bx0 = min(max(0, bx0), max(0, W - bw))
        by0 = min(max(0, by0), max(0, H - bh))
    return [bx0, by0, bx0 + bw, by0 + bh]


def macro_crop(
    rgba_canvas: np.ndarray,
    box: Sequence[int],
    aspect: str = "16:9",
    target_long_edge: int = 1360,
) -> np.ndarray:
    w, h = int(box[2] - box[0]), int(box[3] - box[1])
    if not is_exact_aspect(w, h, aspect):
        raise ValueError(f"Box {box} ({w}x{h}) does not match exact aspect {aspect}")
    aw, ah = SUPPORTED_ASPECTS[aspect]
    k = max(1, int(round(target_long_edge / float(max(aw, ah)))))
    out_wh = (aw * k, ah * k)
    return pm_crop_resize(rgba_canvas, box, out_wh, cv2.INTER_LANCZOS4)


def macro_place(rgba_macro: np.ndarray, box: Sequence[int], canvas_wh: Tuple[int, int]) -> np.ndarray:
    w, h = int(box[2] - box[0]), int(box[3] - box[1])
    mh, mw = rgba_macro.shape[:2]
    if abs((mw / float(mh)) - (w / float(h))) > 0.015:
        raise ValueError(f"Macro image {mw}x{mh} aspect ratio mismatches target box {w}x{h}")
    return pm_paste_box(rgba_macro, box, canvas_wh)


def load_rgba(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"))


def save_rgba(path: str, rgba: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    arr = rgba.copy()
    arr[arr[..., 3] == 0] = 0
    Image.fromarray(arr).save(path)


# ============================================================================
# Fake Checkerboard & Opaque Backdrop Fallback Sanitizer
# ============================================================================
def sanitize_nb3_transparency(rgba: np.ndarray, corner_patch: int = 12, tol: float = 22.0) -> Tuple[np.ndarray, Dict]:
    """Detect native alpha; if NB3 returned an opaque solid or fake checkerboard backdrop, flood-remove it."""
    H, W = rgba.shape[:2]
    a = rgba[..., 3]
    transparent_ratio = float((a < 16).mean())
    if transparent_ratio >= 0.02:
        out = rgba.copy()
        out[out[..., 3] == 0] = 0
        return out, {"native_alpha": True, "transparent_ratio": round(transparent_ratio, 4), "fallback_applied": False}

    # Check 4 corner patches to estimate 1 or 2 background colors (solid white/green/gray or 2-tone checkerboard)
    cp = min(corner_patch, H // 8, W // 8)
    corners = np.concatenate(
        [
            rgba[:cp, :cp, :3].reshape(-1, 3),
            rgba[:cp, W - cp:, :3].reshape(-1, 3),
            rgba[H - cp:, :cp, :3].reshape(-1, 3),
            rgba[H - cp:, W - cp:, :3].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)

    # K=2 k-means on corner pixels covers both uniform solid bg and 2-color gray/white checkerboard!
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, _, centers = cv2.kmeans(corners, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    c0, c1 = centers[0], centers[1]
    is_checker = float(np.linalg.norm(c0 - c1)) > 8.0 and float(np.max(np.abs(c0 - c0.mean()))) < 12.0 and float(np.max(np.abs(c1 - c1.mean()))) < 12.0

    rgb = rgba[..., :3].astype(np.float32)
    d0 = np.linalg.norm(rgb - c0[None, None, :], axis=-1)
    d1 = np.linalg.norm(rgb - c1[None, None, :], axis=-1)
    d_bg = np.minimum(d0, d1)
    cand_bg = (d_bg <= tol).astype(np.uint8)

    # Connected components touching the outer 2px image border
    ncc, labels = cv2.connectedComponents(cand_bg, connectivity=4)
    border_labels = set(np.unique(labels[0, :])) | set(np.unique(labels[-1, :])) | set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1]))
    border_labels.discard(0)
    bg_mask = np.isin(labels, list(border_labels))

    # Soft 1.5px anti-aliased ramp at foreground boundary
    out = rgba.copy()
    fringe = cv2.dilate(bg_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (~bg_mask)
    soft_a = np.clip((d_bg - tol * 0.4) / max(4.0, tol * 0.8), 0.0, 1.0)
    new_a = a.astype(np.float32) / 255.0
    new_a[bg_mask] = 0.0
    new_a[fringe] = np.minimum(new_a[fringe], soft_a[fringe])
    out[..., 3] = np.clip(np.round(new_a * 255.0), 0, 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out, {
        "native_alpha": False,
        "fake_checkerboard": is_checker,
        "bg_centers": centers.round(1).tolist(),
        "fallback_applied": True,
        "removed_ratio": round(float(bg_mask.mean()), 4),
    }


# ============================================================================
# Pluggable Backend Adapters (Explicit Selection Only — No Implicit Guessing)
# ============================================================================
# Jobs that benefit from #00FF00 green-screen + P0 ridge unmixing (white fabric / white fur vulnerable to white-bg flood-fill).
_ALIYUN_GREEN_TAGS = {
    "w1_ponytail", "w1_skirt", "w1_shirt", "w1_collar", "w1_arm_R", "w1_arm_L",
}


def _adapt_aliyun_prompt_to_green_screen(prompt: str) -> str:
    """Adapt RGBA-transparency instructions to a flat #00FF00 chroma-key backdrop for RGB-only image models."""
    g = str(prompt)
    pairs = [
        ("Output ONE lossless RGBA PNG with true 8-bit alpha.", "Output ONE clean cel-shaded layer painted on a pure green screen."),
        ("Output one lossless native RGBA PNG with a true 8-bit alpha channel.", "Output one clean cel-shaded layer painted on a pure green screen."),
        ("Outside the requested hair alpha is zero.", "Outside the requested hair is flat pure #00FF00 green."),
        ("Outside this layer alpha is exactly zero.", "Outside this layer is flat pure #00FF00 green."),
        ("No checkerboard, solid background, matte, cast shadow, border or label.", "No checkerboard, gradient, cast shadow, border or label — only flat #00FF00 green."),
        ("No painted backdrop, transparency grid, text, guides, other islands, frame, halo or drop shadow.", "No checkerboard grid, text, guides, other islands, frame, halo or drop shadow — only flat #00FF00 green."),
        ("real air gaps between loops or tails as true transparency", "real air gaps between loops or tails filled with solid #00FF00 green"),
        ("open air gaps", "open #00FF00 green gaps"),
        ("true transparency", "solid #00FF00 green background"),
        ("real transparency", "solid #00FF00 green background"),
        ("transparent background", "solid #00FF00 green background"),
        ("alpha = 0", "solid #00FF00 green"),
        ("alpha=0", "solid #00FF00 green"),
        ("alpha is exactly zero", "solid #00FF00 green"),
        ("alpha is zero", "solid #00FF00 green"),
        ("is completely empty", "is flat pure #00FF00 green"),
        ("stays completely empty", "is flat pure #00FF00 green"),
        ("transparent", "solid #00FF00 background"),
        ("Keep clean antialiasing only where appropriate.", "Keep clean antialiased edges directly against the flat #00FF00 background."),
    ]
    for a, b in pairs:
        g = g.replace(a, b)
    # Clean any residual standalone alpha wording that contradicts green screen
    g = g.replace("alpha channel", "clean edges").replace("8-bit alpha", "clean edges")
    g += (
        " CRITICAL BACKGROUND FORMAT: The output is an opaque RGB illustration on a single uniform, flat, pure chroma-key green "
        "background (#00FF00, exact RGB 0,255,0). Every pixel outside the requested layer's silhouette MUST be solid #00FF00 with "
        "zero gradient, zero glow, zero vignette, zero shadow and zero checkerboard. Never paint white, gray or black outside the "
        "requested part. Keep the exact framing, scale and pixel coordinates of image 1."
    )
    return g


VALID_BACKENDS: Tuple[str, ...] = ("cohub", "gemini", "openai", "aliyun", "command", "manual")


def resolve_backend(backend: Optional[str] = None) -> str:
    chosen = (backend if backend is not None else os.environ.get("NB3_BACKEND", "")).strip().lower()
    if not chosen or chosen == "auto":
        raise ValueError(
            "Explicit generation backend required (implicit 'auto' guessing is disabled): "
            f"investigate the environment (e.g. `python scripts/env_doctor.py`) and pass --backend {{{'|'.join(VALID_BACKENDS)}}} "
            "or set NB3_BACKEND."
        )
    if chosen not in VALID_BACKENDS:
        raise ValueError(f"Unsupported NB3 backend '{chosen}'; expected one of {VALID_BACKENDS}")
    return chosen


def _valid_png(path: str) -> bool:
    try:
        if not os.path.exists(path) or os.path.getsize(path) < 64:
            return False
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


@dataclass
class NB3Job:
    tag: str
    prompt: str
    images: List[str]
    aspect: str = "1:1"
    image_size: str = "2K"
    num_candidates: int = 1
    sanitize_alpha: bool = True
    contract: str = "rgba"


class NB3Runner:
    """Thread-safe, multi-backend Nano Banana 3 runner with batch concurrency and disk caching."""

    def __init__(
        self,
        cache_dir: str,
        backend: Optional[str] = None,
        model: Optional[str] = None,
        timeout_ms: int = 360000,
        max_retries: int = 3,
        backoff_s: Tuple[float, float] = (30.0, 60.0),
        log: Callable[[str], None] = print,
    ):
        self.cache_dir = cache_dir
        self.backend = resolve_backend(backend)
        env_model = os.environ.get("NB3_MODEL", "").strip() or None
        resolved_model = (model.strip() if isinstance(model, str) and model.strip() else None) or env_model
        if resolved_model:
            self.model = resolved_model
        elif self.backend == "cohub":
            self.model = "nano-banana-3"
        elif self.backend in ("gemini", "openai"):
            raise ValueError(
                f"Explicit model ID required for backend='{self.backend}': pass --model <provider_model_id> or set NB3_MODEL."
            )
        else:
            self.model = self.backend
        self.timeout_ms = int(timeout_ms)
        self.max_retries = int(max_retries)
        self.backoff_s = backoff_s
        self.log = log
        self._lock = threading.Lock()
        os.makedirs(cache_dir, exist_ok=True)

    def _tlog(self, msg: str) -> None:
        with self._lock:
            self.log(msg)

    # ------------------------------------------------------------------ Backend 1: Google Gemini REST API
    def _call_gemini_rest(self, prompt: str, images: Sequence[str], aspect: str, image_size: str, dst_prefix: str) -> Tuple[Dict, List[str]]:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set for backend='gemini'")
        base_url = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base_url}/models/{self.model}:generateContent?key={api_key}"

        parts = []
        for img_path in images:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
        parts.append({"text": prompt})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
                "imageConfig": {"aspectRatio": aspect, "imageSize": image_size},
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_ms / 1000.0) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        saved = []
        idx = 0
        for cand in raw.get("candidates", []):
            for part in (cand.get("content") or {}).get("parts", []):
                inl = part.get("inlineData") or part.get("inline_data")
                if inl and inl.get("data"):
                    dst = f"{dst_prefix}_{idx}.png"
                    with open(dst, "wb") as f:
                        f.write(base64.b64decode(inl["data"]))
                    if _valid_png(dst):
                        saved.append(dst)
                        idx += 1
        return {"backend": "gemini", "model": self.model, "images_count": len(saved)}, saved

    # ------------------------------------------------------------------ Backend 2: OpenAI-Compatible Multimodal Gateway
    def _call_openai_compat(self, prompt: str, images: Sequence[str], aspect: str, image_size: str, dst_prefix: str) -> Tuple[Dict, List[str]]:
        api_key = os.environ.get("NB3_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("NB3_API_BASE", "https://api.openai.com/v1").rstrip("/")
        if not api_key:
            raise RuntimeError("NB3_API_KEY is required for backend='openai'")
        content = []
        for img_path in images:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        content.append({"type": "text", "text": f"[aspect_ratio={aspect}, image_size={image_size}]\n{prompt}"})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "modalities": ["text", "image"],
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_ms / 1000.0) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        saved = []
        msg = ((raw.get("choices") or [{}])[0]).get("message") or {}
        # Handle inline base64 data URLs or structured image blocks
        blocks = msg.get("images") or (msg.get("content") if isinstance(msg.get("content"), list) else [])
        for idx, b in enumerate(blocks):
            u = ""
            if isinstance(b, dict):
                u = (b.get("image_url") or {}).get("url") or b.get("url") or b.get("b64_json") or ""
            dst = f"{dst_prefix}_{idx}.png"
            if u.startswith("data:image"):
                b64_part = u.split(",", 1)[1]
                with open(dst, "wb") as f:
                    f.write(base64.b64decode(b64_part))
            elif u.startswith(("http://", "https://")):
                urllib.request.urlretrieve(u, dst)
            elif len(u) > 128:
                with open(dst, "wb") as f:
                    f.write(base64.b64decode(u))
            if _valid_png(dst):
                saved.append(dst)
        return {"backend": "openai", "model": self.model, "images_count": len(saved)}, saved

    # ------------------------------------------------------------------ Backend 3: Cohub CLI (optional adapter)
    def _call_cohub_cli(self, prompt_file: str, images: Sequence[str], aspect: str, image_size: str, dst_prefix: str) -> Tuple[Dict, List[str]]:
        args = ["--model", self.model]
        for p in images:
            args += ["--image", str(p)]
        args += ["--param", f"aspect_ratio={aspect}", "--param", f"image_size={image_size}", "--timeout-ms", str(self.timeout_ms), "--json"]
        cmd = cli_argv(shutil.which('cohub') or 'cohub', find_git_bash(), prompt_file, args)
        r = subprocess.run(cmd, capture_output=True, timeout=self.timeout_ms / 1000.0 + 90.0)
        out = r.stdout.decode("utf-8", "replace")
        stderr = r.stderr.decode('utf8', 'replace')
        if r.returncode in (66,126,127) or (r.returncode and any(s in stderr.lower() for s in ('required option', 'unknown option', 'too many arguments'))):
            raise LocalCLIError(stderr[:350])
        if "{" not in out:
            return {"returncode": r.returncode, "stderr": stderr[-1000:]}, []
        txt = out[out.index("{"):]
        data = json.loads(txt[:txt.rfind("}") + 1])
        saved = []
        # Support Cohub `savedPaths` (including multi-output `*-outputs/` directories) first, then URL download
        for idx, sp in enumerate(data.get("savedPaths") or []):
            if isinstance(sp, str) and _valid_png(sp):
                dst = f"{dst_prefix}_{idx}.png"
                shutil.copyfile(sp, dst)
                saved.append(dst)
        if not saved:
            items = [o for o in data.get("output", []) if isinstance(o, dict) and o.get("type") == "image"]
            for idx, it in enumerate(items):
                url = (it.get("source") or {}).get("url")
                if url:
                    dst = f"{dst_prefix}_{idx}.png"
                    urllib.request.urlretrieve(url, dst)
                    if _valid_png(dst):
                        saved.append(dst)
        return data, saved

    # ------------------------------------------------------------------ Backend 3.5: Aliyun DashScope (Mengli fork)
    def _call_aliyun_rest(self, prompt: str, images: Sequence[str], aspect: str, image_size: str, dst_prefix: str, tag: str = "") -> Tuple[Dict, List[str]]:
        from io import BytesIO
        from urllib.parse import urlparse
        api_key = (
            os.environ.get("ALIYUN_API_KEY", "").strip()
            or os.environ.get("DASHSCOPE_API_KEY", "").strip()
        )
        creds_file = os.environ.get("ALIYUN_CREDS_FILE", "").strip()
        cred_base = ""
        if not api_key and creds_file and os.path.isfile(creds_file):
            with open(creds_file, encoding="utf-8") as cf:
                cc = json.loads(cf.read())
            api_key = cc.get("api_key", "").strip()
            cred_base = cc.get("base_url", "").strip()
        if not api_key:
            raise LocalCLIError("aliyun backend needs ALIYUN_API_KEY / DASHSCOPE_API_KEY or ALIYUN_CREDS_FILE")
        raw_base = (
            os.environ.get("ALIYUN_BASE_URL", "").strip()
            or cred_base
            or "https://dashscope.aliyuncs.com"
        ).rstrip("/")
        u = urlparse(raw_base)
        api_url = f"{u.scheme}://{u.netloc}/api/v1/services/aigc/multimodal-generation/generation"
        model = (
            (self.model if self.model and self.model != "aliyun" else "")
            or os.environ.get("ALIYUN_IMAGE_MODEL", "").strip()
            or "qwen-image-3.0-pro"
        )
        # Map aspect to a concrete DashScope size (area in [262144, 6553600], multiple of 64).
        _SIZE_MAP = {
            "1:1": "2048*2048",
            "2:3": "1664*2496",
            "3:2": "2496*1664",
            "16:9": "2048*1152",
            "9:16": "1152*2048",
        }
        req_size = _SIZE_MAP.get(str(aspect).strip(), None)

        cg_mode = os.environ.get("ALIYUN_CHROMA_GREEN", "auto").strip().lower()
        base_tag = tag.split("_", 0)[0]
        # token format in cache is f"{job.tag}_{fp16}_{suffix}" -> recover original job.tag prefix
        job_tag = tag
        for cand_tag in _ALIYUN_GREEN_TAGS:
            if tag == cand_tag or tag.startswith(cand_tag + "_"):
                job_tag = cand_tag
                break
        if cg_mode == "1":
            use_green = True
        elif cg_mode == "0":
            use_green = False
        else:
            # auto: white cloth + fluffy white cat tail use green screen (prevents white flood-fill holes);
            # hair, skin, cat ears and dark-blue ornaments use white backdrop (truer hair/skin hues).
            use_green = job_tag in _ALIYUN_GREEN_TAGS
        target_wh = None
        content = []
        for idx, p in enumerate(images[:3]):
            im = Image.open(p)
            if im.mode == "RGBA":
                bg = Image.new("RGBA", im.size, (0, 255, 0, 255) if use_green else (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im).convert("RGB")
            else:
                im = im.convert("RGB")
            if idx == 0:
                target_wh = im.size
            w, h = im.size
            max_edge = 2048
            if max(w, h) > max_edge:
                s = max_edge / float(max(w, h))
                im = im.resize((max(2, int(round(w * s)) // 2 * 2), max(2, int(round(h * s)) // 2 * 2)), Image.LANCZOS)
            buf = BytesIO()
            im.save(buf, format="PNG")
            content.append({"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")})
        if use_green:
            prompt = _adapt_aliyun_prompt_to_green_screen(prompt)
        content.append({"text": prompt})

        import time as _time
        base_params = {"n": 1, "watermark": False, "prompt_extend": False}
        if req_size:
            base_params["size"] = req_size
        variants = [
            base_params,
            {k: v for k, v in base_params.items() if k != "prompt_extend"},
            {k: v for k, v in base_params.items() if k not in ("prompt_extend", "size")},
        ]
        last_err = ""
        timeout_s = float(os.environ.get("ALIYUN_TIMEOUT", str(self.timeout_ms / 1000.0)))
        for vi, params in enumerate(variants):
            payload = {"model": model, "input": {"messages": [{"role": "user", "content": content}]}, "parameters": params}
            req = urllib.request.Request(
                api_url, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if os.environ.get("ALIYUN_DIRECT", "1") == "1" else urllib.request.build_opener()
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                urls = [
                    item["image"]
                    for ch in (data.get("output") or {}).get("choices", [])
                    for item in (ch.get("message") or {}).get("content", []) or []
                    if isinstance(item, dict) and item.get("image")
                ]
                if not urls:
                    last_err = f"no image in response: {str(data)[:300]}"
                    continue
                src_u = urls[0]
                if src_u.startswith("http://") or src_u.startswith("https://"):
                    with opener.open(src_u, timeout=120) as rr:
                        raw = rr.read()
                else:
                    raw = base64.b64decode(src_u.split(",", 1)[-1])
                im_raw = Image.open(BytesIO(raw))
                raw_mode = im_raw.mode
                im = im_raw.convert("RGB")
                raw_size = im.size
                if target_wh and im.size != target_wh:
                    im = im.resize(target_wh, Image.LANCZOS)
                dst = f"{dst_prefix}_0.png"
                if use_green:
                    from p0_matte_defringe import matte as _p0_matte
                    rgba_arr, est_bg = _p0_matte(im, mode="chroma")
                    rgba_im = Image.fromarray(rgba_arr, "RGBA")
                    rgba_im.save(dst, format="PNG")
                else:
                    im.save(dst, format="PNG")
                return {"backend": "aliyun", "model": model, "variant": vi, "raw_mode": raw_mode, "chroma_green": use_green, "job_tag": job_tag, "raw_size": list(raw_size), "saved_size": list(im.size)}, [dst] if _valid_png(dst) else []
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')[:300]}"
                if vi + 1 < len(variants):
                    _time.sleep(15.0)
                continue
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                continue
        raise RuntimeError(f"aliyun backend failed: {last_err}")

    # ------------------------------------------------------------------ Backend 4: Custom Command Template
    def _call_command_template(self, prompt_file: str, images: Sequence[str], aspect: str, image_size: str, dst_prefix: str) -> Tuple[Dict, List[str]]:
        tpl = os.environ["NB3_CMD_TEMPLATE"]
        dst = f"{dst_prefix}_0.png"
        cmd = tpl.format(
            prompt_file=prompt_file,
            image0=images[0] if images else "",
            images=" ".join(f'"{p}"' for p in images),
            aspect=aspect,
            image_size=image_size,
            out_png=dst,
        )
        r = subprocess.run(cmd, shell=True, capture_output=True, timeout=self.timeout_ms / 1000.0 + 60.0)
        saved = [dst] if _valid_png(dst) else []
        return {"backend": "command", "returncode": r.returncode}, saved

    # ------------------------------------------------------------------ Single Candidate Execution with Retry & Alpha Sanitizer
    def _run_one_candidate(
        self,
        tag: str,
        cand_idx: int,
        prompt_final: str,
        prompt_file: str,
        images: Sequence[str],
        aspect: str,
        image_size: str,
        sanitize_alpha: bool,
    ) -> List[str]:
        cand_png = os.path.join(self.cache_dir, f"{tag}_{cand_idx}.png")
        if _valid_png(cand_png):
            return [cand_png]

        if self.backend == "manual":
            task_path = os.path.join(self.cache_dir, f"{tag}_{cand_idx}.manual_task.json")
            with open(task_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "tag": tag,
                        "expected_output_png": cand_png,
                        "aspect_ratio": aspect,
                        "image_size": image_size,
                        "input_images": [os.path.abspath(p) for p in images],
                        "prompt": prompt_final,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            raise RuntimeError(f"Manual backend active: generate image using {task_path} and save to {cand_png}")

        tmp_prefix = os.path.join(self.cache_dir, f"_tmp_{tag}_c{cand_idx}")
        last_err = ""
        for att in range(self.max_retries + 1):
            t0 = time.time()
            try:
                if self.backend == "gemini":
                    meta, pngs = self._call_gemini_rest(prompt_final, images, aspect, image_size, tmp_prefix)
                elif self.backend == "openai":
                    meta, pngs = self._call_openai_compat(prompt_final, images, aspect, image_size, tmp_prefix)
                elif self.backend == "cohub":
                    meta, pngs = self._call_cohub_cli(prompt_file, images, aspect, image_size, tmp_prefix)
                elif self.backend == "aliyun":
                    meta, pngs = self._call_aliyun_rest(prompt_final, images, aspect, image_size, tmp_prefix, tag=tag)
                elif self.backend == "command":
                    meta, pngs = self._call_command_template(prompt_file, images, aspect, image_size, tmp_prefix)
                else:
                    raise ValueError(f"Unknown NB3 backend: {self.backend}")
            except LocalCLIError:
                raise
            except Exception as e:
                meta, pngs = {"error": str(e)}, []
                last_err = str(e)

            if pngs:
                final_paths = []
                for j, src_p in enumerate(pngs):
                    dst = cand_png if j == 0 else os.path.join(self.cache_dir, f"{tag}_{cand_idx}_{j}.png")
                    if sanitize_alpha:
                        rgba, s_info = sanitize_nb3_transparency(load_rgba(src_p))
                        save_rgba(dst, rgba)
                        meta["alpha_sanitize"] = s_info
                        if os.path.exists(src_p) and os.path.abspath(src_p) != os.path.abspath(dst):
                            os.remove(src_p)
                    else:
                        shutil.move(src_p, dst)
                    final_paths.append(dst)
                jname = f"{tag}.json" if cand_idx == 0 else f"{tag}.c{cand_idx}.json"
                meta["elapsed_s"] = round(time.time() - t0, 2)
                with open(os.path.join(self.cache_dir, jname), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
                self._tlog(f"[nb3 {tag}#c{cand_idx}] ok in {meta['elapsed_s']:.1f}s ({self.backend})")
                return final_paths

            err_file = os.path.join(self.cache_dir, f"{tag}.noimage_c{cand_idx}_a{att}.json")
            with open(err_file, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            if att < self.max_retries:
                wait = random.uniform(*self.backoff_s)
                self._tlog(f"[nb3 {tag}#c{cand_idx}] empty/rate-limited ({last_err[:80]}); backoff {wait:.0f}s ({att + 1}/{self.max_retries})")
                time.sleep(wait)

        raise RuntimeError(f"NB3 generation failed for {tag}#c{cand_idx} after {self.max_retries + 1} attempts: {last_err}")

    # ------------------------------------------------------------------ Public Single & Parallel Batch APIs
    def generate(
        self,
        tag: str,
        prompt: str,
        images: Sequence[str],
        aspect: str = "1:1",
        image_size: str = "2K",
        num_candidates: int = 1,
        use_cache: bool = True,
        sanitize_alpha: bool = True,
        concurrency: int = 4,
    ) -> List[str]:
        res = self.generate_batch(
            [NB3Job(tag=tag, prompt=prompt, images=list(images), aspect=aspect, image_size=image_size, num_candidates=num_candidates, sanitize_alpha=sanitize_alpha)],
            concurrency=min(concurrency, max(1, num_candidates)),
            use_cache=use_cache,
        )
        return res[tag]

    def generate_batch(self, jobs: Sequence[NB3Job], concurrency: int = 5, use_cache: bool = True,
                       only=None) -> Dict[str, List[str]]:
        """Reuse only identical inputs. Explicit partial reruns never purchase missing siblings."""
        import hashlib
        from pathlib import Path
        seen_fold: Dict[str, str] = {}
        for job in jobs:
            folded = job.tag.casefold()
            if folded in seen_fold and seen_fold[folded] != job.tag:
                raise ValueError(
                    f"Case-insensitive NB3 job tag collision on Windows/macOS: '{seen_fold[folded]}' vs '{job.tag}'"
                )
            seen_fold[folded] = job.tag
        fingerprints = {}
        pending = []
        results: Dict[str, List[str]] = {}
        for job in jobs:
            prompt_framed = frame_canvas_locked_prompt(job.prompt, contract=job.contract)
            fp_items = [
                self.backend,
                self.model,
                job.aspect,
                job.image_size,
                job.sanitize_alpha,
                prompt_framed,
                [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in job.images],
            ]
            if job.contract != "rgba":
                fp_items.append(job.contract)
            fp = hashlib.sha256(json.dumps(fp_items, ensure_ascii=False).encode()).hexdigest()
            fingerprints[job.tag] = fp
            index = Path(self.cache_dir)/(job.tag+'.index.json')
            previous = json.loads(index.read_text('utf8')) if index.is_file() else {}
            cached = [str(index.parent/Path(x).name) for x in previous.get('pngs',[])]
            if use_cache and (not only or job.tag not in only) and previous.get('fingerprint') == fp and len(cached)>=job.num_candidates and all(_valid_png(x) for x in cached[:job.num_candidates]):
                results[job.tag] = cached[:job.num_candidates]
                continue
            if os.environ.get('NB3_CACHE_ONLY') == '1':
                raise RuntimeError('Offline cache miss, no requests allowed: '+job.tag)
            if only and job.tag not in only:
                raise RuntimeError('Partial rerun blocked by absent or stale dependency: '+job.tag+'; no automatic extra requests')
            pending.append(job)
        jobs = pending
        tasks = []
        for job in jobs:
            if job.aspect not in SUPPORTED_ASPECTS:
                raise ValueError(f"Unsupported aspect '{job.aspect}'; expected one of {sorted(SUPPORTED_ASPECTS)}")
            for p in job.images:
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Input image missing for {job.tag}: {p}")
            prompt_final = frame_canvas_locked_prompt(job.prompt, contract=job.contract)
            p_prompt = os.path.join(self.cache_dir, f"{job.tag}.prompt.txt")
            p_index = os.path.join(self.cache_dir, f"{job.tag}.index.json")

            # Version candidate paths; never delete previously accepted results.
            import uuid
            suffix = uuid.uuid4().hex[:12] if (only or not use_cache) else 'base'
            token = f'{job.tag}_{fingerprints[job.tag][:16]}_{suffix}'

            with open(p_prompt, "w", encoding="utf-8") as f:
                f.write(prompt_final)
            for c in range(job.num_candidates):
                tasks.append((job, c, prompt_final, p_prompt, token))

        if tasks:
            per_tag_cands: Dict[str, Dict[int, List[str]]] = {}
            with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
                fut_map = {
                    pool.submit(
                        self._run_one_candidate,
                        token,
                        c,
                        prompt_final,
                        p_prompt,
                        job.images,
                        job.aspect,
                        job.image_size,
                        job.sanitize_alpha,
                    ): (job, c)
                    for job, c, prompt_final, p_prompt, token in tasks
                }
                for fut in as_completed(fut_map):
                    job, c = fut_map[fut]
                    pngs = fut.result()
                    per_tag_cands.setdefault(job.tag, {})[c] = pngs

            for job in jobs:
                if job.tag in results:
                    continue
                cmap = per_tag_cands.get(job.tag, {})
                ordered_pngs = []
                for c in sorted(cmap):
                    ordered_pngs.extend(cmap[c])
                results[job.tag] = ordered_pngs
                p_index = os.path.join(self.cache_dir, f"{job.tag}.index.json")
                with open(p_index, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "tag": job.tag,
                            "fingerprint": fingerprints[job.tag],
                            "backend": self.backend,
                            "model": self.model,
                            "aspect": job.aspect,
                            "image_size": job.image_size,
                            "pngs": [os.path.basename(p) for p in ordered_pngs],
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
        return results


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="High-Concurrency Nano Banana 3 Generation & Upscaling CLI (P-1 / P1)")
    ap.add_argument("--cache-dir", required=True, help="Output/cache directory for raw PNGs, prompts, and billing JSON")
    ap.add_argument("--tag", required=True, help="Job identifier tag (case-folded unique)")
    ap.add_argument("--prompt", default=None, help="Prompt string (mutually exclusive with --prompt-file)")
    ap.add_argument("--prompt-file", default=None, help="UTF-8 prompt text file path")
    ap.add_argument("--image", action="append", default=[], help="Reference image path (repeatable)")
    ap.add_argument("--aspect", default="1:1", choices=sorted(SUPPORTED_ASPECTS))
    ap.add_argument("--image-size", default="4K", choices=["1K", "2K", "4K"])
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--backend", default=None, choices=VALID_BACKENDS, help="Explicit generation backend (or set NB3_BACKEND)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--contract", default="raw", choices=["raw", "rgba", "white", "face"])
    ap.add_argument("--sanitize-alpha", action="store_true", help="Run transparency sanitizer (off by default for raw P-1 solid-backdrop masters)")
    args = ap.parse_args()

    if bool(args.prompt) == bool(args.prompt_file):
        raise ValueError("Provide exactly one of --prompt or --prompt-file")
    prompt_text = args.prompt if args.prompt is not None else open(args.prompt_file, encoding="utf-8").read()
    runner = NB3Runner(cache_dir=args.cache_dir, backend=args.backend, model=args.model)
    out = runner.generate_batch(
        [
            NB3Job(
                tag=args.tag,
                prompt=prompt_text,
                images=list(args.image),
                aspect=args.aspect,
                image_size=args.image_size,
                num_candidates=args.candidates,
                sanitize_alpha=args.sanitize_alpha,
                contract=args.contract,
            )
        ],
        concurrency=args.concurrency,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
