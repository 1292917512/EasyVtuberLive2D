# -*- coding: utf-8 -*-
"""Preflight Environment Doctor & Cost/Time Estimator (`env_doctor.py`).

Mandatory Step 0 preflight tool before spending any API quota.
Probes:
  1. Python scientific stack (numpy, scipy, opencv-python, Pillow, psd-tools or built-in binary fallback).
  2. Nano Banana 3 image generation backend readiness (`GEMINI_API_KEY`, `NB3_API_KEY`, `cohub`, etc.).
  3. P2 neural distillation runtime: local PyTorch + CUDA/MPS GPU + THA4 `mode_07` weights, OR flags
     automatic Colab / remote GPU bridge availability (`export_p2_colab_bundle.py`).
  4. P3 Cubism runtime verification & Editor export tools: Node.js + `live2dcubismcore.min.js` (or
     PurismCore / built-in Python triangle verifier) and optional `moc2cmo`.
  5. Upfront cost, API call count, and wall-clock time estimate across `eco` / `balanced` / `strict`
     quality tiers and `head` / `fullbody` scopes.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional

VALID_BACKENDS = ("cohub", "gemini", "openai", "command", "manual", "aliyun")


def probe_generation_backends() -> Dict:
    """Zero-dependency environment signal probe. Reports candidate signals without silently picking a default."""
    env_backend = os.environ.get("NB3_BACKEND", "").strip().lower() or None
    env_model = os.environ.get("NB3_MODEL", "").strip() or None
    cohub_bin = shutil.which("cohub")
    bash_bin = shutil.which("bash")
    cohub_needs_bash = bool(cohub_bin and os.path.splitext(cohub_bin)[1].lower() in (".cmd", ".bat") and not bash_bin)
    candidates = {
        "cohub": {
            "cli_detected": bool(cohub_bin),
            "cli_path": cohub_bin,
            "bash_for_windows_cmd_shim": bool(bash_bin) if os.name == "nt" else True,
            "windows_shim_missing_bash": cohub_needs_bash,
            "default_model": "nano-banana-3",
            "live_verified": False,
        },
        "gemini": {
            "api_key_env_present": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
            "model_env": env_model,
            "requires_explicit_model": True,
            "live_verified": False,
        },
        "openai": {
            "api_base_env_present": bool(os.environ.get("NB3_API_BASE")),
            "api_key_env_present": bool(os.environ.get("NB3_API_KEY") or os.environ.get("OPENAI_API_KEY")),
            "model_env": env_model,
            "requires_explicit_model": True,
            "live_verified": False,
        },
        "command": {
            "cmd_template_env_present": bool(os.environ.get("NB3_CMD_TEMPLATE")),
            "live_verified": False,
        },
        "manual": {
            "offline_task_export_available": True,
        },
    }
    explicit_valid = env_backend in VALID_BACKENDS
    return {
        "explicit_nb3_backend_env": env_backend,
        "explicit_backend_valid": explicit_valid,
        "explicit_nb3_model_env": env_model,
        "selection_policy": "agent_must_specify_explicitly_via_flag_or_NB3_BACKEND",
        "candidates": candidates,
    }


def _check_py_pkg(mod_name: str) -> Dict:
    try:
        m = importlib.import_module(mod_name)
        return {"available": True, "version": getattr(m, "__version__", "ok")}
    except Exception as e:
        return {"available": False, "error": str(e)}


def find_tha4_root(explicit: Optional[str] = None) -> Optional[str]:
    candidates = [
        explicit or "",
        os.environ.get("THA4_ROOT", ""),
        os.path.expanduser("~/talking-head-anime-4-demo"),
        os.path.abspath("talking-head-anime-4-demo"),

    ]
    for c in candidates:
        if c and os.path.isdir(c):
            w_check1 = os.path.join(c, "data", "tha4", "upscaler.pt")
            w_check2 = os.path.join(c, "data", "models", "mode_07")
            src_check = os.path.join(c, "src", "tha4")
            parts=('upscaler','face_morpher','eyebrow_decomposer','eyebrow_morphing_combiner','body_morpher')
            if os.path.isfile(os.path.join(src_check,'poser','modes','mode_07.py')) and any(
                    all(os.path.isfile(os.path.join(d,p+'.pt')) and os.path.getsize(os.path.join(d,p+'.pt'))>0 for p in parts)
                    for d in (os.path.dirname(w_check1),w_check2)):
                return os.path.abspath(c)
    return None


def find_cubism_core_js(explicit: Optional[str] = None) -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        explicit or "",
        os.environ.get("CUBISM_CORE", ""),
        os.path.join(here, "_vendor", "cubism", "live2dcubismcore.min.js"),
        os.path.expanduser("~/.cache/cubism/live2dcubismcore.min.js"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    return None


def estimate_cost_and_time(tier: str = "head", quality: str = "balanced", concurrency: int = 5, has_local_gpu: bool = True) -> Dict:
    """Estimate NB3 calls, extra VLM review overhead, and expected wall-clock duration."""
    # v9.3: Wave 0 (1) + Wave 1a/1b two-step M0 hair & 4-piece neckline + Wave 2 C+ 3-way eyeliner & native mouth.
    def requests(total, heavy):
        return 1 + total + (0 if quality=='eco' else heavy if quality=='balanced' else total-5+heavy)
    total_calls_low=requests(28,8) if tier=='head' else requests(30,9)
    total_calls_high=requests(32,10) if tier=='head' else requests(38,11)
    vlm_audit={'eco':'local gates + human review','balanced':'gates + targeted visual review','strict':'gates + independent full visual audit'}[quality]
    batches = (total_calls_high + max(1, concurrency) - 1) // max(1, concurrency)
    nb3_minutes = round(batches * 0.75, 1)  # ~45s per concurrent batch
    p2_minutes = 6.5 if has_local_gpu else 9.0  # Colab T4 upload/run/download ~9m
    p3_minutes = 1.5

    return {
        "tier": tier,
        "quality": quality,
        "concurrency": concurrency,
        "estimated_nb3_calls_range": [total_calls_low, total_calls_high],
        "assumptions": "pipeline_compute_minutes_ideal assumes 45s/batch without retries; typical_agent_production_minutes_range includes M0/P1/P3 visual inspection and targeted --only redraws",
        "attempt_ceiling_default_retries": 4*total_calls_high,
        "vlm_review_overhead": vlm_audit,
        "estimated_wall_time_minutes": {
            "p1_split_and_gates": round(nb3_minutes + 1.2, 1),
            "p2_distill": p2_minutes,
            "p3_compile_and_verify": p3_minutes,
            "total_end_to_end": round(nb3_minutes + 1.2 + p2_minutes + p3_minutes, 1),
        },
        "typical_agent_production_minutes_range": [90, 180] if tier == "head" else [120, 240],
    }


def run_env_doctor(
    target: str = "full_moc3",
    tier: str = "head",
    quality: str = "balanced",
    concurrency: int = 5,
    tha4_root_arg: Optional[str] = None,
    cubism_core_arg: Optional[str] = None,
) -> Dict:
    here = os.path.dirname(os.path.abspath(__file__))
    # 1. Core Python dependencies
    vendor = os.environ.get("PSD_TOOLS_VENDOR", "").strip()
    if vendor and os.path.isdir(vendor) and vendor not in sys.path:
        sys.path.insert(0, vendor)

    py_pkgs = {name: _check_py_pkg(name) for name in ("numpy", "scipy", "cv2", "PIL", "psd_tools")}
    p1_cpu_ready = all(py_pkgs[k]["available"] for k in ("numpy", "scipy", "cv2", "PIL"))
    psd_reader_mode = "psd-tools" if py_pkgs["psd_tools"]["available"] else "built-in-binary-codec"

    # 2. NB3 Backend Signals (no implicit auto-selection)
    nb3_probe = probe_generation_backends()

    # 3. GPU & THA4
    torch_info = _check_py_pkg("torch")
    cuda_ok = False
    mps_ok = False
    gpu_name = None
    if torch_info["available"]:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
        elif mps_ok:
            gpu_name = "Apple Silicon MPS"
    tha4_root = find_tha4_root(tha4_root_arg)
    p2_local_configured = bool(torch_info["available"] and (cuda_ok or mps_ok) and tha4_root)
    exporter_exists = os.path.isfile(os.path.join(here, "export_p2_colab_bundle.py"))

    # 4. P3 Runtime Verifier & Editor Converter
    node_bin = shutil.which("node")
    core_js = find_cubism_core_js(cubism_core_arg)
    moc2cmo_bin = shutil.which("moc2cmo")

    recommendations: List[str] = []
    if not p1_cpu_ready:
        missing = [k for k in ("numpy", "scipy", "cv2", "PIL") if not py_pkgs[k]["available"]]
        recommendations.append(f"Install required Python packages: pip install numpy scipy opencv-python Pillow (optional: psd-tools; missing: {missing})")
    if not nb3_probe["explicit_backend_valid"]:
        recommendations.append(
            "Select an explicit generation backend via `--backend {cohub|gemini|openai|command|manual}` or `NB3_BACKEND` "
            "(no implicit `auto` selection; for `gemini`/`openai`, also pass `--model` or set `NB3_MODEL`)."
        )
    if nb3_probe["candidates"]["cohub"]["windows_shim_missing_bash"]:
        recommendations.append(
            "Windows `cohub.cmd` detected without `bash` on PATH; install Git Bash or add its `bin` directory to PATH so multiline prompts pass cleanly."
        )
    if target == "full_moc3" and not p2_local_configured:
        reasons = []
        if not (cuda_ok or mps_ok):
            reasons.append("no local CUDA/MPS GPU in current Python interpreter")
        if not tha4_root:
            reasons.append("THA4 mode_07 source/weights not found (pass --tha4-root or set THA4_ROOT)")
        recommendations.append(
            f"Local P2 neural distillation not configured ({'; '.join(reasons)}). Options: "
            "(A) Use a Python interpreter with PyTorch GPU + THA4_ROOT / --tha4-root; "
            "(B) Run P2 on another GPU machine/Colab (input: PSD + Manifest -> output: rig_bundle.json + tha4_anchors.npz; reference exporter: `scripts/export_p2_colab_bundle.py`, requires user consent before uploading artwork); "
            "(C) Deliver P1 layered PSD only (`--mode analytic` is preview-only and cannot be packaged as a formal model)."
        )
    if target == "full_moc3" and not (node_bin and core_js):
        recommendations.append(
            "Official Live2D Cubism Core JS (`--cubism-core` or `CUBISM_CORE` -> live2dcubismcore.min.js) or Node.js not detected. "
            "Pure-Python geometry check works offline, but formal runtime audit and `package_vts.py` require Node.js + official Cubism Core."
        )

    all_estimates = {
        q: estimate_cost_and_time(tier=tier, quality=q, concurrency=concurrency, has_local_gpu=p2_local_configured)
        for q in ("eco", "balanced", "strict")
    }

    return {
        "target": target,
        "python_executable": sys.executable,
        "p1_ready": p1_cpu_ready,
        "psd_io_mode": psd_reader_mode,
        "python_packages": py_pkgs,
        "nb3_backend": nb3_probe,
        "p2_distill_env": {
            "local_gpu_configured": p2_local_configured,
            "local_gpu_ready": p2_local_configured,
            "cuda": cuda_ok,
            "mps": mps_ok,
            "gpu_name": gpu_name,
            "tha4_root": tha4_root,
            "remote_bundle_exporter_available": exporter_exists,
            "remote_gpu_verified": False,
            "analytic_preview_only_fallback_available": True,
        },
        "p3_compile_env": {
            "moc3_writer_ready": p1_cpu_ready,
            "node_available": bool(node_bin),
            "official_cubism_core_js": core_js,
            "moc2cmo_available": bool(moc2cmo_bin),
        },
        "selected_estimate": all_estimates[quality],
        "quality_tier_comparison": all_estimates,
        "action_items": recommendations,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Preflight environment probe & NB3 cost/time estimator")
    ap.add_argument("--target", choices=["p1_psd", "full_moc3"], default="full_moc3")
    ap.add_argument("--tier", choices=["head", "fullbody"], default="head")
    ap.add_argument("--quality", choices=["eco", "balanced", "strict"], default="balanced")
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--tha4-root", default=None, help="Optional explicit THA4 root directory")
    ap.add_argument("--cubism-core", default=None, help="Optional explicit path to live2dcubismcore.min.js")
    args = ap.parse_args()
    rep = run_env_doctor(
        target=args.target,
        tier=args.tier,
        quality=args.quality,
        concurrency=args.concurrency,
        tha4_root_arg=args.tha4_root,
        cubism_core_arg=args.cubism_core,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
