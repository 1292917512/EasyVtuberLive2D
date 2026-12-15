# -*- coding: utf-8 -*-
"""One-Command End-to-End Orchestrator: Single Artwork -> Layered PSD -> VTube Studio Cubism .moc3.

Runs after `env_doctor.py` preflight & user quality/cost confirmation:
  1. P1 (`p1_pipeline.py`)       : 3-wave concurrent NB3 decomposition + PSD/Manifest + G1-G8/BH gates
  2. P2 (`p2_distill_cli.py`)    : THA4 neural 5x5 distillation (or Colab bundle export / analytic 2.5D)
  3. P3 (`p3_compiler.py`)       : Universal .moc3 / .physics3.json / .vtube.json compilation
  4. Verify (`p3_verifier.py`)   : Multi-pose 0-flip, UV, zero-crossing C^1 slope, and physics utilization gate
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from export_p2_colab_bundle import export_colab_bundle
from p1_pipeline import run_p1_pipeline
from p2_distill_cli import run_p2_distill
from p3_compiler import run_p3_compile
from p3_verifier import verify_model_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-End Single Image -> Live2D Cubism .moc3 Pipeline")
    ap.add_argument("--input", required=True, help="Input character PNG")
    ap.add_argument("--out-dir", required=True, help="Output workspace directory")
    ap.add_argument("--name", required=True, help="Character/model identifier")
    ap.add_argument("--tier", choices=["head", "fullbody"], default="head")
    ap.add_argument("--quality", choices=["eco", "balanced", "strict"], default="balanced")
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--short-edge", type=int, default=4096)
    ap.add_argument("--backend", default=None, help="Explicit generation backend: cohub|gemini|openai|command|manual (or set NB3_BACKEND)")
    ap.add_argument("--model", default=None, help="Optional explicit generation model ID (or set NB3_MODEL)")
    ap.add_argument("--stage", choices=["p1_only", "full"], default="full")
    ap.add_argument("--p2-mode", choices=["auto", "tha4", "analytic", "colab"], default="auto")
    ap.add_argument("--tha4-root", default=None)
    ap.add_argument("--cubism-core", default=None, help="Optional explicit path to live2dcubismcore.min.js")
    ap.add_argument("--gpu-fraction", type=float, default=0.25)
    ap.add_argument("--transbrow", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument('--reviewed-psd-sha256', help='Hash of the already reviewed P1 PSD; do not approve before inspection')
    import gate_policy
    gate_policy.add_args(ap)
    args = ap.parse_args()
    gate_policy.validate(args.bypass_gate, args.bypass_reason)

    t0 = time.time()
    p1_dir = os.path.join(args.out_dir, "p1_psd")
    p2_dir = os.path.join(args.out_dir, "p2_rig")
    p3_dir = os.path.join(args.out_dir, "p3_models")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.cubism_core:
        if not os.path.isfile(args.cubism_core):
            raise FileNotFoundError(f"CUBISM_CORE file not found: {args.cubism_core}")
        os.environ["CUBISM_CORE"] = os.path.abspath(args.cubism_core)

    # Stage 1: P1 Concurrent Decomposition
    p1_res = run_p1_pipeline(
        input_image=args.input,
        out_dir=p1_dir,
        tag=args.name,
        tier=args.tier,
        quality=args.quality,
        concurrency=args.concurrency,
        short_edge=args.short_edge,
        backend=args.backend,
        model=args.model,
    )
    summary = {"name": args.name, "tier": args.tier, "quality": args.quality, "p1": p1_res}

    p1_gate = gate_policy.resolve(p1_res.get('qc_errors') or ([] if p1_res['qc_pass'] else ['qc_failed']), args.bypass_gate, args.bypass_reason)
    if not p1_gate['ok']:
        print(json.dumps(summary,ensure_ascii=False,indent=2));gate_policy.emit(gate_policy.message(p1_gate,'run_end_to_end / P1 QC'));sys.exit(1)
    if args.stage == "p1_only":
        summary["total_elapsed_sec"] = round(time.time() - t0, 2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    psd_p = p1_res["package"]["psd"]
    man_p = p1_res["package"]["manifest"]
    from pathlib import Path
    from facial_geometry import sha
    actual=sha(Path(psd_p))
    if args.reviewed_psd_sha256!=actual:
        print(json.dumps(dict(status='P1_REVIEW_REQUIRED',psd=psd_p,manifest=man_p,sha256=actual),ensure_ascii=False));sys.exit(2)
    os.makedirs(p2_dir, exist_ok=True)

    # Stage 2: P2 Rig Distillation (or Colab GPU Bridge Export)
    if args.p2_mode == "colab":
        colab_res = export_colab_bundle(psd_p, man_p, p2_dir)
        summary["p2_colab_bridge"] = colab_res
        summary["total_elapsed_sec"] = round(time.time() - t0, 2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    rig_json = os.path.join(p2_dir, "rig_bundle.json")
    p2_bundle = run_p2_distill(
        psd_path=psd_p,
        manifest_path=man_p,
        out_json=rig_json,
        mode=args.p2_mode,
        tha4_root=args.tha4_root,
        gpu_fraction=args.gpu_fraction,
    )
    compile_rig_path = rig_json
    if not p2_bundle.get("preview_only") and str(p2_bundle.get("rig_source", "")).startswith("tha4"):
        from postfit import fit as postfit_rig
        cal_json = os.path.join(p2_dir, "calibrated.json")
        cal_cfg = {
            "source_sha256": p2_bundle["geometry"]["source_sha256"],
            "shoulder_extrapolate": True,
            "spatial_regularize": True,
            "match_tangents": True,
            "mouth_open_floor": True,
        }
        fitted = postfit_rig(Path(rig_json), cal_cfg)
        with open(cal_json, "w", encoding="utf-8") as cf:
            json.dump(fitted, cf, ensure_ascii=False, allow_nan=False)
        compile_rig_path = cal_json

    summary["p2"] = {
        "rig_source": p2_bundle["rig_source"],
        "elapsed_sec": p2_bundle["elapsed_sec"],
        "rig_bundle": rig_json,
        "calibrated_rig": compile_rig_path if compile_rig_path != rig_json else None,
    }

    # Stage 3: P3 Compilation & Verification
    t_p3 = time.time()
    p3_res = run_p3_compile(
        psd_path=psd_p,
        manifest_path=man_p,
        out_dir=p3_dir,
        name=args.name,
        rig_path=compile_rig_path,
        emit_transbrow=args.transbrow,
    )
    ver_std = verify_model_dir(p3_res["standard"]["model_dir"])
    ver_tb = verify_model_dir(p3_res["transbrow"]["model_dir"]) if p3_res.get("transbrow") else None

    summary['release_approved']=False
    summary['next_step']='Run runtime_audit.py for every model and inspect actual renders before package_vts.py'
    summary["p3"] = {
        "elapsed_sec": round(time.time() - t_p3, 2),
        "models": p3_res,
        "verification": {"standard": ver_std, "transbrow": ver_tb},
    }
    summary["total_elapsed_sec"] = round(time.time() - t0, 2)

    sum_path = os.path.join(args.out_dir, "end_to_end_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    errs = list(p1_res.get("qc_errors") or []) + list(ver_std["errors"]) + (list(ver_tb["errors"]) if ver_tb else [])
    gate_policy.enforce(errs, args.bypass_gate, args.bypass_reason, "run_end_to_end")


if __name__ == "__main__":
    main()
