# -*- coding: utf-8 -*-
"""Google Colab / Remote GPU Bridge Exporter for P2 Neural Distillation (`export_p2_colab_bundle.py`).

When `env_doctor.py` detects that the user's machine has no local CUDA/MPS GPU or THA4 weights,
this script packages the lightweight P1 PSD + Manifest + self-contained P2 distiller scripts into:
  1. `<out_dir>/p2_colab_input.zip`
  2. `<out_dir>/p2_distill_colab.ipynb` (ready to upload & Run All on a free Google Colab T4 GPU)

After running (~4 min on Colab T4), the notebook automatically downloads `rig_bundle.json`,
which `p3_compiler.py` compiles locally on pure CPU in <2 seconds.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import zipfile


def _resolve_p2_script_closure(scripts_dir: str, entry: str = "p2_distill_cli") -> list[str]:
    root = Path(scripts_dir)
    local_mods = {p.stem for p in root.glob("*.py")}
    graph: dict[str, set[str]] = {}
    for p in root.glob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in local_mods:
                    deps.add(top)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in local_mods:
                        deps.add(top)
        graph[p.stem] = deps
    seen: set[str] = set()
    queue = [entry]
    while queue:
        cur = queue.pop()
        if cur not in seen and cur in local_mods:
            seen.add(cur)
            queue.extend(graph.get(cur, ()))
    return [f"{m}.py" for m in sorted(seen)]


def build_colab_notebook() -> dict:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Live2D P2 THA4 2.5D Neural Rig Distillation (Remote / Colab GPU Bridge)\n",
                "1. Ensure **Runtime → Change runtime type → T4 (or other CUDA) GPU** is enabled.\n",
                "2. Upload `p2_colab_input.zip` when prompted in Step 1 (or place it in `/content/p2_colab_input.zip`).\n",
                "3. Run all cells — both `rig_bundle.json` and `tha4_anchors.npz` will download when finished (~3–5 min). Note: THA4 weights are licensed under **CC BY-NC 4.0**."
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 1: Upload p2_colab_input.zip & unpack\n",
                "import os, zipfile\n",
                "if not os.path.exists('/content/p2_colab_input.zip'):\n",
                "    from google.colab import files\n",
                "    up = files.upload()\n",
                "    fn = next(iter(up.keys()))\n",
                "    if fn != 'p2_colab_input.zip':\n",
                "        os.rename(fn, '/content/p2_colab_input.zip')\n",
                "with zipfile.ZipFile('/content/p2_colab_input.zip', 'r') as zf:\n",
                "    zf.extractall('/content/p2_work')\n",
                "print('Unpacked:', os.listdir('/content/p2_work'))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 2: Fetch THA4 source & mode_07 weights (cached across runs)\n",
                "!pip install -q psd-tools scipy opencv-python-headless Pillow omegaconf\n",
                "import os\n",
                "THA_DIR = '/content/talking-head-anime-4-demo'\n",
                "if not os.path.exists(THA_DIR):\n",
                "    !git clone --depth 1 https://github.com/pkhungurn/talking-head-anime-4-demo.git {THA_DIR}\n",
                "os.makedirs(f'{THA_DIR}/data/tha4', exist_ok=True)\n",
                "HF_BASE = 'https://huggingface.co/pkhungurn/talking-head-anime-4-demo/resolve/main/data/tha4'\n",
                "for part in ['eyebrow_decomposer', 'eyebrow_morphing_combiner', 'face_morpher', 'body_morpher', 'upscaler']:\n",
                "    dst = f'{THA_DIR}/data/tha4/{part}.pt'\n",
                "    if not os.path.exists(dst) or os.path.getsize(dst) < 1024 * 1024:\n",
                "        !wget -q --show-progress -O {dst} {HF_BASE}/{part}.pt\n",
                "    if not os.path.exists(dst) or os.path.getsize(dst) < 1024 * 1024:\n",
                "        raise RuntimeError(f'Missing or incomplete THA4 weight {dst}; supply official mode_07 .pt weights from pkhungurn/talking-head-anime-4-demo.')\n",
                "print('THA4 weights ready!')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 3: Run 5x5 onion-peel distillation & nested expression rig solver\n",
                "import json\n",
                "cfg = json.load(open('/content/p2_work/job_config.json'))\n",
                "psd_p = '/content/p2_work/' + cfg['psd_filename']\n",
                "man_p = '/content/p2_work/' + cfg['manifest_filename']\n",
                "!python /content/p2_work/scripts/p2_distill_cli.py \\\n",
                "    --psd \"{psd_p}\" --manifest \"{man_p}\" \\\n",
                "    --mode tha4 --tha4-root /content/talking-head-anime-4-demo \\\n",
                "    --gpu-fraction 0.85 --out /content/rig_bundle.json\n",
                "from google.colab import files\n",
                "files.download('/content/rig_bundle.json')\n",
                "files.download('/content/tha4_anchors.npz')\n",
            ],
        },
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": "p2_distill_colab.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "cells": cells,
    }


def export_colab_bundle(psd_path: str, manifest_path: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    zip_path = os.path.join(out_dir, "p2_colab_input.zip")
    nb_path = os.path.join(out_dir, "p2_distill_colab.ipynb")

    psd_fn = os.path.basename(psd_path)
    man_fn = os.path.basename(manifest_path)
    job_cfg = {"psd_filename": psd_fn, "manifest_filename": man_fn}

    needed_scripts = _resolve_p2_script_closure(here, "p2_distill_cli")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(psd_path, arcname=psd_fn)
        zf.write(manifest_path, arcname=man_fn)
        zf.writestr("job_config.json", json.dumps(job_cfg, indent=2))
        for sc in needed_scripts:
            zf.write(os.path.join(here, sc), arcname=f"scripts/{sc}")

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(build_colab_notebook(), f, ensure_ascii=False, indent=2)

    return {
        "zip_bundle": zip_path,
        "colab_notebook": nb_path,
        "bundled_scripts_count": len(needed_scripts),
        "zip_size_mb": round(os.path.getsize(zip_path) / (1024 * 1024), 2),
        "next_step_after_colab": (
            "Place downloaded rig_bundle.json and tha4_anchors.npz together, generate profile with "
            "`python scripts/workflow.py fit-profile <p1_dir> <tag> <fit.json>`, then run "
            "`python scripts/workflow.py build <p1_dir> <tag> <build_dir> --profile <fit.json> --rig <rig_bundle.json> --reviewed-psd <PSD_SHA256>`"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export P1 PSD + Manifest as a ready-to-run Google Colab P2 GPU bundle")
    ap.add_argument("--psd", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    res = export_colab_bundle(args.psd, args.manifest, args.out_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
