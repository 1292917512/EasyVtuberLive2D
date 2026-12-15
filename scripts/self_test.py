# -*- coding: utf-8 -*-
"""Zero-Quota, Zero-GPU Self-Test Suite for `easyvtuber-live2d` (`self_test.py`).

Verifies all deterministic operators, fake-checkerboard transparency fallback, pure-Python PSD binary
round-trip, G1-G8/BH separated-state gates, Colab GPU bridge exporter, P2 analytic 2.5D + nested expression
solver, 2-link CubismPhysics auto-scale calibration, P3 .moc3 compilation, and runtime verification.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from export_p2_colab_bundle import export_colab_bundle
from nb3_runner import sanitize_nb3_transparency
from p1_core_ops import keep_single_main_component
from p1_qc_gate import run_qc_gate
from p2_distill_cli import run_p2_distill
from p3_compiler import run_p3_compile
from p3_verifier import analyze_evaluated_dump, build_verification_poses, eval_moc3_pure_python, verify_model_dir
from psd_packager import PSDLayer, _read_psd_binary, encode_mouth_mask_sqrt, write_package


def run_self_test() -> dict:
    t_all = time.time()
    results = {}
    from test_edges import run as edge_tests
    from p15_edges import refine_package
    from test_v86 import run as v86_tests
    results['v86']=v86_tests()
    results['edges']=edge_tests()

    import hashlib
    from pathlib import Path
    with tempfile.TemporaryDirectory() as scratch:
        from unittest.mock import patch
        from nb3_runner import NB3Job, NB3Runner, save_rgba
        with patch.dict(os.environ, {'NB3_BACKEND': ''}):
            for bad_be in (None, '', 'auto'):
                try:
                    NB3Runner(scratch, backend=bad_be, log=lambda _s: None)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f'implicit backend {bad_be!r} was not rejected')
        calls=[];runner=NB3Runner(scratch,backend='manual',log=lambda _s:None)
        def fake(tag,i,*a):
            calls.append(tag); dst=Path(scratch)/(tag+'.png');save_rgba(str(dst),np.zeros((128,128,4),np.uint8));assert dst.is_file();return [str(dst)]
        runner._run_one_candidate=fake
        jobs=[NB3Job('partA','target',[]),NB3Job('partB','sibling',[])]
        with patch.dict(os.environ,{'NB3_CACHE_ONLY':'0'}):
            original=runner.generate_batch(jobs);calls.clear();refresh=runner.generate_batch(jobs,only={'partA'})
            assert len(calls)==1 and calls[0].startswith('partA_') and original['partB']==refresh['partB']
            jobs[1].prompt='changed';calls.clear()
            try:runner.generate_batch(jobs,only={'partA'})
            except RuntimeError:pass
            else:raise AssertionError('stale sibling not detected')
        assert not calls
        results['local_rerun_no_sibling_requests']='PASS'
    # 1. Fake checkerboard & opaque backdrop sanitizer
    chk = np.zeros((128, 128, 4), np.uint8)
    yy, xx = np.indices((128, 128))
    is_light = ((yy // 8 + xx // 8) % 2 == 0)
    chk[..., :3] = np.where(is_light[..., None], 240, 204)
    chk[..., 3] = 255
    cv2.circle(chk, (64, 64), 32, (220, 80, 100, 255), -1)
    clean_chk, s_info = sanitize_nb3_transparency(chk)
    assert s_info["fallback_applied"] and clean_chk[0, 0, 3] == 0 and clean_chk[64, 64, 3] == 255, s_info
    results["fake_checkerboard_sanitizer"] = "PASS"

    # 2. Synthetic 39-layer full-body character (512x768)
    W, H = 512, 768

    def mk_ellipse(cx, cy, rx, ry, col, a=255):
        mask = np.zeros((H, W), np.uint8)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, int(a), -1, lineType=cv2.LINE_AA)
        im = np.zeros((H, W, 4), np.uint8)
        im[..., :3] = np.array(col[:3], np.uint8)[None, None, :]
        im[..., 3] = mask
        im[im[..., 3] == 0] = 0
        return keep_single_main_component(im)

    def mk_stroke(x0, y0, x1, y1, col, th=4):
        mask = np.zeros((H, W), np.uint8)
        cv2.line(mask, (int(x0), int(y0)), (int(x1), int(y1)), 255, th, lineType=cv2.LINE_AA)
        im = np.zeros((H, W, 4), np.uint8)
        im[..., :3] = np.array(col[:3], np.uint8)[None, None, :]
        im[..., 3] = mask
        im[im[..., 3] == 0] = 0
        return keep_single_main_component(im)

    traced_fg_hair = np.maximum(
        mk_ellipse(256, 128, 72, 38, (65, 75, 115)),
        np.maximum(mk_ellipse(174, 215, 22, 85, (65, 75, 115)), mk_ellipse(338, 215, 22, 85, (65, 75, 115))),
    )
    traced_fg_hair = np.maximum(traced_fg_hair, mk_ellipse(256, 185, 84, 52, (65, 75, 115)))

    layers_spec = [
        ("后发_BackHair", "back_hair", "back_hair", traced_fg_hair, True, None),
        ("马尾_Ponytail", "ponytail", "tail", mk_ellipse(355, 250, 35, 95, (75, 85, 130)), True, None),
        ("右猫耳_EarR", "ear_R", "ear_R", mk_ellipse(185, 95, 24, 32, (80, 90, 135)), True, None),
        ("左猫耳_EarL", "ear_L", "ear_L", mk_ellipse(327, 95, 24, 32, (80, 90, 135)), True, None),
        ("右腿_LegR", "leg_R", "leg_R", mk_ellipse(222, 590, 24, 110, (245, 222, 210)), True, None),
        ("左腿_LegL", "leg_L", "leg_L", mk_ellipse(290, 590, 24, 110, (245, 222, 210)), True, None),
        ("百褶裙_Skirt", "skirt", "skirt", mk_ellipse(256, 470, 78, 55, (45, 58, 98)), True, None),
        ("衬衫躯干_Shirt", "shirt", "shirt", mk_ellipse(256, 365, 68, 78, (242, 244, 248)), True, None),
        ("脖子_Neck", "neck", "neck", mk_ellipse(256, 275, 24, 36, (240, 216, 204)), True, None),
        ("领结_Ribbon", "ribbon", "ribbon", mk_ellipse(256, 315, 28, 18, (110, 175, 235)), True, None),
        ("右臂_ArmR", "arm_R", "arm_R", mk_ellipse(172, 390, 22, 85, (238, 240, 246)), True, None),
        ("左臂_ArmL", "arm_L", "arm_L", mk_ellipse(340, 390, 22, 85, (238, 240, 246)), True, None),
        ("右外套翻领_CoatFlapR", "coat_flap_R", "coat_flap_R", mk_ellipse(158, 405, 16, 35, (50, 65, 110)), True, None),
        ("左外套翻领_CoatFlapL", "coat_flap_L", "coat_flap_L", mk_ellipse(354, 405, 16, 35, (50, 65, 110)), True, None),
        ("脸_Face", "face_base", "face", mk_ellipse(256, 185, 76, 82, (248, 226, 214)), True, None),
        ("右腮红_BlushR", "cheek_blush", "face", mk_ellipse(208, 208, 16, 9, (245, 155, 155), a=90), True, None),
        ("左腮红_BlushL", "cheek_blush", "face", mk_ellipse(304, 208, 16, 9, (245, 155, 155), a=90), True, None),
        ("右眼白遮罩_EyeWhiteR", "eye_white_R", "eye_R", mk_ellipse(218, 185, 16, 12, (252, 252, 254)), True, None),
        ("右完整虹膜_IrisFullR", "iris_R", "eye_R", mk_ellipse(218, 185, 11, 12, (210, 110, 120)), True, "右眼白遮罩_EyeWhiteR"),
        ("右下眼线_EyelashLowerR", "eye_lower_lash_R", "eye_R", mk_stroke(206, 196, 232, 196, (60, 42, 42), 2), True, None),
        ("右外眼角折片_OuterCornerHookR", "outer_corner_hook_R", "eye_R", mk_stroke(202, 175, 205, 186, (48, 34, 34), 2), True, None),
        ("右上眼线睫毛_EyelashUpperR", "eye_upper_lash_R", "eye_R", mk_stroke(202, 174, 234, 175, (48, 34, 34), 4), True, None),
        ("右闭眼线_EyeClosedR", "eye_closed_R", "eye_R", mk_stroke(202, 192, 233, 192, (50, 35, 35), 3), False, None),
        ("右笑眼弧线_EyeSmileR", "eye_smile_R", "eye_R", mk_stroke(202, 184, 233, 184, (50, 35, 35), 3), False, None),
        ("左眼白遮罩_EyeWhiteL", "eye_white_L", "eye_L", mk_ellipse(294, 185, 16, 12, (252, 252, 254)), True, None),
        ("左完整虹膜_IrisFullL", "iris_L", "eye_L", mk_ellipse(294, 185, 11, 12, (210, 110, 120)), True, "左眼白遮罩_EyeWhiteL"),
        ("左下眼线_EyelashLowerL", "eye_lower_lash_L", "eye_L", mk_stroke(280, 196, 306, 196, (60, 42, 42), 2), True, None),
        ("左外眼角折片_OuterCornerHookL", "outer_corner_hook_L", "eye_L", mk_stroke(307, 186, 310, 175, (48, 34, 34), 2), True, None),
        ("左上眼线睫毛_EyelashUpperL", "eye_upper_lash_L", "eye_L", mk_stroke(278, 175, 310, 174, (48, 34, 34), 4), True, None),
        ("左闭眼线_EyeClosedL", "eye_closed_L", "eye_L", mk_stroke(279, 192, 310, 192, (50, 35, 35), 3), False, None),
        ("左笑眼弧线_EyeSmileL", "eye_smile_R" if False else "eye_smile_L", "eye_L", mk_stroke(279, 184, 310, 184, (50, 35, 35), 3), False, None),
        ("嘴_闭合_MouthClosed", "mouth_closed", "face", mk_stroke(245, 228, 267, 228, (95, 58, 58), 2), True, None),
        ("嘴型遮罩_MouthMask", "mouth_mask", "face", encode_mouth_mask_sqrt(mk_ellipse(256, 232, 11, 8, (220, 120, 130))[..., 3] / 255.0, (220, 120, 130)), False, None),
        ("口腔内部_MouthInner", "mouth_inner", "face", mk_ellipse(256, 232, 22, 18, (220, 125, 132)), False, "嘴型遮罩_MouthMask"),
        ("下唇线_MouthLower", "mouth_lower_lip", "face", mk_stroke(242, 239, 270, 239, (95, 58, 58), 2), False, None),
        ("上唇线_MouthUpper", "mouth_upper_lip", "face", mk_stroke(242, 225, 270, 225, (95, 58, 58), 2), False, None),
        ("右眉毛_EyebrowR", "brow_R", "brow_R", mk_stroke(205, 156, 232, 155, (115, 135, 190), 3), True, None),
        ("左眉毛_EyebrowL", "brow_L", "brow_L", mk_stroke(280, 155, 307, 156, (115, 135, 190), 3), True, None),
        ("右侧发_SideHairR", "side_hair_R", "side_hair_R", mk_ellipse(174, 215, 22, 85, (125, 145, 195)), True, None),
        ("左侧发_SideHairL", "side_hair_L", "side_hair_L", mk_ellipse(338, 215, 22, 85, (125, 145, 195)), True, None),
        ("前刘海_FrontBangs", "front_hair", "front_hair", mk_ellipse(256, 128, 72, 38, (135, 155, 205)), True, None),
    ]

    td = tempfile.mkdtemp(prefix="nb3_skill_selftest_")
    try:
        psd_ls = [PSDLayer(name=n, rgba=im, visible=v, clipping=(ct is not None)) for n, r, g, im, v, ct in layers_spec]
        metas = [{"role": r, "group": g, "clip_to": ct} for n, r, g, im, v, ct in layers_spec]
        pkg = write_package(td, "selftest_full", psd_ls, metas, head_tilt_deg=-3.5, tier="fullbody", extra_meta={"transbrow_recommended": True})

        rb_layers, rb_wh = _read_psd_binary(pkg["psd"])
        assert rb_wh == (W, H) and len(rb_layers) == len(psd_ls)
        for L0, L1 in zip(psd_ls, rb_layers):
            assert L0.name == L1.name and np.array_equal(L0.rgba, L1.rgba), L0.name
        results["psd_binary_roundtrip_39_layers"] = "PASS"

        qc = run_qc_gate(pkg["psd"], pkg["manifest"], pkg["composite"], os.path.join(td, "qc"), export_400=False)
        # A back silhouette tracing the foreground is a negative control, not a pass.
        assert any('BH1_contour_coincidence' in err for err in qc['all_errors']), qc
        results['reject_traced_back_hair']='PASS'
        psd_ls[0].rgba=mk_ellipse(256,236,46,64,(65,75,115))
        raw_pkg=write_package(td,'selftest_full',psd_ls,metas,head_tilt_deg=-3.5,tier='fullbody',extra_meta={'transbrow_recommended':True})
        pkg=raw_pkg
        qc=run_qc_gate(pkg['psd'],pkg['manifest'],pkg['composite'],os.path.join(td,'qc_fixed'),export_400=False)
        assert qc['pass'],qc['all_errors']
        results["p1_qc_gate"] = "PASS"
        original_hash=hashlib.sha256(Path(pkg['psd']).read_bytes()).hexdigest()
        stage=refine_package(pkg['psd'],pkg['manifest'],os.path.join(td,'p15'),'ready',pkg['composite'],export_400=False)
        assert stage['qc_pass'],stage['qc_errors']
        assert original_hash==hashlib.sha256(Path(pkg['psd']).read_bytes()).hexdigest()
        results['p15_roundtrip']={'raw_unchanged':True,'elapsed_sec':stage['elapsed_sec']}
        pkg=stage['package']
        try:refine_package(pkg['psd'],pkg['manifest'],os.path.join(td,'repeat'),'repeat',pkg['composite'],export_400=False)
        except ValueError as e:assert 'Already refined' in str(e)
        else:raise AssertionError('repeated refinement')

        cb = export_colab_bundle(pkg["psd"], pkg["manifest"], os.path.join(td, "colab"))
        assert os.path.exists(cb["zip_bundle"]) and os.path.exists(cb["colab_notebook"])
        import ast, zipfile
        with zipfile.ZipFile(cb["zip_bundle"], "r") as zf:
            z_scripts = {Path(n).stem: zf.read(n).decode("utf-8") for n in zf.namelist() if n.startswith("scripts/") and n.endswith(".py")}
        all_local = {p.stem for p in Path(HERE).glob("*.py")}
        assert "p2_distill_cli" in z_scripts
        for mod_name, src_code in z_scripts.items():
            for node in ast.walk(ast.parse(src_code)):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in all_local:
                    assert node.module.split(".")[0] in z_scripts, f"{mod_name} missing local dep {node.module}"
                elif isinstance(node, ast.Import):
                    for al in node.names:
                        if al.name.split(".")[0] in all_local:
                            assert al.name.split(".")[0] in z_scripts, f"{mod_name} missing local dep {al.name}"
        results["p2_colab_bridge_export"] = "PASS"

        t_p2 = time.time()
        rig_p = os.path.join(td, "rig_bundle.json")
        run_p2_distill(pkg["psd"], pkg["manifest"], rig_p, mode="analytic")
        results["p2_analytic_sec"] = round(time.time() - t_p2, 2)

        # Incremental revision contracts: `p15_edges --reuse-refined` + `workflow --reuse-rig`
        import copy as _copy
        from facial_geometry import sha as _sha
        from postfit import fit as _postfit
        from v9_head_distiller import LIVE2D_PARAM_X_9, LIVE2D_PARAM_Y_9, upsample_5x5_to_c1_grid
        from workflow import reuse_rig_for_source

        r02_ls = [_copy.deepcopy(x) for x in psd_ls]
        r02_ls[0].rgba = mk_ellipse(256, 236, 46, 64, (48, 132, 114))
        r02_raw = write_package(os.path.join(td, "r02_raw"), "selftest_r02", r02_ls, metas, head_tilt_deg=-3.5, tier="fullbody", extra_meta={"transbrow_recommended": True})
        r02_stage = refine_package(
            r02_raw["psd"], r02_raw["manifest"], os.path.join(td, "p15_r02"), "ready_r02",
            r02_raw["composite"], export_400=True, only=["back_hair"], reuse_refined=pkg["psd"],
        )
        assert r02_stage["qc_pass"], r02_stage["qc_errors"]
        r02_qc_rep = json.loads((Path(td) / "p15_r02/qc/qc_report.json").read_text("utf-8"))
        assert r02_qc_rep["tiles_400pct_filter"] == ["back_hair"] and 0 < r02_qc_rep["tiles_400pct_count"] <= 4, r02_qc_rep["tiles_400pct_count"]
        r01_rb, _ = _read_psd_binary(pkg["psd"])
        r02_rb, _ = _read_psd_binary(r02_stage["package"]["psd"])
        assert all(np.array_equal(a.rgba, b.rgba) for a, b in zip(r01_rb[1:], r02_rb[1:]))
        assert np.array_equal(r01_rb[0].rgba[..., 3], r02_rb[0].rgba[..., 3]) and not np.array_equal(r01_rb[0].rgba[..., :3], r02_rb[0].rgba[..., :3])
        try:
            refine_package(pkg["psd"], pkg["manifest"], os.path.join(td, "p15_dup"), "dup", pkg["composite"], export_400=False, only=["back_hair"], reuse_refined=pkg["psd"])
        except ValueError as e:
            assert "Already refined" in str(e)
        else:
            raise AssertionError("unchanged refined layer accepted in --reuse-refined")

        # Build synthetic uncalibrated THA4 v9 teacher rig on r01 to test `--reuse-rig` positive & negative guards
        from p2_distill_cli import compute_head_framing_and_boxes, distill_head_analytic
        tha_dir = Path(td) / "r01_tha"
        tha_dir.mkdir()
        tha_rig_obj = json.loads(Path(rig_p).read_text("utf-8"))
        _fr_tmp, _gboxes_tmp = compute_head_framing_and_boxes(r01_rb, json.loads(Path(pkg["manifest"]).read_text("utf-8")))
        _ana_groups, _ = distill_head_analytic(_fr_tmp, {k: v for k, v in _gboxes_tmp.items() if k != "body"})
        for _gk, _gv in _ana_groups.items():
            tha_rig_obj["head"]["groups"].setdefault(_gk, _gv)
        tha_rig_obj["preview_only"] = False
        tha_rig_obj["rig_source"] = "tha4_v9_phaselocked_4depth_9x9"
        tha_rig_obj["head"]["param_x_keys"] = LIVE2D_PARAM_X_9
        tha_rig_obj["head"]["param_y_keys"] = LIVE2D_PARAM_Y_9
        for gd in tha_rig_obj["head"]["groups"].values():
            rest_g = np.asarray(gd["rest_points_canvas"], float)
            kfs5 = np.asarray(gd["keyform_points_canvas"], float)
            gd["keyform_points_canvas"] = upsample_5x5_to_c1_grid(kfs5, rest_g).tolist()
        tha_rig_obj["expressions"]["teacher"] = {
            "eye_wink_L": {"reliable": True},
            "eye_wink_R": {"reliable": True},
            "eye_happy_wink_L": {"reliable": True},
            "eye_happy_wink_R": {"reliable": True},
            "mouth": {"reliable": True, "open": [0.0, 0.5, 1.0], "motion": [0.0, 0.5, 1.0]},
        }
        tha_rig_p = tha_dir / "rig_bundle.json"
        tha_rig_p.write_text(json.dumps(tha_rig_obj), "utf-8")
        np.savez_compressed(
            tha_dir / "tha4_anchors.npz",
            framing_json=json.dumps(tha_rig_obj["framing"]),
            canvas_wh=np.array([W, H]),
            **{f"{lbl}_{i}_{j}": np.zeros((512, 512, 4), np.float32) for lbl in ("merged", "warped") for i in (0, 2, 4) for j in (0, 2, 4)},
        )
        r02_pkg = r02_stage["package"]
        r02_stamp = {"psd": _sha(Path(r02_pkg["psd"])), "manifest": _sha(Path(r02_pkg["manifest"]))}
        r02_p2 = Path(td) / "r02_p2"
        prov = reuse_rig_for_source(tha_rig_p, Path(r02_pkg["psd"]), Path(r02_pkg["manifest"]), r02_p2, r02_stamp, base_psd=Path(pkg["psd"]))
        assert prov["changed_rgb_only_layers"] == ["后发_BackHair"] and prov["changed_alpha_layers"] == [], prov
        assert (r02_p2 / "tha4_anchors.npz").is_file()
        r02_cal = _postfit(r02_p2 / "rig_bundle.json", {"source_sha256": r02_stamp, "match_tangents": True, "mouth_open_floor": True})
        assert r02_cal["geometry"]["source_sha256"] == r02_stamp

        # Negative 1: calibrated rig passed to --reuse-rig must be rejected
        cal_tmp = tha_dir / "calibrated.json"
        cal_tmp.write_text(json.dumps(r02_cal), "utf-8")
        try:
            reuse_rig_for_source(cal_tmp, Path(r02_pkg["psd"]), Path(r02_pkg["manifest"]), Path(td) / "bad_cal", r02_stamp)
        except ValueError as e:
            assert "uncalibrated" in str(e)
        else:
            raise AssertionError("calibrated.json was not rejected by --reuse-rig")

        # Negative 2: shifted eye geometry must be rejected
        bad_eye_ls = [_copy.deepcopy(x) for x in r02_rb]
        idx_ew = next(i for i, m in enumerate(metas) if m["role"] == "eye_white_R")
        bad_eye_ls[idx_ew].rgba = mk_ellipse(224, 189, 16, 12, (252, 252, 254))
        bad_eye_pkg = write_package(os.path.join(td, "bad_eye"), "bad_eye", bad_eye_ls, metas, head_tilt_deg=-3.5, tier="fullbody")
        try:
            reuse_rig_for_source(
                tha_rig_p, Path(bad_eye_pkg["psd"]), Path(bad_eye_pkg["manifest"]), Path(td) / "bad_eye_p2",
                {"psd": _sha(Path(bad_eye_pkg["psd"])), "manifest": _sha(Path(bad_eye_pkg["manifest"]))},
            )
        except ValueError as e:
            assert "facial geometry changed" in str(e)
        else:
            raise AssertionError("shifted eye geometry was not rejected by --reuse-rig")

        # Negative 3: ponytail expanded beyond distilled `tail` lattice box must be rejected
        bad_tail_ls = [_copy.deepcopy(x) for x in r02_rb]
        idx_pt = next(i for i, m in enumerate(metas) if m["role"] == "ponytail")
        bad_tail_ls[idx_pt].rgba = mk_ellipse(390, 340, 85, 190, (75, 85, 130))
        bad_tail_pkg = write_package(os.path.join(td, "bad_tail"), "bad_tail", bad_tail_ls, metas, head_tilt_deg=-3.5, tier="fullbody")
        try:
            reuse_rig_for_source(
                tha_rig_p, Path(bad_tail_pkg["psd"]), Path(bad_tail_pkg["manifest"]), Path(td) / "bad_tail_p2",
                {"psd": _sha(Path(bad_tail_pkg["psd"])), "manifest": _sha(Path(bad_tail_pkg["manifest"]))},
            )
        except ValueError as e:
            assert "exceeds distilled" in str(e)
        else:
            raise AssertionError("out-of-lattice tail expansion was not rejected by --reuse-rig")
        results["incremental_revision_contracts"] = "PASS"

        t_p3 = time.time()
        comp = run_p3_compile(pkg["psd"], pkg["manifest"], os.path.join(td, "p3"), "selftest_full", rig_path=rig_p, emit_transbrow="yes")
        assert comp["standard"]["physics_verification"]["all_pass"], comp["standard"]["physics_verification"]
        results["p3_compile_2models_sec"] = round(time.time() - t_p3, 2)
        results["physics_auto_calibration"] = comp["standard"]["physics_verification"]["channels"]

        moc_file = comp["transbrow"]["moc3_path"]
        poses, px, py = build_verification_poses()
        py_ver = analyze_evaluated_dump(eval_moc3_pure_python(moc_file, poses), px, py)
        assert py_ver["pass"], py_ver
        results["p3_pure_python_verifier"] = py_ver

        # If CUBISM_CORE is configured in env, also verify against Official Core JS
        if os.environ.get("CUBISM_CORE") and os.path.isfile(os.environ["CUBISM_CORE"]):
            off_ver = verify_model_dir(comp["transbrow"]["model_dir"])
            assert off_ver["pass"] and off_ver["consistency"] == 1, off_ver
            results["p3_official_cubism_core_verifier"] = off_ver
            import contextlib,io
            from runtime_audit import audit
            from vts_sim_audit import run_vts_sim_audit
            with contextlib.redirect_stdout(io.StringIO()):
                ev=audit(Path(comp['standard']['model_dir']),Path(pkg['composite']),Path(td)/'dual')
            assert ev['filter_samples'] and (Path(td)/'dual/filter_00.png').is_file()
            assert not ev['failures'], ev['failures']
            assert ev['preview_only'] and not ev['release_approved']
            vsim = run_vts_sim_audit(Path(comp['standard']['model_dir']), Path(td)/'dual/vts_sim.json')
            assert vsim['passed'], vsim
            from compare_core import Probe
            from motion_probe import sample as sample_motion
            mp_rep = sample_motion(Probe(Path(comp['standard']['model_dir'])))
            for grp_scan in mp_rep['local_vertex_scan'].values():
                for ax_scan in grp_scan.values():
                    if ax_scan is not None:
                        assert ax_scan['min_active_px_per_deg'] >= 0.01
                        assert ax_scan['exposed_flags'] == 0, ax_scan
            results['runtime_evidence']={'paired_crops':len(ev['filter_samples']),'checks':ev['failures'],'vts_sim':'PASS','motion_probe':'PASS','preview_only':True}

        results["total_selftest_sec"] = round(time.time() - t_all, 2)
        return results
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    res = run_self_test()
    print(json.dumps(res, ensure_ascii=False, indent=2))
