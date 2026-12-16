"""Profile generator and local P2/P3 runner. Intentionally contains no generation backend."""
import argparse, copy, json, os, sys
from pathlib import Path
import numpy as np
from facial_geometry import sha, extract
from postfit import fit
import gate_policy


def read(f): return json.loads(f.read_text('utf-8-sig'))
def save(f, v): f.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False), 'utf8')


def reuse_rig_for_source(old_rig_path, psd, man, p2_dir, stamp, base_psd=None):
    """Verify geometric & deformer-support compatibility and rebind an uncalibrated THA4 rig to a revised PSD."""
    from p1_core_ops import alpha_bbox
    from p2_distill_cli import HEAD_GROUP_LATTICE_N
    from psd_packager import read_psd_layers

    if not old_rig_path.is_file():
        raise FileNotFoundError(old_rig_path)
    old_rig = read(old_rig_path)
    if 'calibration' in old_rig:
        raise ValueError('Pass the uncalibrated teacher rig_bundle.json (e.g. r01/build/p2/rig_bundle.json) to --reuse-rig, not calibrated.json')
    if old_rig.get('preview_only', True) or not str(old_rig.get('rig_source', '')).startswith('tha4'):
        raise ValueError('--reuse-rig requires a verified THA4 teacher rig, not an analytic preview')
    anchors = old_rig_path.with_name('tha4_anchors.npz')
    if str(old_rig.get('rig_source', '')).startswith('tha4_v9') and not anchors.is_file():
        raise FileNotFoundError(f'tha4_anchors.npz must sit next to {old_rig_path} for v9 THA4 audit')

    old_geo = old_rig['geometry']
    if base_psd is not None:
        if not base_psd.is_file():
            raise FileNotFoundError(base_psd)
        if sha(base_psd) != (old_geo.get('source_sha256') or {}).get('psd'):
            raise ValueError('--base-psd SHA256 does not match the source PSD of --reuse-rig')

    actual_geo, _ = extract(psd, man, p2_dir)
    for k in ('canvas_wh', 'head_tilt_deg', 'basis', 'layer_names', 'eyes', 'mouth'):
        if actual_geo.get(k) != old_geo.get(k):
            raise ValueError(f'--reuse-rig rejected: facial geometry changed in {k!r}; run full P2 THA4 distillation')

    m_data = read(man)
    layers, (W, H) = read_psd_layers(str(psd))
    if [int(W), int(H)] != list(old_rig.get('canvas') or []):
        raise ValueError('--reuse-rig rejected: PSD canvas dimensions changed')
    if len(layers) != len(m_data['layers']) or any(l.name != x['name'] for l, x in zip(layers, m_data['layers'])):
        raise ValueError('PSD and manifest layer order/name mismatch')
    if abs(float(m_data.get('head_tilt_deg', 0.0)) - float(old_rig.get('head_tilt_deg', 0.0))) > 1e-3:
        raise ValueError('--reuse-rig rejected: manifest head_tilt_deg changed')

    fr = old_rig.get('framing') or {}
    role_to_layers = {}
    for l, meta in zip(layers, m_data['layers']):
        role_to_layers.setdefault(meta['role'], []).append(l)

    def _union_bb(ls, thr=16):
        bbs = [alpha_bbox(x.rgba, thr=thr) for x in ls]
        bbs = [b for b in bbs if b is not None]
        if not bbs:
            return None
        return [min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs)]

    face_bb = _union_bb(role_to_layers.get('face_base', []), thr=16)
    if face_bb and 'face_bbox' in fr:
        if max(abs(float(a) - float(b)) for a, b in zip(face_bb, fr['face_bbox'])) > 2.0:
            raise ValueError(f"--reuse-rig rejected: face_base silhouette bbox shifted ({face_bb} vs {fr['face_bbox']}); run full P2 THA4 distillation")
    hair_ls = (role_to_layers.get('front_hair', []) + role_to_layers.get('back_hair', [])
               + role_to_layers.get('side_hair_R', []) + role_to_layers.get('side_hair_L', []))
    hair_bb = _union_bb(hair_ls, thr=16)
    if hair_bb and 'hair_top_y' in fr and abs(float(hair_bb[1]) - float(fr['hair_top_y'])) > 4.0:
        raise ValueError(f"--reuse-rig rejected: hair crown top shifted ({hair_bb[1]} vs {fr['hair_top_y']}); run full P2 THA4 distillation")
    collar_bbs = [alpha_bbox(x.rgba, thr=0) for x in role_to_layers.get('collar', [])]
    collar_bbs = [b for b in collar_bbs if b is not None]
    if collar_bbs and 'collar_y' in fr and 'collar_y' not in m_data:
        cur_collar_y = float(min(b[1] for b in collar_bbs))
        if abs(cur_collar_y - float(fr['collar_y'])) > 2.0:
            raise ValueError(f"--reuse-rig rejected: collar_y shifted ({cur_collar_y} vs {fr['collar_y']}); run full P2 THA4 distillation")

    old_groups = ((old_rig.get('head') or {}).get('groups') or {})
    tracked_head_groups = set(HEAD_GROUP_LATTICE_N) - {'body'}
    for l, meta in zip(layers, m_data['layers']):
        if not l.visible or l.clipping:
            continue
        grp = meta['group']
        if grp not in tracked_head_groups:
            continue
        bb = alpha_bbox(l.rgba, thr=0)
        if bb is None:
            continue
        if grp not in old_groups:
            raise ValueError(f"--reuse-rig rejected: new head group {grp!r} ({l.name}) absent from previous rig; run full P2 THA4 distillation")
        bx = old_groups[grp]['box_canvas']
        if bb[0] < bx[0] - 1.0 or bb[1] < bx[1] - 1.0 or bb[2] > bx[2] + 1.0 or bb[3] > bx[3] + 1.0:
            raise ValueError(
                f"--reuse-rig rejected: layer {l.name!r} bbox {bb} exceeds distilled {grp!r} lattice box {bx}; run full P2 THA4 distillation"
            )

    provenance = {
        'prior_rig_sha256': sha(old_rig_path),
        'prior_source_sha256': old_geo.get('source_sha256'),
    }
    if base_psd is not None:
        base_layers, _ = read_psd_layers(str(base_psd))
        if len(base_layers) != len(layers) or any(a.name != b.name for a, b in zip(base_layers, layers)):
            raise ValueError('--base-psd layer list does not match current PSD')
        changed_rgb, changed_alpha = [], []
        for bl, cl in zip(base_layers, layers):
            if not np.array_equal(bl.rgba[..., 3], cl.rgba[..., 3]):
                changed_alpha.append(cl.name)
            elif not np.array_equal(bl.rgba[..., :3], cl.rgba[..., :3]):
                changed_rgb.append(cl.name)
        provenance['changed_rgb_only_layers'] = changed_rgb
        provenance['changed_alpha_layers'] = changed_alpha

    new_rig = copy.deepcopy(old_rig)
    new_rig['geometry'] = actual_geo
    new_rig['reused_from'] = provenance
    rig_dst = p2_dir / 'rig_bundle.json'
    save(rig_dst, new_rig)
    if anchors.is_file():
        (p2_dir / anchors.name).write_bytes(anchors.read_bytes())
    return provenance


def check_source(folder, tag, bypass=(), reason=''):
    psd = folder / (tag + '.psd')
    man = folder / ('layers_manifest_' + tag + '.json')
    comp = folder / (tag + '_closed_mouth_composite.png')
    stamp = {'psd': sha(psd), 'manifest': sha(man)}
    m = read(man)
    edges = read(folder / 'edges/report.json')
    qc = read(folder / 'qc/qc_report.json')
    # Hard: P1.5 roundtrip / stale PSD / missing edge stage are never bypassable.
    if not (
        edges['roundtrip']
        and edges['psd_sha256'] == stamp['psd']
        and m.get('meta', {}).get('edge_stage')
    ):
        raise ValueError('P1.5 failed or stale')
    # P1 QC: heuristic gates (stray px, bilateral overlap, chin-lift gap) are soft; others stay hard.
    gate_policy.enforce(list(qc['all_errors']) + ([] if qc['pass'] or qc['all_errors'] else ['qc_failed']),
                        bypass, reason, 'P1 QC (workflow check_source)', exit_code=False)
    return psd, man, comp, stamp


def execute(a):
    if not a.tag or Path(a.tag).name != a.tag:
        raise ValueError('invalid tag')
    if a.cubism_core:
        if not a.cubism_core.is_file():
            raise FileNotFoundError(f'CUBISM_CORE file not found: {a.cubism_core}')
        os.environ['CUBISM_CORE'] = str(a.cubism_core.resolve())
    if a.action == 'fit-profile':
        if a.out.exists():
            raise ValueError('do not overwrite a reviewed profile')
        _, _, _, stamp = check_source(a.folder, a.tag, a.bypass_gate, a.bypass_reason)
        cfg = dict(
            source_sha256=stamp,
            shoulder_extrapolate=True,
            spatial_regularize=True,
            match_tangents=True,
            mouth_open_floor=True,
            vowel_lipsync=True,
            flow_physics=dict(
                rear_flow='auto',
                skirt_flow=True,
                iris_jelly=True,
                lid_flick=True,
                ahoge='auto',
                bodice_cloth='auto',
            ),
        )
        save(a.out, cfg)
        return
    psd, man, comp, stamp = check_source(a.folder, a.tag, a.bypass_gate, a.bypass_reason)
    if not a.profile or read(a.profile)['source_sha256'] != stamp:
        raise ValueError('provide a matching fit profile')
    if a.reviewed_psd != stamp['psd']:
        raise ValueError('check actual P1 layers at 400% first; pass reviewed PSD SHA256')
    if a.rig and a.reuse_rig:
        raise ValueError('pass either --rig (exact same PSD) or --reuse-rig (verified compatible revision), not both')
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError('fresh output directory required')
    a.out.mkdir(parents=True, exist_ok=True)
    p2 = a.out / 'p2'
    rig = p2 / 'rig_bundle.json'
    cal = p2 / 'calibrated.json'
    reuse_prov = None
    if a.rig:
        if read(a.rig)['geometry']['source_sha256'] != stamp:
            raise ValueError('stale external teacher (if reusing a prior revision rig on a compatible texture update, pass --reuse-rig instead of --rig)')
        p2.mkdir()
        rig.write_bytes(a.rig.read_bytes())
        save(p2 / 'geometry.json', read(rig)['geometry'])
        anchors = a.rig.with_name('tha4_anchors.npz')
        if anchors.exists():
            (p2 / anchors.name).write_bytes(anchors.read_bytes())
    elif a.reuse_rig:
        reuse_prov = reuse_rig_for_source(a.reuse_rig, psd, man, p2, stamp, base_psd=a.base_psd)
    else:
        from p2_distill_cli import run_p2_distill
        extract(psd, man, p2)
        run_p2_distill(
            str(psd),
            str(man),
            str(rig),
            mode='tha4',
            tha4_root=str(a.tha4_root) if a.tha4_root else None,
            gpu_fraction=a.gpu_fraction,
        )
    fitted = fit(rig, read(a.profile))
    cal.write_text(json.dumps(fitted, allow_nan=False), 'utf8')
    if a.action == 'teacher':
        return
    from p3_compiler import run_p3_compile
    from runtime_audit import audit
    from extended_audit import extend
    from vts_sim_audit import run_vts_sim_audit
    compiled = run_p3_compile(
        str(psd), str(man), str(a.out / 'p3'), a.tag,
        rig_path=str(cal), emit_transbrow=a.transbrow,
        materials=str(a.materials) if a.materials else None,
    )
    result = dict(source_sha256=stamp, teacher_sha256=sha(rig), calibrated_sha256=sha(cal), release_approved=False, variants={})
    if reuse_prov is not None:
        result['rig_reused_from'] = reuse_prov
    for model in compiled.values():
        if not model:
            continue
        md = Path(model['model_dir'])
        review = a.out / 'review' / model['name']
        review.mkdir(parents=True, exist_ok=True)
        base = audit(md, comp, review)
        more = extend(md, review / 'audit.json', cal)
        vsim = run_vts_sim_audit(md, review / 'vts_sim.json')
        vsim_fail = gate_policy.vts_failure_codes(vsim)
        gate = gate_policy.resolve(
            gate_policy.expand(more['failures'] + vsim_fail, base['failures']), a.bypass_gate, a.bypass_reason)
        result['variants'][model['name']] = dict(
            core=base['core'],
            audit_failures=base['failures'],
            extended_failures=more['failures'] + vsim_fail,
            vts_sim_passed=vsim['passed'],
            hard_failures=gate['hard'],
            soft_blocking=gate['soft_blocking'],
            gate_bypass=gate_policy.record(gate),
            manual_review='required',
        )
        save(a.out / 'result.json', result)
    blocked = {k: v for k, v in result['variants'].items() if v['hard_failures'] or v['soft_blocking']}
    for k, v in result['variants'].items():
        res = dict(ok=k not in blocked, hard=v['hard_failures'], soft_blocking=v['soft_blocking'],
                   bypassed=v['gate_bypass']['bypassed'], bypass_patterns=v['gate_bypass']['patterns'],
                   bypass_reason=v['gate_bypass']['reason'])
        if k in blocked or res['bypassed']:
            gate_policy.emit(gate_policy.message(res, 'workflow build / ' + k))
    if blocked:
        raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['fit-profile', 'teacher', 'build'])
    p.add_argument('folder', type=Path)
    p.add_argument('tag')
    p.add_argument('out', type=Path)
    p.add_argument('--profile', type=Path)
    p.add_argument('--materials', type=Path)
    p.add_argument('--rig', type=Path, help='Precomputed teacher rig_bundle.json for the EXACT same PSD SHA256 (e.g. remote GPU or fit.json tuning)')
    p.add_argument('--reuse-rig', type=Path, help='Inherit uncalibrated THA4 rig_bundle.json from a prior revision after verifying facial geometry & deformer lattice compatibility')
    p.add_argument('--base-psd', type=Path, help='Optional prior-revision PSD paired with --reuse-rig to record exact per-layer RGB/Alpha diff provenance')
    p.add_argument('--tha4-root', type=Path, help='Optional explicit THA4 root directory (overrides THA4_ROOT)')
    p.add_argument('--cubism-core', type=Path, help='Optional explicit path to live2dcubismcore.min.js (overrides CUBISM_CORE)')
    p.add_argument('--reviewed-psd')
    p.add_argument('--transbrow', choices=['auto', 'yes', 'no'], default='auto')
    p.add_argument('--gpu-fraction', type=float, default=.22)
    gate_policy.add_args(p)
    execute(p.parse_args())
