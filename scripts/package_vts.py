"""Package only the runtime files bound to the inspected audit. Does not install in VTS."""
import argparse,hashlib,json,zipfile,tempfile,shutil,os,subprocess
from pathlib import Path


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def inventory(md):
    name=read(md/'build_report.json')['name'];files=[name+'.model3.json',name+'.vtube.json']
    model=read(md/files[0]);vts=read(md/files[1]);ref=model['FileReferences']
    if vts['FileReferences']['Model']!=files[0]:raise ValueError('VTS model reference mismatch')
    files+=ref['Textures']+[ref[k] for k in ('Moc','DisplayInfo','Physics')]
    for f in files:
        if not (md/f).resolve().is_relative_to(md.resolve()):raise ValueError('runtime files must be inside model dir')
    return {f:hashlib.sha256((md/f).read_bytes()).hexdigest() for f in files}


def package(md,report,out,reviewed,converter=None,bypass=(),reason=''):
    import gate_policy
    if not reviewed:raise ValueError('Review the actual Core images and motion before approving (compare side by side with THA)')
    gate_policy.validate(bypass,reason)
    checks=read(report);build=read(md/'build_report.json');name=build['name'];inv=inventory(md)
    # ---- Hard checks: never bypassable ----
    if checks['model']!=name or checks['files']!=inv:raise ValueError('audit stale or wrong model')
    if checks['preview_only'] or build['preview_only']:
        raise ValueError('Not eligible: preview-only model or audit')
    if not checks.get('edge_stage') or not checks.get('atlas_filter') or not checks.get('filter_samples'):
        raise ValueError('Review only: run P1.5, rebuild and inspect the dual-filter crops first')
    # ---- Soft + hard failure codes, resolved by gate_policy ----
    failures=list(checks['failures'])
    if not checks['automated_pass'] and not failures:failures.append('base_audit_not_passed')
    if build['warnings']:failures.append('compiler_warnings: '+' | '.join(map(str,build['warnings'])))
    if not build['physics_verification']['all_pass'] and 'physics_calibration_gate_failed' not in failures:
        failures.append('physics_calibration_gate_failed')
    if build.get('workflow')=='8.6':
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        ext=read(report.parent/'extended.json')
        if (ext['model']!=name or ext['audit_sha256']!=digest(report)
            or ext['rig_sha256']!=build['rig_sha256'] or ext['source_sha256']!=build['source_sha256']
            or checks['roles_sha256']!=digest(md/'roles.json') or checks['build_sha256']!=digest(md/'build_report.json')):
            raise ValueError('extended audit missing or stale')
        failures=gate_policy.expand(ext['failures'],failures)
        # Pre-split extended.json files can report a real flip or mouth closure/opening bug as only lash_* or speech_*.
        failures.extend(code for code in gate_policy.facial_flip_codes(ext)+gate_policy.mouth_closure_codes(ext) if code not in failures)
        if not ext['automated_pass'] and not ext['failures']:failures.append('extended_not_passed')
        vsim_path=report.parent/'vts_sim.json'
        if not vsim_path.is_file():
            raise ValueError('vts_sim.json missing: run vts_sim_audit.py before packaging')
        vsim=read(vsim_path)
        if vsim.get('moc_sha256')!=inv.get(name+'.moc3') or vsim.get('vtube_sha256')!=inv.get(name+'.vtube.json'):
            raise ValueError('vts_sim audit stale')
        failures+=[f for f in gate_policy.vts_failure_codes(vsim) if f not in failures]
    gate=gate_policy.enforce(failures,bypass,reason,'package_vts',exit_code=False)
    out.mkdir(parents=True,exist_ok=True);archive=out/(name+'_VTS.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for fn in inv:z.write(md/fn,'model_'+name+'/'+fn)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() or any(hashlib.sha256(z.read('model_'+name+'/'+k)).hexdigest()!=v for k,v in inv.items()):raise ValueError('archive mismatch')
    if gate['bypassed']:
        (out/(name+'_gate_bypass.json')).write_text(json.dumps(gate_policy.record(gate),ensure_ascii=False,indent=2),encoding='utf8')
    print(archive)
    if converter:
        with tempfile.TemporaryDirectory() as temp:
            for f in inv:
                dst=Path(temp)/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(md/f,dst)
            subprocess.run([converter.resolve(),'-f',name+'.moc3'],cwd=temp,env=dict(os.environ,MOC2CMO_FORCE_QUAD='1'),timeout=120,check=True)
            cmo=Path(temp)/(name+'.cmo3')
            if cmo.read_bytes()[:4]!=b'CAFF':raise ValueError('unexpected project header')
            shutil.copy2(cmo,out/cmo.name);print(out/cmo.name)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reviewed',action='store_true');p.add_argument('--quad-converter',type=Path)
    import gate_policy;gate_policy.add_args(p)
    a=p.parse_args();package(a.model_dir,a.audit,a.out,a.reviewed,a.quad_converter,a.bypass_gate,a.bypass_reason)
