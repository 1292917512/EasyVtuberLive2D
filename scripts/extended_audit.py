"""Source-bound supplementary checks on actual Core output, also runnable after a failed base audit."""
import argparse,json
from pathlib import Path
import numpy as np
import gate_policy
from facial_geometry import sha
from compare_core import Probe,rt,speech,roots
from motion_probe import sample
from probe_garment import check
from package_vts import inventory


def lip_error(p,geo):
    p.run([{}])
    target_role='mouth_closed' if 'mouth_closed' in p.idx else 'MouthUpper'
    sp=p.window([target_role],5);a=p.alpha([target_role],0,sp)
    st=geo['mouth']['strokes']['mouth_closed'];x,y=(np.c_[st['u'],st['v']]@geo['basis']+geo['mouth']['origin_xy']).T
    if not np.all(np.diff(x)>0):raise ValueError('ambiguous closed lip target')
    u=(np.arange(sp.w)+.5-sp.tx)/sp.s;v=(np.arange(sp.h)+.5-sp.ty)/sp.s
    mid=(v@a)/np.maximum(a.sum(0),1e-8);support=(u>np.quantile(x,.05))&(u<np.quantile(x,.95));ok=support&(a.max(0)>.06)
    if not ok.any():raise ValueError('no supported closed lip samples')
    return dict(median_px=float(np.median(abs(mid[ok]-np.interp(u[ok],x,y)))),coverage=float(ok.sum()/support.sum()))


def extend(md,audit,rig):
    base=rt.load(audit);fit=rt.load(rig);build=rt.load(md/'build_report.json');problems=[]
    if base['files']!=inventory(md) or base['roles_sha256']!=sha(md/'roles.json') or base['build_sha256']!=sha(md/'build_report.json'):raise ValueError('stale base audit')
    if base['source_sha256']!=fit['geometry']['source_sha256'] or fit.get('calibration')!=build.get('calibration'):raise ValueError('wrong rig')
    if build.get('rig_sha256') and build['rig_sha256']!=sha(rig):raise ValueError('rig checksum mismatch')
    p=Probe(md);p.run([{}]);names=set(p.idx)
    if base['preview_only'] or fit['preview_only'] or not fit['rig_source'].startswith('tha4'):problems.append('preview')
    if build['mouth_mode'] not in ('skin_cover','native_cels'):problems.append('review_mouth_skin')
    if not base['automated_pass']:problems.append('base_audit')
    report=dict(model=base['model'],source_sha256=base['source_sha256'],audit_sha256=sha(audit),rig_sha256=sha(rig),manual_review='required',release_approved=False)
    report['closed_target']=lip_error(p,fit['geometry']);lip=report['closed_target']
    if lip['coverage']<.95 or lip['median_px']>1:problems.append('closed_target')
    report['speech']=speech(p)
    for f,row in report['speech'].items():
        if row['min_step']<-.5:problems.append('speech_'+f)
    problems.extend(gate_policy.mouth_closure_codes(report))
    report['roots']=roots(p) if 'front_hair' in names else {}
    motion=sample(p);report['motion']=motion
    problems.extend(gate_policy.facial_flip_codes(report))
    if sum(motion['grid_flips'].values()):problems.append('grid_flips')
    for k,values in motion['local_vertex_scan'].items():
        for axis,v in values.items():
            if v and v['exposed_flags']:problems.append('local_velocity_'+k+'_'+axis)
    for k,samples in motion['eye_samples'].items():
        if any((v['closed_leak'] or 0)>.05 or not .75<=v['effective_area_ratio']<=1.25 for v in samples):problems.append('lash_'+k)
    for hz,settings in motion['simulated_physics'].items():
        if any(d['residual']>.05 or d['sat']>.05 for d in settings.values()):problems.append('physics_'+hz)
    fd=motion.get('flow_dynamics') or {}
    if fd.get('closed_lid_flick_leak_px',0.)>.01:problems.append('closed_lid_flick_leak')
    if (fd.get('rear_continuity') or {}).get('max_adjacent_speed_peak_jump_frames',0)>7:problems.append('rear_wave_phase_break')
    del p
    if {'shirt','neck','leg_R','leg_L'}<=names and 'skirt' not in names:
        if sum(k.startswith('body') for k in base['review_poses'])!=8:raise ValueError('missing body poses')
        report['garment']=check(md,base['review_poses'])
        for k,d in report['garment']['hem'].items():
            if d['drift']>.01 or max(d['exposed_top_columns'].values()):problems.append('leg_top_'+k)
        if report['garment']['holes']:problems.append('neck_gap')
    anchors=rig.with_name('tha4_anchors.npz')
    if anchors.exists():
        import tha4_audit
        report['tha4_fidelity']=tha4_audit.audit(md,anchors,audit.parent)
        if not report['tha4_fidelity']['automated_pass']:problems.append('tha4_teacher_mismatch')
    elif fit['rig_source'].startswith('tha4_v9'):
        problems.append('missing_tha4_anchors')
    report['failures']=problems;report['automated_pass']=not problems
    (audit.parent/'extended.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8');print('extended',base['model'],problems,flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('audit',type=Path);p.add_argument('rig',type=Path);gate_policy.add_args(p);a=p.parse_args()
    r=extend(a.model,a.audit,a.rig)
    # 'base_audit' is replaced by the detailed base failures so that soft base gates can be bypassed too.
    gate_policy.enforce(gate_policy.expand(r['failures'],rt.load(a.audit)['failures']),a.bypass_gate,a.bypass_reason,'extended_audit')
