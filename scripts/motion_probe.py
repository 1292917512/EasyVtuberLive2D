"""Numerical supplement to runtime_audit; includes mesh-level physics travel & rear-flow wave continuity diagnostics."""
from compare_core import Probe, rt, np, Path, json, argparse
import cubism_physics_sim as ph


def _flow_dynamics(p):
    """Evaluate actual Core vertex travel, onset inertia lag, closed-lid flutter gate, and rear wave continuity."""
    phys_cfg = rt.load(p.md / p.refs['Physics'])
    settings = phys_cfg.get('PhysicsSettings', [])
    if not settings:
        return {}
    ranges = dict(ph.STANDARD_PARAM_RANGES)
    for st in settings:
        for o in st['Output']:
            ranges[o['Destination']['Id']] = (-1.0, 1.0, 0.0)

    # Use real VTSMapper smoothing when `.vtube.json` is present so onset kinematics match live VTS tracking
    vtube_files = list(p.md.glob('*.vtube.json'))
    mapper = None
    if vtube_files:
        from vts_sim_audit import VTSMapper
        mapper = VTSMapper(rt.load(vtube_files[0])['ParameterSettings'])
        mapper.hold({})

    n_total = 150
    inps = []
    for k in range(n_total):
        a = 0.5 - 0.5 * float(np.cos(np.pi * np.clip((k - 30.0) / 13.0, 0.0, 1.0)))
        if mapper is not None:
            row = mapper.step({'FaceAngleX': 23.0 * a, 'FaceAngleZ': 14.0 * a, 'FaceAngleY': 0.0})
            row['ParamBreath'] = 0.0
        else:
            row = {
                'ParamAngleX': 23.0 * a,
                'ParamAngleZ': 14.0 * a,
                'ParamBodyAngleX': 7.67 * a,
                'ParamBodyAngleZ': 4.67 * a,
                'ParamEyeROpen': 1.0,
                'ParamEyeLOpen': 1.0,
                'ParamBreath': 0.0,
            }
        inps.append(row)
    solved = {}
    for st in settings:
        solved.update(ph.simulate_physics_web_exact(st, inps, ranges))

    # Evaluate rest [0], 40 consecutive onset frames [30..69], settled [149], plus no-physics comparison at frame 44
    sample_idx = [0] + list(range(30, 70)) + [n_total - 1]
    poses = [{**inps[k], **{pid: float(arr[k]) for pid, arr in solved.items()}} for k in sample_idx]
    poses.append(dict(inps[44]))  # index -3: identical pose at frame 44 with all physics outputs = 0
    # Eye micro-physics & closed-lid gate probes:
    # index -2: open-eye peak saccade+flutter (`ParamJellyX=0.85, ParamJellyYR=0.85, ParamFlickR=0.85`) vs rest [0]
    # index -1: closed-eye smile with extreme flutter (`Open=0, Smile=1, Flick=±1`) vs closed-eye smile with `Flick=0`
    poses.append({'ParamEyeROpen': 1.0, 'ParamEyeLOpen': 1.0, 'ParamJellyX': 0.85, 'ParamJellyYR': 0.85, 'ParamJellyYL': 0.85, 'ParamFlickR': 0.85, 'ParamFlickL': 0.85})
    poses.append({'ParamEyeROpen': 0.0, 'ParamEyeLOpen': 0.0, 'ParamEyeRSmile': 1.0, 'ParamEyeLSmile': 1.0})
    poses.append({'ParamEyeROpen': 0.0, 'ParamEyeLOpen': 0.0, 'ParamEyeRSmile': 1.0, 'ParamEyeLSmile': 1.0, 'ParamFlickR': 1.0, 'ParamFlickL': -1.0})
    p.run(poses)

    out = {'distal_net_physics_px': {}}
    nophys_f = len(poses) - 4
    eye_open_f = len(poses) - 3
    closed_ref_f = len(poses) - 2
    closed_flick_f = len(poses) - 1
    phys_f = 1 + (44 - 30)
    for role in ('front_hair', 'side_hair_R', 'side_hair_L', 'back_hair', 'pendant', 'ribbon', 'skirt', 'shirt'):
        if role not in p.idx:
            continue
        diff = np.linalg.norm(p.v(role, phys_f) - p.v(role, nophys_f), axis=1)
        out['distal_net_physics_px'][role] = round(float(np.percentile(diff, 98)), 3)
    for role in ('iris_R', 'iris_L', 'eye_upper_lash_R', 'eye_upper_lash_L', 'outer_corner_hook_R', 'outer_corner_hook_L'):
        if role not in p.idx:
            continue
        diff = np.linalg.norm(p.v(role, eye_open_f) - p.v(role, 0), axis=1)
        out['distal_net_physics_px'][role] = round(float(np.max(diff)), 3)
    closed_drift = 0.0
    for role in ('eye_upper_lash_R', 'eye_upper_lash_L', 'outer_corner_hook_R', 'outer_corner_hook_L'):
        if role in p.idx:
            closed_drift = max(closed_drift, float(np.linalg.norm(p.v(role, closed_flick_f) - p.v(role, closed_ref_f), axis=1).max()))
    out['closed_lid_flick_leak_px'] = round(closed_drift, 6)

    if 'back_hair' in p.idx and 'face_base' in p.idx and 'ParamRear1' in solved:
        v0 = p.v('back_hair', 0)
        m_bh = p.d['meta'][p.idx['back_hair']]
        uv = np.asarray(m_bh['uv'], float).reshape(-1, 2)
        tex = p.atlas.pages[m_bh['tex']]
        th, tw = tex.shape[:2]
        al = tex[np.clip(((1.0 - uv[:, 1]) * th).astype(int), 0, th - 1), np.clip((uv[:, 0] * tw).astype(int), 0, tw - 1), 3]
        vis = al > 0.7
        if int(vis.sum()) >= 32:
            yv = v0[vis, 1]
            face_mid_y = float(p.v('face_base', 0)[:, 1].mean())
            y_lo = max(float(np.percentile(yv, 10)), face_mid_y)
            y_hi = float(np.percentile(yv, 95))
            if y_hi - y_lo > 80.0:
                n_bands = 21
                ys_probe = np.linspace(y_lo, y_hi, n_bands)
                band_tol = max(16.0, 0.75 * (y_hi - y_lo) / n_bands)
                # Track mean x,y per vertical band across the 40 onset frames + settled frame
                seq_frames = [0] + list(range(1, 41)) + [41]
                chain_xy = np.zeros((len(seq_frames), n_bands, 2), float)
                valid_bands = np.ones(n_bands, bool)
                for bi, yh in enumerate(ys_probe):
                    sel = vis & (np.abs(v0[:, 1] - yh) <= band_tol)
                    if int(sel.sum()) < 3:
                        valid_bands[bi] = False
                        continue
                    for fi_out, fi_dump in enumerate(seq_frames):
                        chain_xy[fi_out, bi] = p.v('back_hair', fi_dump)[sel].mean(axis=0)
                if int(valid_bands.sum()) >= 8:
                    chain_xy = chain_xy[:, valid_bands]
                    dx = chain_xy[:, :, 0] - chain_xy[0:1, :, 0]
                    face_dx = np.array([float(p.v('face_base', fi)[:, 0].mean() - p.v('face_base', 0)[:, 0].mean()) for fi in seq_frames])
                    settled = dx[-1]
                    # Half-travel frame latency between root band (0) and tip band (-1)
                    def _half_ms(series, target):
                        if abs(target) < 1e-3:
                            return 0.0
                        s = np.sign(target)
                        hit = np.flatnonzero(s * series[1:-1] >= 0.5 * abs(target))
                        return float((hit[0] if len(hit) else len(series) - 2) * 1000.0 / 60.0)
                    root_ms = _half_ms(dx[:, 0], settled[0])
                    tip_ms = _half_ms(dx[:, -1], settled[-1])
                    # Adjacent band speed-peak frame index jump over the 39 onset intervals
                    vel = np.abs(np.diff(dx[1:-1], axis=0))
                    peaks = vel.argmax(axis=0)
                    max_jump = int(np.max(np.abs(np.diff(peaks)))) if len(peaks) > 1 else 0
                    # Local polyline bend-angle change (excluding top/bottom 2 end segments)
                    seg = np.diff(chain_xy[1:-1], axis=1)
                    ang = np.arctan2(seg[..., 0], np.maximum(1e-4, seg[..., 1]))
                    ang0 = np.arctan2(np.diff(chain_xy[0], axis=0)[:, 0], np.maximum(1e-4, np.diff(chain_xy[0], axis=0)[:, 1]))
                    turn = np.abs(np.rad2deg(np.diff(ang - ang0[None, :], axis=1)))
                    inner_turn = turn[:, 1:-1] if turn.shape[1] > 4 else turn
                    nb = dx.shape[1]
                    out['rear_continuity'] = {
                        'onset_200ms_dx_px': {
                            'face': round(float(face_dx[13]), 2),
                            'root': round(float(dx[13, 0]), 2),
                            'mid': round(float(dx[13, nb // 2]), 2),
                            'lower': round(float(dx[13, (3 * nb) // 4]), 2),
                            'tip': round(float(dx[13, -1]), 2),
                        },
                        'tip_vs_root_half_lag_ms': round(tip_ms - root_ms, 1),
                        'max_adjacent_speed_peak_jump_frames': max_jump,
                        'max_local_bend_turn_deg': round(float(inner_turn.max()), 3) if inner_turn.size else 0.0,
                        'p99_local_bend_turn_deg': round(float(np.percentile(inner_turn, 99)), 3) if inner_turn.size else 0.0,
                    }
    return out


def sample(p):
    p.run([{}]);names=[k for k in p.idx if k.startswith(('ponytail','long_lock_','ear_','side_hair_','front_hair','back_hair','Mouth','mouth_','face_base','aperture_','eye_upper_lash_','outer_corner_hook_'))]
    def areas(k,i):
        t=p.v(k,i)[np.array(p.d['meta'][p.idx[k]]['idx']).reshape(-1,3)]
        return np.linalg.det(t[:,1:]-t[:,0:1])
    ref={k:areas(k,0) for k in names};axes=np.linspace(-30,30,11);flips={k:0 for k in names}
    for y in axes:
        p.run([dict(ParamAngleX=x,ParamAngleY=y) for x in axes])
        for k in names:flips[k]+=sum(int((areas(k,i)*ref[k]<0).sum()) for i in range(len(axes)))
    p.run([{},dict(ParamAngleX=-.4),dict(ParamAngleX=.4),dict(ParamAngleY=-.4),dict(ParamAngleY=.4)])
    min_active_px_per_deg = max(0.01, 1e-5 * max(float(p.cv['w']), float(p.cv['h'])))
    cross={}
    for k in names:
        if not k.startswith(('ponytail','ear_','side_hair_','front_hair','back_hair','face_base')):continue
        v=p.v(k,0);cross[k]={}
        sp=p.window([k]);x=(v[:,0]+sp.tx).astype(int);y=(v[:,1]+sp.ty).astype(int)
        fr=p.d['frames'][0]['dr'];above=[r for r,n in p.idx.items() if fr[n]['ro']>fr[p.idx[k]]['ro']]
        own=p.alpha([k],0,sp)[y,x];occluders=p.alpha(above,0,sp)[y,x]
        weight=own*(1-occluders)
        for axis,i in [('X',1),('Y',3)]:
            l=(v-p.v(k,i))/.4;r=(p.v(k,i+1)-v)/.4
            a=np.linalg.norm(l,axis=1);b=np.linalg.norm(r,axis=1);sel=np.maximum(a,b)>min_active_px_per_deg
            ratio=np.maximum(a,b)/np.maximum(1e-8,np.minimum(a,b));dot=(l*r).sum(1)/np.maximum(1e-12,a*b)
            if not sel.any():cross[k][axis]=None;continue
            j=np.argmax(ratio*sel)
            flag=sel&((ratio>=1.3)|(dot<=0));exposed=flag&(weight>.5)
            cross[k][axis]=dict(active=int(sel.sum()),min_active_px_per_deg=round(min_active_px_per_deg,5),worst=ratio[j],abs_speeds=[a[j],b[j]],min_cos=dot[sel].min(),vertex_xy=v[j].tolist(),flags=int(flag.sum()),
                exposed_flags=int(exposed.sum()),exposed_count=int((sel&(weight>.5)).sum()),examples=[dict(xy=v[m].tolist(),speed=[a[m],b[m]],ratio=ratio[m],cos=dot[m],weight=float(weight[m])) for m in np.flatnonzero(exposed)])
    eyes={}
    for s in 'RL':
        opens=[1,.75,.5,.375,.25,.125,0];lid='eye_upper_lash_'+s;ap='aperture_'+s
        p.run([{'ParamEye'+s+'Open':v,'ParamEye'+s+'Smile':sm} for sm in (0,1) for v in opens]);sp=p.window([lid,ap],3)
        base=float(p.alpha([lid],0,sp).sum());samples=[]
        for i in range(2*len(opens)):
            o=opens[i%len(opens)];a=p.alpha([lid],i,sp)
            samples.append(dict(open=o,smile=i//len(opens),effective_area_ratio=float(a.sum()/base),closed_leak=float(p.alpha(['iris_'+s,'eye_white_'+s],i,sp).max()) if not o else None,flips=sum(int((areas(k,i)*ref[k]<0).sum()) for k in (lid,ap))))
        eyes[s]=samples
    waves={}
    for hz in (.5,1.):
        poses=[]
        for i in range(361):
            u=np.sin(2*np.pi*hz*i/60);poses.append(dict(ParamAngleX=u*26,ParamAngleY=u*15,ParamAngleZ=u*18,ParamBodyAngleX=u*8.5,ParamBodyAngleZ=u*7.5) if i<240 else {})
        vals={}
        for st in rt.load(p.md/p.refs['Physics'])['PhysicsSettings']:
            vals.update(ph.simulate_physics_setting(st,poses,ph.STANDARD_PARAM_RANGES))
        waves[str(hz)]={k:dict(peak=float(abs(v).max()),sat=float(np.mean(abs(v[:240])>=.999)),residual=float(abs(v[-1])/max(1e-8,abs(v).max()))) for k,v in vals.items()}
    flow_diag = _flow_dynamics(p)
    return dict(grid_poses=len(axes)**2,grid_flips=flips,local_vertex_scan=cross,eye_samples=eyes,simulated_physics=waves,flow_dynamics=flow_diag)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('model',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args()
    a.out.write_text(json.dumps(sample(Probe(a.model)),indent=2,allow_nan=False))
