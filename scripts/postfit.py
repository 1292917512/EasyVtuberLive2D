"""THA4 P2 postfit: spatial displacement-field regularization, shared crown cap & inner-slope verification."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from body_binding import smooth


SPATIAL_TARGETS = ('back_hair', 'front_hair', 'side_hair_R', 'side_hair_L', 'face')


def compute_spatial_regions(r, opts=None):
    """Derive scale-invariant crown & jaw spatial regularization windows from measured head landmarks."""
    opts = opts or {}
    geo = r['geometry']
    fr = r.get('framing') or {}
    eyes = [np.asarray(geo['eyes'][s]['origin_xy'], float) for s in ('R', 'L') if s in geo.get('eyes', {})]
    if len(eyes) == 2:
        eye_xy = 0.5 * (eyes[0] + eyes[1])
        eye_span = float(np.linalg.norm(eyes[1] - eyes[0]))
    else:
        W, H = geo.get('canvas_wh', [1024, 1024])
        eye_xy = np.array([0.5 * W, 0.35 * H], float)
        eye_span = 0.22 * W

    f_bb = fr.get('face_bbox')
    if f_bb:
        face_cx = float(fr.get('face_cx', 0.5 * (f_bb[0] + f_bb[2])))
        face_w = max(32.0, float(f_bb[2] - f_bb[0]))
        chin_y = float(fr.get('chin_y', f_bb[3]))
    else:
        face_cx = float(eye_xy[0])
        face_w = max(32.0, eye_span * 2.15)
        chin_y = float(eye_xy[1] + 0.62 * face_w)

    lower_h = max(24.0, chin_y - float(eye_xy[1]))
    raw_top = float(fr.get('hair_top_y', eye_xy[1] - 1.65 * lower_h))
    # Anchor the downward fade cutoff to anatomical skull height (~1.72 * lower_h above eye_y)
    # so tall thin ahoge loops never pull the shared crown lock window above the lateral skull dome;
    # everything above `end - ramp` (including any ahoge) remains locked at smooth == 1.0.
    skull_top = float(opts['cap_top_y']) if 'cap_top_y' in opts else max(raw_top, float(eye_xy[1]) - 1.72 * lower_h)
    skull_h = max(24.0, float(eye_xy[1]) - skull_top)

    groups = (r.get('head') or {}).get('groups') or {}
    guide_key = opts.get('guide', 'front_hair' if 'front_hair' in groups else 'back_hair')
    guide_half_w = 0.0
    if guide_key in groups:
        g_rest = np.asarray(groups[guide_key]['rest_points_canvas'], float)
        upper_sel = g_rest[..., 1] <= float(eye_xy[1])
        gx = g_rest[..., 0][upper_sel] if upper_sel.any() else g_rest[..., 0].ravel()
        if gx.size:
            guide_half_w = max(abs(float(gx.min()) - face_cx), abs(float(gx.max()) - face_cx))

    rad = max(face_w * (460.0 / 623.0), guide_half_w + 0.04 * face_w)
    fade = max(1.0, 0.22 * rad)

    return [
        face_cx,
        float(eye_xy[1]) - 0.14 * skull_h,
        max(1.0, 0.34 * skull_h),
        rad,
        fade,
        float(eye_xy[1]) + lower_h * (105.0 / 381.0),
        max(1.0, lower_h * (185.0 / 381.0)),
    ]


def regularize_spatial_displacements(r, opts=None):
    """Smooth THA4 displacement fields strictly along spatial grid rows/cols (never across pose angles).

    Eliminates combined AngleX x AngleY (+Z) crown and jawline contour stair-steps while keeping
    neutral (0, 0), pure Z-roll, and texture pixels bit-identical.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates
    from p2_distill_cli import quad_min_area, untangle_lattice_if_folded

    cfg = opts if isinstance(opts, dict) else {}
    groups = r['head']['groups']
    present = [k for k in SPATIAL_TARGETS if k in groups]
    if not present:
        return {'applied': False, 'reason': 'no target head groups'}

    guide = cfg.get('guide', 'front_hair' if 'front_hair' in groups else 'back_hair')
    if guide not in groups:
        guide = present[0]
    sig = float(cfg.get('sigma', 0.90))
    cap = float(cfg.get('cap_sigma', 1.85 if guide == 'front_hair' else 1.35))
    jaw_sig = float(cfg.get('jaw_sigma', 1.25))
    rear_cfg = cfg.get('rear_strength', 'auto')

    cx, end, ramp, rad, fade, jaw, jr = compute_spatial_regions(r, cfg)

    data = {}
    for k in set(present) | {guide}:
        xy = np.asarray(groups[k]['rest_points_canvas'], float)
        kfs = np.asarray(groups[k]['keyform_points_canvas'], float)
        data[k] = (xy, kfs - xy)

    xy0, v0 = data[guide]
    ny, nx = v0.shape[:2]
    mid_y, mid_x = ny // 2, nx // 2
    step_x = max(1e-6, float(xy0[0, 1, 0] - xy0[0, 0, 0])) if xy0.shape[1] > 1 else 1.0
    step_y = max(1e-6, float(xy0[1, 0, 1] - xy0[0, 0, 1])) if xy0.shape[0] > 1 else 1.0
    step = np.array([step_x, step_y], float)
    field = gaussian_filter(v0, (0, 0, cap, cap, 0), mode='nearest')

    fista_cache = {}
    if 'S' in r.get('framing', {}):
        import concurrent.futures as _cf
        budget0 = .56 / r['framing']['S']
        limit0 = .215 / r['framing']['S']
        def _solve_pose_fista(start):
            if start.shape[0] < 3 and start.shape[1] < 3:
                return start.copy()
            w = start.copy(); last = w
            grad = np.empty_like(w)
            for it in range(88):
                grad.fill(0.0)
                if w.shape[0] >= 3:
                    s1 = w[:-2] - 2.0 * w[1:-1] + w[2:]
                    n1 = np.hypot(s1[..., 0], s1[..., 1])[..., None]
                    s1 *= np.maximum(0.0, 1.0 - limit0 / np.maximum(1e-9, n1))
                    grad[:-2] += s1; grad[1:-1] -= 2.0 * s1; grad[2:] += s1
                if w.shape[1] >= 3:
                    s2 = w[:, :-2] - 2.0 * w[:, 1:-1] + w[:, 2:]
                    n2 = np.hypot(s2[..., 0], s2[..., 1])[..., None]
                    s2 *= np.maximum(0.0, 1.0 - limit0 / np.maximum(1e-9, n2))
                    grad[:, :-2] += s2; grad[:, 1:-1] -= 2.0 * s2; grad[:, 2:] += s2
                corr = w - 0.030 * grad - start
                nc = np.hypot(corr[..., 0], corr[..., 1])[..., None]
                nxt = start + corr / np.maximum(1.0, nc / budget0)
                w = nxt + (it / (it + 3.0)) * (nxt - last); last = nxt
            return last
        for k_f in present:
            if k_f == 'face':
                continue
            _, v_f = data[k_f]
            active_f = np.zeros((ny, nx), bool)
            for axis in (2, 3):
                if v_f.shape[axis] >= 3:
                    active_f |= np.linalg.norm(np.diff(v_f, 2, axis=axis), axis=-1).max(axis=(2, 3)) > limit0
            if active_f.any():
                starts = v_f[active_f]
                n_workers = min(8, len(starts))
                if n_workers > 1 and starts.size > 65536:
                    with _cf.ThreadPoolExecutor(n_workers) as pool:
                        solved = np.stack(list(pool.map(_solve_pose_fista, starts)))
                else:
                    solved = np.stack([_solve_pose_fista(s) for s in starts])
                fista_cache[k_f] = (active_f, solved)

    def _build_group(k, rear_strength_val):
        xy, v = data[k]
        sigma = jaw_sig if k == 'face' else sig
        z = gaussian_filter(v, (0, 0, sigma, sigma, 0), mode='nearest')
        x, y = xy[..., 0], xy[..., 1]
        if k == 'face':
            z = v + (z - v) * smooth((y - jaw) / jr)[..., None]
        else:
            coords = ((xy - xy0[0, 0]) / step).transpose(2, 0, 1)[::-1]
            mixture = smooth((end - y) / ramp) * smooth((rad - np.abs(x - cx)) / fade)
            common = np.stack([
                map_coordinates(a, coords, order=3, mode='nearest')
                for a in field.transpose(0, 1, 4, 2, 3).reshape(-1, *xy0.shape[:2])
            ]).reshape(ny, nx, 2, *y.shape).transpose(0, 1, 3, 4, 2)
            if k == 'back_hair':
                mixture = mixture * float(rear_strength_val)
            z = z + (common - z) * mixture[..., None]
        if 'S' in r.get('framing',{}):
            budget=.56/r['framing']['S']
            delta=z-v
            z=v+delta/np.sqrt(1.+(np.linalg.norm(delta,axis=-1,keepdims=True)/budget)**2)
            if k in fista_cache:
                act_f, solved_f = fista_cache[k]
                z[act_f] = solved_f
        z[mid_y, mid_x] = 0.0
        if r.get('rig_source', '').startswith('tha4_v9') and (ny, nx) == (9, 9):
            tx = 0.5 * (z[4, 5] - z[4, 3])
            z[4, 5] = tx
            z[4, 3] = -tx
            ty = 0.5 * (z[5, 4] - z[3, 4])
            z[5, 4] = ty
            z[3, 4] = -ty
        return z

    if rear_cfg == 'auto':
        rear_strength = 1.0
        if 'back_hair' in data and guide != 'back_hair':
            xy_b = data['back_hair'][0]
            z_indep = _build_group('back_hair', 0.0)
            z_shared = _build_group('back_hair', 1.0)
            min_indep = min(quad_min_area(xy_b + z_indep[iy, ix]) for iy in range(ny) for ix in range(nx))
            min_shared = min(quad_min_area(xy_b + z_shared[iy, ix]) for iy in range(ny) for ix in range(nx))
            # Short nape caps (e.g. twin-tail bases) fold if forced to follow upper front bangs
            if min_shared <= 1e-2 or (min_indep > 1e-2 and min_shared < 0.25 * min_indep):
                rear_strength = 0.0
    else:
        rear_strength = float(rear_cfg)

    report = {
        'applied': True,
        'guide': guide,
        'sigma': sig,
        'cap_sigma': cap,
        'jaw_sigma': jaw_sig,
        'rear_strength': rear_strength,
        'regions': [round(float(v), 3) for v in (cx, end, ramp, rad, fade, jaw, jr)],
        'groups': {},
    }
    for k in present:
        xy, v_old = data[k]
        z = _build_group(k, rear_strength)
        out_kfs = xy + z
        for iy in range(ny):
            for ix in range(nx):
                if (iy, ix) == (mid_y, mid_x):
                    out_kfs[iy, ix] = xy
                else:
                    if 'S' not in r.get('framing',{}):
                        out_kfs[iy, ix] = untangle_lattice_if_folded(out_kfs[iy, ix], xy)
        if r.get('rig_source', '').startswith('tha4_v9') and (ny, nx) == (9, 9):
            # Re-verify strict antisymmetry on the inner +-3 deg ring after any untangle pass
            dx_in = 0.5 * (out_kfs[4, 5] - out_kfs[4, 3])
            out_kfs[4, 5] = xy + dx_in
            out_kfs[4, 3] = xy - dx_in
            dy_in = 0.5 * (out_kfs[5, 4] - out_kfs[3, 4])
            out_kfs[5, 4] = xy + dy_in
            out_kfs[3, 4] = xy - dy_in
        if 'S' in r.get('framing',{}):
            # Convex local correction, not global fallback shrink. Reproject onto fidelity balls.
            from v9_head_distiller import local_untangle_grid
            for j,i in np.ndindex(ny,nx):
                if quad_min_area(out_kfs[j,i])<=0:
                    out_kfs[j,i]=local_untangle_grid(out_kfs[j,i],xy)
            shift=out_kfs-(xy+v_old)
            budget=.56/r['framing']['S']
            shift*=np.minimum(1.,budget/np.maximum(np.linalg.norm(shift,axis=-1,keepdims=True),1e-9))
            out_kfs=xy+v_old+shift
            if k=='face':
                for role in ('eye_R','eye_L','brow_R','brow_L','neck'):
                    if role not in groups:continue
                    sub=groups[role];p=np.asarray(sub['rest_points_canvas']);ij=np.rint((p-xy[0,0])/step).astype(int)
                    adj=shift[:,:,ij[...,1].clip(0,len(xy)-1),ij[...,0].clip(0,xy.shape[1]-1)]
                    if role=='neck':
                        fr=r['framing'];stop=fr['collar_y'];start=min(stop-.15*fr['head_h'],fr['chin_y']-.064*fr['head_h'])
                        adj*=smooth((stop-p[...,1])/(stop-start))[...,None]
                    sub['keyform_points_canvas']=(np.asarray(sub['keyform_points_canvas'])+adj).tolist()
        # Quantization floor must follow spatial filtering (opposite small vectors can cancel).
        if k in ('back_hair','front_hair','side_hair_R','side_hair_L') and (ny,nx)==(9,9) and 'S' in r.get('framing',{}):
            floor=max(r['canvas'])*2.5e-5
            for axis,view in enumerate((out_kfs.swapaxes(0,1),out_kfs)):
                vel=.5*(view[3,4]-view[5,4]);small=np.linalg.norm(vel,axis=-1)<floor
                vel[small]=np.eye(2)[axis]*floor
                view[3,4],view[5,4]=xy+vel,xy-vel
        delta = np.linalg.norm(out_kfs - (xy + v_old), axis=-1)
        groups[k]['keyform_points_canvas'] = out_kfs.tolist()
        report['groups'][k] = {
            'peak_delta_px': round(float(delta.max()), 4),
            'p95_delta_px': round(float(np.percentile(delta, 95)), 4),
            'rest_max_px': round(float(delta[mid_y, mid_x].max()), 6),
        }
    return report


def match_tangents(r):
    """Match the inner slopes. Keep the nine rest/axis/diagonal endpoint samples."""
    from p2_distill_cli import quad_min_area
    if r.get('rig_source','').startswith('tha4_v9'):
        from v9_head_distiller import LIVE2D_PARAM_X_9, LIVE2D_PARAM_Y_9
        h=r['head']
        if h['param_x_keys']!=LIVE2D_PARAM_X_9 or h['param_y_keys']!=LIVE2D_PARAM_Y_9:
            raise ValueError('expected signed symmetric nine-point axes')
        for name,g in h['groups'].items():
            k=np.asarray(g['keyform_points_canvas']);rest=np.asarray(g['rest_points_canvas'])
            if k.shape!=(9,9,*rest.shape) or not np.array_equal(k[4,4],rest):raise ValueError('bad rest '+name)
            for v in (k,k.swapaxes(0,1)):
                if not np.allclose(v[3,4]+v[5,4],2*rest,atol=1e-7,rtol=0):raise ValueError('asymmetric inner tangent '+name)
        return
    for key in ('param_x_keys','param_y_keys'):
        axis=np.asarray(r['head'][key]);
        if len(axis)!=5 or axis[2]!=0 or not np.allclose(axis,-axis[::-1]):raise ValueError('need symmetric five-point axis')
    for name,g in r['head']['groups'].items():
        pts=np.asarray(g['keyform_points_canvas'],float)
        # Unsupported tails outside the teacher crop can approach a singular zero
        # tangent. Couple just that region to the measured upper root's signed
        # displacement. Keep all extreme and rest samples exactly as measured.
        if name in ('back_hair','side_hair_L','side_hair_R'):
            rest=np.asarray(g['rest_points_canvas']);yy=rest[...,1];h=np.ptp(yy)
            fall=smooth(((yy-yy.min())/max(1,h)-.38)/.38)
            for a in (pts,pts.swapaxes(0,1)):
                odd=.5*(a[3,2]-a[1,2]);root=np.median(odd[:2].reshape(-1,2),axis=0)
                span=np.linalg.norm(root)
                if span<1e-6:continue
                # Blend only weakly supported velocities; never normalize a nearly zero vector.
                w=.045*fall*(1-smooth(np.linalg.norm(odd,axis=-1)/(.14*span)))
                # Opposite velocities in adjacent cells may cancel inside one
                # triangle even when neither control point is near zero. Diffuse
                # the inner tangent locally there, not the texture or end poses.
                from scipy.ndimage import gaussian_filter
                avg=gaussian_filter(odd,(.72,.72,0),mode='nearest')
                deviation=np.linalg.norm(odd-avg,axis=-1)
                mixed=fall*smooth(deviation/(.25*span))
                delta=w[...,None]*(root-odd)+.24*mixed[...,None]*(avg-odd)
                a[1,2]-=delta;a[3,2]+=delta
        for a in (pts,pts.swapaxes(0,1)):
            v=(a[3]-a[1])*.5;a[1]=a[2]-v;a[3]=a[2]+v
        if min(quad_min_area(p) for row in pts for p in row)<=0:raise ValueError('tangent correction folds '+name)
        g['keyform_points_canvas']=pts.tolist()


def extrapolate_shoulder_hair(r, opts=None):
    """Eliminate THA4 512-viewport lower-boundary turn kinks/steps on shoulder-grazing or long hair.

    Estimates trusted cheek-to-chin root tangents normalized by face height and extrapolates
    smoothly below the jaw/clavicle with a soft `tanh` slope cap (`kohaku_hair_lab/shoulder.py`).
    """
    from scipy.ndimage import gaussian_filter, gaussian_filter1d
    from p2_distill_cli import untangle_lattice_if_folded

    cfg = opts if isinstance(opts, dict) else {}
    groups = r['head']['groups']
    geo = r['geometry']
    fr = r.get('framing') or {}
    eyes = [np.asarray(geo['eyes'][s]['origin_xy'], float) for s in ('R', 'L') if s in geo.get('eyes', {})]
    eye_y = float(0.5 * (eyes[0][1] + eyes[1][1])) if len(eyes) == 2 else float(geo.get('canvas_wh', [1024, 1024])[1] * 0.35)
    f_bb = fr.get('face_bbox')
    if f_bb:
        cx = float(fr.get('face_cx', 0.5 * (f_bb[0] + f_bb[2])))
        chin = float(fr.get('chin_y', f_bb[3]))
        fh = max(32.0, chin - float(f_bb[1]))
    else:
        cx = float(0.5 * (eyes[0][0] + eyes[1][0])) if len(eyes) == 2 else float(geo.get('canvas_wh', [1024, 1024])[0] * 0.5)
        fh = max(32.0, (eye_y - float(fr.get('hair_top_y', eye_y - 120.0))) * 0.85)
        chin = eye_y + 0.55 * fh

    step = max(2.0, float(r['head'].get('step_px', fh / 16.0)))
    drape = bool(cfg.get('drape', True))
    originals = {}
    for k in ('side_hair_R', 'side_hair_L', 'back_hair'):
        if k in groups:
            xy = np.asarray(groups[k]['rest_points_canvas'], float)
            originals[k] = (xy, np.asarray(groups[k]['keyform_points_canvas'], float) - xy)
    if not originals:
        return {'applied': False, 'reason': 'no side/back hair groups'}

    updated = {}
    for k, (xy, u) in originals.items():
        x = xy[0, :, 0]
        y = xy[:, 0, 1]
        if 'S' in fr:
            # Preserve the observed region. Continue the last reliable tangent only below the viewport.
            edge=(488.-fr['TY'])/fr['S']
            if y[-1]<=edge or y[0]>=edge:continue
            anchor=np.searchsorted(y,edge,side='right')-1
            if anchor<1:continue
            prev=max(0,anchor-3)
            slope=.18*np.tanh((u[:,:,anchor]-u[:,:,prev])/(.18*(y[anchor]-y[prev])))
            reach=.22*fh*np.tanh((y[anchor+1:]-y[anchor])/(.22*fh))
            new=u.copy();new[:,:,anchor+1:]=u[:,:,anchor:anchor+1]+slope[:,:,None]*reach[:,None,None]
            groups[k]['keyform_points_canvas']=(xy+new).tolist()
            updated[k]={'first_extended_y':float(y[anchor+1]),'peak_delta_px':float(np.linalg.norm(new-u,axis=-1).max())}
            continue
        t = (y - chin) / fh
        # Legacy rigs without camera metadata
        if float(t.max()) <= 0.08 or float(t.min()) >= -0.05:
            continue
        ny, nx = u.shape[:2]
        mid_y, mid_x = ny // 2, nx // 2
        w = smooth((t + 0.23) / 0.365)[None, None, :, None, None]
        v = np.zeros_like(u)
        sides = ('R',) if k == 'side_hair_R' else (('L',) if k == 'side_hair_L' else ('R', 'L'))
        for side in sides:
            mask = np.ones(len(x), bool) if k.startswith('side_hair_') else ((x < cx) if side == 'R' else (x >= cx))
            if not mask.any():
                continue
            src_key = f'side_hair_{side}' if f'side_hair_{side}' in originals else k
            rr, uu = originals[src_key]
            rstep = max(1e-6, float(rr[0, 1, 0] - rr[0, 0, 0])) if rr.shape[1] > 1 else step
            col = np.clip(np.rint((x[mask] - rr[0, 0, 0]) / rstep).astype(int), 0, rr.shape[1] - 1)
            ys = (rr[:, 0, 1] - chin) / fh
            source = gaussian_filter1d(uu, max(0.5, 0.09 * fh / step), axis=3, mode='nearest')[:, :, :, col, :]

            def _avg_band(pos):
                weights = np.exp(-0.5 * ((ys - pos) / 0.047) ** 2)
                wsum = float(weights.sum())
                if wsum < 1e-8:
                    idx = int(np.argmin(np.abs(ys - pos)))
                    return source[:, :, idx, :, :]
                return np.einsum('abijc,i->abjc', source, weights / wsum)

            anchor = _avg_band(-0.025)
            up = _avg_band(-0.145)
            slope = 0.13 * np.tanh((anchor - up) / max(1e-6, 0.12 * fh * 0.13))
            reach = (0.17 * fh * np.tanh((t + 0.025) / 0.17))[None, None, :, None, None]
            field = anchor[:, :, None] + reach * slope[:, :, None]
            if k == 'back_hair':
                own = gaussian_filter(
                    u, (0, 0, max(0.5, 0.055 * fh / step), max(0.5, 0.078 * fh / step), 0), mode='nearest'
                )[:, :, :, mask]
                if own.shape[2] >= 4:
                    own[:, :, -3:] = own[:, :, -4:-3]
                mix = smooth((np.abs(x[mask] - cx) / fh - 0.14) / 0.32)[None, None, None, :, None]
                field = field * mix + own * (1.0 - mix)
                if drape:
                    depth = smooth((t + 0.21) / 0.45)[None, None, :, None]
                    field[..., 1] *= (1.0 - 0.78 * depth)
                    field[..., 0] *= (1.0 - 0.22 * depth)
            v[:, :, :, mask, :] = field

        new_u = u * (1.0 - w) + v * w
        new_u[mid_y, mid_x] = 0.0
        out_kfs = xy + new_u
        for iy in range(ny):
            for ix in range(nx):
                if (iy, ix) == (mid_y, mid_x):
                    out_kfs[iy, ix] = xy
                else:
                    out_kfs[iy, ix] = untangle_lattice_if_folded(out_kfs[iy, ix], xy)
        if r.get('rig_source', '').startswith('tha4_v9') and (ny, nx) == (9, 9):
            dx_in = 0.5 * (out_kfs[4, 5] - out_kfs[4, 3])
            out_kfs[4, 5], out_kfs[4, 3] = xy + dx_in, xy - dx_in
            dy_in = 0.5 * (out_kfs[5, 4] - out_kfs[3, 4])
            out_kfs[5, 4], out_kfs[3, 4] = xy + dy_in, xy - dy_in
        delta = np.linalg.norm(out_kfs - (xy + u), axis=-1)
        groups[k]['keyform_points_canvas'] = out_kfs.tolist()
        updated[k] = {
            'peak_delta_px': round(float(delta.max()), 4),
            'p95_delta_px': round(float(np.percentile(delta, 95)), 4),
        }
    return {'applied': bool(updated), 'groups': updated}


def fit_dict(r, config, input_sha256=''):
    teacher=r['expressions']['teacher']
    if 'calibration' in r or r['preview_only'] or not r['rig_source'].startswith('tha4') or not all(teacher[k]['reliable'] for k in ('eye_wink_L','eye_wink_R','eye_happy_wink_L','eye_happy_wink_R','mouth')):
        raise ValueError('fresh reliable THA4 rig required')
    if config['source_sha256']!=r['geometry']['source_sha256']:raise ValueError('stale calibration')
    allowed={'source_sha256','match_tangents','spatial_regularize','shoulder_extrapolate','mouth_open_floor','flow_physics','vowel_lipsync','mouth_anchor_form','collar_y'}
    if set(config)-allowed:raise ValueError('unknown calibration option: '+str(sorted(set(config)-allowed)))
    methods=[]
    if config.get('collar_y') is not None:
        cy_val=config['collar_y']
        if isinstance(cy_val,bool) or not isinstance(cy_val,(int,float)) or float(cy_val)<=0.0:
            raise ValueError('invalid collar_y')
        cy_f=float(cy_val)
        if isinstance(r.get('framing'),dict):r['framing']['collar_y']=cy_f
        sp_fr=((r.get('head') or {}).get('spatial') or {}).get('framing')
        if isinstance(sp_fr,dict):sp_fr['collar_y']=cy_f
        methods.append(f'collar_y={cy_f:g}')
    shoulder_report=None
    if config.get('shoulder_extrapolate'):
        shoulder_report=extrapolate_shoulder_hair(r,config['shoulder_extrapolate'])
        if shoulder_report.get('applied'):methods.append('shoulder extrapolation')
    spatial_report=None
    if config.get('spatial_regularize'):
        spatial_report=regularize_spatial_displacements(r,config['spatial_regularize'])
        if spatial_report.get('applied'):methods.append('spatial regularization')
    if config.get('match_tangents') is True:
        match_tangents(r);methods.append('match_tangents')
    floor_cfg=config.get('mouth_open_floor')
    if floor_cfg:
        floor_k=0.81 if floor_cfg is True else float(floor_cfg)
        if not 0.0<floor_k<=1.0:raise ValueError('invalid mouth_open_floor')
        m_t=teacher['mouth']
        m_t['motion']=np.maximum(np.asarray(m_t['motion'],float),floor_k*np.asarray(m_t['open'],float)).tolist()
        methods.append(f'{floor_k:g} open floor')
    cal=dict(input_sha256=input_sha256,settings=config,method='; '.join(methods) or 'identity',review_required=True)
    if shoulder_report is not None:cal['shoulder_extrapolate']=shoulder_report
    if spatial_report is not None:cal['spatial_regularize']=spatial_report
    r['calibration']=cal
    return r


def fit(path,config):
    raw=path.read_bytes();r=json.loads(raw)
    return fit_dict(r,config,input_sha256=hashlib.sha256(raw).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rig',type=Path);p.add_argument('config',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    if a.out.resolve()==a.rig.resolve():raise ValueError('keep original teacher rig')
    a.out.write_text(json.dumps(fit(a.rig,json.loads(a.config.read_text('utf8'))),allow_nan=False),'utf8')
