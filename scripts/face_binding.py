"""Geometry-driven facial binding: C+ outer-corner hook hinges and native lip/mouth texture pass-through."""
import copy
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt, binary_dilation, grey_erosion
from scipy.interpolate import PchipInterpolator
from p1_core_ops import alpha_bbox
from psd_packager import PSDLayer
from p2_distill_cli import rect_grid, SMOOTH_9_KEYS


VMIN_FORM = round(-0.22 / 0.68, 6)
R9_OPEN_KEYS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.625, 0.75, 0.875, 1.0]
DEFAULT_VOWELS_WIDE = [1.0, 1.08, 0.50, 0.95, 0.56]
DEFAULT_VOWELS_HEIGHT = [1.0, 0.18, 0.24, 0.68, 0.84]


def _ease(t):
    q = np.clip(t, 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def _softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def _upper_lash_ribbon(rgba_full):
    """Estimate smooth bottom eyelid margin, tangent slope, perpendicular core ribbon thickness, and half-envelope."""
    bb = alpha_bbox(rgba_full, thr=8) or alpha_bbox(rgba_full, thr=0)
    if not bb or (bb[2] - bb[0]) < 4:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0]), 8.0, np.array([4.0, 4.0]), 1.0
    x0, y0, x1, y1 = bb
    a = rgba_full[y0:y1, x0:x1, 3].astype(np.float64) / 255.0
    w_box = x1 - x0
    cols = np.arange(x0, x1, dtype=np.float64) + 0.5
    top_y = np.zeros(w_box)
    bot_y = np.zeros(w_box)
    has = np.zeros(w_box, bool)
    for c in range(w_box):
        nz = np.flatnonzero(a[:, c] > 0.12)
        if not len(nz):
            nz = np.flatnonzero(a[:, c] > 0.0)
        if len(nz):
            top_y[c] = y0 + nz[0] + 0.5
            bot_y[c] = y0 + nz[-1] + 0.5
            has[c] = True
    if not has.any():
        mid = 0.5 * (y0 + y1)
        return cols, np.full(w_box, mid), np.zeros(w_box), 8.0, np.full(w_box, 4.0), 1.0
    if not has.all():
        top_y = np.interp(cols, cols[has], top_y[has])
        bot_y = np.interp(cols, cols[has], bot_y[has])
    bot_sm = gaussian_filter1d(bot_y, max(1.8, 0.018 * w_box), mode='nearest')
    slope_open = np.gradient(gaussian_filter1d(bot_y, max(3.0, 0.04 * w_box), mode='nearest'), cols) if w_box > 1 else np.zeros(w_box)
    sec_open = np.sqrt(1.0 + slope_open ** 2)
    w_raw = np.maximum(1.5, bot_y - top_y)
    k_er = max(3, int(round(0.11 * w_box)) | 1)
    w_perp = grey_erosion(w_raw, size=k_er) / sec_open
    c0, c1 = int(0.25 * w_box), max(int(0.25 * w_box) + 1, int(0.75 * w_box))
    ref_T = max(2.0, float(np.percentile(w_perp[c0:c1], 70)))
    mean_sec_open = float(np.clip(np.mean(sec_open[c0:c1]), 1.0, 1.35))
    w_env = gaussian_filter1d(np.minimum(w_raw / sec_open, ref_T * 1.08), max(4.0, 0.095 * w_box), mode='nearest')
    return cols, bot_sm, slope_open, ref_T, 0.5 * w_env, mean_sec_open


def _stroke_curve_canvas(rgba_full, smooth_sigma=1.0, power=2.0):
    """Measure weighted vertical centerline y(x) in full-canvas coordinates from a layer's alpha."""
    bb = alpha_bbox(rgba_full, thr=0)
    if not bb:
        return lambda x: np.zeros_like(np.asarray(x, float))
    x0, y0, x1, y1 = bb
    a = rgba_full[y0:y1, x0:x1, 3].astype(np.float64) / 255.0
    weight = a ** power
    mass = weight.sum(axis=0)
    valid = np.flatnonzero(weight.max(axis=0) > 0.0008)
    if len(valid) == 0:
        mid_y = 0.5 * (y0 + y1)
        return lambda x: np.full_like(np.asarray(x, float), mid_y, dtype=float)
    rows = np.arange(a.shape[0], dtype=np.float64) + 0.5
    v = (rows @ weight) / np.maximum(mass, 1e-9)
    u = valid.astype(np.float64) + x0 + 0.5
    v_sm = gaussian_filter1d(v[valid], max(0.4, float(smooth_sigma)), mode='nearest') + y0
    return lambda x: np.interp(np.asarray(x, float), u, v_sm)


def _extract_inner_divider(inner_rgba, cbb, by):
    """Detect two-tone dark-cavity / light-tongue boundary in `mouth_inner` without fixed green thresholds."""
    ibb = alpha_bbox(inner_rgba, thr=0)
    if not ibb:
        return None, False, 1.0
    ix0, iy0, ix1, iy1 = ibb
    mw, mh = ix1 - ix0, iy1 - iy0
    if mw < 6 or mh < 6:
        return np.full(max(1, mw), 0.5 * (iy0 + iy1), dtype=np.float64), False, 1.0
    mi_g = inner_rgba[iy0:iy1, ix0:ix1, 1].astype(np.float64)
    mi_a = inner_rgba[iy0:iy1, ix0:ix1, 3]
    top_slice = mi_g[:max(1, mh // 3)][mi_a[:max(1, mh // 3)] > 180]
    bot_slice = mi_g[min(mh - 1, (2 * mh) // 3):][mi_a[min(mh - 1, (2 * mh) // 3):] > 180]
    if len(top_slice) < 4 or len(bot_slice) < 4:
        return np.full(mw, 0.5 * (iy0 + iy1), dtype=np.float64), False, 1.0
    g_top = float(np.median(top_slice))
    g_bot = float(np.median(bot_slice))
    if (g_bot - g_top) < 10.0:
        return np.full(mw, 0.5 * (iy0 + iy1), dtype=np.float64), False, 1.0
    g_thr = 0.5 * (g_top + g_bot)
    iy = np.full(mw, np.nan, dtype=np.float64)
    for col in range(mw):
        hits = np.where((mi_g[1:, col] > g_thr) & (mi_g[:-1, col] <= g_thr) & (mi_a[1:, col] > 180) & (mi_a[:-1, col] > 180))[0]
        if len(hits):
            iy[col] = float(hits[0] + 1)
    valid = np.isfinite(iy)
    if float(valid.mean()) < 0.30:
        return np.full(mw, 0.5 * (iy0 + iy1), dtype=np.float64), False, 1.0
    jj = np.arange(mw, dtype=np.float64)
    edge = gaussian_filter1d(np.interp(jj, jj[valid], iy[valid]), 1.6, mode="nearest") + iy0

    skin_g = 235.0
    if "face_base" in by and cbb:
        fb = by["face_base"].rgba
        H_c, W_c = fb.shape[:2]
        pad_s = max(8, int(0.15 * (cbb[2] - cbb[0])))
        patch = fb[max(0, cbb[1] - pad_s):min(H_c, cbb[3] + pad_s), max(0, cbb[0] - pad_s):min(W_c, cbb[2] + pad_s)]
        sel_s = patch[..., 3] > 200
        if sel_s.any():
            skin_g = float(np.median(patch[..., 1][sel_s]))
    max_alpha = float(np.clip(90.0 / max(1.0, skin_g - g_top), 0.58, 0.92))
    return edge, True, max_alpha


def _bind_native_mouth(by, g, ex, framing=None, cal_settings=None):
    """Build UV cage deformers for native mouth cels (`mouth_closed`, `mouth_upper_lip`, `mouth_lower_lip`, `mouth_inner`, optional `mouth_teeth`) + invisible `MouthGate`."""
    import itertools

    cal_settings = cal_settings or {}
    m = g['mouth']
    tr0 = m['tracks']
    basis = np.asarray(g['basis'], float)
    slope = float(basis[0, 1])
    org = np.asarray(m['origin_xy'], float)
    u_open = np.asarray(tr0['u_open'], float)
    strokes = m.get('strokes') or {}
    if all(k in strokes and len(strokes[k].get('u', ())) >= 2 for k in ('mouth_lower_lip', 'mouth_upper_lip', 'mouth_closed')):
        uu = [strokes[k]['u'] for k in ('mouth_lower_lip', 'mouth_upper_lip', 'mouth_closed')]
        common_l = max(float(min(v)) for v in uu)
        common_r = min(float(max(v)) for v in uu)
        if common_r - common_l > float(np.ptp(u_open)):
            u_open = common_l + (u_open - u_open.min()) * (common_r - common_l) / max(1e-6, float(np.ptp(u_open)))
    width = max(4.0, float(np.ptp(u_open)))

    closed_l = by['mouth_closed']
    cbb = alpha_bbox(closed_l.rgba, thr=0)
    if not cbb:
        raise ValueError('empty mouth_closed layer in native mouth binding')
    cw = max(4.0, float(cbb[2] - cbb[0]))
    mid = float(cbb[0]) + 0.5 * cw
    cm = _stroke_curve_canvas(closed_l.rgba, max(0.6, cw * 0.012))

    ibb = alpha_bbox(by['mouth_inner'].rgba, thr=0) or cbb
    gx0 = int(min(cbb[0], ibb[0]))
    gy0 = int(min(cbb[1], ibb[1]))
    gx1 = int(max(cbb[2], ibb[2]))
    gy1 = int(max(cbb[3], ibb[3]))
    if gx1 - gx0 < 16:
        gx0, gx1 = int(mid - 16), int(mid + 16)
    if gy1 - gy0 < 12:
        gy0, gy1 = int(org[1] - 8), int(org[1] + 8)

    inner_edge, has_two_tone, max_inner_alpha = _extract_inner_divider(by['mouth_inner'].rgba, cbb, by)
    teach = ex.get('teacher', {}).get('mouth', {'open': SMOOTH_9_KEYS, 'motion': SMOOTH_9_KEYS})
    r9 = teach.get('r9')
    S_val = float((framing or {}).get('S') or teach.get('pixels_per_canvas') or 0.0)
    TY_val = float((framing or {}).get('TY', 0.0))
    use_r9 = bool(r9 and S_val > 1e-6 and framing is not None and 'TY' in framing)

    fade = [0.0, 0.055, 0.115, 0.19, 1.0]
    open_vals = [0.0, 0.30, 0.85, 1.0, 1.0]
    closed_vals = [round(1.0 - v, 4) for v in open_vals]

    roles = ['mouth_closed', 'mouth_lower_lip', 'mouth_upper_lip', 'mouth_inner', 'MouthGate']
    if 'mouth_teeth' in by and (by['mouth_teeth'].rgba[..., 3] > 0).any():
        roles.append('mouth_teeth')

    if use_r9:
        forms = [float(v) for v in r9['forms']]
        r9_opens = np.asarray(r9['opens'], dtype=np.float64)
        r9_surf = np.asarray(r9['surface'], dtype=np.float64)
        anchor_form = float(r9['anchor_form'])
        if cal_settings.get('mouth_anchor_form') is not None:
            anchor_form = float(np.clip(cal_settings['mouth_anchor_form'], -0.75, 0.80))
            if all(abs(f - anchor_form) > 1e-5 for f in forms):
                surf_f = PchipInterpolator(forms, r9_surf, axis=0)
                forms = sorted([f for f in forms if f in (-1.0, VMIN_FORM, 0.0, 1.0) or abs(f - anchor_form) >= 0.05] + [round(anchor_form, 6)])
                r9_surf = surf_f(forms)
        keys = list(R9_OPEN_KEYS)
        surf_by_f = {round(f, 6): PchipInterpolator(r9_opens, r9_surf[fi], axis=0) for fi, f in enumerate(forms)}

        # Decompose native `mouth_closed` stroke into smooth symmetric arch + fine calligraphic residual
        midY = float(cm(mid))
        a_grid = np.linspace(0.0, 1.0, 41)
        sym_arch = midY - 0.5 * (cm(mid + 0.5 * cw * a_grid) + cm(mid - 0.5 * cw * a_grid))
        B_a = np.stack([a_grid ** 2, a_grid ** 5], axis=1)
        c_a, c_b = np.linalg.solve(B_a.T @ B_a + np.diag([1e-4, 1e-3]), B_a.T @ sym_arch)
        anc_s = float((c_a + c_b) / max(1e-6, 0.155 * cw))

        if anchor_form > 0.15 and anc_s > 0.25:
            xk0 = np.array([-1.0, -0.65, VMIN_FORM, -0.18, -0.08, 0.0, 0.10, 0.24, 0.40, 0.56, 0.70, 0.85, 1.0], dtype=np.float64)
            yk0 = np.array([-0.85, -0.68, -0.51, -0.30, -0.10, 0.0, 0.07, 0.28, 0.55, 0.80, 1.00, 1.19, 1.38], dtype=np.float64)
            xk = np.where(
                xk0 <= 0.0,
                xk0,
                np.where(xk0 <= 0.70, xk0 * (anchor_form / 0.70), anchor_form + (xk0 - 0.70) * (1.0 - anchor_form) / 0.30),
            )
            r_fn = PchipInterpolator(xk, yk0)
            wscale_fn = PchipInterpolator(
                [-1.0, VMIN_FORM, 0.0, 0.57 * anchor_form, anchor_form, 1.0],
                [0.77, 0.81, 0.885, 0.955, 1.0, 1.055],
            )

            def _closed_y(z_arr, f_val):
                a = np.clip(np.abs(z_arr), 0.0, 1.0)
                r = float(r_fn(f_val))
                raw = cm(mid + 0.5 * cw * z_arr)
                arch_nat = c_a * (a ** 2) + c_b * (a ** 5)
                line = midY - arch_nat
                shape = raw - line
                return midY - 0.02 * cw * (1.0 - r) - r * arch_nat + shape * (0.22 + 0.78 * min(1.0, abs(r)))

        elif anchor_form < -0.15 and anc_s < -0.25:
            r_fn = PchipInterpolator([-1.0, anchor_form, 0.0, 1.0], [-1.25, -1.0, 0.0, 1.0])
            wscale_fn = PchipInterpolator([-1.0, anchor_form, 0.0, 1.0], [0.95, 1.0, 1.08, 1.18])

            def _closed_y(z_arr, f_val):
                a = np.clip(np.abs(z_arr), 0.0, 1.0)
                r = float(r_fn(f_val))
                raw = cm(mid + 0.5 * cw * z_arr)
                arch_nat = -(c_a * (a ** 2) + c_b * (a ** 5))
                u_arch = cw * (0.135 * (a ** 2) + 0.020 * (a ** 5))
                line = midY + arch_nat
                shape = raw - line
                arch = (-r * arch_nat) if r <= 0.0 else (r * u_arch)
                return midY + 0.02 * cw * (1.0 + r) - arch + shape * (0.22 + 0.78 * min(1.0, abs(r)))

        else:
            s_fn = PchipInterpolator([-1.0, anchor_form, 1.0], [-0.75, 0.0, 1.0])
            wscale_fn = PchipInterpolator([-1.0, anchor_form, 1.0], [0.86, 1.0, 1.12])

            def _closed_y(z_arr, f_val):
                a = np.clip(np.abs(z_arr), 0.0, 1.0)
                d = float(s_fn(f_val))
                raw = cm(mid + 0.5 * cw * z_arr)
                u_arch = cw * (0.135 * (a ** 2) + 0.020 * (a ** 5))
                return raw + 0.02 * cw * d - d * u_arch

        def _lips_r9(z_arr, o_val, f_val):
            c0, c2, c4, height, _power, rad = surf_by_f[round(f_val, 6)](o_val)
            t = np.clip(z_arr, -1.0, 1.0)
            a = np.abs(t)
            mix = _ease(o_val / 0.30)
            cw0 = cw * float(wscale_fn(f_val))
            width_o = cw0 + (2.0 * rad / S_val - cw0) * o_val
            xx = mid + 0.5 * width_o * z_arr
            cl = _closed_y(z_arr, f_val)
            rad_sc = rad / 8.30
            extra = max(-f_val, 0.0) * 1.35 * rad_sc * (t * t - 0.22) * (1.0 - 0.32 * o_val)
            op_e = _ease((o_val - 0.16) / 0.50)
            sm_01 = float(np.clip((f_val + 0.35) / 1.35, 0.0, 1.0))
            c2_eff = c2 * (1.0 - 0.45 * op_e)
            c4_eff = c4 * (1.0 - 0.65 * op_e)
            up512 = c0 + c2_eff * (t * t) + c4_eff * (t ** 4) + extra
            # Rounded anime superellipse D-cup envelope:
            # wider upper-lip arch + smooth parabolic/elliptic lower-lip U-bowl + rounded cheek corners (no hexagon points).
            g_up = 0.85 - 0.27 * op_e
            g_lo = 0.85 - 0.29 * op_e
            p_up = 2.55 + 0.55 * sm_01
            p_lo = 2.00 + 0.20 * (1.0 - sm_01)
            env_up = np.maximum(1.0 - (a ** p_up), 0.0) ** g_up
            env_lo = np.maximum(1.0 - (a ** p_lo), 0.0) ** g_lo
            target_corner_lift = (0.11 + 0.14 * sm_01 - 0.10 * max(-f_val - 0.20, 0.0)) * height * op_e
            add_lift = max(0.0, target_corner_lift - (-(c2_eff + c4_eff)))
            up_base = up512 - add_lift * (a ** p_up)
            mid512 = up_base + 0.25 * height * (env_lo - env_up)
            span512 = 0.50 * height * (env_up + env_lo)
            center = cl + ((mid512 - TY_val) / S_val - cl) * mix
            span = span512 / S_val
            return xx, center, span

        for role in roles:
            if role == 'MouthGate':
                target_name = 'MouthGate'
                bb = [gx0, gy0, gx1, gy1]
                meas = None
            else:
                layer_obj = by[role]
                target_name = layer_obj.name
                bb = alpha_bbox(layer_obj.rgba, thr=0)
                if not bb:
                    continue
                meas = _stroke_curve_canvas(layer_obj.rgba, max(0.55, (bb[2] - bb[0]) * 0.01))

            w = max(2.0, float(bb[2] - bb[0]))
            h = max(2.0, float(bb[3] - bb[1]))
            rx = float(bb[0]) + 0.5 * w
            ry = float(bb[1]) + 0.5 * h
            pad = 4.0
            rest = rect_grid((bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad), 4, 64)
            x = rest[..., 0]
            y = rest[..., 1]
            z = (x - rx) / (0.5 * w)

            role_keys = [0.0] if role == 'mouth_closed' else keys
            role_params = [['ParamMouthForm', forms]] if role == 'mouth_closed' else [['ParamMouthOpenY', keys], ['ParamMouthForm', forms]]
            kfs = {}
            for o_val, form_val in itertools.product(role_keys, forms):
                xx, avg, span = _lips_r9(z, o_val, form_val)
                if role == 'mouth_closed':
                    xx_out = mid + (x - mid) * float(wscale_fn(form_val))
                    yy_out = y + _closed_y(z, form_val) - cm(x)
                    kf_key = f'ParamMouthForm={form_val:g}'
                else:
                    kf_key = f'ParamMouthOpenY={o_val:g},ParamMouthForm={form_val:g}'
                    if role == 'MouthGate':
                        xx_out = xx
                        yy_out = avg + ((y - ry) / h) * np.maximum(0.55, span + 0.25)
                    elif role == 'mouth_inner':
                        u = z * 1.24
                        xx_out, _, _ = _lips_r9(u, o_val, form_val)
                        _, center0, H0 = _lips_r9(np.zeros_like(z), o_val, form_val)
                        s_e = _ease(form_val)
                        a_e = _ease((o_val - 0.10) / 0.80)
                        depth = 0.245 + 0.05 * a_e - 0.105 * s_e * (1.0 - 0.72 * a_e)
                        bow = (0.137 - 0.035 * a_e) * (0.95 - 0.11 * s_e)
                        div = center0 + H0 * (-0.5 + depth + bow * ((u / 0.60) ** 2))
                        edge_y = np.interp(x, np.arange(len(inner_edge)) + ibb[0] + 0.5, inner_edge) if inner_edge is not None else ry
                        min_cov_h = (0.28 + 0.88 * np.minimum(u * u, 1.0)) * cw
                        yy_out = div + ((y - edge_y) / h) * np.maximum(min_cov_h, 2.02 * H0)
                    elif role == 'mouth_teeth':
                        xx_out, avg_t, span_t = _lips_r9(z * 1.05, o_val, form_val)
                        yy_out = (avg_t - 0.5 * span_t) + (y - bb[1])
                    elif role == 'mouth_upper_lip':
                        xx_out = xx
                        yy_out = (avg - 0.5 * span) + (y - meas(x))
                    else:
                        xx_out = xx
                        yy_out = (avg + 0.5 * span) + (y - meas(x))
                kfs[kf_key] = np.round(np.stack([xx_out, yy_out], axis=-1), 5).tolist()

            ex['deformers'][f'UV_{role}'] = dict(
                layers=[target_name],
                parent='face',
                params=role_params,
                rest_points_canvas=rest.tolist(),
                keyform_points_canvas=kfs,
            )
            if role == 'mouth_closed':
                ex['opacity'][target_name] = {'params': [['ParamMouthOpenY', fade]], 'values': closed_vals}
            elif role == 'mouth_teeth':
                ex['opacity'][target_name] = {'params': [['ParamMouthOpenY', [0.0, 0.18, 0.35, 1.0]]], 'values': [0.0, 0.0, 0.85, 1.0]}
                ex['clip'][target_name] = 'MouthGate'
            elif role == 'mouth_inner':
                ex['clip'][target_name] = 'MouthGate'
                if has_two_tone:
                    base_op = np.array([0.0, 0.057, 0.146, 0.432, 0.525, 0.555, 0.575, 0.58], dtype=np.float64)
                    scaled_op = np.round(base_op * (max_inner_alpha / 0.58), 4).tolist()
                    ex['opacity'][target_name] = {
                        'params': [['ParamMouthOpenY', [0.0, 0.025, 0.055, 0.115, 0.19, 0.35, 0.65, 1.0]]],
                        'values': scaled_op,
                    }
                else:
                    ex['opacity'][target_name] = {'params': [['ParamMouthOpenY', fade]], 'values': open_vals}
            elif role != 'MouthGate':
                ex['opacity'][target_name] = {'params': [['ParamMouthOpenY', fade]], 'values': open_vals}

        ex['mouth_anchor_form'] = round(float(anchor_form), 6)
        ex['mouth_decoupled_smile'] = True
        ex['mouth_vowels'] = {
            'mid_x': round(float(mid), 4),
            'wide': [float(v) for v in r9.get('vowels_wide', DEFAULT_VOWELS_WIDE)],
            'height': [float(v) for v in r9.get('vowels_height', DEFAULT_VOWELS_HEIGHT)],
        }
        if 'face_base' in by and r9.get('jaw512'):
            f_bb = alpha_bbox(by['face_base'].rgba, thr=16)
            if f_bb:
                face_cx = 0.5 * (f_bb[0] + f_bb[2])
                face_w = max(32.0, float(f_bb[2] - f_bb[0]))
                face_h = max(64.0, float(f_bb[3] - f_bb[1]))
                chin_y = float(f_bb[3])
                mc_cy = 0.5 * (cbb[1] + cbb[3])
                y_jaw_top = float(mc_cy - 0.12 * max(12.0, chin_y - mc_cy))
                y_jaw_ramp = float(max(10.0, 0.85 * (chin_y - y_jaw_top)))
                jaw_pchip = PchipInterpolator(r9_opens, np.asarray(r9['jaw512'], dtype=np.float64) / S_val)
                jaw_px = [round(float(np.clip(jaw_pchip(o), 0.0, 0.028 * face_h)), 5) for o in keys]
                jaw_px[0] = 0.0
                jaw_px = np.maximum.accumulate(jaw_px).tolist()
                if max(jaw_px) > 0.05:
                    ex['jaw_binding'] = {
                        'keys': keys,
                        'jaw_px': jaw_px,
                        'face_cx': round(float(face_cx), 4),
                        'face_w': round(float(face_w), 4),
                        'y_top': round(float(y_jaw_top), 4),
                        'y_ramp': round(float(y_jaw_ramp), 4),
                    }
        return [gx0, gy0, gx1, gy1]

    # Fallback / Analytic path (synthetic unit tests, CPU analytic mode, or legacy P2 rig without `r9`)
    t_open = [float(v) for v in teach['open']]
    t_mot = [float(v) for v in teach['motion']]
    gain = 1.0
    if teach.get('size512') and teach.get('pixels_per_canvas'):
        measures = np.asarray(teach['size512'])
        s = teach['pixels_per_canvas']
        native = np.percentile(np.subtract(tr0['v_lower'], tr0['v_upper']), 92)
        if native > 0 and measures[-1, 0] > 1:
            gain = float(np.clip(measures[-1, 0] / (s * native), 0.85, 2.25))
            width = float(np.clip(measures[-1, 1] / s, 0.95 * width, 1.24 * width))
            seq = np.maximum.accumulate(measures[:, 0])
            curve = np.interp(t_open, np.linspace(0, 1, len(seq)), seq / seq[-1])
            t_mot = np.maximum(0.81 * np.array(t_open), 0.75 * curve + 0.25 * np.array(t_mot))
    teacher_fn = PchipInterpolator(t_open, t_mot)
    keys = sorted({round(float(v), 5) for v in (list(t_open) + [0.0, 0.1, 0.3, 0.6, 1.0])})
    forms = [-1.0, 0.0, 1.0]
    params = [['ParamMouthOpenY', keys], ['ParamMouthForm', forms]]

    def _line(track_key, f_norm):
        v = np.asarray(tr0[track_key], float)
        v_sm = gaussian_filter1d(v, 1.5, mode='nearest')
        return np.interp(f_norm, np.linspace(-1.0, 1.0, len(v_sm)), v_sm) + org[1] + slope * f_norm * width * 0.5

    def _lips(z_raw, o_val, form_val):
        f = np.clip(z_raw, -1.0, 1.0)
        t = float(np.clip(teacher_fn(o_val), 0.0, 1.25))
        xx = mid + 0.5 * (cw + (width - cw) * t) * (1.0 + 0.06 * form_val) * z_raw
        cy = cm(mid + 0.5 * cw * f)
        lift = -form_val * width * (0.08 * f * f - 0.02) * (1.0 - 0.25 * t)
        up = _line('v_upper', f)
        low = _line('v_lower', f)
        span = gain * np.maximum(low - up, 0.0) * np.clip((1.0 - np.abs(f)) / 0.095, 0.0, 1.0)
        avg = cy + (0.5 * (up + low) - cy) * t + lift
        if gain > 1.0:
            fullness = 1.0 - np.minimum(1.0, f * f)
            avg += t * min(1.0, gain - 1.0) * (0.34 * span - 0.10 * width)
            span *= 1.0 + 0.30 * (1.0 - fullness) * min(1.0, gain - 1.0)
        return xx, avg - 0.5 * span * t, avg + 0.5 * span * t

    max_v_span = gain * max(2.0, float(np.max(tr0['v_lower']) - np.min(tr0['v_upper'])))
    for role in roles:
        if role == 'MouthGate':
            target_name = 'MouthGate'
            bb = [gx0, gy0, gx1, gy1]
            meas = None
        else:
            layer_obj = by[role]
            target_name = layer_obj.name
            bb = alpha_bbox(layer_obj.rgba, thr=0)
            if not bb:
                continue
            meas = _stroke_curve_canvas(layer_obj.rgba, max(0.55, (bb[2] - bb[0]) * 0.01))

        w = max(2.0, float(bb[2] - bb[0]))
        h = max(2.0, float(bb[3] - bb[1]))
        rx = float(bb[0]) + 0.5 * w
        ry = float(bb[1]) + 0.5 * h
        pad = 4.0
        rest = rect_grid((bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad), 4, 44)
        x = rest[..., 0]
        y = rest[..., 1]
        z = (x - rx) / (0.5 * w)

        kfs = {}
        for o_val, form_val in itertools.product(keys, forms):
            t_cur = float(np.clip(teacher_fn(o_val), 0.0, 1.25))
            xx, up, low = _lips(z, o_val, form_val)
            if role == 'mouth_closed':
                xx_out = x + (x - rx) * 0.06 * form_val
                yy_out = y - form_val * width * (0.08 * (z ** 2) - 0.02)
            elif role == 'MouthGate':
                xx_out = xx
                yy_out = 0.5 * (up + low) + ((y - ry) / h) * np.maximum(0.55, low - up + 0.25)
            elif role == 'mouth_inner':
                u = z * 1.22
                xx_out, up_i, low_i = _lips(u, o_val, form_val)
                if has_two_tone and inner_edge is not None:
                    _, up0, low0 = _lips(np.zeros_like(z), o_val, form_val)
                    center0 = 0.5 * (up0 + low0)
                    H0 = np.maximum(0.0, low0 - up0)
                    s_e = _ease(form_val)
                    a_e = _ease((o_val - 0.10) / 0.80)
                    depth = 0.245 + 0.05 * a_e - 0.105 * s_e * (1.0 - 0.72 * a_e)
                    bow = (0.137 - 0.035 * a_e) * (0.95 - 0.11 * s_e)
                    div = center0 + H0 * (-0.5 + depth + bow * ((u / 0.60) ** 2))
                    edge_y = np.interp(x, np.arange(len(inner_edge)) + ibb[0] + 0.5, inner_edge)
                    min_cov_h = (0.28 + 0.88 * np.minimum(u * u, 1.0)) * cw
                    yy_out = div + ((y - edge_y) / h) * np.maximum(min_cov_h, 2.02 * H0)
                else:
                    yy_out = 0.5 * (up_i + low_i) + ((y - ry) / h) * max(0.8, max_v_span * t_cur * 1.62)
            elif role == 'mouth_teeth':
                xx_out, up_t, _ = _lips(z * 1.05, o_val, form_val)
                yy_out = up_t + (y - bb[1])
            elif role == 'mouth_upper_lip':
                xx_out = xx
                yy_out = up + (y - meas(x))
            else:
                xx_out = xx
                yy_out = low + (y - meas(x))
            pts = np.stack([xx_out, yy_out], axis=-1)
            kfs[f'ParamMouthOpenY={o_val:g},ParamMouthForm={form_val:g}'] = np.round(pts, 5).tolist()

        ex['deformers'][f'UV_{role}'] = dict(
            layers=[target_name],
            parent='face',
            params=params,
            rest_points_canvas=rest.tolist(),
            keyform_points_canvas=kfs,
        )
        if role == 'mouth_closed':
            ex['opacity'][target_name] = {'params': [['ParamMouthOpenY', fade]], 'values': closed_vals}
        elif role == 'mouth_teeth':
            ex['opacity'][target_name] = {'params': [['ParamMouthOpenY', [0.0, 0.18, 0.35, 1.0]]], 'values': [0.0, 0.0, 0.85, 1.0]}
            ex['clip'][target_name] = 'MouthGate'
        elif role != 'MouthGate':
            ex['opacity'][target_name] = {'params': [['ParamMouthOpenY', fade]], 'values': open_vals}
            if role == 'mouth_inner':
                ex['clip'][target_name] = 'MouthGate'

    ex['mouth_anchor_form'] = 0.0
    ex['mouth_decoupled_smile'] = False
    ex['mouth_vowels'] = {
        'mid_x': round(float(mid), 4),
        'wide': list(DEFAULT_VOWELS_WIDE),
        'height': list(DEFAULT_VOWELS_HEIGHT),
    }
    return [gx0, gy0, gx1, gy1]


def bind(layers,manifest,geo,flows):
    by={m['role']:l for l,m in zip(layers,manifest['layers'])}
    ex={'deformers':{},'opacity':{},'clip':{},'aperture_masks':['aperture_R','aperture_L','MouthGate'],'mouth_render':'native'}
    teacher=flows.get('teacher',{}); keys=[-1.,0.,1.]
    for side in 'RL':
        eye=geo['eyes'][side]; U=eye['strokes']; ap=eye['aperture']
        def name(r):return by[r+'_'+side].name
        def names(*roles):return [name(r) for r in roles if r+'_'+side in by]
        def box(roles,pad):
            a=np.array([alpha_bbox(by[k+'_'+side].rgba) for k in roles if k+'_'+side in by]);return [*(a[:,:2].min(0)-pad),*(a[:,2:].max(0)+pad)]
        origin=np.array(eye['origin_xy']);B=np.array(geo['basis']); span=np.ptp(ap['u']);scale=span/132
        po,ps='ParamEye'+side+'Open','ParamEye'+side+'Smile';parent='eye_'+side
        apname='aperture_'+side
        has_hook = ('outer_corner_hook_'+side in by) and bool((by['outer_corner_hook_'+side].rgba[...,3] > 24).any())
        def add(key,targets,parent,rest,params,fn):
            import itertools
            kfs={}
            for vals in itertools.product(*(t for p,t in params)):
                k=','.join(f'{p}={v:g}' for (p,t),v in zip(params,vals));pts=fn(*vals)
                kfs[k]=np.round(pts,5).tolist()
            ex['deformers'][key+'_'+side]=dict(layers=targets,parent=parent,params=params,rest_points_canvas=rest.tolist(),keyform_points_canvas=kfs)
        # Use common *canvas* columns so the outer lids never collapse toward the eye centre.
        def col(u,v):
            xy=np.column_stack([u,v])@B+origin
            order=xy[:,0].argsort();return xy[order,0],xy[order,1]
        def target_curve(role):
            key=('eye_happy_wink_' if role=='eye_smile' else 'eye_wink_')+side
            probe=teacher.get(key,{})
            if probe.get('reliable') and 'x_canvas' in probe and 'y_canvas' in probe:
                return np.asarray(probe['x_canvas'],float),np.asarray(probe['y_canvas'],float),probe.get('span_x')
            st=U[role];x0,y0=col(st['u'],st['v'])
            if role in ('eye_closed','eye_smile') and probe.get('reliable') and 'closed_y_canvas' in probe:
                delta=np.clip(probe['closed_y_canvas']-np.mean(y0),-.24*span,.24*span)
                y0=np.mean(y0)+.78*(y0-np.mean(y0))+.75*delta
            return x0,y0,None
        def interp(x,curve):return np.interp(x,curve[0],curve[1])
        T=col(ap['u'],ap['top']);L=col(ap['u'],ap['bottom'])
        lo=col(U['eye_lower_lash']['u'],U['eye_lower_lash']['v'])
        lo_x_min,lo_x_max=float(lo[0][0]),float(lo[0][-1])
        def lo_full_fn(xq):
            yl=interp(xq,lo);yL=interp(xq,L);blend_w=max(6.0,0.08*span)
            in_l=np.clip((xq-(lo_x_min-blend_w))/blend_w,0.0,1.0)*np.clip(((lo_x_max+blend_w)-xq)/blend_w,0.0,1.0)
            return in_l*yl+(1.0-in_l)*yL
        p_cols,p_bot,p_slope_open,ref_T,p_half_env,mean_sec_open=_upper_lash_ribbon(by['eye_upper_lash_'+side].rgba)
        ubb=alpha_bbox(by['eye_upper_lash_'+side].rgba,thr=8) or alpha_bbox(by['eye_upper_lash_'+side].rgba,thr=0) or [0,0,1,1]
        ux0,ux1=float(ubb[0]),float(ubb[2]);u_span=max(1.0,ux1-ux0)
        def _x_contract(xq,t,sm,span_tha):
            if not span_tha:return xq,1.0
            tx0,tx1=float(span_tha[0]),float(span_tha[1])
            max_pull=(0.135 if sm else 0.095)*u_span
            pull_l=np.clip(tx0-ux0,0.0,max_pull);pull_r=np.clip(ux1-tx1,0.0,max_pull)
            k_pull=t*(0.60+0.32*sm)
            nx0=ux0+k_pull*pull_l;nx1=ux1-k_pull*pull_r
            return nx0+((xq-ux0)/u_span)*(nx1-nx0),max(0.75,float((nx1-nx0)/u_span))
        for mode,targets,roles,r_div,c_div in [
            ('mask',[apname],['eye_white'],24,24),
            ('lid_up',names('eye_upper_lash','eye_open_shading'),['eye_upper_lash','eye_open_shading'],16,36),
            ('lid_lo',names('eye_lower_lash','lower_eyelid_skin'),['eye_lower_lash','lower_eyelid_skin'],14,24),
        ]:
            rest=rect_grid(box(roles,max(5,span*.07)),r_div,c_div);x=rest[...,0];y=rest[...,1]
            top,bot=interp(x,T),interp(x,L);H=np.maximum(bot-top,1.);l_base=lo_full_fn(x)
            bot_lash=np.interp(x,p_cols,p_bot)
            sl_open=np.interp(x,p_cols,p_slope_open);sec_open=np.sqrt(1.0+sl_open**2)
            half_env=np.interp(x,p_cols,p_half_env)
            def lid(o,sm):
                tc=target_curve('eye_smile' if sm else 'eye_closed')
                obs=teacher.get(('eye_happy_wink_' if sm else 'eye_wink_')+side,{})
                t=1-o
                if obs.get('reliable'):t=.55*t+.45*float(PchipInterpolator(np.arange(5)/4,obs['progress'])(t))
                x_new,x_scale=_x_contract(x,t,sm,tc[2]) if mode=='lid_up' else (x,1.0)
                goal=gaussian_filter1d(np.interp(x_new,tc[0],tc[1]),0.6,axis=1,mode='nearest')
                pts=rest.copy()
                if mode=='lid_up':
                    pts[...,0]=x_new
                    sl_closed=np.gradient(goal[0],x_new[0])[None,:] if x_new.shape[1]>1 else np.zeros_like(goal)
                    sec_closed=np.sqrt(1.0+sl_closed**2)
                    d_perp=(bot_lash-y)/sec_open
                    u_norm=d_perp/max(2.0,ref_T*1.05)
                    k_sp=0.14 if sm else 0.25;hinge_s=0.14
                    u_comp=u_norm-(1.0-k_sp)*np.maximum(0.0,_softplus((u_norm-1.0)/hinge_s)*hinge_s)
                    area_comp=float(np.clip(mean_sec_open/max(0.80,x_scale),1.02,1.24))
                    d_perp_closed=u_comp*(ref_T*area_comp)
                    y_bot_closed=goal+half_env*area_comp*sec_closed
                    pts[...,1]=(1.0-t)*y+t*(y_bot_closed-d_perp_closed*sec_closed)
                elif mode=='lid_lo':
                    pts[...,1]=(1.0-t)*y+t*(goal+0.25*(y-l_base))
                else:
                    # Only this invisible aperture is narrowed. Positive thickness at every approach to closure.
                    core=np.interp(x,origin[0]+np.array(ap['u']),ap['core_safe']);band=np.maximum(H/12,np.minimum(.75*core,H*.28))
                    pts[...,1]=(1-t)*y+t*(goal+band*(y-(top+bot)/2)/H)
                return pts
            add(mode,targets,parent,rest,[[po,SMOOTH_9_KEYS],[ps,[0.,1.]]],lid)
        if has_hook:
            # C+ outer-corner hook hinge: root follows upper lid, tip follows lower lid, final closure converges onto closed/smile arc
            hk_layer=by['outer_corner_hook_'+side]
            hbb=alpha_bbox(hk_layer.rgba, thr=0)
            hx0,hy0,hx1,hy1=hbb
            hk_crop=hk_layer.rgba[hy0:hy1,hx0:hx1]
            al=hk_crop[...,3]>36
            if not al.any():
                al=hk_crop[...,3]>0
            xs_hk=np.flatnonzero(al.any(0))
            ink=float(np.median(U['eye_upper_lash']['width']))
            roots_y=al.argmax(0)[xs_hk]+hy0
            roots_sm=gaussian_filter1d(roots_y.astype(float),max(1.0,ink*0.12),mode='nearest')
            tip_y=float(hy0+np.where(al)[0].max()+0.5)
            fh=max(1.0,tip_y-float(roots_y.min()))
            factor=float(np.clip(0.36*ink/fh,0.10,0.28))
            u_fn=_stroke_curve_canvas(by['eye_upper_lash_'+side].rgba,max(1.0,ink*0.19))
            rest_hk=rect_grid([hx0-4,hy0-4,hx1+4,hy1+4],4,18)
            xh,yh=rest_hk[...,0],rest_hk[...,1]
            root_col=np.interp(xh,xs_hk+hx0+0.5,roots_sm)
            end_col=np.maximum(tip_y,root_col+1.0)
            uh_col=u_fn(xh);loh_col=lo_full_fn(xh)
            def cplus_hinge(o,sm):
                tc=target_curve('eye_smile' if sm else 'eye_closed')
                obs=teacher.get(('eye_happy_wink_' if sm else 'eye_wink_')+side,{})
                t=1-o
                if obs.get('reliable'):t=.55*t+.45*float(PchipInterpolator(np.arange(5)/4,obs['progress'])(t))
                xh_new,_=_x_contract(xh,t,sm,tc[2])
                goal_y=gaussian_filter1d(np.interp(xh_new,tc[0],tc[1]),0.6,axis=1,mode='nearest')
                r_y=root_col+t*(goal_y-uh_col)
                l_y=end_col+t*(goal_y-loh_col)
                stretch=np.clip((l_y-r_y)/(end_col-root_col),0.16,1.0)
                weight=(1.0-o)**2
                val=(1.0-weight)*(r_y+(yh-root_col)*stretch)+weight*(goal_y+factor*(yh-0.5*(root_col+end_col)))
                return np.stack([xh_new,val],axis=-1)
            add('Cplus',names('outer_corner_hook'),parent,rest_hk,[[po,SMOOTH_9_KEYS],[ps,[0.,1.]]],cplus_hinge)
        for r in ('iris','eye_white'):
            ex['clip'][name(r)]=apname
            ex['opacity'][name(r)]={'params':[[po,[0.,.05,1.]]],'values':[0.,1.,1.]}
        for n in names('lower_eyelid_skin'):ex['opacity'][n]={'params':[[po,[0.,.04,.16,1.]]],'values':[0.,0.,1.,1.]}
        for n in names('eye_open_shading'):ex['opacity'][n]={'params':[[po,[0.,.15,.6,1.]]],'values':[0.,0.,1.,1.]}
        grid=rect_grid(box(['iris','eye_white'],5),8,8)
        sx=min(span*.21,flows.get('iris_dx_px') or span*.16);sy=min(span*.14,flows.get('iris_dy_px') or span*.1)
        add('iris',names('iris'),parent,grid,[['ParamEyeBallX',keys],['ParamEyeBallY',keys]],lambda a,b:grid+[sx*a,-sy*b])
        grid=rect_grid(box(['brow'],max(5,span*.12)),4,8);pivot=grid.mean((0,1));local=grid-pivot
        def brow(dy,form,angle):
            rad=np.deg2rad(angle*(5 if side=='R' else -5));c,s=np.cos(rad),np.sin(rad)
            p=local@np.array([[c,s],[-s,c]])+pivot
            travel=np.clip(flows.get('brow_dy_px',.12*span),.06*span,.19*span) if teacher.get('observed') else .12*span
            p[...,1]-=travel*dy+span*.05*form*(1-(local[...,0]/max(1,np.ptp(grid[...,0])*.5))**2);return p
        add('brow_x',names('brow'),'brow_'+side,grid,[['ParamBrow'+side+k,keys] for k in ['Y','Form','Angle']],brow)
    ex['teacher']=teacher
    return ex


def prepare(layers,manifest,rig):
    """Materialize runtime masks/meshes once per compilation. Leave the input PSD unchanged.

    Native `mouth_closed`, `mouth_upper_lip`, `mouth_lower_lip`, `mouth_inner` (and optional
    `mouth_teeth`) cels pass directly into the `.moc3` texture atlas with `MouthGate` clipping.
    """
    g=rig['geometry'];ex=rig['expressions'];md=copy.deepcopy(manifest);by={m['role']:l for l,m in zip(layers,md['layers'])}
    result=[];meta=[];W,H=md['canvas']
    required_mouth={'mouth_closed','mouth_upper_lip','mouth_lower_lip','mouth_inner'}
    missing_mouth=sorted(required_mouth-set(by))
    if missing_mouth:
        raise ValueError(f'missing required native mouth cels: {missing_mouth}')

    def emit(key,img,x,y,group='face',role=None):
        if img.shape[:2]!=(H,W):
            h,w=img.shape[:2];arr=np.zeros((H,W,4),np.uint8)
            if x<0 or y<0 or x+w>W or y+h>H:raise ValueError('insufficient mouth canvas margin')
            arr[y:y+h,x:x+w]=img;img=arr
        result.append(PSDLayer(key,img));meta.append(dict(name=key,group=group,role=role or key))

    cal_settings = ((rig.get('calibration') or {}).get('settings') or {})
    gate_box = _bind_native_mouth(by, g, ex, framing=rig.get('framing'), cal_settings=cal_settings)
    ex['mouth_mode'] = 'native_cels'

    for l,m in zip(layers,md['layers']):
        r=m['role']
        if r.startswith(('eye_closed','eye_smile')) or r in ('mouth_mask','mouth_closed_alt'):
            continue
        if r=='mouth_closed':
            gx0,gy0,gx1,gy1=gate_box
            gate_img=np.full((gy1-gy0,gx1-gx0,4),255,np.uint8)
            emit('MouthGate',gate_img,gx0,gy0,'face','MouthGate')
            result.append(l);meta.append(m)
        elif r=='mouth_inner':
            # `mouth_inner` is always clipped to `MouthGate`. Extend its peripheral transparent oval corners
            # to fill its UV deformer box via nearest core-opaque texel so wide smiles never expose bare skin corners,
            # while keeping all original interior opaque texels bit-identical.
            ibb = alpha_bbox(l.rgba, thr=0)
            mi_img = l.rgba.copy()
            if ibb:
                px0, py0 = max(0, ibb[0] - 4), max(0, ibb[1] - 4)
                px1, py1 = min(W, ibb[2] + 4), min(H, ibb[3] + 4)
                sub = mi_img[py0:py1, px0:px1]
                core = sub[..., 3] >= 240
                if not core.any():
                    core = sub[..., 3] > 0
                if core.any() and not core.all():
                    iy_nn, ix_nn = distance_transform_edt(~core, return_distances=False, return_indices=True)
                    fill_m = ~core
                    sub[fill_m, :3] = sub[iy_nn[fill_m], ix_nn[fill_m], :3]
                    sub[..., 3] = 255
            result.append(PSDLayer(l.name,mi_img,visible=True,opacity=l.opacity,clipping=False))
            meta.append(dict(m,clip_to=None))
        elif r.startswith('mouth_'):
            # Ensure visible_default False doesn't hide runtime mesh; opacity curve controls visibility
            result.append(PSDLayer(l.name,l.rgba,visible=True,opacity=l.opacity,clipping=False))
            meta.append(dict(m,clip_to=None))
        elif r.startswith('eye_white_'):
            a=l.rgba[...,3]>0;expanded=binary_dilation(a,iterations=2)
            ix=distance_transform_edt(~a,return_distances=False,return_indices=True)
            rgb=np.zeros_like(l.rgba);rgb[expanded]=l.rgba[ix[0][expanded],ix[1][expanded]];rgb[expanded,3]=255
            emit('aperture_'+r[-1],l.rgba,0,0,m['group']);emit(l.name,rgb,0,0,m['group'],r)
        else:
            result.append(l);meta.append(m)
    md['layers']=meta
    return result,md
