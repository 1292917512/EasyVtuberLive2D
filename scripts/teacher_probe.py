"""THA4 expression probes, on the same poser as the two head passes. No character presets."""
import numpy as np


VMIN_FORM = round(-0.22 / 0.68, 6)


def _ease(t):
    q = np.clip(t, 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def _build_sorted_forms(anchor_form: float):
    anc = round(float(np.clip(anchor_form, -0.75, 0.80)), 4)
    base = [-1.0, -0.65, VMIN_FORM, -0.18, -0.08, 0.0, 0.10, 0.24, 0.40, 0.56, 0.70, 0.85, 1.0]
    protected = {-1.0, VMIN_FORM, 0.0, 1.0}
    kept = [p for p in base if (p in protected) or abs(p - anc) >= 0.055]
    if all(abs(p - anc) > 1e-5 for p in kept):
        kept.append(anc)
    return sorted(round(float(v), 6) for v in kept), anc


def _probe_mouth_r9(poser, image, pp, framing, roles):
    """Sample 2D Smile x Open surface, artwork expression anchor, neural chin jaw curve, and 5-vowel ratios."""
    import torch
    from scipy.ndimage import gaussian_filter1d as smooth
    from scipy.optimize import least_squares
    from p1_core_ops import alpha_bbox
    from p2_distill_cli import to_pm, tha_out_to_pm512, warp_to_512

    if not hasattr(poser, "get_modules") or "mouth_closed" not in roles or "face_base" not in roles:
        return {}
    mods = poser.get_modules()
    if not all(k in mods for k in ("eyebrow_decomposer", "eyebrow_morphing_combiner", "face_morpher")):
        return {}

    S = float(framing["S"])
    TX, TY = float(framing["TX"]), float(framing["TY"])
    mc_rgba = roles["mouth_closed"]
    fb_rgba = roles["face_base"]
    mc_bb = alpha_bbox(mc_rgba, thr=0)
    f_bb = alpha_bbox(fb_rgba, thr=16)
    if not mc_bb or not f_bb:
        return {}

    mc_cx512 = 0.5 * (mc_bb[0] + mc_bb[2]) * S + TX
    mc_cy512 = 0.5 * (mc_bb[1] + mc_bb[3]) * S + TY
    mc_hw512 = max(4.5, 0.5 * (mc_bb[2] - mc_bb[0]) * S)

    x_mid_i = int(round(mc_cx512))
    half_w_i = int(np.clip(np.ceil(mc_hw512 + 3.0), 8, 20))
    y_top_i = max(36, int(round(mc_cy512 - max(6.0, 0.85 * mc_hw512))))
    y_bot_i = min(220, int(round(mc_cy512 + max(11.0, 1.45 * mc_hw512))))
    x0_i, x1_i = x_mid_i - half_w_i, x_mid_i + half_w_i
    if x0_i < 162 or x1_i > 350 or y_bot_i - y_top_i < 10:
        return {}

    # Ground-truth bare face skin reference projected directly from clean `face_base` layer (zero color-vector guessing).
    # Mask strictly to eroded interior clean skin of `face_base` so chin outlines and neck shadows never pollute mouth ink!
    from scipy.ndimage import binary_erosion
    fb_512 = warp_to_512(to_pm(fb_rgba), S, TX, TY) * 255.0
    fb_inner_full = binary_erosion(fb_512[..., 3] > 242.0, iterations=2)
    fb_roi = fb_512[y_top_i:y_bot_i, x0_i:x1_i]
    fb_inner_roi = fb_inner_full[y_top_i:y_bot_i, x0_i:x1_i]
    if not fb_inner_roi.any():
        fb_inner_roi = fb_roi[..., 3] > 220.0
    fb_g_med = float(np.median(fb_roi[..., 1][fb_inner_roi])) if fb_inner_roi.any() else 232.0
    clean_skin_roi = fb_inner_roi & (fb_roi[..., 1] >= (fb_g_med - 30.0))
    if int(clean_skin_roi.sum()) < 16:
        clean_skin_roi = fb_inner_roi
    fb_g_roi = fb_roi[..., 1].astype(np.float64)
    fb_rgb_roi = fb_roi[..., :3].astype(np.float64)

    mx0, my0, mx1, my1 = mc_bb
    mc_crop = mc_rgba[my0:my1, mx0:mx1]
    mc_ink_sel = mc_crop[..., 3] > 64
    mc_g_med = float(np.median(mc_crop[..., 1][mc_ink_sel])) if mc_ink_sel.any() else 60.0
    use_green_diff = (fb_g_med - mc_g_med) > 25.0

    # Measure ground-truth native closed mouth corner lift in 512 units to guard flat/deadpan strokes
    a_mc = mc_crop[..., 3].astype(np.float64) / 255.0
    w_mc = a_mc ** 2
    cols_mc = np.flatnonzero(w_mc.max(0) > 1e-3)
    native_lift_512 = 0.0
    if len(cols_mc) >= 6:
        rows_mc = np.arange(a_mc.shape[0], dtype=np.float64) + 0.5
        cy_mc = (rows_mc @ w_mc[:, cols_mc]) / np.maximum(w_mc[:, cols_mc].sum(0), 1e-9)
        n_seg = max(1, len(cols_mc) // 6)
        mid_c = len(cols_mc) // 2
        native_lift_512 = float((cy_mc[max(0, mid_c - n_seg):mid_c + n_seg + 1].mean() - 0.5 * (cy_mc[:n_seg].mean() + cy_mc[-n_seg:].mean())) * S)

    frm = np.linspace(-1.0, 1.0, 21).round(3)
    op = np.linspace(0.0, 1.0, 21).round(3)
    n_p = pp.get_parameter_count()
    poses_list = []
    for f in frm:
        for o in op:
            p = np.zeros(n_p, np.float32)
            if o > 0.0:
                p[pp.get_parameter_index("mouth_aaa")] = float(o)
            if f != 0.0:
                k_name = "mouth_lowered_corner_" if f < 0.0 else "mouth_raised_corner_"
                p[pp.get_parameter_index(k_name + "left")] = abs(float(f))
                p[pp.get_parameter_index(k_name + "right")] = abs(float(f))
            poses_list.append(p)
    for vk in ("mouth_aaa", "mouth_iii", "mouth_uuu", "mouth_eee", "mouth_ooo"):
        p = np.zeros(n_p, np.float32)
        p[pp.get_parameter_index(vk)] = 1.0
        poses_list.append(p)
    poses_np = np.stack(poses_list, axis=0)

    ed_mod = mods["eyebrow_decomposer"]
    emc_mod = mods["eyebrow_morphing_combiner"]
    fm_mod = mods["face_morpher"]
    eb_idx = 0
    if getattr(poser, "output_list_func", None) and poser.output_list_func.__closure__:
        proto = poser.output_list_func.__closure__[0].cell_contents
        eb_idx = int(getattr(proto, "eyebrow_morphed_image_index", 0))

    with torch.inference_mode():
        eb_out = ed_mod.forward(image[:, :, 64:192, 192:320])
        emc_zero = emc_mod.forward(
            eb_out[ed_mod.BACKGROUND_LAYER_INDEX],
            eb_out[ed_mod.EYEBROW_LAYER_INDEX],
            torch.zeros((1, 12), device=image.device, dtype=image.dtype),
        )
        fm_base = image[:, :, 32:224, 160:352].clone()
        fm_base[:, :, 32:160, 32:160] = emc_zero[eb_idx]

        face_poses = torch.tensor(poses_np[:, 12:39], device=image.device, dtype=image.dtype)
        pm_chunks = []
        grid_y_neutral = {}
        neutral_fi = 10  # frm[10] == 0.0
        n_grid_start = neutral_fi * len(op)
        n_grid_end = n_grid_start + len(op)
        batch_sz = 64
        for s0 in range(0, len(face_poses), batch_sz):
            s1 = min(len(face_poses), s0 + batch_sz)
            b_fp = face_poses[s0:s1]
            fm_outs = fm_mod.forward(fm_base.expand(len(b_fp), -1, -1, -1), b_fp)
            fm_img = fm_outs[0]
            pm_chunks.append(np.stack([tha_out_to_pm512(fm_img[k]) * 255.0 for k in range(len(b_fp))], axis=0))
            if len(fm_outs) > 7 and not (s1 <= n_grid_start or s0 >= n_grid_end):
                g_arr = fm_outs[7][:, 1].detach().cpu().numpy()
                for bi in range(len(b_fp)):
                    gi = s0 + bi
                    if n_grid_start <= gi < n_grid_end:
                        grid_y_neutral[gi - n_grid_start] = g_arr[bi]
        patches = np.concatenate(pm_chunks, axis=0)  # [446, 192, 192, 4] at [32:224, 160:352]

    ry0, ry1 = y_top_i - 32, y_bot_i - 32
    rx0, rx1 = x0_i - 160, x1_i - 160
    grid_p = patches[:441].reshape(21, 21, 192, 192, 4)
    vow_p = patches[441:]

    skin_mask_f = clean_skin_roi.astype(np.float64)
    if use_green_diff:
        ink = np.maximum(0.0, fb_g_roi[None, None, :, :] - grid_p[:, :, ry0:ry1, rx0:rx1, 1]) * skin_mask_f[None, None, :, :]
        v_ink = np.maximum(0.0, fb_g_roi[None, :, :] - vow_p[:, ry0:ry1, rx0:rx1, 1]) * skin_mask_f[None, :, :]
    else:
        ink = np.linalg.norm(fb_rgb_roi[None, None, :, :, :] - grid_p[:, :, ry0:ry1, rx0:rx1, :3], axis=-1) * skin_mask_f[None, None, :, :]
        v_ink = np.linalg.norm(fb_rgb_roi[None, :, :, :] - vow_p[:, ry0:ry1, rx0:rx1, :3], axis=-1) * skin_mask_f[None, :, :]

    ys_roi = np.arange(y_top_i, y_bot_i, dtype=np.float64) + 0.5
    w_cl = np.maximum(ink[:, 0] - 6.0, 0.0)
    w_cl = 0.5 * (w_cl[:, :, half_w_i:] + w_cl[:, :, half_w_i - 1::-1])
    c_lo = max(2, int(np.floor(0.60 * mc_hw512)))
    c_hi = max(c_lo + 1, min(half_w_i, int(np.ceil(0.84 * mc_hw512))))
    cy_cl = (ys_roi @ w_cl) / np.maximum(w_cl.sum(1), 1e-3)
    lift = np.full(len(frm), np.nan, dtype=np.float64)
    for fi in range(len(frm)):
        ok_c = w_cl[fi, :, c_lo:c_hi].sum(0) > 1.0
        if ok_c.any() and w_cl[fi, :, :2].sum() > 1.0:
            lift[fi] = float(cy_cl[fi, :2].mean() - cy_cl[fi, c_lo:c_hi][ok_c].mean())

    valid_l = np.isfinite(lift)
    if abs(native_lift_512) < 0.16 and (not valid_l[10] or abs(float(lift[10])) < 0.22):
        zero_tha = 0.0
        anchor_raw = 0.0
    elif int(valid_l.sum()) >= 7:
        lift_itp = np.interp(np.arange(len(frm)), np.flatnonzero(valid_l), lift[valid_l])
        lift_mono = np.maximum.accumulate(lift_itp)
        if lift_mono[0] <= 0.0 <= lift_mono[-1] and (lift_mono[-1] - lift_mono[0]) > 0.28:
            zero_tha = float(np.interp(0.0, lift_mono, frm))
        elif lift_mono[0] > 0.0 and (lift_mono[10] - lift_mono[0]) > 0.12:
            zero_tha = float(np.clip(-lift_mono[10] / max(0.35, lift_mono[10] - lift_mono[0]), -0.82, 0.0))
        elif lift_mono[-1] < 0.0 and (lift_mono[-1] - lift_mono[10]) > 0.12:
            zero_tha = float(np.clip(-lift_mono[10] / max(0.35, lift_mono[-1] - lift_mono[10]), 0.0, 0.78))
        else:
            zero_tha = 0.0
        anchor_raw = float(np.clip(-0.96 * zero_tha, -0.75, 0.80))
    else:
        zero_tha = 0.0
        anchor_raw = 0.0

    forms, anchor_form = _build_sorted_forms(anchor_raw)
    if anchor_form > 0.12:
        mid_f = 0.57 * anchor_form
        mid_t = 0.47 * min(-0.12, zero_tha)
        mapped = np.interp(forms, [VMIN_FORM, 0.0, mid_f, anchor_form, 1.0], [-1.0, min(-0.08, zero_tha), mid_t, 0.0, 1.0])
    elif anchor_form < -0.12:
        mapped = np.interp(forms, [-1.0, anchor_form, 0.0, 1.0], [-1.0, 0.0, max(0.08, zero_tha), 1.0])
    else:
        mapped = np.interp(forms, [-1.0, anchor_form, 1.0], [-1.0, 0.0, 1.0])

    dark = np.clip((ink - 15.0) / 20.0, 0.0, 1.0)
    dark = 0.5 * (dark[:, :, :, half_w_i:] + dark[:, :, :, half_w_i - 1::-1])
    h_prof = smooth(dark.sum(2), 0.66, axis=1, mode="nearest")
    # Normalized convolution on softer ink weights for centerline y(u) so thin central closed-mouth strokes
    # never produce 0/0 -> y=0 contamination or outer-corner-only polynomial extrapolation spikes at small opens.
    w_cent = np.clip((ink - 8.0) / 16.0, 0.0, 1.0)
    w_cent = 0.5 * (w_cent[:, :, :, half_w_i:] + w_cent[:, :, :, half_w_i - 1::-1])
    w_prof = smooth(w_cent.sum(2), 0.72, axis=1, mode="nearest")
    num_prof = smooth(np.sum(w_cent * ys_roi[None, None, :, None], axis=2), 0.72, axis=1, mode="nearest")
    c_prof = np.where(w_prof > 0.05, num_prof / np.maximum(w_prof, 1e-6), mc_cy512)

    rad_scale = mc_hw512 / 8.0
    u_cols = np.arange(0.5, float(half_w_i), dtype=np.float64)
    max_h_obs = max(9.2, 1.35 * float(np.max(h_prof[:, -1, :2])))
    pars = []
    for f_val, t_val in zip(forms, mapped):
        v_pos = float(np.interp(t_val, frm, np.arange(len(frm))))
        il = min(len(frm) - 1, max(0, int(v_pos)))
        ir = min(len(frm) - 1, il + 1)
        alpha_v = v_pos - il
        hc = h_prof[il] + (h_prof[ir] - h_prof[il]) * alpha_v
        wc = w_prof[il] + (w_prof[ir] - w_prof[il]) * alpha_v
        cc = c_prof[il] + (c_prof[ir] - c_prof[il]) * alpha_v
        block = []
        rad = rad_scale * float(np.clip(np.interp(t_val, [-1.0, -0.7, -0.4, 0.0, 1.0], [6.8, 7.38, 7.93, 8.30, 8.61]), 6.8, 8.65))
        u = u_cols / max(3.5, rad)
        B = np.stack([np.ones_like(u), u * u, u ** 4], axis=1)
        for n_idx, o_val in enumerate(op):
            good = (u < 1.0) & (hc[n_idx] > 0.28)
            good_c = (u < 1.0) & (wc[n_idx] > 0.15)
            if int(good_c.sum()) >= 2:
                wt = np.clip(wc[n_idx] / 1.2, 0.0, 1.0) * good_c
                wt *= np.clip((1.03 - u) * 6.0, 0.0, 1.0)
                inner_w = float(wt[u < 0.45].sum())
                reg_c0 = 0.0 if inner_w > 0.35 else (0.35 - inner_w) * 0.5
                reg_c2 = 0.05 if inner_w > 0.35 else 0.30
                rhs = B.T @ (wt * cc[n_idx]) + np.array([reg_c0 * mc_cy512, 0.0, 0.0], dtype=np.float64)
                coeff = np.linalg.solve(B.T @ (wt[:, None] * B) + np.diag([reg_c0, reg_c2, 0.32]), rhs)
                # Prevent opposite-sign quartic W-wave inflection when fitting discrete pixel columns:
                # dy/du = 2*u*(c2 + 2*c4*u^2) should not reverse sign across u in [0, 1].
                if coeff[1] < 0.0 and coeff[2] > -0.35 * coeff[1]:
                    c4_cap = -0.35 * float(coeff[1])
                    B2 = B[:, :2]
                    y_adj = cc[n_idx] - c4_cap * (u ** 4)
                    rhs2 = B2.T @ (wt * y_adj) + np.array([reg_c0 * mc_cy512, 0.0], dtype=np.float64)
                    c02 = np.linalg.solve(B2.T @ (wt[:, None] * B2) + np.diag([reg_c0, reg_c2]), rhs2)
                    coeff = np.array([c02[0], c02[1], c4_cap], dtype=np.float64)
                elif coeff[1] >= 0.0 and f_val > 0.25 and coeff[2] > 0.25:
                    B2 = B[:, :2]
                    rhs2 = B2.T @ (wt * cc[n_idx]) + np.array([reg_c0 * mc_cy512, 0.0], dtype=np.float64)
                    c02 = np.linalg.solve(B2.T @ (wt[:, None] * B2) + np.diag([reg_c0, reg_c2]), rhs2)
                    coeff = np.array([c02[0], c02[1], 0.0], dtype=np.float64)
            else:
                coeff = np.array([mc_cy512, 0.0, 0.0], dtype=np.float64)
            gain = _ease((o_val - 0.12) / 0.33)
            prior = 7.4 * o_val

            def _res(z):
                ht, pw = z
                fit_err = (ht * np.maximum(1.0 - u ** pw, 0.0) - hc[n_idx] + 0.57) * gain * good
                return np.r_[fit_err, (ht - prior) * (0.4 + 4.0 * (1.0 - gain)), (pw - 3.9) * 0.36]

            ht_sol, pw_sol = least_squares(_res, [min(prior, max_h_obs - 0.1), 3.9], bounds=([0.0, 2.25], [max_h_obs, 5.2])).x
            block.append([float(coeff[0]), float(coeff[1]), float(coeff[2]), float(ht_sol), float(pw_sol), float(rad)])
        p_arr = smooth(np.asarray(block, dtype=np.float64), 0.58, axis=0, mode="nearest")
        p_arr[0, 3] = 0.0
        for j in range(1, len(op)):
            p_arr[j, 3] = max(p_arr[j, 3], p_arr[j - 1, 3] + 0.18)
        pars.append(np.round(p_arr, 5).tolist())

    # Neural chin displacement from FaceMorpher08 `iris_mouth_grid_change` at the character's opaque chin edge
    f_cx = int(round(0.5 * (f_bb[0] + f_bb[2])))
    f_hw = max(4, int(round(0.06 * (f_bb[2] - f_bb[0]))))
    chin_strip_a = fb_rgba[:, max(0, f_cx - f_hw):min(fb_rgba.shape[1], f_cx + f_hw), 3]
    opaque_rows = np.flatnonzero(chin_strip_a.max(1) > 180)
    chin_y_opaque = float(opaque_rows[-1]) if len(opaque_rows) else float(f_bb[3])
    chin_512 = float(np.clip(chin_y_opaque * S + TY, mc_cy512 + 8.0, 202.0))
    jaw512 = np.zeros(len(op), dtype=np.float64)
    if len(grid_y_neutral) == len(op):
        g0 = grid_y_neutral[0]
        fy0 = max(0, int(np.floor(chin_512 - 2.4)) - 32)
        fy1 = min(192, int(np.ceil(chin_512 + 0.5)) - 32)
        fx_c = int(round(0.5 * (f_bb[0] + f_bb[2]) * S + TX)) - 160
        fx0, fx1 = max(0, fx_c - 3), min(192, fx_c + 4)
        if fy1 > fy0 and fx1 > fx0:
            for oi in range(1, len(op)):
                dy_patch = -(grid_y_neutral[oi][fy0:fy1, fx0:fx1] - g0[fy0:fy1, fx0:fx1]) * 96.0
                jaw512[oi] = float(np.mean(dy_patch))
            jaw512[1:-1] = smooth(jaw512, 0.85)[1:-1]
            jaw512 = np.clip(np.maximum.accumulate(np.maximum(0.0, jaw512)), 0.0, 1.40)

    # 5-vowel [A, I, U, E, O] relative width and aperture height ratios
    v_dark = np.clip((v_ink - 15.0) / 20.0, 0.0, 1.0).sum(1)
    vw = (v_dark > 0.55).sum(1).astype(np.float64)
    vh = v_dark[:, max(0, half_w_i - 2):min(v_dark.shape[1], half_w_i + 2)].mean(1)
    v_wide = np.clip(vw / max(1.0, vw[0]), [1.0, 1.08, 0.47, 0.95, 0.48], [1.0, 1.16, 0.58, 1.02, 0.58])
    v_height = np.clip((vh - 0.65) / max(0.5, vh[0] - 0.65), [1.0, 0.16, 0.22, 0.59, 0.78], [1.0, 0.22, 0.31, 0.72, 0.90])

    return {
        "anchor_form": round(float(anchor_form), 4),
        "neutral_tha": round(float(zero_tha), 4),
        "native_lift_512": round(float(native_lift_512), 4),
        "forms": [round(float(v), 6) for v in forms],
        "opens": [round(float(v), 4) for v in op],
        "surface": pars,
        "jaw512": [round(float(v), 4) for v in jaw512],
        "vowels_wide": [round(float(v), 4) for v in v_wide],
        "vowels_height": [round(float(v), 4) for v in v_height],
    }


def probe(poser, image, pp, framing, layers, manifest):
    import torch
    from p1_core_ops import alpha_bbox
    from facial_geometry import center
    roles={m['role']:l.rgba for m,l in zip(manifest['layers'],layers)}
    S=framing['S']; offset=np.array([framing['TX'],framing['TY']])
    def crop(role, pad=3):
        x,y,r,b=np.rint(np.array(alpha_bbox(roles[role]))*S+np.tile(offset,2)).astype(int)
        return np.s_[max(0,y-pad):min(512,b+pad),max(0,x-pad):min(512,r+pad)]
    def infer(controls):
        pose=torch.zeros((1,pp.get_parameter_count()),device=image.device)
        for key,value in controls.items():pose[0,pp.get_parameter_index(key)]=float(value)
        result=poser.get_posing_outputs(image,pose)[0][0,:3].permute(1,2,0)
        return np.clip(1.055*np.clip((result.cpu().numpy()+1)/2,0,1)**(1/2.4)-.055,0,1)
    rest=infer({}); report={};keys=[0,.025,.05,.075,.10,.15,.2,.3,.4,.5,.625,.75,.875,1.]
    cx,cy=np.rint(center(roles['mouth_mask'])*S+offset).astype(int)
    if not (11<=cx<=500 and 10<=cy<=501):raise ValueError('mouth outside teacher frame')
    mass=[]
    for o in keys:
        rgb=rest if not o else infer({'mouth_aaa':o});ink=rgb[cy-10:cy+10,cx-4:cx+3]
        mass.append(float(np.clip((ink[:,:,0]-ink[:,:,1]-.065)*5,0,1).mean(1).sum()))
    rise=np.maximum.accumulate(np.array(mass)-mass[0]);ok=rise[-1]>.4
    report['mouth']=dict(open=keys,mass=mass,reliable=bool(ok),motion=(.65*rise/rise[-1]+.35*np.array(keys)).tolist() if ok else keys)
    # Relative measurements in the hair-peeled Merged pass, not estimates derived from yaw.
    # Use the measured iris colour direction relative to white; this works for cool and warm eyes.
    def centroid(w):
        y,x=np.indices(w.shape);s=max(float(w.sum()),1.e-8)
        return np.array([(x*w).sum()/s,(y*w).sum()/s])
    report['observed']={}
    turns={key:[infer({key:sign}) for sign in (-1,1)] for key in ('iris_rotation_x','iris_rotation_y')}
    brows={key:infer({'eyebrow_'+key+'_'+s:1 for s in ('left','right')}) for key in ('raised','lowered')}
    for side in 'RL':
        eye=crop('eye_white_'+side,2);ir=crop('iris_'+side,0);ink=rest[ir]
        vec=(ink-ink.mean(2,keepdims=True)).mean((0,1));vec/=max(np.linalg.norm(vec),1.e-6)
        def iris(rgb):
            c=rgb[eye];chroma=c@vec;w=np.maximum(chroma-.12,0)*np.clip((.90-c.mean(2))*4,0,1)
            if np.linalg.norm(vec)<.5 or w.sum()<.3:w=np.clip(.56-c.mean(2),0,1)
            return centroid(w)
        center0=iris(rest);travel={k:[(iris(img)-center0).tolist() for img in imgs] for k,imgs in turns.items()}
        bb=crop('brow_'+side,5)
        def brow(rgb):return centroid(np.maximum(.74-rgb[bb].mean(2),0))[1]
        b0=brow(rest);report['observed'][side]=dict(iris=travel,brow={k:float(brow(img)-b0) for k,img in brows.items()})
    # Estimate the opened lumen from the change in luminance, separately from the native closed stroke.
    patch=np.s_[cy-8:cy+8,cx-13:cx+13];ref=rest[patch].mean(2);sizes=[]
    for o in (0,.25,.5,.75,1.):
        c=(rest if not o else infer({'mouth_aaa':o}))[patch].mean(2)
        w=np.clip((ref-c-.035)/.11,0,1)
        sizes.append([float(np.percentile(w.sum(0),90)),float(np.max(w.sum(1))),float(centroid(w)[1]-7.5)])
    report['mouth']['size512']=sizes
    r9_mouth = _probe_mouth_r9(poser, image, pp, framing, roles)
    if r9_mouth:
        report['mouth']['r9'] = r9_mouth
    import cv2
    from scipy.ndimage import binary_erosion, gaussian_filter1d
    from p2_distill_cli import warp_to_512
    TX, TY = float(offset[0]), float(offset[1])
    if 'face_base' in roles:
        face_a512 = warp_to_512(roles['face_base'][..., 3].astype(np.float32) / 255.0, S, TX, TY)
        face_inner_512 = binary_erosion(face_a512 > 0.90, iterations=2)
    else:
        face_inner_512 = np.ones((512, 512), bool)
    brow_a512 = np.zeros((512, 512), np.float32)
    for bs in ('R', 'L'):
        if 'brow_' + bs in roles:
            brow_a512 = np.maximum(brow_a512, warp_to_512(roles['brow_' + bs][..., 3].astype(np.float32) / 255.0, S, TX, TY))
    clean_skin_512 = face_inner_512 & (brow_a512 < 0.05)

    def _closed_curve(rgb512, side):
        if ('eye_upper_lash_' + side) not in roles or ('eye_white_' + side) not in roles:
            return {}
        lash_rgba = roles['eye_upper_lash_' + side]
        ubb = alpha_bbox(lash_rgba)
        wbb = alpha_bbox(roles['eye_white_' + side])
        if not ubb or not wbb:
            return {}
        ux0, uy0, ux1, uy1 = ubb
        wx0, wy0, wx1, wy1 = wbb
        sx0 = max(0, int(np.floor(ux0 * S + TX)) - 1)
        sx1 = min(512, int(np.ceil(ux1 * S + TX)) + 2)
        sy0 = max(0, int(np.floor(uy0 * S + TY)) - 1)
        sy1 = min(512, int(np.ceil(max(uy1, wy1) * S + TY)) + 3)
        if sx1 - sx0 < 5 or sy1 - sy0 < 4:
            return {}
        sub_rgb = rgb512[sy0:sy1, sx0:sx1, :3]
        sub_m = clean_skin_512[sy0:sy1, sx0:sx1]
        if int(sub_m.sum()) < 16:
            return {}
        lum = sub_rgb.mean(2)
        lum_hi = float(np.percentile(lum[sub_m], 70))
        skin_pts = sub_rgb[sub_m & (lum >= lum_hi)]
        skin_rgb = np.median(skin_pts, axis=0) if len(skin_pts) else np.median(sub_rgb[sub_m], axis=0)
        la = lash_rgba[uy0:uy1, ux0:ux1, 3]
        if not (la > 0).any():
            return {}
        core_sel = la >= max(128, int(np.percentile(la[la > 0], 60)))
        if not core_sel.any():
            core_sel = la > 0
        lash_rgb = np.median(lash_rgba[uy0:uy1, ux0:ux1, :3][core_sel], axis=0).astype(np.float32) / 255.0
        d_vec = skin_rgb - lash_rgb
        d_norm = float(np.linalg.norm(d_vec))
        if d_norm >= 0.12:
            u_vec = d_vec / d_norm
            proj = (skin_rgb - sub_rgb) @ u_vec
            thr = max(0.075, 0.13 * d_norm)
            resp = np.clip((proj - thr) / max(0.15, d_norm - thr), 0.0, 1.0) ** 1.8
        else:
            dist = np.linalg.norm(sub_rgb - skin_rgb, axis=2)
            resp = np.clip((dist - 0.075) / 0.35, 0.0, 1.0) ** 1.8
        resp *= sub_m.astype(np.float32)
        if float(resp.max()) <= 1e-5:
            return {}
        bw = np.uint8(resp > float(resp.max()) * 0.025)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
        if num > 1:
            ecx = 0.5 * (wx0 + wx1) * S + TX - sx0
            ecy = 0.5 * (wy0 + wy1) * S + TY - sy0
            best_lbl = 1 + int(np.argmin([
                ((centroids[k][0] - ecx) ** 2 + (centroids[k][1] - ecy) ** 2) / max(1.0, float(stats[k, cv2.CC_STAT_AREA]) ** 0.5)
                for k in range(1, num)
            ]))
            resp *= (labels == best_lbl).astype(np.float32)
        rows = np.arange(sy0, sy1)[:, None] + 0.5
        cols = np.arange(sx0, sx1) + 0.5
        mass = resp.sum(0)
        ok = mass > float(mass.max()) * 0.025
        if int(ok.sum()) < 5:
            return {}
        xc = (cols[ok] - TX) / S
        yc = ((rows * resp).sum(0)[ok] / mass[ok] - TY) / S
        yc = gaussian_filter1d(yc, 0.75, mode='nearest')
        w_fit = mass[ok] / max(1e-8, float(mass[ok].max()))
        poly = np.polyfit(xc, yc, deg=2, w=np.sqrt(w_fit))
        xs_full = np.linspace(float(ux0) - 8.0, float(ux1) + 8.0, 49)
        ys_full = np.interp(xs_full, xc, yc)
        sl_l = float(np.clip(2.0 * poly[0] * xc[0] + poly[1], -0.52, 0.52))
        sl_r = float(np.clip(2.0 * poly[0] * xc[-1] + poly[1], -0.52, 0.52))
        a_down = max(0.0, float(poly[0])) * 0.45
        ml = xs_full < xc[0]
        if ml.any():
            dl = xc[0] - xs_full[ml]
            ys_full[ml] = yc[0] - sl_l * dl + a_down * (dl ** 2)
        mr = xs_full > xc[-1]
        if mr.any():
            dr_ = xs_full[mr] - xc[-1]
            ys_full[mr] = yc[-1] + sl_r * dr_ + a_down * (dr_ ** 2)
        ys_full = gaussian_filter1d(ys_full, 0.65, mode='nearest')
        return {
            'x_canvas': [round(float(v), 3) for v in xs_full],
            'y_canvas': [round(float(v), 3) for v in ys_full],
            'span_x': [round(float(xc[0]), 3), round(float(xc[-1]), 3)],
            'closed_y_canvas': round(float(yc.mean()), 3),
        }

    for kind in ('eye_wink','eye_happy_wink'):
        rgb=[rest]+[infer({kind+'_'+s:o for s in ('left','right')}) for o in (.25,.5,.75,1)]
        for s in 'RL':
            sl=crop('eye_white_'+s,4);delta=rgb[-1][sl]-rest[sl];den=float((delta**2).sum())
            ratio=np.maximum.accumulate(np.clip([float(((im[sl]-rest[sl])*delta).sum())/max(den,1e-6) for im in rgb],0,1))
            w=np.maximum(.66-rgb[-1][sl].mean(2),0.);w[:2]=0;w[-2:]=0
            entry=dict(reliable=den>.1,progress=ratio.tolist(),closed_y_canvas=float((sl[0].start+centroid(w)[1]+.5-offset[1])/S))
            if entry['reliable']:
                entry.update(_closed_curve(rgb[-1], s))
            report[kind+'_'+s]=entry
    return report
