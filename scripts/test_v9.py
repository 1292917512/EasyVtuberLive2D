"""Offline v9.4 contracts. No model weights, character data or API required."""
import json
import numpy as np
import gate_policy

from cubism_physics_sim import build_and_calibrate_physics3, simulate_physics_web_exact, STANDARD_PARAM_RANGES
from derive_materials import geometric_cast, project
from feature_guard import hair_guard
from flow_physics import apply_mesh_flow_bindings, inspect_flow_features
from p0_matte_defringe import matte
from p1_core_ops import clean_soft
from p1_parse_color_id import COLOR_ID_PALETTE, classify_color_id_map, split_bilateral_masks
from p2_distill_cli import rect_grid, quad_min_area
from p3_compiler import _extremal_axis_from_alpha, _rot2d, build_vtube_json
from postfit import compute_spatial_regions, match_tangents, fit_dict
from moc3_writer import MocBuilder, _axis_lines, read_moc3
from psd_packager import PSDLayer
from face_binding import _bind_native_mouth, _extract_inner_divider, _upper_lash_ribbon, prepare as prepare_face
from tail_axes import axes, swing, twin_masks
from tha4_audit import foreground_metrics, gate, metrics
from v9_head_distiller import upsample_5x5_to_c1_grid, LIVE2D_PARAM_X_9, LIVE2D_PARAM_Y_9


def surfaces():
    canvas = np.zeros((160, 120, 4), 'uint8')
    a = canvas.copy()
    a[12:94, 22:98] = 255

    soft = canvas.copy()
    soft[1, :23, 3] = 1
    soft[4, :24, 3] = 2
    clean_soft('hair_shadow', soft)
    assert np.count_nonzero(soft) == 24 and not soft[1].any()

    face = canvas.copy()
    face[49:94, 36:84] = 255
    orig = a.copy()
    orig[94:107, 32:88] = [50, 60, 90, 255]
    visible = (orig[..., 3] > 0) & (a[..., 3] == 0)
    visible[150, 42] = True
    m = dict(face=face[..., 3] > 0, back_hair=visible, leg=np.indices(visible.shape)[0] > 140)
    m['front_hair'] = a[..., 3] > 0
    m['front_hair'][70:150, 53] = True
    hair_guard(m)
    assert not visible[150, 42] and m['leg'][150, 42] and m['front_hair'][149, 53]

    skirt = np.zeros((300, 460, 4), 'uint8')
    skirt[20:130, 25:435] = 255
    for pattern in [False, True]:
        legs = []
        for x in (100, 250):
            im = np.zeros_like(skirt)
            roi = im[90:, x:x + 110]
            roi[..., 3] = 255
            for i in range(110):
                base = np.array([205, 196, 170]) + int(33 * np.cos(i / 35))
                if pattern:
                    base += 30 if i % 4 < 2 else -30
                roi[:, i, :3] = base
                roi[40:46 + i % 8, i, :3] = base - 40
            legs.append(im)
        if pattern:
            try:
                project(legs, skirt)
            except ValueError as e:
                assert 'patterned' in str(e)
            else:
                raise AssertionError('patterned leg flattened')
        else:
            cast = project(legs, skirt)
            assert cast[133, 140, 3] and not cast[153, 140, 3] and abs(int(legs[0][133, 140, 1]) - int(legs[0][190, 140, 1])) < 4
    return dict(soft_23_24='PASS', hair_guard='PASS', narrow_gradient='PASS', pattern='BLOCKED')


def test_staircase_postfit():
    """Verify spatial displacement regularization & shoulder hair extrapolation eliminate steps without breaking rest/tangents."""
    rest_fh = rect_grid((100, 40, 300, 220), 10, 10)
    rest_sh = rect_grid((80, 100, 160, 360), 14, 6)
    rest_fc = rect_grid((120, 80, 280, 250), 10, 10)
    k = np.linspace(-1, 1, 5)

    def _mk_9x9(rest, add_step=False):
        d5 = np.array([[rest + [-14.0 * x + 2.0 * x * x, -10.0 * y + 2.5 * y * y] for x in k] for y in k])
        kfs = upsample_5x5_to_c1_grid(d5, rest)
        if add_step:
            # Inject a spatial displacement step at row 4 on outer yaw poses (not neutral [4,4])
            for iy in range(9):
                for ix in range(9):
                    if (iy, ix) in ((4, 4), (4, 3), (4, 5), (3, 4), (5, 4)):
                        continue
                    kfs[iy, ix, 4:, :, 0] += 8.0 * (1 if ix < 4 else -1)
        return kfs

    kfs_fh = _mk_9x9(rest_fh, add_step=True)
    kfs_sh = _mk_9x9(rest_sh, add_step=True)
    kfs_fc = _mk_9x9(rest_fc, add_step=True)
    raw_jump = float(np.abs(np.diff(kfs_fh[0, 0, :, 5, 0] - rest_fh[:, 5, 0], n=2)).max())

    rig = {
        'rig_source': 'tha4_v9_phaselocked_4depth_9x9',
        'preview_only': False,
        'framing': {'face_cx': 200.0, 'face_bbox': [130.0, 95.0, 270.0, 240.0], 'chin_y': 240.0, 'hair_top_y': 50.0},
        'geometry': {
            'source_sha256': {'psd': 'p', 'manifest': 'm'},
            'canvas_wh': [400, 400],
            'eyes': {'R': {'origin_xy': [165.0, 160.0]}, 'L': {'origin_xy': [235.0, 160.0]}},
        },
        'head': {
            'step_px': 18.0,
            'param_x_keys': LIVE2D_PARAM_X_9,
            'param_y_keys': LIVE2D_PARAM_Y_9,
            'groups': {
                'front_hair': {'rest_points_canvas': rest_fh.tolist(), 'keyform_points_canvas': kfs_fh.tolist()},
                'side_hair_R': {'rest_points_canvas': rest_sh.tolist(), 'keyform_points_canvas': kfs_sh.tolist()},
                'face': {'rest_points_canvas': rest_fc.tolist(), 'keyform_points_canvas': kfs_fc.tolist()},
            },
        },
        'expressions': {
            'teacher': {
                'eye_wink_L': {'reliable': True},
                'eye_wink_R': {'reliable': True},
                'eye_happy_wink_L': {'reliable': True},
                'eye_happy_wink_R': {'reliable': True},
                'mouth': {'reliable': True, 'open': [0.0, 0.2, 0.5, 1.0], 'motion': [0.0, 0.04, 0.25, 1.0]},
            }
        },
    }
    fitted = fit_dict(
        rig,
        {
            'source_sha256': {'psd': 'p', 'manifest': 'm'},
            'shoulder_extrapolate': True,
            'spatial_regularize': True,
            'match_tangents': True,
            'mouth_open_floor': True,
        },
    )
    sm_fh = np.asarray(fitted['head']['groups']['front_hair']['keyform_points_canvas'])
    sm_jump = float(np.abs(np.diff(sm_fh[0, 0, :, 5, 0] - rest_fh[:, 5, 0], n=2)).max())
    assert sm_jump < raw_jump * 0.55, (sm_jump, raw_jump)
    assert np.array_equal(sm_fh[4, 4], rest_fh)
    assert min(quad_min_area(sm_fh[iy, ix]) for iy in range(9) for ix in range(9)) > 0
    assert np.isclose(fitted['expressions']['teacher']['mouth']['motion'][1], 0.81 * 0.2)
    return {'stair_jump_reduction': round(1.0 - sm_jump / raw_jump, 3), 'mouth_floor': 'PASS'}


def test_facial_flip_gates():
    # Legacy reports mixed geometric flips with eye area and mouth timing warnings.
    report = {'speech': {'-1': {'flips': 0}},
              'motion': {'eye_samples': {'R': [{'flips': 0}, {'flips': 0}]}}}
    soft = ['speech_-1', 'lash_R']
    assert not gate_policy.resolve(soft)['ok']
    for mouth, eye in [(0, 0), (1, 0), (0, 1), (2, 1)]:
        report['speech']['-1']['flips'] = mouth
        report['motion']['eye_samples']['R'][1]['flips'] = eye
        codes = gate_policy.facial_flip_codes(report)
        expected = (['mouth_flips_-1'] if mouth else []) + (['eye_flips_R'] if eye else [])
        assert codes == expected
        for bypass in (soft, ['speech_', 'lash_']):
            result = gate_policy.resolve(soft + codes, bypass, 'offline test')
            assert result['hard'] == expected and result['bypassed'] == soft
            assert result['ok'] == (not expected)
    # Non-zero MouthForm closed leak or failed opening must never be bypassable via speech_.
    for bad_samples in ([[0.0, 0.5, 0.12], [1.0, 200.0, 1.0]], [[0.0, 0.0, 0.0], [1.0, 0.4, 0.2]]):
        rep2 = {'speech': {'-1': {'flips': 0, 'min_step': -0.8, 'samples': bad_samples}},
                'motion': {'eye_samples': {'R': [{'flips': 0}]}}}
        mc = gate_policy.mouth_closure_codes(rep2)
        assert mc == ['mouth_closure_or_opening_-1']
        res2 = gate_policy.resolve(['speech_-1'] + mc, ['speech_'], 'offline test')
        assert res2['hard'] == ['mouth_closure_or_opening_-1'] and not res2['ok']


def run():
    test_facial_flip_gates()
    rest = rect_grid((0, 0, 80, 80), 4, 4)
    k = np.linspace(-1, 1, 5)
    data = np.array([[rest + [-12 * x + 3 * x * x, -9 * y + 4 * y * y] for x in k] for y in k])
    a = upsample_5x5_to_c1_grid(data, rest)
    assert a.shape[:2] == (9, 9) and np.allclose(a[::4, ::4], data[::2, ::2])
    for v in (a, a.swapaxes(0, 1)):
        left = v[4, 4] - v[3, 4]
        right = v[5, 4] - v[4, 4]
        assert np.allclose(left, right, atol=1e-12) and np.isclose(np.linalg.norm(left) / np.linalg.norm(right), 1.0, rtol=1e-12)
        assert np.max(abs(v[2, 4] + v[6, 4] - 2 * rest)) > 0.5
    g = dict(rest_points_canvas=rest, keyform_points_canvas=a)
    rig = dict(rig_source='tha4_v9_test', head=dict(param_x_keys=LIVE2D_PARAM_X_9, param_y_keys=LIVE2D_PARAM_Y_9, groups={'face': g}))
    match_tangents(rig)
    a[3, 4] += 1
    try:
        match_tangents(rig)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted asymmetric grid')

    rgba = np.zeros((96, 100, 4), 'uint8')
    rgba[5:88, 10:22] = 255
    rgba[6:92, 80:95] = 255
    masks = split_bilateral_masks({'ponytail': rgba[..., 3] > 0}, 50)
    assert all(masks['ponytail_' + s].any() for s in 'RL') and not twin_masks(masks['ponytail_R'], 50)
    roots = axes(dict(x0=0, y0=0, rgba=rgba), (50, 5), _extremal_axis_from_alpha)
    bases = np.array([[b for b, t in roots]])
    tips = np.array([[t for b, t in roots]])
    assert bases[0, 0, 0] < 50 < bases[0, 1, 0] and np.allclose(swing(bases, roots, 50, 1, 1, _rot2d), bases)
    assert np.min(np.linalg.norm(swing(tips, roots, 50, 1, 1, _rot2d) - tips, axis=-1)) > 1
    ph, check = build_and_calibrate_physics3(['ponytail_R', 'ponytail_L', 'pendant'])
    assert check['all_pass'] and [len(s['Output']) for s in ph['PhysicsSettings']] == [2, 2, 1]

    # P0 white backdrop + bottom-touching torso + green chroma screen
    rgb = np.full((60, 60, 3), 250, 'uint8')
    rgb[8:52, 8:52] = 30
    rgb[13:47, 13:47] = 250
    rgb[7, 9:51] = 140
    art, _ = matte(rgb)
    assert art[30, 30, 3] == 255 and not art[0].any() and abs(int(art[7, 25, 3]) - 128) <= 1 and np.all(art[7, 25, :3] == 30)

    bust = np.full((80, 80, 3), 252, 'uint8')
    bust[20:80, 16:64] = 45  # torso crosses 60% of bottom border
    bust_rgba, _ = matte(bust)
    assert bust_rgba[79, 40, 3] == 255 and bust_rgba[79, 2, 3] == 0

    green = np.full((80, 80, 3), (20, 235, 35), 'uint8')
    green[20:60, 25:55] = (238, 240, 246)  # silver-white foreground on green screen
    gr_rgba, _ = matte(green)
    assert gr_rgba[40, 40, 3] == 255 and gr_rgba[0, 0, 3] == 0

    cast = np.zeros_like(art)
    cast[8:31, 5:55] = 255
    orig = cast.copy()
    shade = geometric_cast(cast)
    assert np.array_equal(cast, orig) and shade[31, 30, 3] > shade[35, 30, 3] and not shade[45].any()

    def ref(x, y):
        im = np.zeros((96, 96, 4), 'float32')
        im[30 + y:65 + y, 30 + x:65 + x] = 1
        return im

    poses = [(x, y) for x in (-12, 0, 12) for y in (-12, 0, 12) if x or y]
    assert gate([metrics(ref(x, y), ref(x, y), 96) for x, y in poses])['automated_pass']
    assert not gate([metrics(ref(-x, -y), ref(x, y), 96) for x, y in poses])['automated_pass']
    assert not gate([(26.49, 0.99)] * 8)['automated_pass'] and not gate([(35, 0.954)] * 8)['automated_pass']

    # 1) P0 low-sat dark-hair enclosed vertical white cavity opens, horizontal eye box stays opaque
    h_img = np.full((600, 520, 3), 254, 'uint8')
    h_img[40:560, 80:440] = (36, 38, 52)
    h_img[120:320, 115:155] = 254   # vertical enclosed hair slit (d/a = 200/40 = 5.0)
    h_img[180:212, 220:268] = 254   # horizontal sclera-like white box (d/a = 32/48 = 0.67)
    h_rgba, _ = matte(h_img, mode='auto')
    assert h_rgba[220, 135, 3] == 0 and h_rgba[196, 244, 3] == 255

    # 2) Color-ID per-component outlier speck pruning + false-leg suppression
    orig_cid = np.zeros((300, 200, 4), 'uint8')
    orig_cid[20:290, 20:180] = (200, 200, 200, 255)
    seg_cid = np.zeros((300, 200, 4), 'uint8')
    seg_cid[20:290, 20:180] = (*COLOR_ID_PALETTE['shirt'], 255)
    seg_cid[110:150, 130:160] = (*COLOR_ID_PALETTE['pendant'], 255)  # 1200px real pendant
    seg_cid[280:283, 30:33] = (*COLOR_ID_PALETTE['pendant'], 255)    # 9px remote speck
    seg_cid[270:275, 90:96] = (*COLOR_ID_PALETTE['leg'], 255)        # 30px fake leg (<0.6% fg)
    m_cid = classify_color_id_map(seg_cid, orig_cid, tier='fullbody')
    assert m_cid['pendant'][130, 145] and not m_cid['pendant'][281, 31] and not m_cid['leg'].any()

    # 3) Integer-lattice multi-cell stride when mesh step exceeds deformer cell
    xs_coarse = _axis_lines(0.0, 220.0, 0.0, 22.0, 30.0)
    assert len(xs_coarse) < 11 and np.allclose(np.mod(xs_coarse, 22.0), 0.0)

    # 4) Native mouth common lip-stroke x-span registration prevents open-mouth corner squeezing
    mc = np.zeros((80, 120, 4), 'uint8'); mc[40:43, 20:100] = (40, 20, 25, 255)
    mu = np.zeros((80, 120, 4), 'uint8'); mu[35:38, 22:98] = (40, 20, 25, 255)
    ml = np.zeros((80, 120, 4), 'uint8'); ml[45:48, 22:98] = (40, 20, 25, 255)
    mi = np.zeros((80, 120, 4), 'uint8'); mi[35:48, 22:98] = (210, 120, 130, 255)
    by_m = {
        'mouth_closed': PSDLayer('mc', mc),
        'mouth_upper_lip': PSDLayer('mu', mu),
        'mouth_lower_lip': PSDLayer('ml', ml),
        'mouth_inner': PSDLayer('mi', mi),
    }
    g_m = {
        'basis': [[1.0, 0.0], [0.0, 1.0]],
        'mouth': {
            'origin_xy': [60.0, 41.0],
            'strokes': {
                'mouth_closed': {'u': [-40.0, 40.0]},
                'mouth_upper_lip': {'u': [-38.0, 38.0]},
                'mouth_lower_lip': {'u': [-38.0, 38.0]},
            },
            'tracks': {
                'u_open': [-20.0, 0.0, 20.0],  # narrow inner mask cavity (40px vs 76px common stroke span)
                'v_upper': [-5.0, -6.0, -5.0],
                'v_lower': [5.0, 6.0, 5.0],
            },
        },
    }
    ex_m = {'deformers': {}, 'opacity': {}, 'clip': {}, 'teacher': {'mouth': {'open': [0.0, 1.0], 'motion': [0.0, 1.0]}}}
    _bind_native_mouth(by_m, g_m, ex_m)
    kf_open = np.asarray(ex_m['deformers']['UV_mouth_upper_lip']['keyform_points_canvas']['ParamMouthOpenY=1,ParamMouthForm=0'])
    assert float(np.ptp(kf_open[:, :, 0])) > 72.0

    # 5) Ahoge-immune shared crown window covers full upper front_hair half-width
    reg_ahoge = compute_spatial_regions({
        'geometry': {'eyes': {'R': {'origin_xy': [150.0, 200.0]}, 'L': {'origin_xy': [250.0, 200.0]}}},
        'framing': {'face_cx': 200.0, 'face_bbox': [130.0, 110.0, 270.0, 280.0], 'chin_y': 280.0, 'hair_top_y': 10.0},
        'head': {'groups': {'front_hair': {'rest_points_canvas': rect_grid((90, 10, 310, 210), 4, 4).tolist()}}},
    })
    assert reg_ahoge[1] > 170.0 and reg_ahoge[3] > 110.0

    # 6) v9.4 Flow physics & R7 eye/foreground contracts:
    #    - 2-link secondary output Reflect=True on additive hair chains (no link-1/link-2 cancellation)
    #    - Exact Web physics solver rest zeroing & 4-channel rear flow + micro-physics calibration
    #    - Smooth crown auto-skips ahoge; protruding tuft enables ahoge
    #    - Lid flick strictly gated to 0.0px at EyeOpen <= 0.25
    #    - Normal-ribbon upper lash core thickness ignores outer eyelash spikes
    ph_flow, check_flow = build_and_calibrate_physics3([
        'side_hair', 'ribbon', 'rear_near', 'rear_bridge', 'rear_1', 'rear_2',
        'ahoge', 'cloth_x', 'cloth_y', 'jelly_x', 'jelly_y_R', 'flick_R',
    ])
    assert check_flow['all_pass'], check_flow
    by_name = {s['Name']: s for s in ph_flow['PhysicsSettings']}
    assert by_name['Side Hair 2-Link']['Output'][1]['Reflect'] is True
    assert by_name['Neck Ribbon Pendulum']['Output'][1]['Reflect'] is False
    rest_web = simulate_physics_web_exact(by_name['FlickR'], [{}] * 30, STANDARD_PARAM_RANGES)
    assert float(np.max(np.abs(rest_web['ParamFlickR']))) < 1e-7

    # Synthetic smooth crown vs protruding ahoge detection + closed-lid 0.0px gate
    face_a = np.zeros((160, 120, 4), 'uint8'); face_a[:, :, 3] = 255
    fh_smooth = np.zeros((110, 140, 4), 'uint8'); fh_smooth[10:110, 10:130, 3] = 255
    fh_tuft = fh_smooth.copy(); fh_tuft_pad = np.zeros((150, 140, 4), 'uint8')
    fh_tuft_pad[40:150] = fh_smooth; fh_tuft_pad[2:42, 62:74, 3] = 255  # narrow protruding ahoge above crown
    bh_long = np.zeros((340, 200, 4), 'uint8'); bh_long[:, :, 3] = 255
    iris_im = np.full((36, 32, 4), (70, 90, 180, 255), 'uint8')
    iris_im[6:13, 6:13] = (250, 252, 255, 255)   # main glint
    iris_im[24:28, 21:25] = (242, 245, 250, 255) # sub glint
    lash_im = np.zeros((40, 80, 4), 'uint8')
    lash_im[20:28, 4:76] = (25, 20, 22, 255)     # 8px core ribbon
    lash_im[4:20, 62:67] = (25, 20, 22, 255)     # 16px outer spike
    _, _, _, ref_T, _, _ = _upper_lash_ribbon(lash_im)
    assert 6.0 <= ref_T <= 10.5, ref_T

    piv_syn = {'face_center': (200.0, 180.0), 'face_h': 160.0, 'face_top_y': 100.0, 'jaw_y': 250.0}
    base_layers = [
        {'name': 'Face', 'role': 'face_base', 'group': 'face', 'rgba': face_a, 'x0': 140, 'y0': 100},
        {'name': 'BackHair', 'role': 'back_hair', 'group': 'back_hair', 'rgba': bh_long, 'x0': 100, 'y0': 92},
        {'name': 'IrisR', 'role': 'iris_R', 'group': 'eye_R', 'rgba': iris_im, 'x0': 155, 'y0': 162},
        {'name': 'LashR', 'role': 'eye_upper_lash_R', 'group': 'eye_R', 'rgba': lash_im, 'x0': 135, 'y0': 150},
    ]
    plan_smooth = inspect_flow_features(
        base_layers + [{'name': 'FrontHair', 'role': 'front_hair', 'group': 'front_hair', 'rgba': fh_smooth, 'x0': 130, 'y0': 84}],
        piv_syn, (400, 600),
    )
    plan_tuft = inspect_flow_features(
        base_layers + [{'name': 'FrontHair', 'role': 'front_hair', 'group': 'front_hair', 'rgba': fh_tuft_pad, 'x0': 130, 'y0': 52}],
        piv_syn, (400, 600),
    )
    assert not plan_smooth['ahoge']['enabled'] and plan_tuft['ahoge']['enabled']
    assert plan_tuft['rear_flow']['enabled'] and plan_tuft['iris_jelly']['eyes']['R']['sub_glint'] is not None

    V_lash = np.array([[140.0, 168.0], [175.0, 168.0], [210.0, 168.0]], dtype=float)
    dbox_l = (130.0, 145.0, 220.0, 195.0)
    vuv_l = np.stack([(V_lash[:, 0] - 130.0) / 90.0, (V_lash[:, 1] - 145.0) / 50.0], axis=-1)
    b_fl, kfs_fl, _, chs_fl = apply_mesh_flow_bindings(
        base_layers[3], V_lash, dbox_l, [], [vuv_l], None, plan_tuft,
    )
    assert chs_fl == ['flick_R'] and len(kfs_fl) == 12
    # First 6 keyforms correspond to ParamEyeROpen in {0.0, 0.25} across ParamFlickR in {-1, 0, 1}: all must equal rest!
    for kf_closed in kfs_fl[:6]:
        assert np.allclose(kf_closed, vuv_l, atol=1e-12)
    assert float(np.max(np.abs(kfs_fl[-1] - vuv_l))) > 1e-3

    fg_img = np.zeros((512, 512, 4), 'uint8'); fg_img[80:180, 200:300] = (180, 150, 140, 255)
    fg_sc = foreground_metrics(fg_img, fg_img)
    assert fg_sc[0][0] > 90.0 and np.isclose(fg_sc[0][2], 1.0)

    # 7) v9.4 R9 decoupled smile anchor, two-tone oral divider + oval corner pad, jaw drop & 5-vowel dedup contracts
    mi_oval = np.zeros((100, 140, 4), 'uint8')
    yy_o, xx_o = np.ogrid[:100, :140]
    oval_mask = ((xx_o - 70.0) / 38.0) ** 2 + ((yy_o - 50.0) / 20.0) ** 2 <= 1.0
    mi_oval[oval_mask & (yy_o < 49)] = (168, 86, 98, 255)
    mi_oval[oval_mask & (yy_o >= 49)] = (248, 160, 170, 255)
    fb_syn = np.full((100, 140, 4), (254, 234, 218, 255), 'uint8')
    mc_syn = np.zeros((100, 140, 4), 'uint8')
    for cx_i in range(40, 101):
        u_s = abs(cx_i - 70.0) / 30.0
        cy_i = int(round(52.0 - 5.0 * (u_s ** 2)))
        mc_syn[cy_i - 1:cy_i + 1, cx_i] = (80, 35, 30, 255)
    mu_syn = np.zeros_like(mc_syn); mu_syn[43:45, 38:102] = (80, 35, 30, 255)
    ml_syn = np.zeros_like(mc_syn); ml_syn[57:59, 38:102] = (80, 35, 30, 255)
    div_edge, has_tt, max_ia = _extract_inner_divider(mi_oval, [40, 46, 100, 54], {'face_base': PSDLayer('fb', fb_syn)})
    assert has_tt and 0.58 <= max_ia <= 0.92 and 47.0 <= float(np.median(div_edge)) <= 51.0

    forms_r9 = [-1.0, -0.65, -0.323529, -0.18, -0.08, 0.0, 0.10, 0.24, 0.40, 0.56, 0.70, 0.85, 1.0]
    opens_r9 = np.linspace(0.0, 1.0, 21).round(4).tolist()
    surf_r9 = [[[181.0, -0.8 * f_v, 0.0, 6.5 * o_v, 3.9, 8.2] for o_v in opens_r9] for f_v in forms_r9]
    rig_r9 = {
        'geometry': g_m,
        'framing': {'S': 0.10, 'TX': 249.0, 'TY': 176.0},
        'calibration': {'settings': {'vowel_lipsync': True}},
        'expressions': {
            'deformers': {}, 'opacity': {}, 'clip': {}, 'aperture_masks': ['MouthGate'],
            'teacher': {'mouth': {
                'open': [0.0, 1.0], 'motion': [0.0, 1.0], 'reliable': True,
                'r9': {
                    'anchor_form': 0.70, 'forms': forms_r9, 'opens': opens_r9, 'surface': surf_r9,
                    'jaw512': (0.8 * np.linspace(0.0, 1.0, 21)).tolist(),
                    'vowels_wide': [1.0, 1.08, 0.50, 0.95, 0.56],
                    'vowels_height': [1.0, 0.18, 0.24, 0.68, 0.84],
                },
            }},
        },
    }
    p_layers, p_man = prepare_face(
        [PSDLayer('fb', fb_syn), PSDLayer('mc', mc_syn), PSDLayer('mi', mi_oval), PSDLayer('ml', ml_syn), PSDLayer('mu', mu_syn)],
        {'canvas': [140, 100], 'layers': [
            {'name': 'fb', 'group': 'face', 'role': 'face_base'},
            {'name': 'mc', 'group': 'face', 'role': 'mouth_closed'},
            {'name': 'mi', 'group': 'face', 'role': 'mouth_inner'},
            {'name': 'ml', 'group': 'face', 'role': 'mouth_lower_lip'},
            {'name': 'mu', 'group': 'face', 'role': 'mouth_upper_lip'},
        ]},
        rig_r9,
    )
    mi_prepared = next(L.rgba for L, m in zip(p_layers, p_man['layers']) if m['role'] == 'mouth_inner')
    assert (mi_prepared[30:70, 32:108, 3] == 255).all() and np.array_equal(mi_prepared[oval_mask], mi_oval[oval_mask])
    ex_r9 = rig_r9['expressions']
    assert ex_r9['mouth_anchor_form'] == 0.70 and ex_r9['mouth_decoupled_smile'] is True
    assert ex_r9['jaw_binding']['jaw_px'][0] == 0.0 and 1.5 < ex_r9['jaw_binding']['jaw_px'][-1] <= 2.81
    kf_anc = np.asarray(ex_r9['deformers']['UV_mouth_closed']['keyform_points_canvas']['ParamMouthForm=0.7'])
    kf_neu = np.asarray(ex_r9['deformers']['UV_mouth_closed']['keyform_points_canvas']['ParamMouthForm=0'])
    rest_mc = np.asarray(ex_r9['deformers']['UV_mouth_closed']['rest_points_canvas'])
    assert np.allclose(kf_anc, rest_mc, atol=1e-4) and float(np.max(np.abs(kf_neu[..., 1] - rest_mc[..., 1]))) > 1.0

    # Ahoge smile link binds to decoupled ParamCurlSmile, and MocBuilder interns duplicate keyforms
    V_ah = np.array([[195.0, 58.0], [200.0, 55.0]], dtype=float)
    b_ah, _, _, ch_ah = apply_mesh_flow_bindings(
        {'name': 'FrontHair', 'role': 'front_hair', 'group': 'front_hair', 'rgba': fh_tuft_pad, 'x0': 130, 'y0': 52},
        V_ah, (120.0, 40.0, 280.0, 210.0), [], [np.full((2, 2), 0.5)], None, plan_tuft,
    )
    assert ch_ah == ['ahoge'] and [p for p, _ in b_ah] == ['ParamAhoge', 'ParamCurlSmile']
    vt_dec = build_vtube_json('test', decoupled_smile=True, vowel_lipsync=True)
    vt_outs = {row['OutputLive2D']: row for row in vt_dec['ParameterSettings'] if row.get('Input')}
    assert {'ParamA', 'ParamI', 'ParamU', 'ParamE', 'ParamO', 'ParamSilence', 'ParamCurlSmile'} <= set(vt_outs)
    assert vt_outs['ParamMouthForm']['InputRangeLower'] == 0.0 and vt_outs['ParamMouthForm']['OutputRangeLower'] < -0.3

    mb_dedup = MocBuilder(100, 100)
    mb_dedup.add_part('PartRoot')
    mb_dedup.add_param('ParamSilence', 0.0, 1.0, 1.0)
    mb_dedup.add_param('ParamMouthOpenY', 0.0, 1.0, 0.0)
    shared_q = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    mb_dedup.add_warp('Warp_test', 'PartRoot', None, 1, 1, [('ParamMouthOpenY', [0.0, 1.0]), ('ParamSilence', [0.0, 1.0])], [shared_q] * 4)
    _, c_dedup, _, _ = read_moc3(mb_dedup.build())
    assert c_dedup['warp_kfs'] == 4 and c_dedup['kf_positions'] == 16

    # Declarative ownership slots, unmarked occlusion probe, collarless NeckZ & skirt_flow=False contracts
    import tempfile
    from pathlib import Path
    import review_plan
    import p1_occlusion_probe
    from p1_parse_color_id import compute_scene_plan, save_rgba
    from p1_pipeline import NB3Job, _apply_plan_prompt_overrides, BF_RGBA
    from psd_packager import write_package
    from p3_compiler import derive_character_pivots, wrap_kinematics_and_2link_physics
    from facial_geometry import sha

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        W_t, H_t = 240, 360
        art_t = np.zeros((H_t, W_t, 4), np.uint8)
        art_t[20:340, 40:200] = (230, 210, 200, 255)
        m_t = {k: np.zeros((H_t, W_t), bool) for k in COLOR_ID_PALETTE}
        m_t['face'][40:120, 80:160] = True
        m_t['eye'][70:85, 92:112] = True
        m_t['eye'][70:85, 128:148] = True
        m_t['eye_R'] = m_t['eye'] & (np.arange(W_t)[None, :] < 120)
        m_t['eye_L'] = m_t['eye'] & (np.arange(W_t)[None, :] >= 120)
        m_t['brow_R'] = np.zeros((H_t, W_t), bool)
        m_t['brow_L'] = np.zeros((H_t, W_t), bool)
        m_t['mouth'][100:106, 112:128] = True
        m_t['neck'][120:150, 105:135] = True
        m_t['shirt'][180:260, 75:165] = True
        m_t['skirt'][255:310, 75:165] = True
        m_t['leg'][300:340, 85:155] = True
        m_t['back_hair'][25:280, 55:185] = True

        norm_p = tp / 'orig.png'
        masks_p = tp / 'color_id_masks.npz'
        ov_p = tp / 'color_id_preview.png'
        cand_p = tp / 'cand0.png'
        save_rgba(str(norm_p), art_t)
        save_rgba(str(cand_p), art_t)
        np.savez_compressed(masks_p, **{k: v.astype(np.uint8) for k, v in m_t.items()})
        pl_t = compute_scene_plan(art_t, m_t, {'pad_xyxy': [0, 0, 0, 0], 'scale': 1.0}, tier='fullbody')
        pl_t['input_sha256'] = sha(norm_p)
        pl_t['orig_sha256'] = sha(norm_p)
        pl_t['paths'] = {'orig_normalized': str(norm_p), 'masks_npz': str(masks_p), 'overlay_preview': str(ov_p)}
        (tp / 'scene_plan.json').write_text(json.dumps(pl_t), 'utf8')

        base_cfg = {'input_sha256': pl_t['input_sha256'], 'canvas_wh': [W_t, H_t], 'reviewed': True}
        for legacy_key in ('separate_collar_skin', 'arms_behind_shirt'):
            try:
                review_plan.apply(tp, {**base_cfg, legacy_key: True})
            except ValueError:
                pass
            else:
                raise AssertionError(f'accepted removed switch {legacy_key}')
        try:
            review_plan.apply(tp, {**base_cfg, 'place_below': {'arm_R': 'shirt', 'shirt': 'arm_R'}})
        except ValueError:
            pass
        else:
            raise AssertionError('accepted cyclic place_below')
        try:
            review_plan.apply(tp, {**base_cfg, 'skip_jobs': ['w1_face_base']})
        except ValueError:
            pass
        else:
            raise AssertionError('accepted non-skippable core job')
        try:
            review_plan.apply(tp, {**base_cfg, 'skip_jobs': ['w1_front_hair', 'w1_side_hair_R']})
        except ValueError:
            pass
        else:
            raise AssertionError('accepted w1_front_hair skip while w1_side_hair_L remained enabled')

        reviewed_pl = review_plan.apply(tp, {
            **base_cfg,
            'skip_jobs': ['w1_collar', 'w1_side_hair_R', 'w1_side_hair_L', 'w1_front_hair'],
            'part_prompts': {'w1_skirt': 'FITTED TROUSERS ONLY. Reconstruct clean waist top under shirt hem.'},
            'part_notes': {'w1_shirt': 'Keep open collarless clavicle skin attached to torso.'},
            'place_below': {'arm_R': 'shirt'},
            'layer_labels': {'skirt': '长裤_Trousers'},
            'selected_candidates': {'w1_shirt': 'cand0.png'},
            'collar_y': 142.5,
            'eyeliner_hook_split': False,
            'back_hair_crop': 'head',
        }, base_dir=tp)
        assert reviewed_pl['skip_jobs'] == ['w1_collar', 'w1_side_hair_R', 'w1_side_hair_L', 'w1_front_hair']
        assert reviewed_pl['place_below'] == {'arm_R': 'shirt'}
        assert reviewed_pl['layer_labels'] == {'skirt': '长裤_Trousers'}
        assert reviewed_pl['collar_y'] == 142.5 and reviewed_pl['eyeliner_hook_split'] is False and reviewed_pl['back_hair_crop'] == 'head'

        j_sk = NB3Job(tag='w1_skirt', prompt='ORIG_SKIRT', images=[str(norm_p)], aspect='2:3', image_size='2K', contract='raw')
        j_sh = NB3Job(tag='w1_shirt', prompt=f'LOCK BODY {BF_RGBA}', images=[str(norm_p)], aspect='1:1', image_size='2K', contract='raw')
        _apply_plan_prompt_overrides([j_sk, j_sh], {})
        assert j_sk.prompt == 'ORIG_SKIRT'
        _apply_plan_prompt_overrides([j_sk, j_sh], reviewed_pl)
        assert 'FITTED TROUSERS ONLY.' in j_sk.prompt and j_sk.prompt.endswith(BF_RGBA)
        assert 'Keep open collarless clavicle skin' in j_sh.prompt and j_sh.prompt.endswith(BF_RGBA)

        # Unmarked occlusion probe + collarless NeckZ + skirt_flow=False P3 kinematics
        def _mk_layer(y0, y1, x0, x1, color):
            im = np.zeros((H_t, W_t, 4), np.uint8)
            im[y0:y1, x0:x1] = (*color, 255)
            return im

        probe_layers = [
            PSDLayer('后发_BackHair', _mk_layer(25, 280, 55, 185, (60, 50, 80))),
            PSDLayer('马尾_Ponytail', _mk_layer(40, 295, 175, 215, (70, 55, 90))),
            PSDLayer('右腿_LegR', _mk_layer(290, 345, 85, 112, (235, 210, 195))),
            PSDLayer('左腿_LegL', _mk_layer(290, 345, 128, 155, (235, 210, 195))),
            PSDLayer('长裤_Trousers', _mk_layer(245, 310, 78, 162, (45, 55, 85))),
            PSDLayer('右臂_ArmR', _mk_layer(160, 265, 52, 82, (235, 210, 195))),
            PSDLayer('衬衫躯干_Shirt', _mk_layer(180, 255, 78, 162, (240, 240, 248))),
            PSDLayer('左臂_ArmL', _mk_layer(160, 265, 158, 188, (235, 210, 195))),
            PSDLayer('脖子_Neck', _mk_layer(118, 185, 105, 135, (235, 210, 195))),
            PSDLayer('脸_Face', _mk_layer(40, 124, 80, 160, (242, 218, 205))),
        ]
        probe_metas = [
            {'role': 'back_hair', 'group': 'back_hair', 'clip_to': None},
            {'role': 'ponytail', 'group': 'tail', 'clip_to': None},
            {'role': 'leg_R', 'group': 'leg_R', 'clip_to': None},
            {'role': 'leg_L', 'group': 'leg_L', 'clip_to': None},
            {'role': 'skirt', 'group': 'skirt', 'clip_to': None},
            {'role': 'arm_R', 'group': 'arm_R', 'clip_to': None},
            {'role': 'shirt', 'group': 'shirt', 'clip_to': None},
            {'role': 'arm_L', 'group': 'arm_L', 'clip_to': None},
            {'role': 'neck', 'group': 'neck', 'clip_to': None},
            {'role': 'face_base', 'group': 'face', 'clip_to': None},
        ]
        pkg_t = write_package(str(tp / 'pkg'), 'probe_t', probe_layers, probe_metas, tier='fullbody', collar_y=reviewed_pl['collar_y'])
        assert json.loads(Path(pkg_t['manifest']).read_text('utf8'))['collar_y'] == 142.5
        occ_rep = p1_occlusion_probe.inspect(Path(pkg_t['psd']), Path(pkg_t['manifest']), norm_p, tp / 'occ')
        assert 'exact_p0_rgb_under_body_px' not in occ_rep and len(occ_rep['plates']) == 7
        assert all((tp / 'occ' / fn).is_file() for fn in occ_rep['plates'].values())

        raw_p3 = []
        for L, m in zip(probe_layers, probe_metas):
            ys, xs = np.nonzero(L.rgba[..., 3] > 0)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            raw_p3.append({'name': L.name, 'role': m['role'], 'group': m['group'], 'x0': x0, 'y0': y0, 'rgba': L.rgba[y0:y1, x0:x1]})
        piv_t = derive_character_pivots(raw_p3, (W_t, H_t), tier='fullbody')
        orig_collar_y = piv_t['collar_y']
        fp_t = inspect_flow_features(raw_p3, piv_t, (W_t, H_t), overrides={'skirt_flow': False})
        assert fp_t['skirt_flow']['enabled'] is False
        D_t = {'face': {'parent': None, 'rest': rect_grid((70, 30, 170, 130), 2, 2), 'kfs': [rect_grid((70, 30, 170, 130), 2, 2)], 'box': (70.0, 30.0, 170.0, 130.0), 'kind': 'head', 'bindings': []}}
        ld_t = {L['name']: ('face' if L['group'] == 'face' else L['group']) for L in raw_p3}
        act_t = wrap_kinematics_and_2link_physics(D_t, raw_p3, ld_t, piv_t, tier='fullbody', flow_plan=fp_t)
        assert 'Phys_Skirt' not in D_t and 'skirt' not in act_t and D_t['skirt']['parent'] == 'BodyRoot'
        assert np.isclose(piv_t['collar_y'], orig_collar_y) and piv_t['collar_y'] != 180.0

    return dict(
        v93=surfaces(),
        postfit_staircase=test_staircase_postfit(),
        v94_facial_flip_gates='PASS',
        v94_flow_and_eye_contracts='PASS',
        v94_r9_mouth_and_vowel_contracts='PASS',
        v94_declarative_ownership_and_skirt_flow='PASS',
        waist23_regressions='PASS',
        inner_ratio=1.0,
        independent_axes=len(roots),
        pendant='PASS',
        p0_white_bust_green='PASS',
        geometric_cast='PASS',
        reversed_polarity='REJECTED',
    )


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
