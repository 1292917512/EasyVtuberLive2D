"""Offline v8.6/v9.3 CLI, material, localization, contract-dispatch & postfit contracts."""
from pathlib import Path
import json, os, shutil, subprocess, tempfile
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image

from contract_dispatch import route_line_contract
from feature_guard import localize
from materials import apply
from nb3_runner import cli_argv, LocalCLIError, NB3Runner, NB3Job, find_git_bash
from postfit import match_tangents, fit_dict
from psd_packager import PSDLayer


def blocked(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise AssertionError('expected rejection')


def run():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "arg's dir"
        d.mkdir()
        cmd = d / 'fake.CMD'
        cmd.write_text('exit /b 9')
        shim = cmd.with_suffix('')
        prompt = d / 'p.txt'
        text = "中文 $x\n保留 '引号' & 空格\n最后一行\n"
        prompt.write_bytes(text.encode())
        args = ['--model', 'mock', '--image', "D:/Offline Work/It's local.png", '--json']
        blocked(lambda: cli_argv(str(cmd), (find_git_bash() or shutil.which('bash')), prompt, args), LocalCLIError)
        shim.write_bytes(b'#!/usr/bin/env bash\nprintf "%s\\0" "$@"\n')
        shim.chmod(0o755)
        blocked(lambda: cli_argv(str(cmd), None, prompt, args), LocalCLIError)
        bash = (find_git_bash() or shutil.which('bash'))
        if bash:
            proc = subprocess.run(cli_argv(str(cmd), bash, prompt, args), capture_output=True, check=True)
            assert proc.stdout.decode().split('\0') == ['generate', text, *args, '']
        assert cli_argv('fake.exe', None, prompt, args) == ['fake.exe', 'generate', text, *args]
        fake = NB3Runner(tmp, backend='cohub', model='mock', max_retries=3)
        result = subprocess.CompletedProcess([], 1, b'', b'error: required option --model not specified')
        with patch.dict(os.environ, {'NB3_CACHE_ONLY': '0'}), patch('nb3_runner.shutil.which', return_value='mock.exe'), patch('nb3_runner.subprocess.run', return_value=result) as call, patch('nb3_runner.time.sleep', side_effect=AssertionError('unexpected retry')):
            blocked(lambda: fake.generate_batch([NB3Job('transport', 'test', [])]), LocalCLIError)
            assert call.call_count == 1
        with patch.dict(os.environ, {'NB3_CACHE_ONLY': '1'}), patch.object(fake, '_run_one_candidate', side_effect=AssertionError('cache miss dispatched')):
            blocked(lambda: fake.generate_batch([NB3Job('absent', 'test', [])]), RuntimeError)

        role = ['leg_R', 'leg_L', 'shirt']
        im = np.full((20, 20, 4), 255, 'uint8')
        layers = [PSDLayer(k, im.copy()) for k in role]
        man = dict(tier='fullbody', canvas=[20, 20], layers=[dict(name=k, role=k) for k in role])
        rig = {'geometry': {'source_sha256': {'psd': 'a'}}, 'expressions': {'clip': {}}}
        cfg = {'source_sha256': {'psd': 'a'}, 'shirt_cast': 'cast.png'}
        f = d / 'm.json'
        Image.fromarray(im).save(d / 'cast.png')

        def attempt(**extra):
            f.write_text(json.dumps(dict(cfg, **extra)))
            apply(f, layers, man, rig)

        blocked(attempt)
        blocked(lambda: attempt(clean_legs_confirmed=True, skirt_cast='cast.png'))
        blocked(lambda: attempt(clean_legs_confirmed=True, source_sha256={}))
        attempt(clean_legs_confirmed=True)
        assert rig['expressions']['clip'] == {'ShirtCast_R': 'leg_R', 'ShirtCast_L': 'leg_L'}
        assert all(x['group'] == 'shirt' for x in man['layers'][2:4])

    m = {k: np.zeros((260, 160), bool) for k in ('face', 'eye', 'mouth', 'brow', 'neck')}
    m['face'][20:130, 25:135] = True
    m['eye'][60:75, 38:63] = True
    m['eye'][60:75, 98:123] = True
    m['mouth'][100:105, 68:92] = True
    m['brow'][42:47, 38:63] = True
    m['neck'][125:150, 66:94] = True
    m['brow'][237, 9] = True
    m['mouth'][9, 135] = True
    z = localize(m)
    assert z['removed_px']['brow'] == 1 and z['removed_px']['mouth'] == 1
    m['eye'][:, 80:] = False
    blocked(lambda: localize(m))

    # Contract dispatch: pale-center native RGBA mouth_closed passes without supported_line truncation
    base = np.full((90, 160, 4), (248, 226, 214, 255), np.uint8)
    anchor = np.zeros((90, 160), bool)
    anchor[40:48, 45:115] = True
    draw_rgba = np.zeros((90, 160, 4), np.uint8)
    cv2.line(draw_rgba, (48, 44), (112, 44), (115, 68, 68, 130), 2, lineType=cv2.LINE_AA)
    draw_rgba[43:46, 74:86, 3] = 85  # soft pale lip center (<235 alpha)
    routed, info = route_line_contract(draw_rgba, base, anchor, role='mouth_closed', contract='auto')
    assert routed is not None and info['ok'] and info['contract'] == 'rgba'

    y, x = np.indices((5, 5))
    rest = np.stack([x, y], -1) * 30.0
    p = np.broadcast_to(rest, (5, 5, 5, 5, 2)).copy()
    p[1] += 1.5
    p[3] -= 0.9
    p[:, 1] -= 0.8
    p[:, 3] += 1.3
    g = {'keyform_points_canvas': p.tolist()}
    head = dict(groups={'front_hair': g}, param_x_keys=[30, 15, 0, -15, -30], param_y_keys=[-30, -15, 0, 15, 30])
    match_tangents({'head': head})
    q = np.array(g['keyform_points_canvas'])
    assert np.allclose(q[1] + q[3], 2 * q[2]) and np.allclose(q[:, 1] + q[:, 3], 2 * q[:, 2])
    assert np.allclose(p[::2, ::2], q[::2, ::2])
    return dict(
        shim='PASS' if bash else 'SKIP no bash',
        local_error='PASS',
        cache_only='PASS',
        shirt_receiver='PASS',
        id='PASS',
        contract_dispatch='PASS',
        tangents='PASS',
    )


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
