"""Soft-gate policy: heuristic thresholds block by default, but can be bypassed explicitly.

Golden standard: head/face deformation must look *natural*, and the best judge of natural
is "looks like THA" (P0 -> THA4 Merged at the same parameters). Numeric thresholds below are
locating aids only. Without arguments they still block (exit 1 / ValueError), so the executor
must look at the problem first. After a fix, the result must be compared with THA again. If a
fix passes the gate but visibly drifts away from THA and the executor maintains that the gate's
target problem does not actually exist, the executor must NOT apply that fix and should pass
``--bypass-gate <code> --bypass-reason "<THA comparison conclusion>"`` to move on.

Hard errors (stale/mismatched hashes, missing official Core, preview-only, binary corruption,
mesh flips, mask wiring, missing P1.5/dual-filter evidence, ...) are never bypassable.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Dict, Iterable, List, Optional

# Code prefix -> short description. Only these heuristic gates are bypassable.
SOFT_GATES: Dict[str, str] = {
    # P1 / P1.5 separated-state QC (p1_qc_gate.py)
    'G1_stray_px': 'P1 单层孤立半透飞点 >0',
    'G3_bilateral_overlap': 'P1 左右成对部件 alpha>128 重叠 >0px',
    'G7_neck_top_gap_on_chin_lift': 'P1 抬下巴压力图颈顶缝隙',
    # THA4 teacher fidelity (tha4_audit.py / extended_audit.py)
    'tha4_teacher_mismatch': 'Gate 3 全图对 THA4 Warped PSNR>=26.5dB / IoU>=0.955',
    # Zero-crossing velocity (p3_verifier.py / motion_probe.py)
    'zero_crossing_slope_ratio': '±3° 过零左右速度比 <1.30',
    'local_velocity_': '±0.4° 单顶点局部速度比 <1.30',
    # Eyes (runtime_audit.py / extended_audit.py)
    'lash_': '睫毛有效面积比 0.75–1.25 / 分档闭眼残余',
    'outer_hook_protrusion_': 'C+ 外眦折片闭眼越界像素',
    # Mouth (extended_audit.py / runtime_audit.py)
    'closed_target': '闭嘴中位误差 <=1px / 覆盖率 >=0.95',
    'speech_': '张嘴序列面积单调性 (min_step >= -0.5)',
    'nonmonotonic_mouth': '张嘴面积非单调 <-0.5',
    # Physics (cubism_physics_sim.py / extended_audit.py)
    'physics_': '物理峰值区间 [0.40,0.97] / 饱和 / 残余 / 多频标定',
    'rear_wave_phase_break': '后发相邻排速度峰值帧差 <=7',
    # VTS closed-loop simulation (vts_sim_audit.py)
    'vts_G-VTS5': 'VTS 俯仰 1.5x 增益 / 双眉独立',
    'vts_extreme_wink_leak': '16 组极限转头视线单眼 Wink 漏白 <=0.05',
    # Neck / ornament backing (runtime_audit.py / extended_audit.py)
    'review_neck_gap_': '领口局部闭孔',
    'neck_gap': '无裙全身领口闭孔',
    'ornament_backing_hole': '移开挂饰后底布闭孔',
    # Packaging
    'compiler_warnings': 'P3 编译器 warnings（如子变形器轻微越出父级 / 可选 cmo3 转换跳过）',
}

# Aggregate codes that only summarise failures reported in detail elsewhere.
AGGREGATE_CODES = ('base_audit',)

PRINCIPLE = (
    '【门限原则｜黄金标准是“自然 = 像 THA”】头部与面部变形的目标是自然，而判断自然的最好方式就是看它像不像 THA'
    '（P0→THA4 Merged 同参数画面）。数值门限只是辅助定位手段，不是目标本身：\n'
    '  1. 被门限拦住时，首先尝试解决门限提到的问题；\n'
    '  2. 解决之后，必须再次与 THA 的结果并排对比；\n'
    '  3. 如果过了门限，但和 THA 产生了明显差异，并且你坚持门限本身要解决的问题并不存在，'
    '则不要应用该变更（保留更像 THA 的版本），改用 '
    '--bypass-gate <门限代码> --bypass-reason "<与 THA 对比的结论>" 绕过门限进入下一步。\n'
    '  严禁为了过门限而把画面改得不像 THA。硬错误（哈希/陈旧报告、非官方 Core、preview、翻面、遮罩接线、二进制损坏等）不可绕过。\n'
    '  关物理对照头脸；后发、衣饰等附加物理另看惯性与回弹，不要求逐帧贴合 THA。'
)


def _tokens(err: str) -> List[str]:
    return [t for t in re.split(r'[:\s]+', str(err)) if t]


def soft_key(err: str) -> Optional[str]:
    """Return the soft-gate key of a failure string, or None for a hard error."""
    for tok in _tokens(err):
        for key in SOFT_GATES:
            if tok.startswith(key):
                return key
    return None


def _matches(err: str, pattern: str) -> bool:
    return any(tok.startswith(pattern) for tok in _tokens(err))


def add_args(parser) -> None:
    parser.add_argument(
        '--bypass-gate', action='append', default=[], metavar='CODE',
        help='绕过一个软门限（门限代码或其前缀，如 tha4_teacher_mismatch、lash_、G3_bilateral_overlap）。'
             '仅在修复后与 THA 对比确认门限所指问题并不存在时使用；可重复。硬错误不可绕过。')
    parser.add_argument(
        '--bypass-reason', default='',
        help='使用 --bypass-gate 时必填：写明与 THA（P0→THA4 Merged）同参数对比的结论。')


def validate(bypass: Iterable[str], reason: str) -> List[str]:
    bypass = [b.strip() for b in (bypass or []) if b and b.strip()]
    if not bypass:
        return []
    if not (reason or '').strip():
        raise ValueError('--bypass-gate 需要同时提供 --bypass-reason（写明与 THA 并排对比的结论）。\n' + PRINCIPLE)
    bad = [b for b in bypass if not any(b.startswith(k) or b == k.rstrip('_') for k in SOFT_GATES)]
    if bad:
        raise ValueError(f'以下代码不是可绕过的软门限：{bad}。可绕过列表：{sorted(SOFT_GATES)}')
    return bypass


def expand(failures: Iterable[str], base_failures: Iterable[str] = ()) -> List[str]:
    """Replace the aggregate code base_audit by the detailed failures supplied elsewhere."""
    out = [f for f in failures if f not in AGGREGATE_CODES]
    return out + [f for f in base_failures if f not in out]


def facial_flip_codes(report: Dict) -> List[str]:
    """Read the samples, not just failures: older reports grouped flips under speech_/lash_."""
    codes = [f'mouth_flips_{form}' for form, row in report['speech'].items() if row['flips']]
    for side, samples in report['motion']['eye_samples'].items():
        if any(sample['flips'] for sample in samples):
            codes.append(f'eye_flips_{side}')
    return codes


def mouth_closure_codes(report: Dict) -> List[str]:
    """Hard check across all MouthForm samples: closed mouth must not leak (>0.05) and full open must open (>=1)."""
    codes = []
    for form, row in (report.get('speech') or {}).items():
        samples = row.get('samples')
        if samples and (samples[0][2] > 0.05 or samples[-1][1] < 1):
            codes.append(f'mouth_closure_or_opening_{form}')
    return codes


def vts_failure_codes(info: Dict) -> List[str]:
    codes = [f'vts_G-VTS{k}' for k in range(1, 6) if not (info.get(f'G-VTS{k}') or {}).get('passed', False)]
    if float(info.get('extreme_wink_max_leak', 1.0)) > 0.05:
        codes.append('vts_extreme_wink_leak')
    if not info.get('passed') and not codes:
        codes.append('vts_sim_failed')
    return codes


def resolve(failures: Iterable[str], bypass: Iterable[str] = (), reason: str = '') -> Dict:
    """Split failures into hard / soft-blocking / bypassed. ``ok`` means nothing blocks."""
    bypass = validate(bypass, reason)
    hard, soft, bypassed = [], [], []
    for f in failures:
        key = soft_key(f)
        if key is None:
            hard.append(f)
        elif any(_matches(f, b) for b in bypass):
            bypassed.append(f)
        else:
            soft.append(f)
    return dict(ok=not hard and not soft, hard=hard, soft_blocking=soft, bypassed=bypassed,
                bypass_patterns=bypass, bypass_reason=(reason or '').strip() if bypassed else '')


def message(res: Dict, stage: str) -> str:
    lines = [f'[{stage}] ' + ('软门限已按参数绕过，放行并记录。' if res.get('ok') else '门限未通过。')]
    if res['hard']:
        lines.append('硬错误（不可绕过，必须修复）：' + json.dumps(res['hard'], ensure_ascii=False))
    if res['soft_blocking']:
        lines.append('软门限（辅助定位，默认阻断，可带参绕过）：' + json.dumps(res['soft_blocking'], ensure_ascii=False))
        keys = sorted({soft_key(f) for f in res['soft_blocking']})
        lines.append('对应门限代码：' + ', '.join(f'{k}（{SOFT_GATES[k]}）' for k in keys))
        lines.append(PRINCIPLE)
    if res['bypassed']:
        lines.append('已按参数绕过：' + json.dumps(res['bypassed'], ensure_ascii=False) + '；理由：' + res['bypass_reason'])
    return '\n'.join(lines)


def record(res: Dict) -> Dict:
    return dict(bypassed=res['bypassed'], patterns=res['bypass_patterns'], reason=res['bypass_reason'],
                principle='自然 = 像 THA；门限只是辅助定位，绕过前须修复尝试并与 THA 并排对比。')


def emit(text: str) -> None:
    """Print to stderr without crashing on non-UTF-8 (e.g. GBK) Windows consoles."""
    try:
        print(text, file=sys.stderr, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stderr, 'encoding', None) or 'utf-8'
        print(text.encode(enc, 'replace').decode(enc, 'replace'), file=sys.stderr, flush=True)


def enforce(failures: Iterable[str], bypass: Iterable[str], reason: str, stage: str, exit_code: bool = True) -> Dict:
    """Print the outcome; raise SystemExit(1) (or ValueError) when something still blocks."""
    res = resolve(failures, bypass, reason)
    if res['ok']:
        if res['bypassed']:
            emit(message(res, stage))
        return res
    text = message(res, stage)
    if exit_code:
        emit(text)
        raise SystemExit(1)
    raise ValueError(text)
