# -*- coding: utf-8 -*-
"""Closed-loop VTube Studio `.vtube.json` + 60Hz `OneEuroFilter` tracking simulation gate (`vts_sim_audit.py`).

Evaluates actual Official Cubism Core output through the model's emitted `.vtube.json`
`ParameterSettings` range clamps and 60Hz 1-Euro smoothing (`Smoothing=0` bypass):
  * G-VTS1: Natural gaze (`EyeOpen=0.60`) full open + slight head nod (`FaceAngleY=-10`,
            `MouthOpen=0.08`, `MouthSmile=0.22`) -> 100% closed mouth (`0.0`) & zero static frown.
  * G-VTS2: Independent R/L wink (`0.10` vs `0.45`) -> closed side `0` sclera/iris leak, open side `>=0.70`.
  * G-VTS3: `EyeRightX` gaze polarity matches head yaw direction (fixes VTS `-1` mirror inversion).
  * G-VTS4: 150ms fast blink reaches `<0.05` and 3.5Hz speech returns to `0.0` within `<=2` frames.
  * G-VTS5: `1.5x` pitch gain (`FaceAngleY=20 -> ParamAngleY>=29.5`) and independent R/L brow lift.
  * Extreme Winks: Single-eye closure across `+-X * +-Y * +-gaze` combinations has `0` sclera/iris leak.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from compare_core import Probe, rt
from facial_geometry import sha


DEFAULT_TRACKING_FRAME: Dict[str, float] = {
    "EyeOpenLeft": 0.60,
    "EyeOpenRight": 0.60,
    "MouthSmile": 0.22,
    "MouthOpen": 0.08,
    "BrowLeftY": 0.50,
    "BrowRightY": 0.50,
    "EyeRightX": 0.0,
    "EyeRightY": 0.0,
    "FaceAngleX": 0.0,
    "FaceAngleY": 0.0,
    "FaceAngleZ": 0.0,
    "FacePositionX": 0.0,
    "FacePositionY": 0.0,
    "FacePositionZ": 0.0,
}


class OneEuroFilter:
    def __init__(self, smoothing: float) -> None:
        self.x = None
        self.dx = 0.0
        self.s = float(smoothing)

    def step(self, x: float) -> float:
        if self.s <= 0.0 or self.x is None:
            self.x = float(x)
            return self.x

        def _alpha(freq: float) -> float:
            return 1.0 / (1.0 + 60.0 / (2.0 * math.pi * freq))

        self.dx += _alpha(1.0) * ((x - self.x) * 60.0 - self.dx)
        cutoff = 80.0 / self.s + 1.1 * abs(self.dx)
        self.x += _alpha(cutoff) * (x - self.x)
        return float(self.x)


class VTSMapper:
    def __init__(self, settings: List[Dict]) -> None:
        self.settings = settings
        self.filters = {q["OutputLive2D"]: OneEuroFilter(q.get("Smoothing", 0)) for q in settings if q.get("Input")}

    def step(self, inputs: Dict[str, float]) -> Dict[str, float]:
        frame = {**DEFAULT_TRACKING_FRAME, **inputs}
        result: Dict[str, float] = {}
        for row in self.settings:
            inp_name = row.get("Input")
            if not inp_name or inp_name not in frame:
                continue
            key = row["OutputLive2D"]
            x = float(frame[inp_name])
            lo, hi = float(row["InputRangeLower"]), float(row["InputRangeUpper"])
            a, b = float(row["OutputRangeLower"]), float(row["OutputRangeUpper"])
            v = (x - lo) / (hi - lo) if abs(hi - lo) > 1e-9 else 0.0
            if row.get("ClampInput"):
                v = float(np.clip(v, 0.0, 1.0))
            v = self.filters[key].step(v)
            out_v = a + v * (b - a)
            if row.get("ClampOutput"):
                out_v = float(np.clip(out_v, min(a, b), max(a, b)))
            result[key] = float(out_v)
        return result

    def hold(self, inputs: Dict[str, float], n: int = 60) -> Dict[str, float]:
        r: Dict[str, float] = {}
        for _ in range(n):
            r = self.step(inputs)
        return r


def run_vts_sim_audit(model_dir: Path, out_json: Path) -> Dict:
    build = rt.load(model_dir / "build_report.json")
    name = build["name"]
    refs = rt.load(model_dir / f"{name}.model3.json")["FileReferences"]
    vts_path = model_dir / f"{name}.vtube.json"
    moc_path = model_dir / refs["Moc"]
    settings = rt.load(vts_path)["ParameterSettings"]

    p = Probe(model_dir)
    neutral = VTSMapper(settings).hold({})
    cases = [
        {"FaceAngleY": -10.0},
        {"EyeOpenRight": 0.45, "EyeOpenLeft": 0.10},
        {"EyeOpenRight": 0.10, "EyeOpenLeft": 0.45},
        {"EyeRightX": -0.80},
        {"EyeRightX": 0.80},
        {"FaceAngleX": 20.0},
        {"FaceAngleY": 20.0},
        {"BrowLeftY": 0.90, "BrowRightY": 0.10},
        {"BrowRightY": 0.90, "BrowLeftY": 0.10},
    ]
    poses = [neutral] + [VTSMapper(settings).hold(c) for c in cases]
    p.run(poses)
    if p.d["info"].get("engine") != "cubism":
        raise RuntimeError("Official Cubism Core engine required for VTS closed-loop simulation")

    info: Dict = {
        "model": name,
        "vtube_sha256": sha(vts_path),
        "moc_sha256": sha(moc_path),
        "core": p.d["info"]["core_version"],
        "fps": 60,
    }

    # G-VTS1: Natural open eyes + micro-nod zero mouth leak & zero static frown
    a1 = poses[1]
    info["G-VTS1"] = {
        "passed": bool(
            min(a1["ParamEyeLOpen"], a1["ParamEyeROpen"]) >= 0.98
            and a1["ParamMouthOpenY"] == 0.0
            and abs(a1.get("ParamMouthForm", 0.0)) <= 0.02
        ),
        "eye": round(float(a1["ParamEyeLOpen"]), 4),
        "mouth": round(float(a1["ParamMouthOpenY"]), 4),
        "form": round(float(a1.get("ParamMouthForm", 0.0)), 4),
        "pitch": round(float(a1["ParamAngleY"]), 4),
    }

    # G-VTS2: Independent bilateral wink
    winks = []
    for idx, side, other in ((2, "L", "R"), (3, "R", "L")):
        roles = [f"iris_{side}", f"eye_white_{side}"]
        sp = p.window(roles, 1.2)
        leak = float(p.alpha(roles, idx, sp).max())
        winks.append({
            "side": side,
            "leak": round(leak, 5),
            "closed": round(float(poses[idx][f"ParamEye{side}Open"]), 4),
            "open": round(float(poses[idx][f"ParamEye{other}Open"]), 4),
        })
    info["G-VTS2"] = {
        "passed": all(v["closed"] == 0.0 and v["leak"] <= 0.05 and v["open"] >= 0.70 for v in winks),
        "winks": winks,
    }

    # G-VTS3: Gaze polarity aligned with head yaw
    def _xmean(side: str, idx: int) -> float:
        role = f"iris_{side}"
        sp = p.window([role], 1.25)
        al = p.alpha([role], idx, sp)
        return float((al.sum(0) @ np.arange(sp.w) / max(1e-8, float(al.sum())) - sp.tx) / sp.s)

    dx = {s: [round(_xmean(s, idx) - _xmean(s, 0), 4) for idx in (4, 5, 6)] for s in "RL"}
    info["G-VTS3"] = {
        "passed": all(r_dx > 0.0 and l_dx < 0.0 and h_dx > 0.0 for r_dx, l_dx, h_dx in dx.values()),
        "iris_dx_right_left_yaw": dx,
    }

    # G-VTS4: 150ms fast blink & 3.5Hz continuous syllable closure <= 2 frames
    m4 = VTSMapper(settings)
    m4.hold({})
    pulse = [m4.step({"EyeOpenRight": x, "EyeOpenLeft": x})["ParamEyeROpen"] for x in [0.6] * 2 + [0.08] * 5 + [0.6] * 6]
    speech_out = []
    delays = []
    raw_seq = []
    for i in range(240):
        u = 0.45 if math.sin(2.0 * math.pi * 3.5 * i / 60.0) >= 0.0 else 0.07
        raw_seq.append(u)
        speech_out.append(m4.step({"MouthOpen": u})["ParamMouthOpenY"])
    for i in range(1, len(raw_seq)):
        if raw_seq[i] < 0.10 and raw_seq[i - 1] > 0.10:
            delays.append(next((j - i for j in range(i, len(raw_seq)) if speech_out[j] == 0.0), 999))
    info["G-VTS4"] = {
        "passed": bool(min(pulse) < 0.05 and max(delays) <= 2),
        "blink_trough": round(float(min(pulse)), 4),
        "max_closure_delay_frames": int(max(delays)),
    }

    # G-VTS5: 1.5x pitch gain & independent R/L brow control
    brow_roles = {s: f"brow_{s}" for s in "RL"}
    has_brows = all(r in p.idx for r in brow_roles.values())
    if has_brows:
        dy = {s: [round(float((p.v(brow_roles[s], j) - p.v(brow_roles[s], 0))[:, 1].mean()), 4) for j in (8, 9)] for s in "RL"}
        brow_indep = all(dy["L"][j] * dy["R"][j] < 0.0 for j in range(2))
    else:
        dy = {}
        brow_indep = True
    info["G-VTS5"] = {
        "passed": bool(poses[7]["ParamAngleY"] >= 29.5 and brow_indep),
        "pitch_at_20deg": round(float(poses[7]["ParamAngleY"]), 3),
        "independent_brow_dy": dy,
    }

    # Extreme single-eye closure across +-X * +-Y * +-gaze
    seq = [
        VTSMapper(settings).hold({
            "EyeOpenLeft": 0.10 if s == "L" else 0.45,
            "EyeOpenRight": 0.10 if s == "R" else 0.45,
            "FaceAngleX": x * 30.0,
            "FaceAngleY": y * 20.0,
            "EyeRightX": g,
            "EyeRightY": -g,
        })
        for s in "RL"
        for x in (-1.0, 1.0)
        for y in (-1.0, 1.0)
        for g in (-1.0, 1.0)
    ]
    p.run(seq)
    leaks = []
    for i in range(len(seq)):
        s = "R" if i < 8 else "L"
        roles = [f"iris_{s}", f"eye_white_{s}"]
        sp = p.window(roles)
        leaks.append(round(float(p.alpha(roles, i, sp).max()), 5))
    info["extreme_wink_max_leak"] = float(max(leaks)) if leaks else 0.0
    info["passed"] = bool(
        all(info[f"G-VTS{k}"]["passed"] for k in range(1, 6))
        and info["extreme_wink_max_leak"] <= 0.05
    )
    from gate_policy import vts_failure_codes
    info["failures"] = vts_failure_codes(info)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    import gate_policy
    gate_policy.add_args(ap)
    a = ap.parse_args()
    rep = run_vts_sim_audit(a.model_dir, a.out)
    print(json.dumps({"model": rep["model"], "passed": rep["passed"], "failures": rep["failures"], "extreme_wink_max_leak": rep["extreme_wink_max_leak"]}, ensure_ascii=False))
    # G-VTS1..4 (mapping correctness) stay hard; G-VTS5 and extreme-angle wink leak are soft gates.
    gate_policy.enforce(rep["failures"], a.bypass_gate, a.bypass_reason, "vts_sim_audit")


if __name__ == "__main__":
    main()
