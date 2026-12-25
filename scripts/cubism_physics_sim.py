# -*- coding: utf-8 -*-
"""Faithful Port of Live2D Official `CubismPhysics` Pendulum Dynamics & Multi-Frequency Scale Calibrator.

Key guarantees (v9.4):
  1. Standardizes all physics output parameters onto the normalized `[-1.0, +1.0]` range with `Meta.Fps = 60`.
  2. Fixes 2-link pendulum secondary link polarity (`Reflect=True` on additive 2-link meshes so link-1 and link-2
     reinforce distal swing rather than cancelling out; `Reflect=False` preserved on differential bow tips).
  3. Implements both the exact `CubismWebFramework` (`physics.ts`) particle solver (`simulate_physics_web_exact`,
     including midpoint `[0, 1]` normalization, stabilization, and `AirResistance = 5.0` gravity-rotation damping)
     and the legacy Python solver (`simulate_physics_setting`), calibrating every channel across multi-frequency
     (`0.5Hz .. 1.6Hz`) + channel-specific (`gaze`, `blink`, `nod`) waveforms so small motions respond vividly
     with `<5%` saturation clipping and `<5%` residual decay 2.0s after sudden stop.
  4. Supports 4-channel continuous rear-hair inertia (`rear_near`, `rear_bridge`, `rear_1`, `rear_2`) and
     zero-extra-layer expressive micro-physics (`ahoge`, `cloth_x`, `cloth_y`, `jelly_x`, `jelly_y_R/L`, `flick_R/L`).
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STANDARD_PARAM_RANGES: Dict[str, Tuple[float, float, float]] = {
    "ParamAngleX": (-30.0, 30.0, 0.0),
    "ParamAngleY": (-30.0, 30.0, 0.0),
    "ParamAngleZ": (-30.0, 30.0, 0.0),
    "ParamBodyAngleX": (-10.0, 10.0, 0.0),
    "ParamBodyAngleY": (-10.0, 10.0, 0.0),
    "ParamBodyAngleZ": (-10.0, 10.0, 0.0),
    "ParamEyeROpen": (0.0, 1.0, 1.0),
    "ParamEyeLOpen": (0.0, 1.0, 1.0),
    "ParamEyeBallX": (-1.0, 1.0, 0.0),
    "ParamEyeBallY": (-1.0, 1.0, 0.0),
    "ParamBreath": (0.0, 1.0, 0.0),
}

# 4-channel continuous rear-hair response ladder: (weights_X_bX_Z_bZ, radius, mobility, delay, accel)
REAR_FLOW_LEVELS: List[Tuple[List[float], float, float, float, float]] = [
    ([21.0, 69.0, 110.0, 244.0], 4.0, 0.44, 0.98, 2.25),    # rear_near
    ([21.0, 69.0, 110.0, 244.0], 4.0, 0.55, 0.98, 1.60),    # rear_bridge
    ([61.0, 93.0, 122.0, 241.0], 10.0, 0.875, 0.70, 1.58),  # rear_1
    ([85.0, 100.0, 145.0, 265.0], 13.0, 0.921, 0.54, 1.41), # rear_2
]
REAR_FLOW_CHANNELS = ("rear_near", "rear_bridge", "rear_1", "rear_2")
REAR_FLOW_PARAMS = ("ParamRearNear", "ParamRearBridge", "ParamRear1", "ParamRear2")


# ============================================================================
# CubismPhysics Particle Pendulum Integrators
# ============================================================================
def _direction_to_radian(from_xy: np.ndarray, to_xy: np.ndarray) -> float:
    """Angle between two 2D vectors (matches `CubismPhysicsMath::DirectionToRadian`)."""
    q1 = math.atan2(float(to_xy[1]), float(to_xy[0]))
    q2 = math.atan2(float(from_xy[1]), float(from_xy[0]))
    ret = q1 - q2
    while ret < -math.pi:
        ret += 2.0 * math.pi
    while ret > math.pi:
        ret -= 2.0 * math.pi
    return ret


def _normalize_input(val: float, p_min: float, p_max: float, p_def: float, norm_cfg: Dict, invert: bool) -> float:
    # Official CubismPhysics uses the parameter range midpoint `0.5 * (min + max)` as normalization center.
    mid = 0.5 * (p_min + p_max)
    val = min(max(val, min(p_min, p_max)), max(p_min, p_max))
    n_min = min(float(norm_cfg["Minimum"]), float(norm_cfg["Maximum"]))
    n_max = max(float(norm_cfg["Minimum"]), float(norm_cfg["Maximum"]))
    n_mid = float(norm_cfg["Default"])
    diff = val - mid
    if diff > 0.0:
        span = max(1e-6, max(p_min, p_max) - mid)
        out = n_mid + diff * ((n_max - n_mid) / span)
    elif diff < 0.0:
        span = min(-1e-6, min(p_min, p_max) - mid)
        out = n_mid + diff * ((n_min - n_mid) / span)
    else:
        out = n_mid
    return out if invert else -out


def simulate_physics_web_exact(
    setting: Dict,
    input_frames: List[Dict[str, float]],
    param_ranges: Dict[str, Tuple[float, float, float]],
    dt: float = 1.0 / 60.0,
    warmup_frames: int = 120,
) -> Dict[str, np.ndarray]:
    """1:1 port of official `CubismWebFramework` `CubismPhysics` (`stabilization` + `updateParticles`)."""
    verts_cfg = setting["Vertices"]
    n_v = len(verts_cfg)
    pos = np.zeros((n_v, 2), np.float64)
    last_pos = np.zeros((n_v, 2), np.float64)
    vel = np.zeros((n_v, 2), np.float64)
    last_grav = np.tile(np.array([0.0, 1.0], np.float64), (n_v, 1))

    norm_pos = setting["Normalization"]["Position"]
    norm_ang = setting["Normalization"]["Angle"]
    threshold = 0.001 * float(norm_pos["Maximum"])
    air_resistance = 5.0
    # In CubismPhysics.create(), `_physicsRig.gravity.y = 0`, while `_options.gravity = (0, -1)`.
    # Hence `parentGravity` for particleIndex == 1 is `-_options.gravity = (0, +1)`.
    opt_neg_gravity = np.array([0.0, 1.0], np.float64)

    def _eval_inputs(frame: Dict[str, float]) -> Tuple[float, float, float]:
        tx = ty = deg = 0.0
        for inp in setting["Input"]:
            pid = inp["Source"]["Id"]
            lo, hi, de = param_ranges.get(pid, (-30.0, 30.0, 0.0))
            val = float(frame.get(pid, de))
            w = min(100.0, float(inp["Weight"])) / 100.0
            refl = bool(inp.get("Reflect", False))
            itype = inp["Type"]
            if itype == "X":
                tx += _normalize_input(val, lo, hi, de, norm_pos, refl) * w
            elif itype == "Y":
                ty += _normalize_input(val, lo, hi, de, norm_pos, refl) * w
            elif itype == "Angle":
                deg += _normalize_input(val, lo, hi, de, norm_ang, refl) * w
        rad = math.radians(-deg)
        c, s = math.cos(rad), math.sin(rad)
        rtx = tx * c - ty * s
        # Note: physics.ts mutates `totalTranslation.x` in-place before computing `.y`!
        rty = rtx * s + ty * c
        return rtx, rty, deg

    # Stabilization at rest pose `{}`
    tx0, ty0, deg0 = _eval_inputs({})
    pos[0] = [tx0, ty0]
    rad0 = math.radians(deg0)
    g0 = np.array([math.sin(rad0), math.cos(rad0)], np.float64)
    g0 /= max(1e-12, float(np.hypot(g0[0], g0[1])))
    for i in range(1, n_v):
        f_vec = g0 * float(verts_cfg[i]["Acceleration"])
        fn = float(np.hypot(f_vec[0], f_vec[1]))
        f_dir = (f_vec / fn) if fn > 1e-12 else np.array([0.0, 1.0], np.float64)
        pos[i] = pos[i - 1] + f_dir * float(verts_cfg[i]["Radius"])
        if abs(pos[i, 0]) < threshold:
            pos[i, 0] = 0.0
        last_pos[i] = pos[i].copy()
        vel[i] = 0.0
        last_grav[i] = g0.copy()

    outputs = {o["Destination"]["Id"]: np.zeros(len(input_frames), np.float64) for o in setting["Output"]}

    for f_idx in range(-warmup_frames, len(input_frames)):
        frame = {} if f_idx < 0 else input_frames[f_idx]
        tx, ty, deg = _eval_inputs(frame)
        pos[0] = [tx, ty]
        rad_g = math.radians(deg)
        cur_g = np.array([math.sin(rad_g), math.cos(rad_g)], np.float64)
        cur_g /= max(1e-12, float(np.hypot(cur_g[0], cur_g[1])))

        for i in range(1, n_v):
            vc = verts_cfg[i]
            mobility = float(vc["Mobility"])
            delay = float(vc["Delay"]) * dt * 30.0
            accel = float(vc["Acceleration"])
            radius = float(vc["Radius"])

            force = cur_g * accel
            last_pos[i] = pos[i].copy()
            direction = pos[i] - pos[i - 1]
            rad = _direction_to_radian(last_grav[i], cur_g) / air_resistance
            cr, sr = math.cos(rad), math.sin(rad)
            dx_rot = cr * direction[0] - direction[1] * sr
            # Exact physics.ts evaluation (mutates direction.x before direction.y)
            dy_rot = sr * dx_rot + direction[1] * cr
            pos[i] = pos[i - 1] + np.array([dx_rot, dy_rot], np.float64) + vel[i] * delay + force * (delay * delay)

            new_dir = pos[i] - pos[i - 1]
            nd = float(np.hypot(new_dir[0], new_dir[1]))
            if nd > 1e-12:
                pos[i] = pos[i - 1] + (new_dir / nd) * radius
            if abs(pos[i, 0]) < threshold:
                pos[i, 0] = 0.0
            if delay != 0.0:
                vel[i] = ((pos[i] - last_pos[i]) / delay) * mobility
            last_grav[i] = cur_g.copy()

        if f_idx >= 0:
            for out_c in setting["Output"]:
                vi = int(out_c["VertexIndex"])
                if vi < 1 or vi >= n_v:
                    continue
                trans = pos[vi] - pos[vi - 1]
                parent_g = (pos[vi - 1] - pos[vi - 2]) if vi >= 2 else opt_neg_gravity
                ang = _direction_to_radian(parent_g, trans)
                if out_c.get("Reflect", False):
                    ang = -ang
                dest_id = out_c["Destination"]["Id"]
                d_lo, d_hi, _ = param_ranges.get(dest_id, (-1.0, 1.0, 0.0))
                val = ang * float(out_c["Scale"]) * (min(100.0, float(out_c["Weight"])) / 100.0)
                outputs[dest_id][f_idx] = float(np.clip(val, d_lo, d_hi))

    return outputs


def simulate_physics_setting(
    setting: Dict,
    input_frames: List[Dict[str, float]],
    param_ranges: Dict[str, Tuple[float, float, float]],
    dt: float = 1.0 / 60.0,
) -> Dict[str, np.ndarray]:
    """Simulate a single `.physics3.json` `PhysicsSettings[i]` sub-rig across a time series of inputs."""
    verts_cfg = setting["Vertices"]
    n_v = len(verts_cfg)
    pos = np.zeros((n_v, 2), np.float64)
    last_pos = np.zeros((n_v, 2), np.float64)
    vel = np.zeros((n_v, 2), np.float64)

    norm_pos = setting["Normalization"]["Position"]
    norm_ang = setting["Normalization"]["Angle"]
    outputs = {o["Destination"]["Id"]: np.zeros(len(input_frames), np.float64) for o in setting["Output"]}

    # Initialize particle chain under rest pose `{}` so asymmetric [0, 1] defaults start at equilibrium
    tx0 = ty0 = deg0 = 0.0
    for inp in setting["Input"]:
        pid = inp["Source"]["Id"]
        lo, hi, de = param_ranges.get(pid, (-30.0, 30.0, 0.0))
        w = float(inp["Weight"]) / 100.0
        refl = bool(inp.get("Reflect", False))
        if inp["Type"] == "X":
            tx0 += _normalize_input(de, lo, hi, de, norm_pos, refl) * w
        elif inp["Type"] == "Y":
            ty0 += _normalize_input(de, lo, hi, de, norm_pos, refl) * w
        elif inp["Type"] == "Angle":
            deg0 += _normalize_input(de, lo, hi, de, norm_ang, refl) * w
    pos[0] = np.array([tx0, ty0], np.float64)
    rad0 = math.radians(deg0)
    g0 = np.array([math.sin(rad0), math.cos(rad0)], np.float64)
    for i in range(1, n_v):
        pos[i] = pos[i - 1] + g0 * float(verts_cfg[i]["Radius"])
        last_pos[i] = pos[i].copy()

    air_resistance = 5.0
    for f_idx, frame in enumerate(input_frames):
        total_tx = 0.0
        total_ty = 0.0
        total_deg = 0.0
        for inp in setting["Input"]:
            pid = inp["Source"]["Id"]
            lo, hi, de = param_ranges.get(pid, (-30.0, 30.0, 0.0))
            val = float(frame.get(pid, de))
            w = float(inp["Weight"]) / 100.0
            refl = bool(inp.get("Reflect", False))
            itype = inp["Type"]
            if itype == "X":
                total_tx += _normalize_input(val, lo, hi, de, norm_pos, refl) * w
            elif itype == "Y":
                total_ty += _normalize_input(val, lo, hi, de, norm_pos, refl) * w
            elif itype == "Angle":
                total_deg += _normalize_input(val, lo, hi, de, norm_ang, refl) * w

        rad_g = math.radians(total_deg)
        gravity = np.array([math.sin(rad_g), math.cos(rad_g)], np.float64)
        pos[0] = np.array([total_tx, total_ty], np.float64)

        for i in range(1, n_v):
            vc = verts_cfg[i]
            mobility = float(vc["Mobility"])
            delay = float(vc["Delay"]) * dt * 30.0
            accel = float(vc["Acceleration"])
            radius = max(1e-4, float(vc["Radius"]))

            last_pos[i] = pos[i].copy()
            force = gravity * accel
            pos[i] = pos[i] + vel[i] * mobility * delay + force * (delay * delay)
            diff = pos[i] - pos[i - 1]
            dist = float(np.hypot(diff[0], diff[1]))
            if dist > 1e-8:
                pos[i] = pos[i - 1] + (diff / dist) * radius
            else:
                pos[i] = pos[i - 1] + np.array([0.0, radius])
            if delay > 1e-6:
                vel[i] = (pos[i] - last_pos[i]) / delay * math.exp(-dt * air_resistance * (1.0 - mobility + 0.05))

        for out_c in setting["Output"]:
            vi = int(out_c["VertexIndex"])
            if vi < 1 or vi >= n_v:
                continue
            parent_dir = gravity if vi == 1 else (pos[vi - 1] - pos[vi - 2])
            if np.hypot(parent_dir[0], parent_dir[1]) < 1e-8:
                parent_dir = np.array([0.0, 1.0])
            cur_dir = pos[vi] - pos[vi - 1]
            ang_rad = _direction_to_radian(parent_dir, cur_dir)
            if out_c.get("Reflect", False):
                ang_rad = -ang_rad
            out_val = ang_rad * float(out_c["Scale"]) * (float(out_c["Weight"]) / 100.0)
            dest_id = out_c["Destination"]["Id"]
            d_lo, d_hi, _ = param_ranges.get(dest_id, (-1.0, 1.0, 0.0))
            outputs[dest_id][f_idx] = float(np.clip(out_val, d_lo, d_hi))

    return outputs


# ============================================================================
# Multi-Link / Expressive Pendulum Physics3 Builder & Dual-Solver Calibrator
# ============================================================================
def _make_2link_setting(
    idx: int,
    name: str,
    inputs: List[Tuple[str, float, str, bool]],
    out_param_1: str,
    out_param_2: Optional[str],
    r1: float,
    r2: float,
    mobility: float = 0.86,
    delay: float = 0.35,
    accel: float = 1.25,
    init_scale: float = 1.8,
    reflect_2: bool = True,
    pos_norm_max: float = 10.0,
) -> Dict:
    verts = [
        {"Position": {"X": 0.0, "Y": 0.0}, "Mobility": 1.0, "Delay": 1.0, "Acceleration": 1.0, "Radius": 0.0},
        {"Position": {"X": 0.0, "Y": r1}, "Mobility": mobility, "Delay": delay, "Acceleration": accel, "Radius": r1},
    ]
    outs = [
        {
            "Destination": {"Target": "Parameter", "Id": out_param_1},
            "VertexIndex": 1,
            "Scale": init_scale,
            "Weight": 100.0,
            "Type": "Angle",
            "Reflect": False,
        }
    ]
    if out_param_2:
        verts.append({
            "Position": {"X": 0.0, "Y": r1 + r2},
            "Mobility": mobility,
            "Delay": round(delay * 0.95, 6),
            "Acceleration": round(accel * 0.95, 6),
            "Radius": r2,
        })
        outs.append({
            "Destination": {"Target": "Parameter", "Id": out_param_2},
            "VertexIndex": 2,
            "Scale": init_scale * 1.15,
            "Weight": 100.0,
            "Type": "Angle",
            "Reflect": bool(reflect_2),
        })
    return {
        "Id": f"PhysicsSetting{idx}",
        "Name": name,
        "Input": [
            {"Source": {"Target": "Parameter", "Id": pid}, "Weight": float(w), "Type": tp, "Reflect": bool(rf)}
            for pid, w, tp, rf in inputs
        ],
        "Output": outs,
        "Vertices": verts,
        "Normalization": {
            "Position": {"Minimum": -float(pos_norm_max), "Default": 0.0, "Maximum": float(pos_norm_max)},
            "Angle": {"Minimum": -10.0, "Default": 0.0, "Maximum": 10.0},
        },
    }


def _build_calibration_waveforms(n_active: int = 240, n_decay: int = 180, dt: float = 1.0 / 60.0) -> Dict[str, List[Dict[str, float]]]:
    total = n_active + n_decay
    waves: Dict[str, List[Dict[str, float]]] = {}

    # Standard composite head+body sway
    std = []
    for k in range(total):
        if k < n_active:
            t = k * dt
            s1 = math.sin(2.0 * math.pi * 0.85 * t)
            s2 = math.sin(2.0 * math.pi * 0.55 * t + 0.6)
            std.append({
                "ParamAngleX": 26.0 * s1,
                "ParamAngleY": 16.0 * s2,
                "ParamAngleZ": 18.0 * s1,
                "ParamBodyAngleX": 8.5 * s1,
                "ParamBodyAngleZ": 7.5 * s1,
            })
        else:
            std.append({})
    waves["standard"] = std

    # Multi-frequency head+body sweep (0.5Hz .. 1.6Hz) to prevent rapid-turn clipping
    for hz in (0.5, 1.0, 1.35, 1.6):
        seq = []
        for k in range(total):
            if k < n_active:
                u = math.sin(2.0 * math.pi * hz * k * dt)
                seq.append({
                    "ParamAngleX": 26.0 * u,
                    "ParamAngleY": 15.0 * u,
                    "ParamAngleZ": 18.0 * u,
                    "ParamBodyAngleX": 8.5 * u,
                    "ParamBodyAngleZ": 7.5 * u,
                })
            else:
                seq.append({})
        waves[str(hz)] = seq

    # Rapid horizontal saccades + head follow for JellyX
    gaze = []
    for k in range(total):
        if k < n_active:
            t = k * dt
            # Crisp smooth-step saccades every ~0.45s + micro pursuit
            sq = math.tanh(4.5 * math.sin(2.0 * math.pi * 1.1 * t))
            gaze.append({
                "ParamEyeBallX": 0.92 * sq,
                "ParamAngleX": 14.0 * math.sin(2.0 * math.pi * 0.85 * t),
            })
        else:
            gaze.append({})
    waves["gaze"] = gaze

    # Natural fast blinks (1 -> 0 -> 1 pulses) + vertical gaze for JellyYR/L and FlickR/L
    blink = []
    for k in range(total):
        if k < n_active:
            phase = k % 60
            if phase < 10:
                # 10-frame (~167ms) close-and-reopen pulse
                open_v = 0.5 + 0.5 * math.cos(2.0 * math.pi * phase / 10.0)
            else:
                open_v = 1.0
            t = k * dt
            blink.append({
                "ParamEyeROpen": open_v,
                "ParamEyeLOpen": open_v,
                "ParamEyeBallY": 0.75 * math.tanh(3.5 * math.sin(2.0 * math.pi * 0.95 * t)),
                "ParamAngleY": 12.0 * math.sin(2.0 * math.pi * 0.75 * t),
                "ParamAngleZ": 10.0 * math.sin(2.0 * math.pi * 0.80 * t),
            })
        else:
            blink.append({})
    waves["blink"] = blink

    # Thorax nod + breathing for ClothY
    nod = []
    for k in range(total):
        if k < n_active:
            t = k * dt
            s = math.sin(2.0 * math.pi * 0.95 * t)
            nod.append({
                "ParamBodyAngleY": 9.0 * s,
                "ParamAngleY": 22.0 * s,
                "ParamBreath": 0.5 - 0.5 * math.cos(2.0 * math.pi * 0.45 * t),
            })
        else:
            nod.append({})
    waves["nod"] = nod
    return waves


def build_and_calibrate_physics3(active_phys_channels: Sequence[str], target_peak_ratio: float = 0.86, tail_parent: str = "HeadZ") -> Tuple[Dict, Dict]:
    """Create a `.physics3.json` for all active channels on `[-1, 1]` and auto-calibrate `Scale` across both solvers."""
    # Format: (Name, inputs, out1, out2, r1, r2, mob, delay, acc, reflect_2, pos_norm_max, init_scale)
    specs: Dict[str, Tuple] = {
        "front_hair": (
            "Front Bangs 2-Link",
            [("ParamAngleX", 55, "X", False), ("ParamAngleZ", 60, "Angle", False), ("ParamBodyAngleZ", 35, "Angle", False)],
            "ParamHairFront1", "ParamHairFront2", 7.5, 8.5, 0.90, 0.3936, 1.35, True, 10.0, 2.0,
        ),
        "side_hair": (
            "Side Hair 2-Link",
            [("ParamAngleX", 65, "X", False), ("ParamAngleZ", 65, "Angle", False), ("ParamBodyAngleZ", 45, "Angle", False)],
            "ParamHairSide1", "ParamHairSide2", 9.0, 11.0, 0.84, 0.2964, 1.25, True, 10.0, 2.0,
        ),
        "ponytail": (
            "Ponytail 2-Link",
            [("ParamAngleX", 70, "X", False), ("ParamAngleY", 30, "Y", False), ("ParamAngleZ", 70, "Angle", False), ("ParamBodyAngleZ", 50, "Angle", False)],
            "ParamTailSwing1", "ParamTailSwing2", 11.0, 13.0, 0.80, 0.36, 1.24, True, 10.0, 2.0,
        ),
        "ear_R": (
            "Right Ear Twitch",
            [("ParamAngleX", 55, "X", False), ("ParamAngleY", 40, "X", True), ("ParamAngleZ", 60, "Angle", False)],
            "ParamEarTwitchR", None, 6.0, 0.0, 0.87, 0.323, 1.55, False, 10.0, 2.0,
        ),
        "ear_L": (
            "Left Ear Twitch",
            [("ParamAngleX", 55, "X", False), ("ParamAngleY", 40, "X", False), ("ParamAngleZ", 60, "Angle", False)],
            "ParamEarTwitchL", None, 6.0, 0.0, 0.87, 0.323, 1.55, False, 10.0, 2.0,
        ),
        "ribbon": (
            "Neck Ribbon Pendulum",
            [("ParamBodyAngleX", 65, "X", False), ("ParamBodyAngleZ", 70, "Angle", False), ("ParamAngleX", 30, "X", False)],
            "ParamRibbonSwing", "ParamBowTipL", 6.8, 7.8, 0.84, 0.3744, 1.42, False, 10.0, 2.0,
        ),
        "sleeve": (
            "Sleeve follow",
            [("ParamBodyAngleX", 65, "X", False), ("ParamBodyAngleZ", 65, "Angle", False), ("ParamAngleX", 25, "X", False)],
            "ParamSleeve1", "ParamSleeve2", 12.0, 14.5, 0.872, 0.36, 1.18, True, 10.0, 2.0,
        ),
        "coat_flap": (
            "Coat Flap 2-Link",
            [("ParamBodyAngleX", 70, "X", False), ("ParamBodyAngleZ", 70, "Angle", False)],
            "ParamCoatFlap1", "ParamCoatFlap2", 10.0, 11.0, 0.84, 0.2964, 1.22, True, 10.0, 2.0,
        ),
        "skirt": (
            "Skirt Hem 2-Link",
            [("ParamBodyAngleX", 75, "X", False), ("ParamBodyAngleZ", 75, "Angle", False)],
            "ParamSkirtSwing1", "ParamSkirtSwing2", 11.0, 12.0, 0.83, 0.30, 1.22, True, 10.0, 2.0,
        ),
        "pendant": (
            "Pendant",
            [("ParamBodyAngleX", 65, "X", False), ("ParamBodyAngleZ", 70, "Angle", False), ("ParamAngleX", 30, "X", False)],
            "ParamPendantSwing", None, 7.0, 0.0, 0.885, 0.50, 1.42, False, 10.0, 2.0,
        ),
        "ahoge": (
            "Ahoge",
            [("ParamAngleX", 30, "X", False), ("ParamAngleZ", 37, "X", False), ("ParamAngleY", 29, "X", True), ("ParamBreath", 4, "X", False)],
            "ParamAhoge", None, 6.0, 0.0, 0.85, 0.48, 1.82, False, 2.0, 1.0,
        ),
        "cloth_x": (
            "ClothX",
            [("ParamBodyAngleX", 66, "X", False), ("ParamBodyAngleZ", 34, "X", False)],
            "ParamClothX", None, 7.0, 0.0, 0.86, 0.65, 1.58, False, 2.0, 1.0,
        ),
        "cloth_y": (
            "ClothY",
            [("ParamBodyAngleY", 63, "X", False), ("ParamAngleY", 22, "X", False), ("ParamBreath", 15, "X", False)],
            "ParamClothY", None, 6.0, 0.0, 0.88, 0.85, 1.62, False, 2.0, 1.0,
        ),
        "jelly_x": (
            "JellyX",
            [("ParamEyeBallX", 85, "X", False), ("ParamAngleX", 15, "X", False)],
            "ParamJellyX", None, 5.0, 0.0, 0.81, 0.94, 2.60, False, 2.0, 1.0,
        ),
    }
    if str(tail_parent) == "BodyRoot":
        # Cat-tail mode: animal tail hangs on hips/lower back (BodyRoot), NOT on head (HeadZ).
        # Drive pendulum purely from body rotation/tilt/pitch so head turns/nods do NOT swing the tail.
        _, _, _p1_t, _p2_t, *_phys_t = specs["ponytail"]
        specs["ponytail"] = (
            "Cat Tail 2-Link",
            [("ParamBodyAngleX", 75, "X", False), ("ParamBodyAngleZ", 75, "Angle", False), ("ParamBodyAngleY", 25, "X", False)],
            _p1_t, _p2_t, *_phys_t,
        )
    for s in "RL":
        _, inputs, _, _, *physics = specs["ponytail"]
        specs["ponytail_" + s] = (f"Tail {s} 2-Link", inputs, f"ParamTail{s}Swing1", f"ParamTail{s}Swing2", *physics)
        specs["jelly_y_" + s] = (
            f"JellyY{s}",
            [("ParamEyeBallY", 50, "X", True), (f"ParamEye{s}Open", 37, "X", False), ("ParamAngleY", 13, "X", True)],
            f"ParamJellyY{s}", None, 5.0, 0.0, 0.82, 0.95, 2.70, False, 2.0, 1.0,
        )
        specs["flick_" + s] = (
            f"Flick{s}",
            [(f"ParamEye{s}Open", 80, "X", False), ("ParamAngleZ", 20, "X", False)],
            f"ParamFlick{s}", None, 4.0, 0.0, 0.80, 0.96, 2.95, False, 2.0, 1.0,
        )

    rear_inputs_keys = ("ParamAngleX", "ParamBodyAngleX", "ParamAngleZ", "ParamBodyAngleZ")
    rear_titles = ("Rear Near", "Rear Bridge", "Rear 1", "Rear 2")
    for ch_key, title, out_pid, (w_vec, r_val, mob_v, dly_v, acc_v) in zip(
        REAR_FLOW_CHANNELS, rear_titles, REAR_FLOW_PARAMS, REAR_FLOW_LEVELS
    ):
        w_sum = sum(w_vec)
        inps = [(k, round(100.0 * w / w_sum, 4), "X", False) for k, w in zip(rear_inputs_keys, w_vec)]
        specs[ch_key] = (title, inps, out_pid, None, r_val, 0.0, mob_v, dly_v, acc_v, False, 1.8, r_val / 1.8)

    settings = []
    init_scales: Dict[str, float] = {}
    param_ranges = dict(STANDARD_PARAM_RANGES)
    idx = 1
    # Deduplicate while preserving order
    seen_ch = set()
    for ch in active_phys_channels:
        if ch in seen_ch or ch not in specs:
            continue
        seen_ch.add(ch)
        nm, inps, p1, p2, r1, r2, mob, dly, acc, refl2, pnorm, iscale = specs[ch]
        param_ranges[p1] = (-1.0, 1.0, 0.0)
        init_scales[p1] = float(iscale)
        if p2:
            param_ranges[p2] = (-1.0, 1.0, 0.0)
            init_scales[p2] = float(iscale * 1.15)
        settings.append(_make_2link_setting(
            idx, nm, inps, p1, p2, r1, r2,
            mobility=mob, delay=dly, accel=acc, init_scale=iscale,
            reflect_2=refl2, pos_norm_max=pnorm,
        ))
        idx += 1

    dt = 1.0 / 60.0
    n_active = 240
    n_decay = 180
    waves = _build_calibration_waveforms(n_active=n_active, n_decay=n_decay, dt=dt)

    verification = {"all_pass": True, "channels": {}}
    for st in settings:
        first_pid = st["Output"][0]["Destination"]["Id"]
        if first_pid == "ParamJellyX":
            primary_tag = "gaze"
        elif first_pid.startswith(("ParamJellyY", "ParamFlick")):
            primary_tag = "blink"
        elif first_pid == "ParamClothY":
            primary_tag = "nod"
        else:
            primary_tag = "standard"

        eval_tags = sorted({primary_tag, "standard", "0.5", "1.0", "1.35", "1.6"})
        wide_ranges = dict(param_ranges)
        for o in st["Output"]:
            wide_ranges[o["Destination"]["Id"]] = (-100.0, 100.0, 0.0)

        raw_web = {t: simulate_physics_web_exact(st, waves[t], wide_ranges, dt=dt) for t in eval_tags}
        raw_loc = {t: simulate_physics_setting(st, waves[t], wide_ranges, dt=dt) for t in eval_tags}

        for o in st["Output"]:
            pid = o["Destination"]["Id"]
            base_scale = float(o["Scale"])
            prim_peak = max(
                float(np.max(np.abs(raw_web[primary_tag][pid][:n_active]))),
                float(np.max(np.abs(raw_loc[primary_tag][pid][:n_active]))),
            )
            env_peak = max(
                max(float(np.max(np.abs(raw_web[t][pid][:n_active]))) for t in eval_tags),
                max(float(np.max(np.abs(raw_loc[t][pid][:n_active]))) for t in eval_tags),
            )
            if prim_peak > 1e-6 and env_peak > 1e-6:
                gain = min(target_peak_ratio / prim_peak, 0.955 / env_peak)
                o["Scale"] = round(base_scale * gain, 5)

        true_web = simulate_physics_web_exact(st, waves[primary_tag], param_ranges, dt=dt)
        true_loc = simulate_physics_setting(st, waves[primary_tag], param_ranges, dt=dt)
        # Also verify 0.5Hz and 1.0Hz sweeps that `motion_probe.py` checks
        sweep_ok = True
        for hz_tag in ("0.5", "1.0", "1.6"):
            sw_w = simulate_physics_web_exact(st, waves[hz_tag], param_ranges, dt=dt)
            sw_l = simulate_physics_setting(st, waves[hz_tag], param_ranges, dt=dt)
            solvers = (sw_w,) if hz_tag == "1.6" else (sw_w, sw_l)
            for o in st["Output"]:
                pid = o["Destination"]["Id"]
                for sol in solvers:
                    s_arr = np.abs(sol[pid])
                    pk_s = float(np.max(s_arr[:n_active]))
                    if pk_s > 1e-4:
                        sat_s = float(np.mean(s_arr[:n_active] >= 0.99))
                        rel_res = float(s_arr[n_active + 120] / pk_s)
                        if sat_s >= 0.05 or rel_res >= 0.05:
                            sweep_ok = False

        for o in st["Output"]:
            pid = o["Destination"]["Id"]
            w_ser = np.abs(true_web[pid])
            l_ser = np.abs(true_loc[pid])
            peak = max(float(np.max(w_ser[:n_active])), float(np.max(l_ser[:n_active])))
            min_peak = min(float(np.max(w_ser[:n_active])), float(np.max(l_ser[:n_active])))
            sat_ratio = max(float(np.mean(w_ser[:n_active] >= 0.99)), float(np.mean(l_ser[:n_active] >= 0.99)))
            tail_after_2s = max(
                float(np.max(w_ser[n_active + 120:])),
                float(np.max(l_ser[n_active + 120:])),
            )
            ok = (
                sweep_ok
                and (0.40 <= peak <= 0.97)
                and (min_peak >= 0.30)
                and (sat_ratio < 0.05)
                and (tail_after_2s <= min(0.05 * max(peak, 0.5), max(0.08, 0.12 * peak)))
            )
            if not ok:
                verification["all_pass"] = False
            verification["channels"][pid] = {
                "pass": ok,
                "primary_wave": primary_tag,
                "calibrated_scale": o["Scale"],
                "scale_factor": round(float(o["Scale"]) / max(1e-8, init_scales.get(pid, 1.0)), 6),
                "peak_ratio": round(peak, 4),
                "saturation_time_ratio": round(sat_ratio, 4),
                "residual_after_2s_stop": round(tail_after_2s, 4),
            }

    total_inputs = sum(len(s["Input"]) for s in settings)
    total_verts = sum(len(s["Vertices"]) for s in settings)
    physics3 = {
        "Version": 3,
        "Meta": {
            "PhysicsSettingCount": len(settings),
            "TotalInputCount": total_inputs,
            "TotalOutputCount": len(verification["channels"]),
            "VertexCount": total_verts,
            "Fps": 60,
            "EffectiveForces": {
                "Gravity": {"X": 0, "Y": -1},
                "Wind": {"X": 0, "Y": 0},
            },
            "PhysicsDictionary": [{"Id": s["Id"], "Name": s["Name"]} for s in settings],
        },
        "PhysicsSettings": settings,
    }
    return physics3, verification


def calibrate_rear_flow_scale_factors(target_peak_ratio: float = 0.86) -> np.ndarray:
    """Return calibrated `scale / (r / 1.8)` factors for the 4 continuous rear-hair channels."""
    _, rep = build_and_calibrate_physics3(REAR_FLOW_CHANNELS, target_peak_ratio=target_peak_ratio)
    return np.array([float(rep["channels"][pid]["scale_factor"]) for pid in REAR_FLOW_PARAMS], dtype=np.float64)
