"""WeldMate Humanoid AI - Adaptive Industrial Welding Assistant (digital twin).

Single-file Streamlit application. Simulates welding ONLY. It never connects to,
or controls, real welding equipment. Safety-critical scenarios require explicit
human authorization in the sidebar before the simulated arc may start.

Run:
    streamlit run app.py

Everything (geometry, planner, controller, inspection, report, canvas player,
audio synthesis) lives in this file. No network access, no API keys, CPU only.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.components.v1 import html as components_html

# ----------------------------------------------------------------------------
# Constants (immutable; all mutable state lives in st.session_state)
# ----------------------------------------------------------------------------
PIPELINE_VERSION = "2.4.1"
WORLD_W, WORLD_H = 360.0, 230.0
DT = 0.05
WORKER = (322.0, 202.0)
HOME = (180.0, 26.0)
PARK = (332.0, 40.0)

PAL = {
    "bg": "#070b10", "surface": "#0d141c", "surface2": "#121b26",
    "line": "#1f2c3b", "text": "#e8eef5", "muted": "#8fa1b3",
    "amber": "#ffb020", "molten": "#ff7a1a", "arc": "#6fd6ff",
    "cyan": "#22d3ee", "green": "#34d399", "lime": "#a3e635",
    "red": "#fb4d6d", "magenta": "#e879f9", "violet": "#a78bfa",
}

MATERIALS: dict[str, dict[str, Any]] = {
    "steel":     {"name": "S235 mild steel", "c1": "#5f7080", "c2": "#3d4c5c",
                  "reflect": 0.15, "pool": 1.00, "amps": 1.00},
    "stainless": {"name": "304 stainless",   "c1": "#93a7ba", "c2": "#66798c",
                  "reflect": 0.55, "pool": 1.12, "amps": 0.90},
    "aluminum":  {"name": "5083 aluminum",   "c1": "#b3bec9", "c2": "#8494a3",
                  "reflect": 0.40, "pool": 0.92, "amps": 1.15},
}
JOINTS = {"butt": "Butt seam (V)", "lap": "Lap seam", "fillet": "T-joint fillet",
          "corner": "Corner seam (L)"}
SURFACES = {"mill": "Mill finish", "brushed": "Brushed", "mirror": "Mirror-polished",
            "oxidized": "Oxidized"}
NOISE_SIGMA = {"low": 0.05, "medium": 0.14, "high": 0.30}
DEFECT_META = {
    "BT": ("Burn-through", 45.0), "LF": ("Lack of fusion", 38.0),
    "OS": ("Off-seam", 30.0), "UC": ("Undercut", 22.0),
    "PO": ("Porosity", 14.0), "SP": ("Spatter", 8.0),
}
PHASE_NAMES = ["APPROACH", "ARC START", "WELDING", "CRATER FILL", "INSPECTION", "COMPLETE"]

DEFAULTS: dict[str, Any] = {
    "wm_preset": "Nominal - butt seam", "wm_joint": "butt", "wm_material": "steel",
    "wm_th": 3.0, "wm_gap": 0.6, "wm_surface": "brushed", "wm_noise": "low",
    "wm_speed": 6.5, "wm_current": 125, "wm_gas": 11.0, "wm_zone": 45,
    "wm_seed": 7, "wm_rand": False, "wm_role": "approver", "wm_auth": False,
    "wm_play": 1.0,
}
PRESETS: dict[str, dict[str, Any]] = {
    "Nominal - butt seam": {},
    "Production - lap seam": {"wm_joint": "lap", "wm_th": 4.0, "wm_gap": 0.4,
                              "wm_surface": "mill", "wm_speed": 7.5,
                              "wm_current": 150, "wm_gas": 14.0, "wm_seed": 21},
    "Stress - root gap": {"wm_joint": "butt", "wm_th": 6.0, "wm_gap": 2.4,
                          "wm_surface": "mill", "wm_noise": "medium",
                          "wm_speed": 5.5, "wm_current": 170, "wm_gas": 12.0,
                          "wm_seed": 33},
    "Risk - thin burn-through": {"wm_joint": "lap", "wm_material": "stainless",
                                 "wm_th": 1.2, "wm_gap": 0.3, "wm_noise": "medium",
                                 "wm_speed": 8.0, "wm_current": 165,
                                 "wm_gas": 13.0, "wm_seed": 5},
    "Risk - mirror slip": {"wm_joint": "fillet", "wm_material": "stainless",
                           "wm_th": 3.0, "wm_gap": 0.5, "wm_surface": "mirror",
                           "wm_noise": "high", "wm_speed": 7.0,
                           "wm_current": 130, "wm_gas": 13.0, "wm_seed": 44,
                           "wm_rand": True},
    "Safety - zone conflict": {"wm_joint": "corner", "wm_th": 5.0, "wm_gap": 0.5,
                               "wm_surface": "mill", "wm_noise": "medium",
                               "wm_speed": 6.0, "wm_current": 160,
                               "wm_gas": 14.0, "wm_zone": 65, "wm_seed": 12},
}
HARD_LIMITS_MSG = (
    "WeldMate simulates welding only. It never controls real welding equipment. "
    "Safety-critical steps require human authorization."
)


# ----------------------------------------------------------------------------
# Small typed helpers (pure functions)
# ----------------------------------------------------------------------------
def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp v into [lo, hi].

    >>> clamp(5.0, 0.0, 1.0)
    1.0
    """
    return max(lo, min(hi, v))


def recommend_params(material: str, thickness_mm: float, gap_mm: float) -> dict[str, float]:
    """Transparent rule-based planner recommendation (Level-1 baseline).

    >>> recommend_params('steel', 3.0, 0.6)['gas']
    12.0
    """
    th = clamp(thickness_mm, 0.8, 12.0)
    amps = (42.0 + 26.0 * th) * MATERIALS[material]["amps"]
    speed = clamp(9.2 - 0.55 * th, 3.0, 9.5)
    gas = 12.0 + (4.0 if material == "aluminum" else 0.0) + (2.0 if th > 8 else 0.0)
    if gap_mm > 1.5:
        amps *= 0.95
        speed *= 0.8
    return {"current": round(amps), "speed": round(speed, 1), "gas": gas}


def is_high_risk(th: float, gap: float, surface: str, noise: str) -> bool:
    """Safety-critical scenarios need human authorization (Rule 3).

    >>> is_high_risk(1.2, 0.3, 'mill', 'low')
    True
    """
    return th < 1.6 or gap > 1.8 or (surface == "mirror" and noise == "high")


def quality_verdict(score: float) -> str:
    """Map a 0-100 quality score to a verdict label.

    >>> quality_verdict(90.0)
    'PASS'
    """
    return "PASS" if score >= 85 else ("REWORK" if score >= 65 else "REJECT")


def chain_hash(prev: str, actor: str, action: str, detail: str) -> str:
    """Append-only audit hash chain: each entry commits to the previous hash."""
    core = json.dumps([actor, action, detail], separators=(",", ":"))
    return hashlib.sha256((prev + core).encode("utf-8")).hexdigest()


def verify_chain(entries: list[dict[str, Any]]) -> bool:
    """Recompute the audit chain and detect any tampering.

    >>> verify_chain([])
    True
    """
    prev = "0" * 64
    for e in entries:
        prev = chain_hash(prev, e["actor"], e["action"], e["detail"])
        if prev != e["hash"]:
            return False
    return True


def refuse_hardware_control() -> None:
    """Guard clause (Rules 1 & 2). Any hardware bridge call is refused."""
    raise RuntimeError(HARD_LIMITS_MSG)


def log_line(run_id: str, level: str, msg: str, **ctx: Any) -> None:
    """Structured JSON log line -> logs/app.log, stderr fallback. No secrets."""
    rec = {"run_id": run_id, "ts": round(time.time(), 3), "level": level,
           "msg": msg, **ctx}
    line = json.dumps(rec, separators=(",", ":"))
    try:
        Path("logs").mkdir(exist_ok=True)
        with open(Path("logs") / "app.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        sys.stderr.write(line + "\n")


def resample_path(pts: list[tuple[float, float]], ds: float = 1.0
                  ) -> list[tuple[float, float, float]]:
    """Resample a polyline at ~ds spacing. Returns (x, y, arc-length s)."""
    out: list[tuple[float, float, float]] = []
    s = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(seg / ds))
        for i in range(n):
            f = i / n
            out.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, s + seg * f))
        s += seg
    out.append((pts[-1][0], pts[-1][1], s))
    return out


# ----------------------------------------------------------------------------
# Config model
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SimConfig:
    """Validated, hashable simulation configuration (cache key)."""
    joint: str
    material: str
    thickness_mm: float
    gap_mm: float
    surface: str
    noise: str
    travel_mm_s: float
    current_a: int
    gas_l_min: float
    zone_mm: float
    seed: int
    randomize: bool
    role: str
    authorized: bool
    estop: bool

    def __post_init__(self) -> None:
        if self.joint not in JOINTS:
            raise ValueError(f"Unknown joint '{self.joint}'.")
        if self.material not in MATERIALS:
            raise ValueError(f"Unknown material '{self.material}'.")
        if not 0.8 <= self.thickness_mm <= 12.0:
            raise ValueError("Thickness must be 0.8-12.0 mm.")
        if not 0.0 <= self.gap_mm <= 4.0:
            raise ValueError("Root gap must be 0.0-4.0 mm.")
        if not 0 <= self.seed <= 9999:
            raise ValueError("Seed must be 0-9999.")


def build_config() -> SimConfig:
    """Read widget state into a validated SimConfig (fail fast, clear message)."""
    g = st.session_state
    return SimConfig(
        joint=g.wm_joint, material=g.wm_material,
        thickness_mm=float(g.wm_th), gap_mm=float(g.wm_gap),
        surface=g.wm_surface, noise=g.wm_noise,
        travel_mm_s=float(g.wm_speed), current_a=int(g.wm_current),
        gas_l_min=float(g.wm_gas), zone_mm=float(g.wm_zone),
        seed=int(g.wm_seed), randomize=bool(g.wm_rand),
        role=g.wm_role, authorized=bool(g.wm_auth), estop=bool(g.wm_estop),
    )


# ----------------------------------------------------------------------------
# Simulation core (pure, seeded, deterministic)
# ----------------------------------------------------------------------------
def _base_geometry(cfg: SimConfig) -> tuple[list[dict[str, Any]], list[tuple[float, float]], dict | None]:
    """Plate polygons, seam polyline and gap slot per joint type."""
    g = max(cfg.gap_mm, 0.15)
    if cfg.joint == "butt":
        plates = [
            {"poly": [[40, 60], [320, 60], [320, 125 - g / 2], [40, 125 - g / 2]],
             "kind": "base", "label": "PLATE A"},
            {"poly": [[40, 125 + g / 2], [320, 125 + g / 2], [320, 190], [40, 190]],
             "kind": "base", "label": "PLATE B"},
        ]
        slot = {"x0": 40, "y0": 125 - g / 2, "x1": 320, "y1": 125 + g / 2}
        path = [(60.0, 125.0), (300.0, 125.0)]
    elif cfg.joint == "lap":
        plates = [
            {"poly": [[40, 60], [320, 60], [320, 190], [40, 190]], "kind": "base", "label": "LOWER PLATE"},
            {"poly": [[40, 60], [320, 60], [320, 132], [40, 132]], "kind": "top", "label": "UPPER PLATE"},
        ]
        slot, path = None, [(60.0, 132.0), (300.0, 132.0)]
    elif cfg.joint == "fillet":
        plates = [
            {"poly": [[40, 60], [320, 60], [320, 190], [40, 190]], "kind": "base", "label": "BASE PLATE"},
            {"poly": [[40, 119], [320, 119], [320, 133], [40, 133]], "kind": "web", "label": "WEB (VERTICAL)"},
        ]
        slot, path = None, [(60.0, 133.0), (300.0, 133.0)]
    else:  # corner
        plates = [
            {"poly": [[40, 60], [168, 60], [168, 190], [40, 190]], "kind": "base", "label": "PLATE A"},
            {"poly": [[172, 60], [320, 60], [320, 156], [172, 156]], "kind": "base", "label": "PLATE B"},
        ]
        slot, path = None, [(170.0, 72.0), (170.0, 158.0), (300.0, 158.0)]
    return plates, path, slot


@st.cache_data(show_spinner=False, max_entries=48)
def simulate(cfg: SimConfig) -> dict[str, Any]:
    """Run the full 6-stage pipeline. Same seed + config => identical episode."""
    marks: list[float] = [time.perf_counter()]
    rng = random.Random(cfg.seed)
    mat = MATERIALS[cfg.material]
    rec = recommend_params(cfg.material, cfg.thickness_mm, cfg.gap_mm)
    mirror = cfg.surface == "mirror"
    reflect = 0.9 if mirror else mat["reflect"] * (1.15 if cfg.surface == "brushed" else 1.0)
    sigma = NOISE_SIGMA[cfg.noise] * (1 + reflect * 1.6) * (1.4 if mirror else 1.0)
    high_risk = is_high_risk(cfg.thickness_mm, cfg.gap_mm, cfg.surface, cfg.noise)
    hold = high_risk and not cfg.authorized

    # -- Stage 1: workpiece model / joint recognition (noisy estimate) ---------
    plates, base_pts, slot = _base_geometry(cfg)
    dx = dy = rot = 0.0
    if cfg.randomize:
        dx, dy = rng.uniform(-4, 4), rng.uniform(-4, 4)
        rot = rng.uniform(-1.2, 1.2) * math.pi / 180

    def pose(x: float, y: float) -> tuple[float, float]:
        cx, cy = x - 180, y - 125
        return (180 + cx * math.cos(rot) - cy * math.sin(rot) + dx,
                125 + cx * math.sin(rot) + cy * math.cos(rot) + dy)

    for p in plates:
        p["poly"] = [list(pose(x, y)) for x, y in p["poly"]]
        p["label"] += f" · {cfg.thickness_mm:.1f}mm"
    if slot:
        (sx0, sy0), (sx1, sy1) = pose(slot["x0"], slot["y0"]), pose(slot["x1"], slot["y1"])
        slot = {"x0": sx0, "y0": sy0, "x1": sx1, "y1": sy1}
    base_pts = [pose(x, y) for x, y in base_pts]
    marks.append(time.perf_counter())

    # -- Stage 2: joint analysis / path generation -----------------------------
    rs = resample_path(base_pts)
    length = rs[-1][2]
    weave_amp = min(2.2, cfg.gap_mm * 0.55) if cfg.gap_mm > 1.2 else 0.0
    lam1, lam2 = rng.uniform(60, 110), rng.uniform(23, 41)
    ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    slip = mirror and cfg.noise == "high"
    s_slip = rng.uniform(0.35, 0.7) * length if slip else -1.0
    intended: list[tuple[float, float]] = []
    actual: list[tuple[float, float]] = []
    devs: list[float] = []
    for i, (x, y, s) in enumerate(rs):
        j = min(i + 1, len(rs) - 1)
        k = max(i - 1, 0)
        tx, ty = rs[j][0] - rs[k][0], rs[j][1] - rs[k][1]
        tl = math.hypot(tx, ty) or 1.0
        px, py = -ty / tl, tx / tl
        wv = weave_amp * math.sin(2 * math.pi * s / 6.5)
        dev = sigma * 2.2 * (0.6 * math.sin(2 * math.pi * s / lam1 + ph1)
                             + 0.4 * math.sin(2 * math.pi * s / lam2 + ph2))
        dev += rng.gauss(0, sigma * 0.3)
        if slip:
            dev += 1.6 * math.exp(-((s - s_slip) / 9.0) ** 2)
        intended.append((x + px * wv, y + py * wv))
        actual.append((x + px * (wv + dev), y + py * (wv + dev)))
        devs.append(dev)
    s_bend = math.hypot(base_pts[1][0] - base_pts[0][0],
                        base_pts[1][1] - base_pts[0][1]) if cfg.joint == "corner" else -1.0
    marks.append(time.perf_counter())

    # -- Stage 3: task planning / parameter recommendation + limit clipping ----
    clips = 0
    i_set = float(cfg.current_a)
    i_max = rec["current"] * 1.6
    if i_set > i_max:
        i_set, clips = i_max, clips + 1
    v_max = min(cfg.travel_mm_s, 12.0)
    if cfg.travel_mm_s > 12.0:
        clips += 1
    marks.append(time.perf_counter())

    # -- Stage 4: simulated welding controller (fixed-rate ticks) --------------
    ticks: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    temp = 24.0
    boost = clamp(1 + (2.2 - cfg.thickness_mm) * 0.22, 0.6, 1.5)

    def push(t: float, x: float, y: float, v: float, a: float, ph: int,
             s: float = 0.0, sc: float = 0.0, d: float = 0.0) -> None:
        volts = 14 + 0.05 * a + (rng.gauss(0, 0.4) if a > 0 else 0.0)
        ticks.append({"t": round(t, 3), "x": round(x, 2), "y": round(y, 2),
                      "v": round(v, 2), "a": round(a, 1), "w": round(volts, 1),
                      "T": round(temp), "ph": ph, "s": round(s, 2),
                      "sc": round(sc, 3), "d": round(d, 3)})

    t = 0.0
    while t < 1.2:  # approach
        f = t / 1.2
        e = f * f * (3 - 2 * f)
        push(t, HOME[0] + (actual[0][0] - HOME[0]) * e,
             HOME[1] + (actual[0][1] - HOME[1]) * e, 0, 0, 0)
        t += DT
    t_arc0 = t
    while t < t_arc0 + 0.5:  # arc start
        f = (t - t_arc0) / 0.5
        a = i_set * f
        h = a * (14 + 0.05 * a) / (1.2 * 1000)
        temp += (24 + h * 3400 * mat["pool"] * boost * 0.8 - temp) * min(1, DT * 3.2)
        push(t, actual[0][0], actual[0][1], 0, a, 1)
        t += DT
    events.append({"t": round(t_arc0, 2), "cls": "info", "msg": "Arc ignition",
                   "rec": "upslope 0.5 s", "x": actual[0][0], "y": actual[0][1]})
    if weave_amp > 0:
        events.append({"t": round(t_arc0, 2), "cls": "info",
                       "msg": f"Weave enabled ({weave_amp:.1f} mm) to bridge root gap",
                       "rec": "adaptive path", "x": actual[0][0], "y": actual[0][1]})
    if hold:  # Rule 3 gate: no arc without human authorization
        for _ in range(8):
            push(t, actual[0][0], actual[0][1], 0, 0, 0)
            t += DT
        meta_dur = t
        ticks = [tk for tk in ticks if tk["ph"] == 0]
        events = [{"t": 1.2, "cls": "operator",
                   "msg": "HOLD - human authorization required (safety-critical scenario)",
                   "rec": "awaiting approver", "x": actual[0][0], "y": actual[0][1]}]
        return _finish(cfg, plates, slot, intended, ticks, [], events, marks,
                       rec, length, 0, 0.0, 24.0, 0, 0, meta_dur, "HOLD",
                       None, True, None, devs, sigma, rng, mat, mirror, high_risk)

    s, v = 0.0, 0.0
    t_weld0 = t
    weld_dur_est = length / max(v_max, 0.5)
    abort_t = t_weld0 + 0.45 * weld_dur_est if cfg.estop else None
    zone_spans: list[list[float]] = []
    in_zone = False
    slip_fired = False
    peak, hot_s = temp, 0.0
    idx = 0
    while s < length:
        x, y = actual[idx]
        vlim = v_max
        if s_bend > 0 and abs(s - s_bend) < 8:
            vlim *= 0.45
        near = math.hypot(x - WORKER[0], y - WORKER[1]) < cfg.zone_mm
        if near:
            vlim *= 0.45
            if not in_zone:
                zone_spans.append([t, t])
                in_zone = True
        elif in_zone:
            zone_spans[-1][1] = t
            in_zone = False
        vt = min(vlim, math.sqrt(2 * 30.0 * max(0.0, length - s)) + 0.2)
        v += clamp(vt - v, -30 * DT, 30 * DT)
        s = min(length, s + v * DT)
        while idx < len(rs) - 1 and rs[idx + 1][2] < s:
            idx += 1
        a = i_set * (1 + 0.02 * math.sin(t * 9)) + rng.gauss(0, 1.5)
        volts = 14 + 0.05 * a
        h = a * volts / (max(v, 1.2) * 1000)
        target = 24 + h * 3400 * mat["pool"] * boost + (180 if cfg.gap_mm > 1.6 else 0)
        temp += (target - temp) * min(1, DT * 3.2) + rng.gauss(0, 4)
        if temp > peak:
            peak, hot_s = temp, s
        if slip and not slip_fired and s >= s_slip:
            slip_fired = True
            events.append({"t": round(t, 2), "cls": "slip",
                           "msg": "Seam-tracking slip on specular surface",
                           "rec": "structured-light fallback + re-center",
                           "x": x, "y": y})
        push(t, x, y, v, a, 2, s, 0.0, devs[idx])
        t += DT
        if abort_t is not None and t >= abort_t:
            break
    if in_zone:
        zone_spans[-1][1] = t
    for t0, t1 in zone_spans:
        events.append({"t": round(t0, 2), "cls": "zone",
                       "msg": f"Exclusion-zone intrusion ({t1 - t0:.1f}s) - torch near operator",
                       "rec": "speed override 45% + standoff re-plan",
                       "x": WORKER[0], "y": WORKER[1]})
    if clips:
        events.append({"t": 0.2, "cls": "limit",
                       "msg": f"{clips} command limit violation(s) clipped by supervisor",
                       "rec": "clipped to joint/velocity envelope", "x": 180, "y": 26})

    if cfg.estop:
        events.append({"t": round(abort_t or t, 2), "cls": "operator",
                       "msg": "EMERGENCY STOP latched by operator",
                       "rec": "safe stop - arc off, arm retract", "x": ticks[-1]["x"],
                       "y": ticks[-1]["y"]})
        return _finish(cfg, plates, slot, intended, ticks, [], events, marks, rec,
                       length, s, peak, temp, len(zone_spans), clips,
                       (abort_t or t) + 1.4, "ABORTED", None, False, abort_t,
                       devs, sigma, rng, mat, mirror, high_risk)

    t_cr0 = t
    while t < t_cr0 + 0.6:  # crater fill
        f = (t - t_cr0) / 0.6
        a = i_set * (1 - 0.65 * f)
        temp += (temp * 0.985 - temp) * 0.5 - 6
        push(t, actual[-1][0], actual[-1][1], 0, a, 3, length)
        t += DT
    events.append({"t": round(t_cr0, 2), "cls": "info", "msg": "Arc end - crater fill",
                   "rec": "downslope 0.6 s", "x": actual[-1][0], "y": actual[-1][1]})
    t_pk0 = t
    while t < t_pk0 + 1.0:  # park
        f = (t - t_pk0) / 1.0
        e = f * f * (3 - 2 * f)
        temp -= 9
        push(t, actual[-1][0] + (PARK[0] - actual[-1][0]) * e,
             actual[-1][1] + (PARK[1] - actual[-1][1]) * e, 0, 0, 4)
        t += DT
    marks.append(time.perf_counter())

    # -- Stage 5: inspection engine (scan + defect analysis) -------------------
    t_scan0 = t
    scan_dur = 2.4
    events.append({"t": round(t_scan0, 2), "cls": "inspect",
                   "msg": "Inspection scan started", "rec": "laser profilometry sweep",
                   "x": PARK[0], "y": PARK[1]})
    while t < t_scan0 + scan_dur:
        sc = (t - t_scan0) / scan_dur
        temp -= 5
        push(t, PARK[0], PARK[1], 0, 0, 4, sc * length, sc)
        t += DT

    def at_s(starget: float) -> tuple[float, float, float]:
        for tk in ticks:
            if tk["ph"] in (2, 3) and tk["s"] >= starget:
                return tk["x"], tk["y"], tk["t"]
        return actual[-1][0], actual[-1][1], t_cr0

    raw: list[dict[str, Any]] = []

    def add_defect(kind: str, s0: float, s1: float, sev: float, ev: str) -> None:
        sm = clamp((s0 + s1) / 2, 0, length)
        x, y, td = at_s(sm)
        _, _, t0 = at_s(s0)
        _, _, t1 = at_s(s1)
        raw.append({"kind": kind, "s0": round(s0, 1), "s1": round(s1, 1),
                    "x": round(x, 2), "y": round(y, 2), "severity": round(clamp(sev, 0.05, 1.0), 2),
                    "evidence": ev, "td": td, "t0": t0, "t1": max(t1, t0 + 0.3)})

    burn_thr = 1650.0
    if cfg.thickness_mm < 2.6 and peak > burn_thr:
        add_defect("BT", hot_s - 5, hot_s + 5, (peak - burn_thr) / 600,
                   f"pool peaked {peak:.0f}°C on {cfg.thickness_mm:.1f}mm sheet - keyhole collapse")
    if cfg.gap_mm > 1.2 and (cfg.current_a < rec["current"] * 0.85 or cfg.gap_mm > 1.8):
        sev = (0.3 + cfg.gap_mm * 0.12) * (0.7 if weave_amp else 1.0)
        gs = rng.uniform(0.3, 0.6) * length
        add_defect("LF", gs, gs + 26, sev,
                   f"root gap {cfg.gap_mm:.1f}mm exceeds fusion window; sidewall wetting incomplete")
    if cfg.gas_l_min < 12 or cfg.surface == "oxidized":
        n = math.ceil(max(0.0, 12 - cfg.gas_l_min) * 1.2) + (1 if cfg.surface == "oxidized" else 0)
        for _ in range(max(1, n)):
            ps = rng.uniform(0.1, 0.9) * length
            add_defect("PO", ps, ps + 3, rng.uniform(0.18, 0.30),
                       f"shielding {cfg.gas_l_min:.1f} L/min below 12 L/min floor / surface contamination")
    if cfg.travel_mm_s > rec["speed"] * 1.22:
        add_defect("UC", length * 0.7, length * 0.92,
                   (cfg.travel_mm_s / rec["speed"] - 1.2) * 1.4,
                   f"travel {cfg.travel_mm_s:.1f} mm/s exceeds planner window - toe undercut")
    if slip:
        add_defect("OS", s_slip - 9, s_slip + 9, 0.65,
                   "specular highlights saturated seam camera; torch wandered 1.6mm off joint line")
    spatter = cfg.current_a > rec["current"] * 1.25
    if spatter:
        add_defect("SP", length * 0.2, length * 0.8, 0.15,
                   f"current {cfg.current_a}A >125% of recommendation - explosive droplet transfer")

    defects: list[dict[str, Any]] = []
    for i, d in enumerate(raw):
        pen = {"low": 0.0, "medium": 0.05, "high": 0.12}[cfg.noise]
        p = 0.97 - pen - (0.10 if mirror else 0.0) - (0.15 if d["kind"] == "OS" and mirror else 0.0)
        detected = rng.random() < p
        d.update({"id": f"D{i + 1:02d}", "name": DEFECT_META[d["kind"]][0],
                  "detected": detected,
                  "conf": round(clamp(p * rng.uniform(0.92, 1.05), 0.5, 0.99), 2),
                  "tdet": round(t_scan0 + ((d["s0"] + d["s1"]) / 2 / length) * scan_dur, 2)})
        defects.append(d)
        if detected:
            events.append({"t": d["tdet"], "cls": "inspect",
                           "msg": f"{d['id']} {d['name']} flagged (severity {d['severity']:.2f})",
                           "rec": "logged for quality report", "x": d["x"], "y": d["y"]})
    while t < t_scan0 + scan_dur + 0.8:  # complete hold
        temp -= 4
        push(t, PARK[0], PARK[1], 0, 0, 5, length, 1.0)
        t += DT
    events.append({"t": round(t - 0.8, 2), "cls": "info", "msg": "Episode complete - report signed",
                   "rec": "hash-chained audit", "x": PARK[0], "y": PARK[1]})
    marks.append(time.perf_counter())
    return _finish(cfg, plates, slot, intended, ticks, defects, events, marks, rec,
                   length, length, peak, temp, len(zone_spans), clips, t, None,
                   None, False, None, devs, sigma, rng, mat, mirror, high_risk,
                   spatter=spatter, scan0=t_scan0, scan_dur=scan_dur)


def _finish(cfg: SimConfig, plates: list, slot: dict | None, intended: list,
            ticks: list, defects: list, events: list, marks: list, rec: dict,
            length: float, welded: float, peak: float, temp: float,
            zone_n: int, clips: int, dur: float, forced: str | None,
            score_x: Any, hold: bool, abort_t: float | None, devs: list,
            sigma: float, rng: random.Random, mat: dict, mirror: bool,
            high_risk: bool, spatter: bool = False, scan0: float = 0.0,
            scan_dur: float = 2.4) -> dict[str, Any]:
    """Stage 6: metrics, verdict, stage cards, audit chain, canvas payload."""
    weld_tk = [tk for tk in ticks if tk["ph"] in (2, 3)]
    dev_rms = math.sqrt(sum(d * d for d in devs) / max(1, len(devs)))
    dev_max = max((abs(d) for d in devs), default=0.0)
    detected = [d for d in defects if d["detected"]]
    score = 100.0
    for d in defects:
        score -= d["severity"] * DEFECT_META[d["kind"]][1]
    score -= max(0.0, dev_rms - 0.5) * 18 + zone_n * 6 + clips * 3
    score = round(clamp(score, 0, 100), 1)
    outcome = forced or "COMPLETE"
    verdict = forced or quality_verdict(score)
    arc_s = sum(DT for tk in ticks if tk["ph"] in (1, 2, 3))
    energy = sum(tk["a"] * tk["w"] * DT / 1000 for tk in ticks)
    safety_n = zone_n + (1 if cfg.estop else 0)
    metrics = {"score": None if forced else score, "verdict": verdict,
               "dev_rms": round(dev_rms, 3), "dev_max": round(dev_max, 3),
               "defects_true": len(defects), "defects_detected": len(detected),
               "recall": round(len(detected) / len(defects), 2) if defects else 1.0,
               "safety_events": safety_n, "cycle_s": round(dur, 2),
               "arc_s": round(arc_s, 2), "energy_kj": round(energy, 1),
               "length_mm": round(length, 1), "welded_mm": round(welded, 1),
               "peak_c": round(peak), "clips": clips}

    noise_pen = {"low": 0.0, "medium": 0.05, "high": 0.11}[cfg.noise]
    stages = []

    def stage(name: str, status: str, conf: float, i: int, ev: list[str],
              warns: list[str]) -> None:
        ms = (marks[min(i + 1, len(marks) - 1)] - marks[min(i, len(marks) - 1)]) * 1000
        stages.append({"name": name, "status": status,
                       "conf": round(clamp(conf, 0.5, 0.99), 2),
                       "ms": round(max(ms, 0.1), 2), "evidence": ev, "warnings": warns})

    c1 = 0.99 - noise_pen - (0.12 if mirror else 0)
    stage("3D workpiece model", "ok" if c1 >= 0.8 else "needs_review", c1, 0,
          [f"joint class: {JOINTS[cfg.joint]}", f"2 plate edges detected",
           f"thickness estimate {cfg.thickness_mm:.1f} ± {sigma * 2:.2f} mm",
           f"root gap estimate {cfg.gap_mm:.1f} ± {sigma * 2:.2f} mm"],
          ["specular highlights saturating camera"] if mirror else [])
    c2 = 0.97 - noise_pen - (0.06 if cfg.gap_mm > 1.5 else 0)
    stage("Joint analysis", "ok" if c2 >= 0.8 else "needs_review", c2, 1,
          [f"path length {length:.0f} mm, {len(intended)} waypoints @1mm",
           f"weave {'ON ' + format(min(2.2, cfg.gap_mm * 0.55), '.1f') + 'mm' if cfg.gap_mm > 1.2 else 'off'}",
           f"predicted deviation σ {sigma:.2f} mm"],
          ["root gap beyond fusion window"] if cfg.gap_mm > 1.8 else [])
    stage("Task planning", "needs_review" if clips else "ok", 0.93, 2,
          [f"recommend {rec['current']}A · {rec['speed']}mm/s · {rec['gas']:.0f}L/min",
           f"force estimate 12N ≤ 25N limit", f"velocity envelope ≤ 12 mm/s"],
          [f"{clips} limit violation(s) clipped"] if clips else [])
    st4 = "failed" if cfg.estop else ("needs_review" if (hold or safety_n) else "ok")
    stage("Welding controller (sim)", st4, 0.98 - safety_n * 0.08, 3,
          [f"{len(ticks)} ticks @ {1 / DT:.0f} Hz sim clock",
           f"{safety_n} safety event(s), supervisor active every tick",
           "hardware link: DISABLED (simulation only)"],
          ["E-STOP latched"] if cfg.estop else (["awaiting human authorization"] if hold else []))
    st5 = "needs_review" if (forced or (defects and len(detected) < len(defects))) else "ok"
    stage("Inspection engine", st5 if not cfg.estop else "failed",
          metrics["recall"] * 0.97, 4,
          [f"{len(detected)}/{len(defects)} defects detected (oracle comparison)",
           f"scan sweep {scan_dur:.1f}s laser profilometry",
           "labels: SIMULATED inspection, not a certified NDT result"],
          ["inspection skipped - episode aborted"] if forced else [])
    stage("Quality report", "ok" if not forced else "needs_review", 0.95, 5,
          [f"verdict {verdict}" + (f" · score {score}" if not forced else ""),
           f"audit chain {len(events) + 4} entries, hash-linked",
           f"pipeline v{PIPELINE_VERSION}"], [])

    actor = cfg.role
    audit_entries: list[dict[str, Any]] = []
    prev = "0" * 64

    def audit(a: str, act: str, det: str) -> None:
        nonlocal prev
        prev = chain_hash(prev, a, act, det)
        audit_entries.append({"actor": a, "action": act, "detail": det, "hash": prev})

    audit("system", "scene.loaded", f"seed={cfg.seed} joint={cfg.joint} th={cfg.thickness_mm}")
    audit("system", "perception.done", f"conf={stages[0]['conf']}")
    audit("system", "plan.recommended", json.dumps(rec))
    if high_risk:
        audit(actor, "authorization." + ("granted" if cfg.authorized else "required"),
              "safety-critical scenario (Rule 3)")
    audit("system", "controller." + ("aborted" if cfg.estop else "executed"),
          f"ticks={len(ticks)} safety={safety_n}")
    audit("system", "inspection.done", f"detected={len(detected)}/{len(defects)}")
    audit(actor, "report.signed", f"verdict={verdict} v{PIPELINE_VERSION}")

    recs: list[str] = []
    if cfg.gas_l_min < rec["gas"]:
        recs.append(f"Raise shielding gas {cfg.gas_l_min:.1f} → {rec['gas']:.0f} L/min to suppress porosity.")
    if cfg.gap_mm > 1.8:
        recs.append(f"Root gap {cfg.gap_mm:.1f} mm: add backing bar or reduce gap below 1.5 mm; weave alone cannot guarantee fusion.")
    if cfg.thickness_mm < 1.6:
        recs.append(f"Thin sheet {cfg.thickness_mm:.1f} mm: use pulsed mode and ≤ {rec['current']} A to avoid burn-through.")
    if abs(cfg.current_a - rec["current"]) > rec["current"] * 0.15:
        recs.append(f"Current {cfg.current_a} A vs planner {rec['current']} A - re-center heat input.")
    if cfg.travel_mm_s > rec["speed"] * 1.15:
        recs.append(f"Slow travel {cfg.travel_mm_s:.1f} → {rec['speed']} mm/s to prevent undercut.")
    if mirror:
        recs.append("Mirror finish: matte the seam band or switch to structured-light tracking (specular slip risk).")
    if safety_n:
        recs.append("Re-fixture workpiece or shrink torch envelope: operator exclusion zone was intruded.")
    if not recs:
        recs.append("Parameters inside planner window - continue with periodic seam-camera calibration.")

    spatter_dots = []
    if spatter and weld_tk:
        for _ in range(46):
            tk = weld_tk[rng.randrange(len(weld_tk))]
            ang, r = rng.uniform(0, 6.28), rng.uniform(3, 11)
            spatter_dots.append({"x": round(tk["x"] + r * math.cos(ang), 1),
                                 "y": round(tk["y"] + r * math.sin(ang), 1),
                                 "r": round(rng.uniform(0.3, 0.9), 2), "td": tk["t"]})
    phases = []
    for ph in range(6):
        pt = [tk["t"] for tk in ticks if tk["ph"] == ph]
        if pt:
            phases.append({"ph": ph, "t0": min(pt), "t1": max(pt), "name": PHASE_NAMES[ph]})
    events.sort(key=lambda e: e["t"])
    ep_id = f"EP-{cfg.seed:04d}-{hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:6].upper()}"
    return {"cfg": asdict(cfg), "metrics": metrics, "stages": stages,
            "defects": defects, "events": events, "audit": audit_entries,
            "recommendations": recs, "rec": rec, "ticks": ticks,
            "scene": {"plates": plates, "slot": slot, "gap": cfg.gap_mm,
                      "joint": cfg.joint, "th": cfg.thickness_mm,
                      "material": {"name": mat["name"], "c1": mat["c1"],
                                   "c2": mat["c2"], "mirror": mirror},
                      "path": [[round(x, 1), round(y, 1)] for x, y in intended[::3]],
                      "clamps": [[52, 72], [308, 72], [52, 178], [308, 178]],
                      "worker": list(WORKER), "zone": cfg.zone_mm,
                      "spatter": spatter_dots},
            "meta": {"duration": round(dur, 3), "phases": phases, "hold": hold,
                     "abort_t": abort_t, "outcome": outcome, "verdict": verdict,
                     "score": metrics["score"], "ep_id": ep_id, "seed": cfg.seed,
                     "version": PIPELINE_VERSION, "high_risk": high_risk}}


# ----------------------------------------------------------------------------
# Presentation helpers (SVG charts, HTML cards, exports)
# ----------------------------------------------------------------------------
def chart_svg(title: str, unit: str, series: list[dict[str, Any]],
              bands: list[dict[str, Any]] | None = None,
              tol: float | None = None, w: int = 780, h: int = 250) -> str:
    """Build a self-contained, downloadable SVG line chart (no dependencies)."""
    ml, mr, mt, mb = 52, 16, 34, 26
    pw, ph = w - ml - mr, h - mt - mb
    xs = [p[0] for s in series for p in s["pts"]] or [0, 1]
    ys = [p[1] for s in series for p in s["pts"]] or [0, 1]
    x0, x1 = min(xs), max(xs) or 1
    y0, y1 = min(ys), max(ys)
    if tol is not None:
        y0, y1 = min(y0, -tol * 1.3), max(y1, tol * 1.3)
    pad = (y1 - y0) * 0.12 or 1
    y0, y1 = y0 - pad, y1 + pad

    def X(v: float) -> float:
        return ml + (v - x0) / (x1 - x0 or 1) * pw

    def Y(v: float) -> float:
        return mt + ph - (v - y0) / (y1 - y0 or 1) * ph

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'viewBox="0 0 {w} {h}" font-family="Consolas,monospace">',
             f'<rect width="{w}" height="{h}" rx="12" fill="{PAL["surface"]}"/>',
             f'<text x="{ml}" y="21" fill="{PAL["text"]}" font-size="13" '
             f'font-weight="bold">{title}</text>',
             f'<text x="{w - mr}" y="21" fill="{PAL["muted"]}" font-size="11" '
             f'text-anchor="end">{unit}</text>']
    band_c = {0: "#3a4a5c", 1: "#ffb020", 2: "#ff7a1a", 3: "#a78bfa", 4: "#22d3ee", 5: "#34d399"}
    for b in bands or []:
        bx0, bx1 = X(b["t0"]), X(b["t1"])
        if bx1 - bx0 > 2:
            parts.append(f'<rect x="{bx0:.1f}" y="{mt}" width="{bx1 - bx0:.1f}" '
                         f'height="{ph}" fill="{band_c.get(b["ph"], "#333")}" opacity="0.07"/>')
            if bx1 - bx0 > 52:
                parts.append(f'<text x="{(bx0 + bx1) / 2:.1f}" y="{mt + 12}" fill="{PAL["muted"]}" '
                             f'font-size="8" text-anchor="middle">{b["name"]}</text>')
    for i in range(5):
        gy = mt + ph * i / 4
        val = y1 - (y1 - y0) * i / 4
        parts.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{w - mr}" y2="{gy:.1f}" '
                     f'stroke="{PAL["line"]}" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 6}" y="{gy + 3:.1f}" fill="{PAL["muted"]}" '
                     f'font-size="9" text-anchor="end">{val:.0f}</text>')
    for i in range(6):
        gx = ml + pw * i / 5
        val = x0 + (x1 - x0) * i / 5
        parts.append(f'<text x="{gx:.1f}" y="{h - 8}" fill="{PAL["muted"]}" '
                     f'font-size="9" text-anchor="middle">{val:.0f}</text>')
    if tol is not None:
        for tv, lab in ((tol, f"+{tol} tol"), (-tol, f"-{tol} tol")):
            parts.append(f'<line x1="{ml}" y1="{Y(tv):.1f}" x2="{w - mr}" y2="{Y(tv):.1f}" '
                         f'stroke="{PAL["red"]}" stroke-width="1" stroke-dasharray="5 4" opacity="0.7"/>')
            parts.append(f'<text x="{w - mr - 4}" y="{Y(tv) - 3:.1f}" fill="{PAL["red"]}" '
                         f'font-size="8" text-anchor="end">{lab}</text>')
    for si, s in enumerate(series):
        pts = s["pts"][:: max(1, len(s["pts"]) // 260)]
        pl = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)
        dash = ' stroke-dasharray="6 4"' if s.get("dash") else ""
        if si == 0:
            gid = "g" + hashlib.md5(title.encode()).hexdigest()[:6]
            parts.append(f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
                         f'<stop offset="0" stop-color="{s["color"]}" stop-opacity="0.30"/>'
                         f'<stop offset="1" stop-color="{s["color"]}" stop-opacity="0"/></linearGradient></defs>')
            parts.append(f'<polygon points="{X(pts[0][0]):.1f},{mt + ph} {pl} '
                         f'{X(pts[-1][0]):.1f},{mt + ph}" fill="url(#{gid})"/>')
        parts.append(f'<polyline points="{pl}" fill="none" stroke="{s["color"]}" '
                     f'stroke-width="2"{dash}/>')
        lx, ly = X(pts[-1][0]), Y(pts[-1][1])
        parts.append(f'<text x="{min(lx, w - 90):.1f}" y="{max(ly - 6, mt + 10):.1f}" '
                     f'fill="{s["color"]}" font-size="9" font-weight="bold">'
                     f'{s["name"]} {pts[-1][1]:.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def score_dial_svg(score: float | None, verdict: str) -> str:
    """Semi-circular quality dial as standalone SVG."""
    tone = {"PASS": PAL["green"], "REWORK": PAL["amber"], "REJECT": PAL["red"],
            "ABORTED": PAL["red"], "HOLD": PAL["amber"]}.get(verdict, PAL["muted"])
    frac = (score or 0) / 100

    def pt(f: float) -> tuple[float, float]:
        a = math.pi * (1 + f)
        return 110 + 86 * math.cos(a), 112 + 86 * math.sin(a)

    ex, ey = pt(frac)
    large = 1 if frac > 0.5 else 0
    val = f"{score:.0f}" if score is not None else "--"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="220" height="150" viewBox="0 0 220 150" '
            f'font-family="Consolas,monospace">'
            f'<path d="M 24 112 A 86 86 0 0 1 196 112" fill="none" stroke="{PAL["line"]}" stroke-width="12" stroke-linecap="round"/>'
            f'<path d="M 24 112 A 86 86 0 {large} 1 {ex:.1f} {ey:.1f}" fill="none" stroke="{tone}" stroke-width="12" stroke-linecap="round"/>'
            f'<text x="110" y="98" text-anchor="middle" fill="{PAL["text"]}" font-size="40" font-weight="bold">{val}</text>'
            f'<text x="110" y="120" text-anchor="middle" fill="{tone}" font-size="14" font-weight="bold">{verdict}</text>'
            f'<text x="110" y="140" text-anchor="middle" fill="{PAL["muted"]}" font-size="9">SIMULATED QUALITY SCORE / 100</text></svg>')


def kpi_card(label: str, value: str, sub: str, tone: str, icon: str) -> str:
    """One KPI tile (custom HTML, color + text label for accessibility)."""
    return (f'<div class="wm-kpi wm-anim" style="border-top:3px solid {tone}">'
            f'<div class="wm-kpi-h">{icon} {label}</div>'
            f'<div class="wm-kpi-v" style="color:{tone}">{value}</div>'
            f'<div class="wm-kpi-s">{sub}</div></div>')


def chip(text: str, tone: str) -> str:
    return (f'<span style="display:inline-block;padding:2px 10px;border-radius:99px;'
            f'border:1px solid {tone};color:{tone};font-size:11px;font-weight:700;'
            f'letter-spacing:.08em;background:{tone}18">{text}</span>')


def defects_table_html(defects: list[dict[str, Any]]) -> str:
    if not defects:
        return ('<div class="wm-empty">✨ No defects predicted or detected — bead verified '
                'clean by the simulated inspection sweep.</div>')
    colors = {"BT": PAL["red"], "LF": PAL["amber"], "OS": PAL["magenta"],
              "UC": PAL["molten"], "PO": PAL["violet"], "SP": PAL["muted"]}
    rows = []
    for d in defects:
        c = colors[d["kind"]]
        det = (f'<span style="color:{PAL["green"]};font-weight:700">✓ DETECTED</span>'
               if d["detected"] else
               f'<span style="color:{PAL["red"]};font-weight:700">✗ MISSED (oracle)</span>')
        rows.append(
            f'<tr><td style="color:{PAL["muted"]}">{d["id"]}</td>'
            f'<td><span style="color:{c};font-weight:700">[{d["kind"]}]</span> {d["name"]}</td>'
            f'<td>{d["s0"]:.0f}–{d["s1"]:.0f} mm</td>'
            f'<td><div style="background:{PAL["line"]};border-radius:4px;height:8px;width:90px">'
            f'<div style="width:{d["severity"] * 100:.0f}%;height:8px;border-radius:4px;background:{c}"></div></div>'
            f'<span style="font-size:10px;color:{PAL["muted"]}">{d["severity"]:.2f}</span></td>'
            f'<td>{det}</td><td>{d["conf"] * 100:.0f}%</td>'
            f'<td style="color:{PAL["muted"]};font-size:11px">{d["evidence"]}</td></tr>')
    return ('<table class="wm-table"><tr><th>ID</th><th>Defect</th><th>Location</th>'
            '<th>Severity</th><th>Inspection</th><th>Conf.</th><th>Evidence</th></tr>'
            + "".join(rows) + "</table>")


def events_table_html(events: list[dict[str, Any]]) -> str:
    if not events:
        return '<div class="wm-empty">No events logged this episode.</div>'
    colors = {"zone": PAL["red"], "slip": PAL["magenta"], "limit": PAL["amber"],
              "operator": PAL["red"], "inspect": PAL["cyan"], "info": PAL["muted"]}
    rows = []
    for e in events:
        c = colors.get(e["cls"], PAL["muted"])
        rows.append(f'<tr><td>{e["t"]:.2f}s</td>'
                    f'<td><span style="color:{c};font-weight:700;text-transform:uppercase">{e["cls"]}</span></td>'
                    f'<td>{e["msg"]}</td>'
                    f'<td style="color:{PAL["muted"]};font-size:11px">{e["rec"]}</td></tr>')
    return ('<table class="wm-table"><tr><th>t</th><th>Class</th><th>Event</th>'
            '<th>Recovery / action</th></tr>' + "".join(rows) + "</table>")


def telemetry_csv(ticks: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["t_s", "x_mm", "y_mm", "s_mm", "travel_mm_s", "current_a",
                "voltage_v", "pool_c", "phase", "dev_mm"])
    for tk in ticks:
        w.writerow([tk["t"], tk["x"], tk["y"], tk["s"], tk["v"], tk["a"],
                    tk["w"], tk["T"], PHASE_NAMES[tk["ph"]], tk["d"]])
    return buf.getvalue()


def defects_csv(defects: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "kind", "name", "s0_mm", "s1_mm", "severity", "detected",
                "confidence", "evidence"])
    for d in defects:
        w.writerow([d["id"], d["kind"], d["name"], d["s0"], d["s1"],
                    d["severity"], d["detected"], d["conf"], d["evidence"]])
    return buf.getvalue()


def print_report_html(ep: dict[str, Any], charts: list[str]) -> str:
    """Standalone printable HTML report (light theme for paper)."""
    m = ep["metrics"]
    drows = "".join(f"<tr><td>{d['id']}</td><td>{d['name']}</td><td>{d['s0']}-{d['s1']}mm</td>"
                    f"<td>{d['severity']}</td><td>{'detected' if d['detected'] else 'MISSED'}</td>"
                    f"<td>{d['evidence']}</td></tr>" for d in ep["defects"]) or \
        "<tr><td colspan=6>No defects.</td></tr>"
    erows = "".join(f"<tr><td>{e['t']}s</td><td>{e['cls']}</td><td>{e['msg']}</td>"
                    f"<td>{e['rec']}</td></tr>" for e in ep["events"])
    recs = "".join(f"<li>{r}</li>" for r in ep["recommendations"])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>WeldMate report {m['verdict']}</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#111;max-width:900px}}
h1{{border-bottom:3px solid #ff7a1a;padding-bottom:8px}}
table{{border-collapse:collapse;width:100%;font-size:12px;margin:12px 0}}
td,th{{border:1px solid #bbb;padding:6px;text-align:left}}
.badge{{display:inline-block;padding:4px 14px;border-radius:6px;font-weight:700;
background:{'#d1fae5' if m['verdict']=='PASS' else '#fef3c7' if m['verdict'] in ('REWORK','HOLD') else '#fee2e2'}}}
.note{{background:#fff7ed;border:1px solid #fdba74;padding:10px;border-radius:8px;font-size:12px}}
svg{{max-width:100%}}</style></head><body>
<h1>WeldMate Humanoid AI — Quality Report</h1>
<p>Episode <b>{ep['meta']['ep_id']}</b> · seed {ep['meta']['seed']} · pipeline v{PIPELINE_VERSION}
 · <span class="badge">{m['verdict']}{' ' + str(m['score']) if m['score'] is not None else ''}</span></p>
<p class="note"><b>SIMULATED RESULT.</b> {HARD_LIMITS_MSG} This document is not a certified
weld inspection and must not be used for production acceptance.</p>
<h2>Metrics</h2><table><tr><th>Path deviation RMS</th><td>{m['dev_rms']} mm</td>
<th>Safety events</th><td>{m['safety_events']}</td></tr>
<tr><th>Defects detected / true</th><td>{m['defects_detected']} / {m['defects_true']}</td>
<th>Cycle time</th><td>{m['cycle_s']} s</td></tr>
<tr><th>Arc-on time</th><td>{m['arc_s']} s</td><th>Peak pool temp</th><td>{m['peak_c']} °C</td></tr>
<tr><th>Arc energy</th><td>{m['energy_kj']} kJ</td><th>Limit clips</th><td>{m['clips']}</td></tr></table>
<h2>Recommendations</h2><ul>{recs}</ul>
<h2>Defects</h2><table><tr><th>ID</th><th>Type</th><th>Location</th><th>Severity</th>
<th>Inspection</th><th>Evidence</th></tr>{drows}</table>
<h2>Event log</h2><table><tr><th>t</th><th>Class</th><th>Event</th><th>Action</th></tr>{erows}</table>
<h2>Telemetry</h2>{''.join(charts)}
<p style="color:#666;font-size:11px">Audit head: {ep['audit'][-1]['hash'][:32]}… ·
Generated locally, offline. Roles: viewer / analyst / approver / admin.</p></body></html>"""


# ----------------------------------------------------------------------------
# Canvas player (self-contained HTML/JS, injected via components.html)
# ----------------------------------------------------------------------------
CANVAS_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:#070b10;overflow:hidden;height:100%}
canvas{display:block;width:100%;height:100%;cursor:crosshair;outline:none}
</style></head><body><canvas id="cv" tabindex="0"></canvas><script>
const P=__PAYLOAD__;
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
const off=document.createElement('canvas'),octx=off.getContext('2d');
const C={bg:'#070b10',line:'#1f2c3b',text:'#e8eef5',muted:'#8fa1b3',amber:'#ffb020',
molten:'#ff7a1a',arc:'#6fd6ff',cyan:'#22d3ee',green:'#34d399',red:'#fb4d6d',
magenta:'#e879f9',violet:'#a78bfa'};
const DC={BT:{c:C.red,n:'Burn-through'},LF:{c:C.amber,n:'Lack of fusion'},
OS:{c:C.magenta,n:'Off-seam'},UC:{c:C.molten,n:'Undercut'},PO:{c:C.violet,n:'Porosity'},
SP:{c:C.muted,n:'Spatter'}};
const PHN=['APPROACH','ARC START','WELDING','CRATER FILL','INSPECTION','COMPLETE'];
const PHC=[C.muted,C.amber,C.molten,C.violet,C.cyan,C.green];
const W=360,H=230,TK=P.ticks,DUR=P.meta.duration;
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
const S={t:Math.min(P.meta.start_t||0,DUR),playing:true,speed:P.meta.playback||1,
zoom:1,panX:0,panY:0,ov:{path:true,heat:true,zone:true,tags:true,orcl:false},
sound:true,armed:false,hover:null,drag:null,scrub:false,wasPlaying:true,
fired:new Set(),pinned:null,carX:180,toasts:[],acc:0,accS:0,mx:0,my:0,buttons:[]};
let cw=800,ch=600,dpr=1,view={ox:0,oy:0,s:2},last=0,dirty=true;
let AC=null,master=null,arcGain=null,servoGain=null,servoOsc=null,noiseBuf=null;
// seeded rng for particles
let rs=P.meta.seed*2654435761>>>0;
function rnd(){rs^=rs<<13;rs^=rs>>>17;rs^=rs<<5;rs>>>=0;return rs/4294967296;}
// precompute bead segments + ripples
const segs=[];for(const k of TK){if((k.ph===2||k.ph===3)&&k.s>0.01)
segs.push({x:k.x,y:k.y,s:k.s,td:k.t,peak:k.T});}
const L=P.scene.path.length?TK.filter(k=>k.ph===2).slice(-1)[0]:null;
const LEN=Math.max(1,(L?L.s:240));
const ripples=[];{let next=2.5;for(let i=1;i<segs.length;i++){const a=segs[i-1],b=segs[i];
if(b.s>=next){const ang=Math.atan2(b.y-a.y,b.x-a.x);ripples.push({x:b.x,y:b.y,a:ang,td:b.t});next+=2.5;}}}
const sparks=[],smoke=[],dust=[];
for(let i=0;i<(reduceMotion?8:26);i++)dust.push({x:rnd()*W,y:rnd()*H,
vx:-1.5-rnd(),vy:-2-rnd()*1.5,al:.04+rnd()*.07,ph:rnd()*6.28});
function idxAt(t){let lo=0,hi=TK.length-1;while(lo<hi){const m=(lo+hi+1)>>1;
if(TK[m].t<=t)lo=m;else hi=m-1;}return lo;}
function interp(t){const i=idxAt(t),a=TK[i],b=TK[Math.min(i+1,TK.length-1)];
const f=b.t>a.t?Math.min(1,(t-a.t)/(b.t-a.t)):0;const o={};
for(const k of['x','y','v','a','w','T','s','sc'])o[k]=a[k]+(b[k]-a[k])*f;
o.ph=a.ph;o.t=t;return o;}
function pathAt(s){const p=P.scene.path;let acc=0;
for(let i=1;i<p.length;i++){const d=Math.hypot(p[i][0]-p[i-1][0],p[i][1]-p[i-1][1])*3;
if(acc+d>=s){const f=(s-acc)/(d||1);return[p[i-1][0]+(p[i][0]-p[i-1][0])*f,
p[i-1][1]+(p[i][1]-p[i-1][1])*f];}acc+=d;}return p[p.length-1];}
function resize(){const r=cv.getBoundingClientRect();dpr=Math.min(2,devicePixelRatio||1);
cw=Math.max(320,r.width);ch=Math.max(300,r.height);
cv.width=cw*dpr;cv.height=ch*dpr;off.width=cw*dpr;off.height=ch*dpr;fit();dirty=true;}
function fit(){const s0=Math.min((cw-30)/W,(ch-116)/H);
view={ox:(cw-W*s0)/2,oy:(ch-92-H*s0)/2+30,s:s0};}
function sx(x){return view.ox+S.panX+x*view.s*S.zoom;}
function sy(y){return view.oy+S.panY+y*view.s*S.zoom;}
function toWorld(mx,my){return[(mx-view.ox-S.panX)/(view.s*S.zoom),
(my-view.oy-S.panY)/(view.s*S.zoom)];}
function world(c){c.setTransform(dpr,0,0,dpr,0,0);
c.translate(view.ox+S.panX,view.oy+S.panY);c.scale(view.s*S.zoom,view.s*S.zoom);}
function poly(c,p){c.beginPath();c.moveTo(p[0][0],p[0][1]);
for(let i=1;i<p.length;i++)c.lineTo(p[i][0],p[i][1]);c.closePath();}
function rr(c,x,y,w,h,r){c.beginPath();c.moveTo(x+r,y);c.arcTo(x+w,y,x+w,y+h,r);
c.arcTo(x+w,y+h,x,y+h,r);c.arcTo(x,y+h,x,y,r);c.arcTo(x,y,x+w,y,r);c.closePath();}
// ---------- static layer ----------
function bake(){const c=octx;c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,cw,ch);
const bg=c.createLinearGradient(0,0,0,ch);bg.addColorStop(0,'#0a1017');bg.addColorStop(1,'#070b10');
c.fillStyle=bg;c.fillRect(0,0,cw,ch);world(c);
// floor grid
c.lineWidth=.25;for(let x=0;x<=W;x+=20){c.strokeStyle=x%100?'#121b26':'#1a2634';
c.beginPath();c.moveTo(x,0);c.lineTo(x,H);c.stroke();}
for(let y=0;y<=H;y+=20){c.strokeStyle=y%100?'#121b26':'#1a2634';
c.beginPath();c.moveTo(0,y);c.lineTo(W,y);c.stroke();}
// hazard border
c.save();c.globalAlpha=.3;for(let x=6;x<W-6;x+=10){c.fillStyle=(x/10)%2?C.amber:'#0c0f13';
c.fillRect(x,2,6,2.4);c.fillRect(x,H-4.4,6,2.4);}c.restore();
// gantry rail
c.fillStyle='#141d28';rr(c,58,10,244,9,2);c.fill();c.strokeStyle='#26344a';c.lineWidth=.5;c.stroke();
c.fillStyle='#2c3c52';for(let x=66;x<300;x+=16){c.beginPath();c.arc(x,14.5,.9,0,7);c.fill();}
if(S.ov.tags){c.fillStyle=C.muted;c.font='4px Consolas,monospace';c.fillText('WM-7 HUMANOID GANTRY',60,8);}
// plates
for(const p of P.scene.plates){c.save();c.translate(0,2.1);poly(c,p.poly);
c.fillStyle='rgba(3,5,8,.85)';c.fill();c.restore();
poly(c,p.poly);const ys=p.poly.map(q=>q[1]);
const g=c.createLinearGradient(0,Math.min(...ys),0,Math.max(...ys));
if(p.kind==='web'){g.addColorStop(0,'#7b8ea1');g.addColorStop(.5,P.scene.material.c1);
g.addColorStop(1,'#2c3947');}else{g.addColorStop(0,P.scene.material.c1);g.addColorStop(1,P.scene.material.c2);}
c.fillStyle=g;c.fill();c.strokeStyle='rgba(210,228,244,.35)';c.lineWidth=.4;c.stroke();
c.save();poly(c,p.poly);c.clip();c.globalAlpha=.06;c.strokeStyle='#dfe9f2';c.lineWidth=.22;
for(let y=Math.min(...ys);y<Math.max(...ys);y+=2.2){c.beginPath();
c.moveTo(30,y);c.lineTo(330,y);c.stroke();}c.restore();
if(p.kind==='top'){c.strokeStyle='rgba(0,0,0,.5)';c.lineWidth=1.2;c.beginPath();
c.moveTo(p.poly[3][0],p.poly[3][1]+.6);c.lineTo(p.poly[2][0],p.poly[2][1]+.6);c.stroke();}
if(p.kind==='web'){c.strokeStyle='rgba(235,245,255,.5)';c.lineWidth=.5;c.beginPath();
c.moveTo(p.poly[0][0],p.poly[0][1]);c.lineTo(p.poly[1][0],p.poly[1][1]);c.stroke();}
if(S.ov.tags){const cx=p.poly.reduce((a,q)=>a+q[0],0)/p.poly.length,
cy=p.poly.reduce((a,q)=>a+q[1],0)/p.poly.length;
c.fillStyle='rgba(232,238,245,.55)';c.font='4.2px Consolas,monospace';
c.textAlign='center';c.fillText(p.label,cx,p.kind==='web'?cy+1.4:cy);c.textAlign='left';}}
// gap slot
if(P.scene.slot){const s=P.scene.slot;c.fillStyle='#04060a';
c.fillRect(s.x0,s.y0,s.x1-s.x0,Math.max(.5,s.y1-s.y0));
if(P.scene.gap>1.8){c.fillStyle=C.amber;c.globalAlpha=.5;
for(let x=s.x0+8;x<s.x1-8;x+=18)c.fillRect(x,(s.y0+s.y1)/2-.4,4,.8);c.globalAlpha=1;}}
// clamps
for(const[clx,cly]of P.scene.clamps){c.fillStyle='#20303f';rr(c,clx-5,cly-3.4,10,6.8,1.4);c.fill();
c.fillStyle=C.amber;rr(c,clx-3.4,cly-2,6.8,4,1);c.fill();
c.fillStyle='#101720';c.beginPath();c.arc(clx,cly,1.1,0,7);c.fill();}
// exclusion zone + operator
const[wx,wy]=P.scene.worker,zr=P.scene.zone;
if(S.ov.zone){c.save();c.beginPath();c.arc(wx,wy,zr,0,7);c.clip();
c.fillStyle='rgba(251,77,109,.07)';c.fillRect(wx-zr,wy-zr,zr*2,zr*2);
c.strokeStyle='rgba(251,77,109,.22)';c.lineWidth=.5;
for(let i=-zr*2;i<zr*2;i+=5){c.beginPath();c.moveTo(wx+i,wy-zr);c.lineTo(wx+i+zr*2,wy+zr);c.stroke();}
c.restore();c.setLineDash([3,2.2]);c.strokeStyle='rgba(251,77,109,.6)';c.lineWidth=.7;
c.beginPath();c.arc(wx,wy,zr,0,7);c.stroke();c.setLineDash([]);
if(S.ov.tags){c.fillStyle='rgba(251,77,109,.8)';c.font='3.8px Consolas,monospace';
c.textAlign='center';c.fillText('OPERATOR EXCLUSION ZONE',wx,wy-zr-2);c.textAlign='left';}}
c.fillStyle='rgba(0,0,0,.4)';c.beginPath();c.ellipse(wx+1,wy+2,7.5,5,0,0,7);c.fill();
c.fillStyle='#3d4c5c';c.beginPath();c.ellipse(wx,wy,7,4.6,0,0,7);c.fill();
c.fillStyle='#a3e635';c.fillRect(wx-5.5,wy-1.2,11,1.1);c.fillRect(wx-5.5,wy+1,11,1.1);
c.fillStyle=C.amber;c.beginPath();c.arc(wx,wy,3.1,0,7);c.fill();
c.fillStyle='#7a5210';c.beginPath();c.arc(wx,wy,1.2,0,7);c.fill();
if(S.ov.tags){c.fillStyle='rgba(163,230,53,.85)';c.font='3.6px Consolas,monospace';
c.textAlign='center';c.fillText('OPERATOR',wx,wy+9);c.textAlign='left';}
c.restore();dirty=false;}
// ---------- audio (synthesized, tied to visible events) ----------
function initAudio(){if(AC)return;try{AC=new(window.AudioContext||window.webkitAudioContext)();
master=AC.createGain();master.gain.value=S.sound?0.8:0;master.connect(AC.destination);
noiseBuf=AC.createBuffer(1,AC.sampleRate*1.5,AC.sampleRate);
const d=noiseBuf.getChannelData(0);for(let i=0;i<d.length;i++)d[i]=Math.random()*2-1;
const src=AC.createBufferSource();src.buffer=noiseBuf;src.loop=true;
const bp=AC.createBiquadFilter();bp.type='bandpass';bp.frequency.value=1700;bp.Q.value=.9;
arcGain=AC.createGain();arcGain.gain.value=0;
src.connect(bp);bp.connect(arcGain);arcGain.connect(master);src.start();
servoOsc=AC.createOscillator();servoOsc.type='triangle';servoOsc.frequency.value=85;
servoGain=AC.createGain();servoGain.gain.value=0;
const lp=AC.createBiquadFilter();lp.type='lowpass';lp.frequency.value=320;
servoOsc.connect(lp);lp.connect(servoGain);servoGain.connect(master);servoOsc.start();
S.armed=true;}catch(e){S.armed=false;}}
function blip(f,dur,vol,type){if(!AC||!S.sound)return;const o=AC.createOscillator(),g=AC.createGain();
o.type=type||'sine';o.frequency.value=f;g.gain.setValueAtTime(vol,AC.currentTime);
g.gain.exponentialRampToValueAtTime(.0001,AC.currentTime+dur);
o.connect(g);g.connect(master);o.start();o.stop(AC.currentTime+dur);}
function ping(){blip(1320,.2,.12);blip(1980,.14,.05);}
function chime(good){if(good){blip(660,.3,.12);setTimeout(()=>blip(880,.4,.12),140);}
else{blip(220,.5,.14,'square');setTimeout(()=>blip(165,.5,.12,'square'),180);}}
function alarm(){blip(210,.18,.13,'square');setTimeout(()=>blip(210,.18,.13,'square'),240);}
function crackle(){if(!AC||!S.sound)return;const s=AC.createBufferSource();s.buffer=noiseBuf;
s.playbackRate.value=1.5+Math.random();const hp=AC.createBiquadFilter();hp.type='highpass';
hp.frequency.value=3200;const g=AC.createGain();g.gain.setValueAtTime(.09,AC.currentTime);
g.gain.exponentialRampToValueAtTime(.0001,AC.currentTime+.04);
s.connect(hp);hp.connect(g);g.connect(master);
s.start(AC.currentTime,Math.random()*1.2,.05);}
// ---------- update ----------
function seek(t){S.t=Math.max(0,Math.min(DUR,t));
for(const e of P.events)if(e.t>S.t)S.fired.delete(e.t+e.msg);
sparks.length=0;smoke.length=0;S.toasts=[];const st=interp(S.t);S.carX=Math.max(72,Math.min(292,st.x));}
function update(dt){if(S.playing&&!S.scrub){S.t=Math.min(DUR,S.t+dt*S.speed);}
const st=interp(S.t);
const aborted=P.meta.abort_t!=null&&S.t>=P.meta.abort_t;
const arcOn=!aborted&&!P.meta.hold&&st.ph>=1&&st.ph<=3&&st.a>5;
// events crossed
for(const e of P.events){const key=e.t+e.msg;
if(e.t<=S.t&&!S.fired.has(key)){S.fired.add(key);
if(['zone','slip','limit','operator'].includes(e.cls)){
S.toasts.push({msg:e.msg,until:S.t+3,c:e.cls==='zone'||e.cls==='operator'?C.red:C.magenta});
if(e.cls==='zone'||e.cls==='operator')alarm();else ping();}
if(e.cls==='inspect'&&e.msg.startsWith('D'))ping();
if(e.msg.startsWith('Episode complete'))chime(P.meta.verdict==='PASS');}}
S.toasts=S.toasts.filter(x=>x.until>S.t);
// carriage follow
const target=Math.max(72,Math.min(292,st.x));
S.carX+=Math.abs(target-S.carX)>60?(target-S.carX):(target-S.carX)*(1-Math.exp(-dt*6));
// particles
const inten=arcOn?st.a/240:0;
if(arcOn&&S.playing&&!reduceMotion){S.acc+=dt*inten*150;
while(S.acc>1&&sparks.length<220){S.acc--;const a=rnd()*6.28,sp=30+rnd()*130;
sparks.push({x:st.x,y:st.y,vx:Math.cos(a)*sp-st.v*.8,vy:Math.sin(a)*sp,
life:.25+rnd()*.45,max:.7});}
S.accS+=dt*5;while(S.accS>1&&smoke.length<40){S.accS--;
smoke.push({x:st.x+(rnd()-.5)*3,y:st.y+(rnd()-.5)*3,vx:-5-rnd()*4,vy:-8-rnd()*5,
r:1.5,life:1.6,max:1.6});}
if(AC&&S.sound&&Math.random()<inten*.5)crackle();}
for(let i=sparks.length-1;i>=0;i--){const p=sparks[i];p.life-=dt;
if(p.life<=0){sparks.splice(i,1);continue;}
p.x+=p.vx*dt;p.y+=p.vy*dt;p.vx*=Math.exp(-dt*3.2);p.vy*=Math.exp(-dt*3.2);}
for(let i=smoke.length-1;i>=0;i--){const p=smoke[i];p.life-=dt;
if(p.life<=0){smoke.splice(i,1);continue;}p.x+=p.vx*dt;p.y+=p.vy*dt;p.r+=dt*3.5;}
for(const p of dust){p.x+=p.vx*dt;p.y+=p.vy*dt;
if(p.x<0)p.x+=W;if(p.y<0)p.y+=H;}
if(AC){const now=AC.currentTime;
arcGain.gain.setTargetAtTime(arcOn?.15*inten*(0.85+0.15*Math.sin(S.t*47)):0,now,.05);
servoGain.gain.setTargetAtTime(Math.min(.05,st.v*.006),now,.08);
servoOsc.frequency.setTargetAtTime(70+st.v*9,now,.1);}
return st;}
// ---------- drawing ----------
function tempColor(T){if(T>1350)return'#fff3c4';if(T>1150)return'#ffd166';
if(T>950)return'#ff9a3d';if(T>750)return'#ff6a2a';if(T>550)return'#c93a20';
if(T>380)return'#7a2c1e';return'#55606c';}
function ik(bx,by,tx,ty){const L1=82,L2=76;const dx=tx-bx,dy=ty-by;
let d=Math.hypot(dx,dy);d=Math.max(10,Math.min(L1+L2-1.5,d));
const a=Math.atan2(dy,dx),arg=Math.max(-1,Math.min(1,(L1*L1+d*d-L2*L2)/(2*L1*d)));
const a1=a-Math.acos(arg);
return{ex:bx+L1*Math.cos(a1),ey:by+L1*Math.sin(a1),
wx:bx+d*Math.cos(a),wy:by+d*Math.sin(a)};}
function drawWorld(st){const c=ctx;world(c);
// ambient ceiling light drift
if(!reduceMotion){const g1=c.createRadialGradient(90+20*Math.sin(S.t*.3),40,5,90,40,150);
g1.addColorStop(0,'rgba(255,176,32,.05)');g1.addColorStop(1,'rgba(255,176,32,0)');
c.fillStyle=g1;c.fillRect(0,0,W,H);
const g2=c.createRadialGradient(290,190+15*Math.sin(S.t*.23+2),5,290,190,140);
g2.addColorStop(0,'rgba(34,211,238,.045)');g2.addColorStop(1,'rgba(34,211,238,0)');
c.fillStyle=g2;c.fillRect(0,0,W,H);}
// mirror sheen
if(P.scene.material.mirror&&!reduceMotion){const bx=((S.t*40)%(W+160))-80;
c.save();for(const p of P.scene.plates){poly(c,p.poly);c.clip();}
const g=c.createLinearGradient(bx-30,0,bx+30,60);
g.addColorStop(0,'rgba(255,255,255,0)');g.addColorStop(.5,'rgba(255,255,255,.13)');
g.addColorStop(1,'rgba(255,255,255,0)');c.fillStyle=g;c.fillRect(bx-40,50,80,150);c.restore();}
// dust
for(const p of dust){c.globalAlpha=p.al*(0.7+0.3*Math.sin(S.t+p.ph));
c.fillStyle='#bfe3f5';c.fillRect(p.x,p.y,.7,.7);}c.globalAlpha=1;
// planned path
if(S.ov.path){c.setLineDash([2.4,2]);c.strokeStyle='rgba(111,214,255,.65)';c.lineWidth=.6;
c.beginPath();const p=P.scene.path;c.moveTo(p[0][0],p[0][1]);
for(let i=1;i<p.length;i++)c.lineTo(p[i][0],p[i][1]);c.stroke();c.setLineDash([]);
c.fillStyle='rgba(111,214,255,.8)';
for(let i=0;i<p.length;i+=10){c.beginPath();c.arc(p[i][0],p[i][1],.7,0,7);c.fill();}}
// zone pulse
const zoneActive=P.events.some(e=>e.cls==='zone'&&S.t>=e.t&&S.t<=e.t+2.5);
if(S.ov.zone&&zoneActive){const[wx,wy]=P.scene.worker;
c.globalAlpha=.25+.2*Math.sin(S.t*10);c.fillStyle=C.red;
c.beginPath();c.arc(wx,wy,P.scene.zone,0,7);c.fill();c.globalAlpha=1;}
// weld bead (cooling colors)
const heat=S.ov.heat;
for(let pass=0;pass<2;pass++){for(const s of segs){if(s.td>S.t)continue;
const age=S.t-s.td,T=24+(s.peak-24)*Math.exp(-age/6);
if(pass===0){if(T<650||!heat)continue;c.globalAlpha=Math.min(.4,(T-650)/1400);
c.strokeStyle='#ff7a1a';c.lineWidth=4.6;c.lineCap='round';
c.beginPath();c.moveTo(s.x,s.y);c.lineTo(s.x+.01,s.y);c.stroke();}
else{c.globalAlpha=1;c.strokeStyle=heat?tempColor(T):'#6b7684';c.lineWidth=2.6;
c.lineCap='round';c.beginPath();c.moveTo(s.x,s.y);c.lineTo(s.x+.01,s.y);c.stroke();}}}
c.globalAlpha=1;
// ripples (weld dimes)
c.lineWidth=.4;for(const r of ripples){if(r.td>S.t)continue;
c.strokeStyle='rgba(20,26,34,.55)';c.beginPath();
c.arc(r.x-Math.cos(r.a)*1.1,r.y-Math.sin(r.a)*1.1,1.5,r.a-1.2,r.a+1.2);c.stroke();}
// spatter
for(const sp of P.scene.spatter){if(sp.td>S.t)continue;c.fillStyle='#4a545f';
c.beginPath();c.arc(sp.x,sp.y,sp.r,0,7);c.fill();}
// burn-through holes
for(const d of P.defects){if(d.kind!=='BT'||d.td>S.t)continue;
const age=S.t-d.td;c.fillStyle='#05070a';c.beginPath();c.ellipse(d.x,d.y,3.2,2.4,0,0,7);c.fill();
c.strokeStyle=tempColor(24+1500*Math.exp(-age/5));c.lineWidth=.9;c.stroke();}
// porosity dots after detection
for(const d of P.defects){if(d.kind!=='PO'||!d.detected||d.tdet>S.t)continue;
c.fillStyle='#20262e';for(let i=0;i<4;i++){c.beginPath();
c.arc(d.x+(i-1.5)*1.1,d.y+((i%2)-.5)*1.2,.45,0,7);c.fill();}}
// inspection scan beam + verified ticks
if(st.ph===4&&st.sc>0&&st.sc<1){const[bx,by]=pathAt(st.sc*LEN);
const g=c.createLinearGradient(bx-8,by,bx+2,by);
g.addColorStop(0,'rgba(34,211,238,0)');g.addColorStop(1,'rgba(34,211,238,.35)');
c.fillStyle=g;c.fillRect(bx-8,by-12,10,24);
c.fillStyle=C.cyan;c.fillRect(bx,by-12,.8,24);
c.strokeStyle='rgba(52,211,153,.7)';c.lineWidth=.5;
for(const s of segs){if(s.s<st.sc*LEN&&s.s%9<1){
const inDef=P.defects.some(d=>d.detected&&s.s>=d.s0&&s.s<=d.s1);
if(!inDef){c.beginPath();c.moveTo(s.x,s.y-2.4);c.lineTo(s.x,s.y-1.4);c.stroke();}}}}
// defect markers
for(const d of P.defects){const show=d.detected?d.tdet<=S.t:(S.ov.orcl&&S.t>=DUR-.1);
if(!show)continue;const col=DC[d.kind].c,age=S.t-d.tdet;
if(d.detected&&age<.6){c.globalAlpha=1-age/.6;c.strokeStyle=col;c.lineWidth=.7;
c.beginPath();c.arc(d.x,d.y,3+age*14,0,7);c.stroke();c.globalAlpha=1;}
c.setLineDash(d.detected?[]:[1.4,1.4]);c.strokeStyle=col;c.lineWidth=.8;
c.beginPath();c.arc(d.x,d.y,3.4,0,7);c.stroke();c.setLineDash([]);
c.fillStyle=col;c.font='bold 3.4px Consolas,monospace';c.textAlign='center';
c.fillText(d.kind,d.x,d.y-4.6);c.textAlign='left';
d._sx=sx(d.x);d._sy=sy(d.y);}
// smoke
for(const p of smoke){c.globalAlpha=.12*(p.life/p.max);c.fillStyle='#9fb4c8';
c.beginPath();c.arc(p.x,p.y,p.r,0,7);c.fill();}c.globalAlpha=1;
// torch position (retract on abort)
let tx=st.x,ty=st.y;
const aborted=P.meta.abort_t!=null&&S.t>=P.meta.abort_t;
if(aborted){const f=Math.min(1,(S.t-P.meta.abort_t)/1);
tx=st.x+(180-st.x)*f;ty=st.y+(26-st.y)*f;}
// arm shadow
c.globalAlpha=.25;c.fillStyle='#000';c.beginPath();c.ellipse(tx+2,ty+3,5,3,0,0,7);c.fill();c.globalAlpha=1;
// humanoid arm IK
const bx=S.carX,by=16,k=ik(bx,by,tx,ty);
c.fillStyle='#1b2634';rr(c,bx-11,8,22,12,2.5);c.fill();
c.strokeStyle='#31445c';c.lineWidth=.5;c.stroke();
c.fillStyle=C.amber;rr(c,bx-7,10.5,14,2,1);c.fill();
c.fillStyle='#0e151d';c.beginPath();c.arc(bx,16,3.6,0,7);c.fill();
c.strokeStyle='#3a4d63';c.lineWidth=.6;c.stroke();
function link(x0,y0,x1,y1,w,col){c.strokeStyle=col;c.lineWidth=w;c.lineCap='round';
c.beginPath();c.moveTo(x0,y0);c.lineTo(x1,y1);c.stroke();}
link(bx+1.5,by+1.5,k.ex+1.5,k.ey+1.5,6.4,'rgba(0,0,0,.3)');
link(k.ex+1.5,k.ey+1.5,k.wx+1.5,k.wy+1.5,5,'rgba(0,0,0,.3)');
link(bx,by,k.ex,k.ey,6.4,'#3c4f63');link(bx,by,k.ex,k.ey,4.6,'#55697f');
link(k.ex,k.ey,k.wx,k.wy,5,'#33455a');link(k.ex,k.ey,k.wx,k.wy,3.4,'#4b6076');
c.strokeStyle='rgba(255,176,32,.8)';c.lineWidth=.8;
c.beginPath();c.moveTo(k.ex+(k.wx-k.ex)*.6,k.ey+(k.wy-k.ey)*.6);
c.lineTo(k.wx,k.wy);c.stroke();
for(const[jx,jy,jr]of[[bx,by,3],[k.ex,k.ey,2.6],[k.wx,k.wy,2]]){
c.fillStyle='#141d28';c.beginPath();c.arc(jx,jy,jr,0,7);c.fill();
c.strokeStyle='#5b7188';c.lineWidth=.5;c.stroke();
c.fillStyle=C.amber;c.beginPath();c.arc(jx,jy,.7,0,7);c.fill();}
// cable
c.strokeStyle='rgba(120,140,160,.5)';c.lineWidth=1;
c.beginPath();c.moveTo(bx+8,12);
c.quadraticCurveTo((bx+k.wx)/2+14,Math.max(by,k.wy)/2+22,k.wx,k.wy-3);c.stroke();
// torch head
c.fillStyle='#8a7466';c.beginPath();c.arc(tx,ty,4.2,0,7);c.fill();
c.fillStyle='#c98a4b';c.beginPath();c.arc(tx,ty,2.1,0,7);c.fill();
c.strokeStyle='#e8d9c8';c.lineWidth=.7;c.beginPath();c.moveTo(tx,ty);c.lineTo(tx,ty+1.6);c.stroke();
// arc bloom + light cast
const arcOn=!aborted&&!P.meta.hold&&st.ph>=1&&st.ph<=3&&st.a>5;
if(arcOn){const fl=.8+.1*(Math.sin(S.t*47)+Math.sin(S.t*89+1.7)),R=16*fl*(st.a/240+.4);
const cast=c.createRadialGradient(tx,ty,2,tx,ty,55);
cast.addColorStop(0,'rgba(255,150,50,.14)');cast.addColorStop(1,'rgba(255,150,50,0)');
c.fillStyle=cast;c.fillRect(tx-55,ty-55,110,110);
const g=c.createRadialGradient(tx,ty,0,tx,ty,R);
g.addColorStop(0,'rgba(255,255,255,.95)');g.addColorStop(.25,'rgba(160,225,255,.8)');
g.addColorStop(.6,'rgba(255,150,40,.35)');g.addColorStop(1,'rgba(255,120,20,0)');
c.fillStyle=g;c.beginPath();c.arc(tx,ty,R,0,7);c.fill();
c.fillStyle='#fff';c.beginPath();c.arc(tx,ty,1.4*fl,0,7);c.fill();}
// sparks
for(const p of sparks){const f=p.life/p.max;
c.strokeStyle=f>.6?'#fff6d8':(f>.3?'#ffb020':'#ff5c1a');c.globalAlpha=f;
c.lineWidth=.55;c.beginPath();c.moveTo(p.x,p.y);
c.lineTo(p.x-p.vx*.02,p.y-p.vy*.02);c.stroke();}c.globalAlpha=1;
// hover marker
if(S.hover){c.strokeStyle='rgba(232,238,245,.7)';c.lineWidth=.4;
c.beginPath();c.arc(S.hover.x,S.hover.y,2.6,0,7);c.stroke();}
c.setTransform(dpr,0,0,dpr,0,0);}
function gauge(x,y,w,label,val,frac,col,unit){const c=ctx;
c.fillStyle='rgba(13,20,28,.88)';rr(c,x,y,w,34,6);c.fill();
c.strokeStyle=C.line;c.lineWidth=1;c.stroke();
c.fillStyle=C.muted;c.font='8px Consolas,monospace';c.fillText(label,x+8,y+11);
c.fillStyle=col;c.font='bold 12px Consolas,monospace';c.fillText(val,x+8,y+24);
c.fillStyle=C.muted;c.font='7px Consolas,monospace';
c.fillText(unit,x+8+c.measureText(val).width+14,y+24);
c.fillStyle=C.line;rr(c,x+w-10,y+6,4,22,2);c.fill();
c.fillStyle=col;const hh=22*Math.max(0,Math.min(1,frac));rr(c,x+w-10,y+6+22-hh,4,hh,2);c.fill();}
function drawHUD(st){const c=ctx;S.buttons=[];
const aborted=P.meta.abort_t!=null&&S.t>=P.meta.abort_t;
// phase chip
const phName=aborted?'E-STOP':(P.meta.hold&&S.t>=DUR-.05?'HOLD':PHN[st.ph]);
const phCol=aborted?C.red:(P.meta.hold?C.amber:PHC[st.ph]);
c.fillStyle='rgba(13,20,28,.9)';rr(c,12,10,190,34,8);c.fill();
c.strokeStyle=C.line;c.stroke();
c.fillStyle=phCol;c.beginPath();c.arc(26,27,4+(st.ph===2?Math.sin(S.t*8)*1.2:0),0,7);c.fill();
c.fillStyle=C.text;c.font='bold 12px Consolas,monospace';c.fillText(phName,38,24);
c.fillStyle=C.muted;c.font='8px Consolas,monospace';
c.fillText(P.meta.ep_id+' · seed '+P.meta.seed+' · '+(S.t/DUR*100).toFixed(0)+'%',38,36);
// gauges
const compact=cw<860,gw=compact?86:104,gx=compact?12:212,gy=compact?50:10;
gauge(gx,gy,gw,'TRAVEL',st.v.toFixed(1),st.v/14,C.green,'mm/s');
gauge(gx+gw+6,gy,gw,'CURRENT',st.a.toFixed(0),st.a/260,C.amber,'A');
gauge(gx+(gw+6)*2,gy,gw,'VOLTAGE',st.w.toFixed(1),st.w/32,C.arc,'V');
gauge(gx+(gw+6)*3,gy,gw,'POOL',st.T.toFixed(0),st.T/2400,C.molten,'°C');
// buttons top-right
function btn(id,x,y,w,label,active){const hov=S.mx>=x&&S.mx<=x+w&&S.my>=y&&S.my<=y+22;
c.fillStyle=active?'rgba(255,176,32,.14)':(hov?'#182432':'#121a24');
rr(c,x,y,w,22,6);c.fill();
c.strokeStyle=active?C.amber:(hov?'#3a4d63':C.line);c.lineWidth=1;c.stroke();
c.fillStyle=active?C.amber:C.text;c.font='bold 9px Consolas,monospace';
c.textAlign='center';c.fillText(label,x+w/2,y+14);c.textAlign='left';
S.buttons.push({id,x,y,w,h:22});}
const bw=34,gap=5;let bx=cw-12-(bw*4+gap*3);
btn('play',bx,10,bw,S.playing?'❚❚':'▶',false);
btn('restart',bx+bw+gap,10,bw,'↺',false);
btn('speed',bx+(bw+gap)*2,10,bw,S.speed+'×',S.speed!==1);
btn('sound',bx+(bw+gap)*3,10,bw,S.sound?(S.armed?'SND':'SND?'):'MUTE',S.sound);
const chips=[['path','PATH'],['heat','HEAT'],['zone','ZONE'],['tags','TAGS'],['orcl','ORCL']];
let cx2=cw-12-(40*5+4*4);
for(const[id,lab]of chips){btn('ov_'+id,cx2,37,40,lab,S.ov[id]);cx2+=44;}
if(S.sound&&!S.armed){c.fillStyle=C.muted;c.font='8px Consolas,monospace';
c.textAlign='right';c.fillText('audio arms on first click',cw-12,70);c.textAlign='left';}
// hints + watermark
c.fillStyle='rgba(143,161,179,.6)';c.font='8px Consolas,monospace';
c.fillText('wheel zoom · drag pan · double-click reset · space play/pause',12,ch-44);
c.textAlign='right';c.fillStyle='rgba(255,176,32,.55)';c.font='bold 8px Consolas,monospace';
c.fillText('SIMULATED · NOT FOR PRODUCTION · v'+P.meta.version,cw-12,ch-44);c.textAlign='left';
// timeline
const tl={x:12,y:ch-32,w:cw-24,h:14};S.tl=tl;
c.fillStyle='#0d141c';rr(c,tl.x,tl.y,tl.w,tl.h,7);c.fill();
c.strokeStyle=C.line;c.stroke();
c.fillStyle='rgba(255,122,26,.25)';
rr(c,tl.x,tl.y,tl.w*(S.t/DUR),tl.h,7);c.fill();
for(const d of P.defects){if(!d.detected&&!S.ov.orcl)continue;
c.fillStyle=DC[d.kind].c+'88';
c.fillRect(tl.x+tl.w*(d.t0/DUR),tl.y+tl.h-3,Math.max(2,tl.w*((d.t1-d.t0)/DUR)),3);}
for(const e of P.events){const col=e.cls==='zone'||e.cls==='operator'?C.red:
e.cls==='slip'?C.magenta:e.cls==='inspect'?C.cyan:e.cls==='limit'?C.amber:'#3a4d63';
c.fillStyle=col;c.fillRect(tl.x+tl.w*(e.t/DUR)-1,tl.y+2,2,4);}
if(P.meta.abort_t!=null){c.fillStyle=C.red;
c.fillRect(tl.x+tl.w*(P.meta.abort_t/DUR)-1.5,tl.y,3,tl.h);}
const px=tl.x+tl.w*(S.t/DUR);
c.fillStyle=C.amber;c.beginPath();c.moveTo(px-4,tl.y-3);c.lineTo(px+4,tl.y-3);
c.lineTo(px,tl.y+3);c.closePath();c.fill();
c.fillRect(px-.8,tl.y,1.6,tl.h);
c.fillStyle=C.muted;c.font='8px Consolas,monospace';
c.fillText('0s',tl.x,tl.y-5);c.textAlign='right';
c.fillText(DUR.toFixed(1)+'s',tl.x+tl.w,tl.y-5);c.textAlign='left';
// toasts
let ty2=compact?92:52;
for(const t of S.toasts){c.font='bold 10px Consolas,monospace';
const w2=c.measureText(t.msg).width+24;
c.fillStyle='rgba(13,20,28,.92)';rr(c,cw/2-w2/2,ty2,w2,22,6);c.fill();
c.strokeStyle=t.c;c.stroke();c.fillStyle=t.c;c.textAlign='center';
c.fillText(t.msg,cw/2,ty2+15);c.textAlign='left';ty2+=27;}
// banners
if(P.meta.hold&&S.t>=DUR-.1){const al=.7+.3*Math.sin(S.t*6);
c.fillStyle='rgba(255,176,32,'+(.12*al)+')';rr(c,cw/2-215,86,430,40,8);c.fill();
c.strokeStyle=C.amber;c.lineWidth=1.5;c.stroke();
c.fillStyle=C.amber;c.font='bold 13px Consolas,monospace';c.textAlign='center';
c.fillText('⚠ HUMAN AUTHORIZATION REQUIRED',cw/2,103);
c.font='9px Consolas,monospace';c.fillStyle=C.text;
c.fillText('Safety-critical scenario — tick "Authorize safety-critical run" in Mission Control',cw/2,118);
c.textAlign='left';}
if(aborted){const al=.5+.5*Math.sin(S.t*8);
c.strokeStyle='rgba(251,77,109,'+(.5*al)+')';c.lineWidth=6;c.strokeRect(3,3,cw-6,ch-6);
c.fillStyle='rgba(251,77,109,.14)';rr(c,cw/2-160,86,320,36,8);c.fill();
c.strokeStyle=C.red;c.lineWidth=1.5;c.stroke();
c.fillStyle=C.red;c.font='bold 14px Consolas,monospace';c.textAlign='center';
c.fillText('⛔ EMERGENCY STOP — OPERATOR',cw/2,103);
c.font='9px Consolas,monospace';c.fillStyle=C.text;
c.fillText('Arc off · arm retracted · reset cell in Mission Control to resume',cw/2,116);
c.textAlign='left';}
// verdict stamp
if(!P.meta.hold&&P.meta.abort_t==null&&S.t>=DUR-.05){
const age=Math.min(1,(S.t-(DUR-.05))/.35+ (S.playing?0:1));
const sc2=1.5-.5*Math.min(1,age*3);
const tone=P.meta.verdict==='PASS'?C.green:P.meta.verdict==='REWORK'?C.amber:C.red;
c.save();c.translate(cw-150,compact?150:120);c.rotate(-.12);c.scale(sc2,sc2);
c.globalAlpha=.92;c.strokeStyle=tone;c.lineWidth=3;rr(c,-80,-32,160,64,8);c.stroke();
c.lineWidth=1;rr(c,-74,-26,148,52,6);c.stroke();
c.fillStyle=tone;c.font='bold 24px Consolas,monospace';c.textAlign='center';
c.fillText(P.meta.verdict,0,-2);
c.font='bold 11px Consolas,monospace';
c.fillText('SCORE '+(P.meta.score!=null?P.meta.score:'--')+' / 100',0,15);
c.font='7px Consolas,monospace';c.fillStyle=C.muted;
c.fillText('SIMULATED VERIFICATION',0,26);c.restore();c.globalAlpha=1;c.textAlign='left';}
// hover tooltip
if(S.hover&&!S.drag&&!S.scrub){const h=S.hover,lines=h.lines;
c.font='9px Consolas,monospace';
const w2=Math.max(...lines.map(l=>c.measureText(l).width))+18;
let hx=Math.min(S.mx+14,cw-w2-8),hy=Math.max(80,S.my-14-lines.length*13);
c.fillStyle='rgba(13,20,28,.94)';rr(c,hx,hy,w2,lines.length*13+12,6);c.fill();
c.strokeStyle=h.c||C.line;c.stroke();
lines.forEach((l,i)=>{c.fillStyle=i===0?(h.c||C.text):C.muted;
c.fillText(l,hx+9,hy+16+i*13);});}
// pinned defect card
if(S.pinned){const d=S.pinned,col=DC[d.kind].c,x=cw-262,y=compact?190:150;
c.fillStyle='rgba(13,20,28,.96)';rr(c,x,y,250,128,8);c.fill();
c.strokeStyle=col;c.lineWidth=1.5;c.stroke();
c.fillStyle=col;c.font='bold 12px Consolas,monospace';
c.fillText(d.id+' · '+d.name,x+12,y+20);
c.fillStyle=C.text;c.font='9px Consolas,monospace';
c.fillText('severity '+d.severity.toFixed(2)+' · confidence '+(d.conf*100).toFixed(0)+'%',x+12,y+36);
c.fillText(d.detected?'DETECTED by inspection':'MISSED (oracle only)',x+12,y+50);
c.fillStyle=C.muted;c.font='8px Consolas,monospace';
const words=d.evidence.split(' ');let line='',ly=y+66;
for(const w3 of words){if(c.measureText(line+w3).width>222){c.fillText(line,x+12,ly);ly+=11;line='';}
line+=w3+' ';}c.fillText(line,x+12,ly);
c.fillStyle=col;c.font='bold 11px Consolas,monospace';c.fillText('✕',x+232,y+18);
S.buttons.push({id:'close_pin',x:x+224,y:y+4,w:22,h:20});}}
function render(st){if(dirty)bake();
ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,cw,ch);
ctx.drawImage(off,0,0,cw,ch);drawWorld(st);drawHUD(st);}
function frame(ts){const dt=Math.min(.05,(ts-last)/1000||.016);last=ts;
const st=update(dt);render(st);requestAnimationFrame(frame);}
// ---------- input ----------
function hitBtn(mx,my){for(const b of S.buttons)
if(mx>=b.x&&mx<=b.x+b.w&&my>=b.y&&my<=b.y+b.h)return b.id;return null;}
function doBtn(id){if(id==='play')S.playing=!S.playing;
else if(id==='restart'){seek(0);S.playing=true;}
else if(id==='speed'){const sp=[0.5,1,2,4];S.speed=sp[(sp.indexOf(S.speed)+1)%sp.length];}
else if(id==='sound'){S.sound=!S.sound;if(AC)master.gain.setTargetAtTime(S.sound?.8:0,AC.currentTime,.05);}
else if(id==='close_pin')S.pinned=null;
else if(id.startsWith('ov_')){const k=id.slice(3);S.ov[k]=!S.ov[k];
if(k==='tags'||k==='zone')dirty=true;}}
cv.addEventListener('pointerdown',e=>{cv.focus();
if(!S.armed&&S.sound)initAudio();if(AC&&AC.state==='suspended')AC.resume();
const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
S.mx=mx;S.my=my;cv.setPointerCapture(e.pointerId);
const b=hitBtn(mx,my);if(b){doBtn(b);return;}
const tl=S.tl;
if(tl&&my>=tl.y-6&&my<=tl.y+tl.h+6&&mx>=tl.x&&mx<=tl.x+tl.w){
S.scrub=true;S.wasPlaying=S.playing;S.playing=false;
seek((mx-tl.x)/tl.w*DUR);return;}
for(const d of P.defects){if(d._sx!=null&&Math.hypot(mx-d._sx,my-d._sy)<12){
S.pinned=d;return;}}
S.drag={mx,my,px:S.panX,py:S.panY};});
cv.addEventListener('pointermove',e=>{const r=cv.getBoundingClientRect(),
mx=e.clientX-r.left,my=e.clientY-r.top;S.mx=mx;S.my=my;
if(S.scrub){const tl=S.tl;seek((mx-tl.x)/tl.w*DUR);return;}
if(S.drag){S.panX=S.drag.px+(mx-S.drag.mx);S.panY=S.drag.py+(my-S.drag.my);dirty=true;return;}
// hover: defects first, then bead
S.hover=null;const[wx,wy]=toWorld(mx,my);
for(const d of P.defects){const show=d.detected?d.tdet<=S.t:S.ov.orcl;
if(show&&Math.hypot(wx-d.x,wy-d.y)<4){S.hover={x:d.x,y:d.y,c:DC[d.kind].c,
lines:[d.id+' '+d.name,'severity '+d.severity.toFixed(2)+' · click for evidence']};return;}}
let best=null,bd=6;
for(const s of segs){if(s.td>S.t)continue;const dd=Math.hypot(wx-s.x,wy-s.y);
if(dd<bd){bd=dd;best=s;}}
if(best){const age=S.t-best.td,T=24+(best.peak-24)*Math.exp(-age/6);
S.hover={x:best.x,y:best.y,c:C.arc,lines:['s = '+best.s.toFixed(0)+' mm',
'peak '+best.peak+'°C · now '+T.toFixed(0)+'°C','deposited t='+best.td.toFixed(1)+'s']};}
cv.style.cursor=hitBtn(mx,my)||(S.tl&&my>=S.tl.y-6&&my<=S.tl.y+S.tl.h+6)?'pointer':'crosshair';});
cv.addEventListener('pointerup',()=>{if(S.scrub){S.scrub=false;S.playing=S.wasPlaying;}
S.drag=null;});
cv.addEventListener('wheel',e=>{e.preventDefault();
const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
const nz=Math.max(.7,Math.min(2.6,S.zoom*(e.deltaY<0?1.12:0.89)));
S.panX=mx-view.ox-(mx-view.ox-S.panX)*nz/S.zoom;
S.panY=my-view.oy-(my-view.oy-S.panY)*nz/S.zoom;
S.zoom=nz;dirty=true;},{passive:false});
cv.addEventListener('dblclick',()=>{S.zoom=1;S.panX=0;S.panY=0;dirty=true;});
cv.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();S.playing=!S.playing;}
if(e.code==='KeyR'){seek(0);S.playing=true;}});
new ResizeObserver(resize).observe(cv);resize();requestAnimationFrame(frame);
</script></body></html>"""


def canvas_payload(ep: dict[str, Any], start_t: float, playback: float) -> str:
    """Serialize the episode into the canvas player's JSON contract."""
    meta = dict(ep["meta"])
    meta.update({"start_t": round(start_t, 2), "playback": playback})
    payload = {"scene": ep["scene"], "ticks": ep["ticks"],
               "defects": ep["defects"], "events": ep["events"], "meta": meta}
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


# ----------------------------------------------------------------------------
# UI: CSS, sidebar, panels
# ----------------------------------------------------------------------------
CSS = """
<style>
[data-testid="stAppViewContainer"]{background:
 radial-gradient(1100px 500px at 8% -5%, rgba(255,122,26,.07), transparent 60%),
 radial-gradient(900px 500px at 100% 110%, rgba(34,211,238,.06), transparent 60%),
 #070b10;}
[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
[data-testid="stMainBlockContainer"]{padding-top:1.2rem;max-width:1500px}
html,body,[class*="css"]{font-family:"Segoe UI",Roboto,Arial,sans-serif;color:#e8eef5}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1219,#0a0f16);
 border-right:1px solid #1f2c3b}
[data-testid="stSidebar"] *{scrollbar-color:#ff7a1a #0d141c}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:#0d141c}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#ffb020,#ff7a1a);
 border-radius:6px;border:2px solid #0d141c}
::-webkit-scrollbar-thumb:hover{background:#ffc95e}
h1,h2,h3{color:#e8eef5;letter-spacing:.02em}
.wm-head{display:flex;align-items:center;gap:16px;padding:14px 18px;
 background:linear-gradient(120deg,#0d141c,#121b26 55%,#0d141c);
 border:1px solid #1f2c3b;border-radius:14px;position:relative;overflow:hidden}
.wm-head::after{content:"";position:absolute;left:0;right:0;bottom:0;height:3px;
 background:linear-gradient(90deg,#ffb020,#ff7a1a,#e879f9,#22d3ee)}
.wm-title{font-size:24px;font-weight:800;letter-spacing:.14em}
.wm-sub{color:#8fa1b3;font-size:12px;letter-spacing:.06em}
.wm-kpi{background:#0d141c;border:1px solid #1f2c3b;border-radius:12px;
 padding:10px 12px;height:100%}
.wm-kpi-h{color:#8fa1b3;font-size:10px;letter-spacing:.12em;font-weight:700}
.wm-kpi-v{font-family:Consolas,monospace;font-size:24px;font-weight:800;margin:2px 0}
.wm-kpi-s{color:#8fa1b3;font-size:10px}
.wm-stage{background:#0d141c;border:1px solid #1f2c3b;border-radius:10px;
 padding:8px 10px;text-align:center;height:100%}
.wm-stage-n{color:#8fa1b3;font-size:9px;letter-spacing:.1em;font-weight:700}
.wm-stage-v{font-family:Consolas,monospace;font-size:13px;font-weight:800}
.wm-stage-m{color:#8fa1b3;font-size:9px;font-family:Consolas,monospace}
.wm-table{width:100%;border-collapse:collapse;font-size:12px}
.wm-table th{color:#8fa1b3;text-align:left;font-size:10px;letter-spacing:.1em;
 padding:6px 8px;border-bottom:1px solid #1f2c3b}
.wm-table td{padding:7px 8px;border-bottom:1px solid #121b26;vertical-align:top}
.wm-empty{background:#0d141c;border:1px dashed #1f2c3b;border-radius:12px;
 padding:22px;text-align:center;color:#8fa1b3;font-size:13px}
.wm-gov{background:#0d141c;border:1px solid #1f2c3b;border-left:3px solid #ffb020;
 border-radius:10px;padding:10px 12px;font-size:12px;height:100%}
.wm-anim{animation:wmRise .5s ease both}
@keyframes wmRise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.stButton>button,[data-testid="stDownloadButton"]>button{
 background:#121b26;color:#e8eef5;border:1px solid #2a3a4e;border-radius:9px;
 font-weight:700;letter-spacing:.04em;transition:all .15s}
.stButton>button:hover,[data-testid="stDownloadButton"]>button:hover{
 border-color:#ffb020;color:#ffb020;box-shadow:0 0 14px rgba(255,176,32,.25)}
[data-testid="baseButton-primary"]>button,.stButton>button[kind="primary"]{
 background:linear-gradient(135deg,#ffb020,#ff7a1a)!important;color:#1a0e00!important;
 border:none!important}
[data-testid="baseButton-primary"]>button:hover{filter:brightness(1.1);
 box-shadow:0 0 18px rgba(255,122,26,.5)}
.st-key-estop_box button{background:linear-gradient(135deg,#fb4d6d,#c81e42)!important;
 color:#fff!important;border:none!important;font-weight:800!important}
.st-key-estop_box button:hover{filter:brightness(1.15);box-shadow:0 0 18px rgba(251,77,109,.5)}
[data-baseweb="tab"]{color:#8fa1b3;font-weight:700;letter-spacing:.05em;font-size:13px}
[aria-selected="true"][data-baseweb="tab"]{color:#ffb020}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#ffb020,#ff7a1a)}
[data-baseweb="tab-border"]{background:#1f2c3b}
div[data-baseweb="select"]>div{background:#121b26;border-color:#2a3a4e;color:#e8eef5}
div[data-baseweb="popover"] ul{background:#0d141c!important;border:1px solid #2a3a4e}
div[data-baseweb="popover"] li{color:#e8eef5}
div[data-baseweb="popover"] li:hover{background:#1a2634}
[data-testid="stSlider"] [role="slider"]{background:#ffb020;border-color:#ff7a1a}
[data-testid="stSlider"]>div>div>div{background:linear-gradient(90deg,#ff7a1a,#ffb020)}
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{
 background:#121b26;color:#e8eef5;border-color:#2a3a4e}
[data-testid="stExpander"]{background:#0d141c;border:1px solid #1f2c3b;border-radius:10px}
[data-testid="stAlert"]{background:#0d141c;border:1px solid #2a3a4e;border-radius:10px}
[data-testid="stCheckbox"] label p{color:#e8eef5;font-size:13px}
[data-testid="stWidgetLabel"] p{color:#c6d2de;font-size:12px;font-weight:600}
.stCaption,small{color:#8fa1b3!important}
[data-testid="stTooltipContent"]{background:#0d141c;color:#e8eef5;border:1px solid #2a3a4e}
hr{border-color:#1f2c3b}
</style>
"""


def ensure_defaults() -> None:
    """Initialize session state exactly once (no global mutable state)."""
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v
    for k, v in (("wm_nonce", 0), ("wm_estop", False), ("wm_start", 0.0),
                 ("wm_verify", None)):
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset_cb() -> None:
    """Preset selectbox callback: overwrite task fields with a curated scenario."""
    label = st.session_state.wm_preset
    if label in PRESETS and label != "Custom":
        for k, v in DEFAULTS.items():
            if k.startswith("wm_") and k not in ("wm_role", "wm_play", "wm_preset"):
                st.session_state[k] = v
        for k, v in PRESETS[label].items():
            st.session_state[k] = v
    st.session_state.wm_auth = False
    st.session_state.wm_estop = False
    st.session_state.wm_start = 0.0
    st.session_state.wm_nonce += 1


def reset_cb() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.wm_estop = False
    st.session_state.wm_start = 0.0
    st.session_state.wm_nonce += 1


def demo_cb() -> None:
    """One-click Demo Mode: curated stress scenario, pre-authorized, full run."""
    for k, v in DEFAULTS.items():
        if k not in ("wm_role", "wm_play", "wm_preset"):
            st.session_state[k] = v
    for k, v in PRESETS["Stress - root gap"].items():
        st.session_state[k] = v
    st.session_state.wm_preset = "Stress - root gap"
    st.session_state.wm_auth = True
    st.session_state.wm_estop = False
    st.session_state.wm_start = 0.0
    st.session_state.wm_nonce += 1
    st.toast("🎬 Demo scenario dispatched: 6mm butt seam, 2.4mm root gap", icon="🤖")


def run_cb() -> None:
    st.session_state.wm_start = 0.0
    st.session_state.wm_nonce += 1
    st.toast("▶ Episode dispatched to digital twin", icon="⚡")


def estop_cb() -> None:
    st.session_state.wm_estop = True
    st.toast("⛔ E-STOP latched — safe stop executed", icon="🛑")


def dice_cb() -> None:
    st.session_state.wm_seed = random.randint(0, 9999)
    st.session_state.wm_start = 0.0


def sidebar() -> SimConfig:
    """Mission Control: every capability mapped to a visible, live control."""
    with st.sidebar:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">'
            '<span style="font-size:22px">🤖</span><div>'
            '<div style="font-weight:800;letter-spacing:.14em;font-size:15px">MISSION CONTROL</div>'
            '<div style="color:#8fa1b3;font-size:10px">WELDMATE HUMANOID AI · DIGITAL TWIN</div>'
            '</div></div>', unsafe_allow_html=True)
        st.selectbox("Scenario preset", list(PRESETS.keys()) + ["Custom"],
                     key="wm_preset", on_change=apply_preset_cb,
                     help="Curated scenarios overwrite the fields below. Presets include "
                          "gap stress, thin-sheet burn-through risk, mirror-slip and a zone conflict.")
        c1, c2 = st.columns(2)
        can_run = st.session_state.wm_role != "viewer" and not st.session_state.wm_estop
        c1.button("▶ RUN WELD", type="primary", use_container_width=True,
                  on_click=run_cb, disabled=not can_run,
                  help="Re-dispatch the episode from t=0. Viewer role is read-only; "
                       "reset the cell after an E-STOP.")
        c2.button("🎬 DEMO MODE", use_container_width=True, on_click=demo_cb,
                  help="One click: load the synthetic root-gap scenario, authorize, run, "
                       "and show the full result pipeline.")
        c3, c4 = st.columns(2)
        with c3:
            with st.container(key="estop_box"):
                st.button("⛔ E-STOP", use_container_width=True, on_click=estop_cb,
                          help="Operator emergency stop: arc off, arm retracts, episode aborted. "
                               "Available to every role.")
        c4.button("↺ RESET CELL", use_container_width=True, on_click=reset_cb,
                  help="Clear E-STOP and restore nominal defaults.")
        st.divider()
        st.markdown("**🧩 TASK**")
        st.selectbox("Joint profile", list(JOINTS), format_func=JOINTS.get, key="wm_joint",
                     help="Joint recognition + geometry. Corner seam adds a bend with automatic "
                          "corner slowdown; the L-path ends near the operator zone.")
        st.selectbox("Material", list(MATERIALS), format_func=lambda m: MATERIALS[m]["name"],
                     key="wm_material", help="Changes pool thermals, recommended current and "
                                             "surface reflectivity (stainless is specular).")
        st.slider("Thickness (mm)", 0.8, 12.0, step=0.1, key="wm_th",
                  help="Thin sheet (<1.6mm) is safety-critical: burn-through risk requires "
                       "human authorization.")
        st.slider("Root gap (mm)", 0.0, 4.0, step=0.1, key="wm_gap",
                  help="Gap >1.2mm enables adaptive weaving; >1.8mm risks lack of fusion and "
                       "requires authorization.")
        st.selectbox("Surface condition", list(SURFACES), format_func=SURFACES.get,
                     key="wm_surface", help="Mirror-polished surfaces saturate the seam camera "
                                            "(watch the sheen sweep) and can cause off-seam slip.")
        st.divider()
        st.markdown("**🔥 PROCESS**")
        rec = recommend_params(st.session_state.wm_material, st.session_state.wm_th,
                               st.session_state.wm_gap)
        st.caption(f"🧠 Planner suggests **{rec['current']} A · {rec['speed']} mm/s · "
                   f"{rec['gas']:.0f} L/min**")
        st.slider("Travel speed (mm/s)", 2.0, 14.0, step=0.1, key="wm_speed",
                  help="Too fast → undercut; supervisor clips anything above 12 mm/s.")
        st.slider("Weld current (A)", 60, 240, step=1, key="wm_current",
                  help="Too hot for thin sheet → burn-through. Supervisor clips >160% of "
                       "the planner recommendation and logs the violation.")
        st.slider("Shielding gas (L/min)", 5.0, 25.0, step=0.5, key="wm_gas",
                  help="Below 12 L/min → porosity cluster predicted by the inspection engine.")
        st.divider()
        st.markdown("**📡 PERCEPTION & SAFETY**")
        st.selectbox("Sensor noise", ["low", "medium", "high"], key="wm_noise",
                     help="Domain noise on seam tracking and inspection confidence.")
        st.slider("Operator exclusion zone (mm)", 20, 80, step=1, key="wm_zone",
                  help="Radius around the operator. Torch intrusion triggers a safety event "
                       "and a 45% speed override. Try the corner joint with a large zone.")
        st.toggle("Domain randomization", key="wm_rand",
                  help="Seeded pose offset + rotation of the fixture (lighting/friction "
                       "analog in this 2.5D twin). Same seed ⇒ identical scene.")
        cs, cd = st.columns([3, 1])
        cs.number_input("Random seed", 0, 9999, step=1, key="wm_seed",
                        help="Deterministic: identical seed + config ⇒ identical episode, "
                             "defects and audit chain.")
        cd.button("🎲", on_click=dice_cb, help="Randomize the seed", use_container_width=True)
        st.select_slider("Playback speed", [0.5, 1.0, 2.0, 4.0], key="wm_play",
                         help="Initial playback rate in the viewport (also cyclable there).")
        st.divider()
        st.markdown("**🛡️ GOVERNANCE**")
        st.selectbox("Operator role", ["viewer", "analyst", "approver", "admin"], key="wm_role",
                     help="viewer: read-only · analyst: run, cannot authorize · "
                          "approver/admin: may authorize safety-critical runs.")
        risky = is_high_risk(st.session_state.wm_th, st.session_state.wm_gap,
                             st.session_state.wm_surface, st.session_state.wm_noise)
        can_auth = st.session_state.wm_role in ("approver", "admin")
        st.checkbox("Authorize safety-critical run", key="wm_auth", disabled=not can_auth,
                    help="Rule 3: thin sheet, wide root gap or mirror+high-noise scenarios "
                         "hold at the arc-start gate until a human approver authorizes.")
        if risky and not st.session_state.wm_auth:
            st.warning("⚠ Authorization required — the arc will HOLD at the gate.", icon="🔒")
        elif risky:
            st.success(f"✓ Authorized by {st.session_state.wm_role}.", icon="🔓")
        st.caption("100% local · no network · no API keys · simulation only")
    return build_config()


def main() -> None:
    st.set_page_config(page_title="WeldMate Humanoid AI", page_icon="🤖",
                       layout="wide", initial_sidebar_state="expanded")
    ensure_defaults()
    st.markdown(CSS, unsafe_allow_html=True)
    cfg = sidebar()

    try:
        ep = simulate(cfg)
    except (ValueError, KeyError) as exc:
        st.error(f"Simulation could not start: {exc}")
        log_line("config", "error", str(exc))
        st.stop()
    log_line(ep["meta"]["ep_id"], "info", "episode.rendered",
             verdict=ep["metrics"]["verdict"], seed=cfg.seed)

    m, meta = ep["metrics"], ep["meta"]
    tone = {"PASS": PAL["green"], "REWORK": PAL["amber"], "REJECT": PAL["red"],
            "ABORTED": PAL["red"], "HOLD": PAL["amber"]}[meta["verdict"]]
    cell = "E-STOP" if cfg.estop else ("HOLD" if meta["hold"] else "ONLINE")

    # Header -------------------------------------------------------------
    st.markdown(
        f'<div class="wm-head wm-anim"><div style="font-size:34px">🤖</div>'
        f'<div style="flex:1"><div class="wm-title">WELDMATE <span style="color:{PAL["molten"]}">'
        f'//</span> HUMANOID AI</div>'
        f'<div class="wm-sub">ADAPTIVE INDUSTRIAL WELDING ASSISTANT · EMBODIED-AI DIGITAL TWIN</div></div>'
        f'<div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end">'
        f'{chip("PIPELINE v" + PIPELINE_VERSION, PAL["arc"])}'
        f'{chip("SEED " + str(cfg.seed), PAL["violet"])}'
        f'{chip("CELL " + cell, PAL["red"] if cfg.estop else PAL["green"] if cell == "ONLINE" else PAL["amber"])}'
        f'{chip("SIM-ONLY", PAL["amber"])}</div></div>', unsafe_allow_html=True)
    st.write("")
    if cfg.estop:
        st.error("⛔ **E-STOP LATCHED** — the simulated arc was cut and the arm retracted. "
                 "Press **↺ RESET CELL** in Mission Control to resume.", icon="🛑")
    elif meta["hold"]:
        st.warning("🔒 **Safety gate active** — this scenario is safety-critical. An approver "
                   "must tick **Authorize safety-critical run** in Mission Control.", icon="⚠️")

    # Pipeline stage chips -----------------------------------------------
    scols = st.columns(6)
    short = ["01 · MODEL", "02 · JOINT", "03 · PLAN", "04 · CONTROL", "05 · INSPECT", "06 · REPORT"]
    st_tone = {"ok": PAL["green"], "needs_review": PAL["amber"], "failed": PAL["red"]}
    for col, name, s in zip(scols, short, ep["stages"]):
        t = st_tone.get(s["status"], PAL["muted"])
        col.markdown(
            f'<div class="wm-stage wm-anim" title="{" | ".join(s["evidence"])}">'
            f'<div class="wm-stage-n">{name}</div>'
            f'<div class="wm-stage-v" style="color:{t}">● {s["status"].replace("_", " ").upper()}</div>'
            f'<div class="wm-stage-m">conf {s["conf"] * 100:.0f}% · {s["ms"]:.1f} ms</div></div>',
            unsafe_allow_html=True)
    st.write("")

    # Live viewport --------------------------------------------------------
    if st.session_state.wm_start > meta["duration"]:
        st.session_state.wm_start = 0.0
    html_doc = CANVAS_HTML.replace(
        "__PAYLOAD__", canvas_payload(ep, st.session_state.wm_start, float(st.session_state.wm_play)))
    components_html(html_doc, height=620, scrolling=False)
    st.caption("🎥 Live 60 fps simulation viewport — auto-loaded and auto-playing. Scrub the "
               "timeline, click defect rings for evidence, wheel-zoom, drag-pan. Audio "
               "(arc crackle, servos, alarms) arms on your first click inside the viewport; "
               "**SND** mutes everything.")

    # KPI row ---------------------------------------------------------------
    score = m["score"]
    k = st.columns(6)
    k[0].markdown(kpi_card("QUALITY SCORE", f"{score:.0f}" if score is not None else "—",
                           meta["verdict"] + " · target ≥ 85", tone, "🏆"), unsafe_allow_html=True)
    k[1].markdown(kpi_card("PATH DEVIATION", f"{m['dev_rms']:.2f}", "mm RMS · tol ±0.80",
                           PAL["green"] if m["dev_rms"] <= 0.8 else PAL["amber"], "🎯"),
                  unsafe_allow_html=True)
    k[2].markdown(kpi_card("DEFECTS", f"{m['defects_detected']}/{m['defects_true']}",
                           "detected / oracle-true",
                           PAL["green"] if m["defects_true"] == 0 else PAL["amber"], "🔍"),
                  unsafe_allow_html=True)
    k[3].markdown(kpi_card("SAFETY EVENTS", str(m["safety_events"]), "supervisor vetoes + e-stops",
                           PAL["green"] if m["safety_events"] == 0 else PAL["red"], "🛡️"),
                  unsafe_allow_html=True)
    k[4].markdown(kpi_card("CYCLE TIME", f"{m['cycle_s']:.1f}", "seconds · sim clock 20 Hz",
                           PAL["arc"], "⏱️"), unsafe_allow_html=True)
    k[5].markdown(kpi_card("ARC ENERGY", f"{m['energy_kj']:.1f}", f"kJ · arc-on {m['arc_s']:.1f}s",
                           PAL["molten"], "⚡"), unsafe_allow_html=True)
    st.write("")

    # Charts (built once, reused in tabs + print report) ---------------------
    tk = ep["ticks"]
    charts = [
        chart_svg("Thermal cycle — weld pool", "°C",
                  [{"name": "pool", "color": PAL["molten"],
                    "pts": [(t["t"], t["T"]) for t in tk]}], bands=meta["phases"]),
        chart_svg("Arc current profile", "A",
                  [{"name": "current", "color": PAL["amber"],
                    "pts": [(t["t"], t["a"]) for t in tk]}], bands=meta["phases"]),
        chart_svg("Torch travel speed", "mm/s",
                  [{"name": "travel", "color": PAL["green"],
                    "pts": [(t["t"], t["v"]) for t in tk]}], bands=meta["phases"]),
        chart_svg("Seam-tracking deviation", "mm",
                  [{"name": "dev", "color": PAL["magenta"],
                    "pts": [(t["s"], t["d"]) for t in tk if t["ph"] == 2]},], tol=0.8),
    ]

    tab_q, tab_t, tab_e, tab_a = st.tabs(
        ["🏆 Quality report", "📈 Telemetry", "🧯 Event & failure log", "🧾 Evidence & audit"])

    with tab_q:
        cq, cr = st.columns([1, 2])
        with cq:
            st.markdown(score_dial_svg(score, meta["verdict"]), unsafe_allow_html=True)
            st.markdown(chip("LABEL: SIMULATED", PAL["amber"]) + " " +
                        chip("ESTIMATED TELEMETRY", PAL["arc"]), unsafe_allow_html=True)
        with cr:
            st.markdown("**🧠 Planner recommendations**")
            for r in ep["recommendations"]:
                st.markdown(f"- {r}")
            rec = ep["rec"]
            st.markdown(
                f'<table class="wm-table"><tr><th>Parameter</th><th>Planner</th>'
                f'<th>Operator</th><th>Δ</th></tr>'
                f'<tr><td>Current</td><td>{rec["current"]} A</td><td>{cfg.current_a} A</td>'
                f'<td>{cfg.current_a - rec["current"]:+d} A</td></tr>'
                f'<tr><td>Travel</td><td>{rec["speed"]} mm/s</td><td>{cfg.travel_mm_s} mm/s</td>'
                f'<td>{cfg.travel_mm_s - rec["speed"]:+.1f}</td></tr>'
                f'<tr><td>Gas</td><td>{rec["gas"]:.0f} L/min</td><td>{cfg.gas_l_min} L/min</td>'
                f'<td>{cfg.gas_l_min - rec["gas"]:+.1f}</td></tr></table>',
                unsafe_allow_html=True)
        st.markdown("**🔍 Defect analysis** (inspection vs oracle ground truth)")
        st.markdown(defects_table_html(ep["defects"]), unsafe_allow_html=True)
        st.write("")
        st.markdown("**📤 Export**")
        e1, e2, e3, e4 = st.columns(4)
        report_json = json.dumps({k2: ep[k2] for k2 in
                                  ("cfg", "metrics", "stages", "defects", "events",
                                   "audit", "recommendations", "meta")}, indent=2)
        e1.download_button("⬇ JSON report", report_json,
                           f"weldmate_{meta['ep_id']}.json", "application/json",
                           use_container_width=True)
        e2.download_button("⬇ Telemetry CSV", telemetry_csv(tk),
                           f"weldmate_{meta['ep_id']}_telemetry.csv", "text/csv",
                           use_container_width=True)
        e3.download_button("⬇ Defects CSV", defects_csv(ep["defects"]),
                           f"weldmate_{meta['ep_id']}_defects.csv", "text/csv",
                           use_container_width=True)
        e4.download_button("🖨 Printable report", print_report_html(ep, charts),
                           f"weldmate_{meta['ep_id']}_report.html", "text/html",
                           use_container_width=True,
                           help="Standalone light-theme HTML — open and print to paper/PDF.")

    with tab_t:
        ct1, ct2 = st.columns(2)
        for col, svg, name in ((ct1, charts[0], "thermal"), (ct2, charts[1], "current"),
                               (ct1, charts[2], "travel"), (ct2, charts[3], "deviation")):
            col.markdown(svg, unsafe_allow_html=True)
            col.download_button(f"⬇ {name}.svg", svg,
                                f"weldmate_{meta['ep_id']}_{name}.svg", "image/svg+xml",
                                key=f"dl_{name}")
        st.caption("Phase bands: gray approach · amber arc-start · orange welding · violet "
                   "crater-fill · cyan inspection · green complete. Charts are labeled "
                   "directly (color-blind safe) and downloadable.")

    with tab_e:
        st.markdown(events_table_html(ep["events"]), unsafe_allow_html=True)
        st.write("")
        if ep["events"]:
            ce, cb = st.columns([3, 1])
            labels = [f'{e["t"]:.2f}s · [{e["cls"]}] {e["msg"]}' for e in ep["events"]]
            pick = ce.selectbox("Replay from event", labels,
                                help="Jump the viewport playhead to 1.5s before this event.")

            def replay_cb() -> None:
                idx = labels.index(pick)
                st.session_state.wm_start = max(0.0, ep["events"][idx]["t"] - 1.5)
                st.session_state.wm_nonce += 1
            cb.button("▶ REPLAY", on_click=replay_cb, use_container_width=True,
                      help="Restarts the viewport at the selected event.")
        st.caption("Failure classes: zone intrusion, seam slip, limit clip, operator e-stop, "
                   "inspection findings — each with the recovery behavior the supervisor took.")

    with tab_a:
        ca, cb2 = st.columns([2, 1])
        with ca:
            for s in ep["stages"]:
                with st.expander(f'{s["name"]} — {s["status"]} · conf {s["conf"] * 100:.0f}% '
                                 f'· {s["ms"]:.1f} ms'):
                    for ev in s["evidence"]:
                        st.markdown(f"- {ev}")
                    for w2 in s["warnings"]:
                        st.warning(w2, icon="⚠️")
            st.markdown(f'**Inspection recall vs oracle:** {m["recall"] * 100:.0f}% '
                        f'({m["defects_detected"]}/{m["defects_true"]} detected). '
                        'Missed defects are shown honestly in the report and revealed in the '
                        'viewport with the **ORCL** overlay.')
        with cb2:
            st.markdown("**🔗 Append-only audit chain**")
            rows = "".join(
                f'<tr><td style="color:{PAL["muted"]}">{e["actor"]}</td>'
                f'<td>{e["action"]}</td>'
                f'<td style="font-family:Consolas,monospace;color:{PAL["arc"]};font-size:10px">'
                f'{e["hash"][:14]}…</td></tr>' for e in ep["audit"])
            st.markdown(f'<table class="wm-table"><tr><th>Actor</th><th>Action</th>'
                        f'<th>Hash</th></tr>{rows}</table>', unsafe_allow_html=True)
            if st.button("🔎 VERIFY CHAIN", use_container_width=True):
                st.session_state.wm_verify = verify_chain(ep["audit"])
            if st.session_state.wm_verify is True:
                st.success("✓ Chain verified — every entry commits to the previous hash.", icon="🔗")
            elif st.session_state.wm_verify is False:
                st.error("✗ Chain broken — tampering detected.")
            st.markdown(chip("VERIFIED (SIM)", PAL["green"]) + " " +
                        chip(f"v{PIPELINE_VERSION}", PAL["arc"]), unsafe_allow_html=True)
            st.caption("Hardware link: **DISABLED** (compiled out). Any bridge call raises: "
                       f'"{HARD_LIMITS_MSG}"')

    # Persistent governance panel -------------------------------------------
    st.write("")
    g1, g2, g3 = st.columns(3)
    auth_txt = ("granted by " + cfg.role) if (meta["high_risk"] and cfg.authorized) else \
        ("required — awaiting approver" if meta["high_risk"] else "not required this scenario")
    g1.markdown('<div class="wm-gov"><b style="color:#ffb020">RULE 1 · SIMULATION ONLY</b><br>'
                'All physics, defects and metrics are synthetic. Nothing here is a certified '
                'weld procedure or NDT result.</div>', unsafe_allow_html=True)
    g2.markdown('<div class="wm-gov"><b style="color:#fb4d6d">RULE 2 · NO REAL EQUIPMENT</b><br>'
                'The hardware abstraction layer refuses every control call. This app cannot '
                'drive a robot, power source or torch.</div>', unsafe_allow_html=True)
    g3.markdown(f'<div class="wm-gov"><b style="color:#34d399">RULE 3 · HUMAN AUTHORIZATION</b><br>'
                f'Safety-critical steps gate on an approver role. Status: <b>{auth_txt}</b>.</div>',
                unsafe_allow_html=True)
    with st.expander("🚫 What this system will NOT do (persistent notice)"):
        st.markdown(
            "- **Never** controls real welding equipment, robots or power sources.\n"
            "- **Never** starts a safety-critical simulated arc without human authorization.\n"
            "- **Never** claims certified inspection — outputs are labeled *simulated / "
            "estimated / verified (sim)*.\n"
            "- **Never** uses real personal, proprietary or customer data — all scenarios "
            "are seeded synthetic.\n"
            "- **Never** hides missed defects — the oracle comparison is always shown.\n"
            "- **Not** a substitute for a qualified welding engineer, WPS/PQR, or applicable "
            "safety standards.")
    st.caption(f"WeldMate Humanoid AI · pipeline v{PIPELINE_VERSION} · episode "
               f"{meta['ep_id']} · fully offline · single file · CPU only")


if __name__ == "__main__":
    main()