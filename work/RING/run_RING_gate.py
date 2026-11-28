#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training-set inclusion gate for ring-trajectory descriptors (3a-3l, 1,4-dioxane, 4 h).

Evaluates whether adding dMe, pathVbur_traj, or dVinyl to M-A|Gfull preserves
training fit stability (|dR2|, |dQ2| <= 0.05, stable negative a/b coefficients).

Writes: work/RING/ring_gate_stats.json
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "RING"
WORK.mkdir(parents=True, exist_ok=True)
RNG_SEED = 20260924
N_PERM = 2000

FIT_IDS = ["3a", "3b", "3c", "3d", "3e", "3g", "3h", "3i", "3j", "3k", "3l"]
EXT_IDS = [f"3{c}" for c in "mnopqrstuvwxyz"] + ["3aa"]


def json_sanitize(obj):
    if isinstance(obj, dict):
        return {k: json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    return obj


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ffloat(x, default=np.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def r2_score(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def loo_q2(X, y):
    n = len(y)
    press = 0.0
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        beta = ols(X[m], y[m])
        press += (y[i] - float(X[i] @ beta)) ** 2
    tss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - press / tss if tss > 0 else float("nan")


def coef_ci(X, y, beta, alpha=0.05):
    n, k = X.shape
    resid = y - X @ beta
    dof = n - k
    s2 = float(np.sum(resid**2)) / dof
    xtx_inv = np.linalg.inv(X.T @ X)
    try:
        from scipy import stats as sps
        tcrit = float(sps.t.ppf(1 - alpha / 2, dof))
    except Exception:
        tcrit = 1.96
    out = []
    for j in range(k):
        se = math.sqrt(max(s2 * float(xtx_inv[j, j]), 0.0))
        out.append((float(beta[j] - tcrit * se), float(beta[j] + tcrit * se)))
    return out


def vif_values(X):
    out = []
    for j in range(1, X.shape[1]):
        yj = X[:, j]
        Xo = np.delete(X, j, axis=1)
        beta = ols(Xo, yj)
        r2j = r2_score(yj, Xo @ beta)
        out.append(float("inf") if r2j >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2j)))
    return out


def fit(X_cols, y, terms):
    n = len(y)
    X = np.column_stack([np.ones(n)] + X_cols)
    beta = ols(X, y)
    yhat = X @ beta
    return {
        "terms": terms,
        "beta": [float(b) for b in beta],
        "ci": coef_ci(X, y, beta),
        "vif": vif_values(X),
        "R2": r2_score(y, yhat),
        "Q2": loo_q2(X, y),
        "yhat": [float(v) for v in yhat],
    }


def main():
    ma = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "models_MA_Gfull.csv")}
    ring = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "descriptors_ring_traj.csv")}
    gfull_stats = json.loads((ROOT / "work" / "GFULL" / "ma_gfull_stats.json").read_text(encoding="utf-8"))
    ref = gfull_stats["model_MA_Gfull"]

    y = np.array([float(ma[p]["ddG_Y12h"]) for p in FIT_IDS])
    oop = np.array([float(ma[p]["ddOOP_vs_Cy"]) for p in FIT_IDS])
    g = np.array([float(ma[p]["G_nsub"]) for p in FIT_IDS])
    dme = np.array([float(ring[p]["dMe"]) for p in FIT_IDS])
    pvb = np.array([float(ring[p]["pathVbur_traj"]) for p in FIT_IDS])
    dvi = np.array([float(ring[p]["dVinyl"]) for p in FIT_IDS])

    base = fit([oop, g], y, ["ddOOP", "G_nsub"])
    repro = {
        "a_base": base["beta"][1], "b_base": base["beta"][2], "c_base": base["beta"][0],
        "a_gfull_json": ref["beta"][1], "b_gfull_json": ref["beta"][2], "c_gfull_json": ref["beta"][0],
        "R2_base": base["R2"], "Q2_base": base["Q2"],
        "R2_gfull_json": ref["r2"], "Q2_gfull_json": ref["q2"],
    }
    repro_ok = (abs(base["beta"][1] - ref["beta"][1]) < 1e-6
                and abs(base["beta"][2] - ref["beta"][2]) < 1e-6)
    print("base M-A reproduction:", "OK" if repro_ok else "MISMATCH")

    def stats(a):
        return {"mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)),
                "min": float(np.min(a)), "max": float(np.max(a)),
                "range": float(np.max(a) - np.min(a))}

    TRAIN_ALL = FIT_IDS + ["3f"]
    constancy = {}
    for name, col in (("dMe", "dMe"), ("pathVbur", "pathVbur_traj"), ("dVinyl", "dVinyl")):
        constancy[f"{name}_train12"] = stats(np.array([ffloat(ring[p][col]) for p in TRAIN_ALL]))
        constancy[f"{name}_train11"] = stats(np.array([ffloat(ring[p][col]) for p in FIT_IDS]))
    ext_stats = {}
    for name, col in (("dMe", "dMe"), ("pathVbur", "pathVbur_traj"), ("dVinyl", "dVinyl")):
        vals = [ffloat(ring[p][col]) for p in EXT_IDS]
        ext_stats[name] = stats(np.array(vals))

    sens = {}
    for name, col in (("dMe", dme), ("pathVbur", pvb), ("both", None), ("dVinyl", dvi)):
        if name == "both":
            m = fit([oop, g, dme, pvb], y, ["ddOOP", "G_nsub", "dMe", "pathVbur"])
        else:
            m = fit([oop, g, col], y, ["ddOOP", "G_nsub", name])
        sens[name] = {
            "beta": m["beta"], "ci": m["ci"], "vif": m["vif"],
            "R2": m["R2"], "Q2": m["Q2"],
            "dR2": m["R2"] - base["R2"], "dQ2": m["Q2"] - base["Q2"],
            "a_drift": m["beta"][1] - base["beta"][1],
            "b_drift": m["beta"][2] - base["beta"][2],
            "a_sign_ok": m["beta"][1] < 0, "b_sign_ok": m["beta"][2] < 0,
        }
        print(f"M-A+{name:9s} R2={m['R2']:.4f} (d{m['R2']-base['R2']:+.4f}) Q2={m['Q2']:.4f} "
              f"(d{m['Q2']-base['Q2']:+.4f}) a={m['beta'][1]:+.4f} b={m['beta'][2]:+.4f} "
              f"new={m['beta'][3]:+.4f}")

    tol = 0.05
    verdict = {}
    for name in ("dMe", "pathVbur", "both"):
        s = sens[name]
        if name == "dMe":
            const_ok = bool(constancy["dMe_train12"]["sd"] < 0.15)
        elif name == "pathVbur":
            const_ok = bool(constancy["pathVbur_train11"]["sd"] < 1.0)
        else:
            const_ok = bool(constancy["dMe_train12"]["sd"] < 0.15
                            and constancy["pathVbur_train11"]["sd"] < 1.0)
        verdict[name] = {
            "constancy_ok": const_ok,
            "dR2_ok": bool(abs(s["dR2"]) <= tol),
            "dQ2_ok": bool(abs(s["dQ2"]) <= tol),
            "coef_stable": bool(s["a_sign_ok"] and s["b_sign_ok"]
                                and abs(s["a_drift"]) <= 0.35 * abs(base["beta"][1]) + 0.25
                                and abs(s["b_drift"]) <= 0.35 * abs(base["beta"][2]) + 0.25),
        }
        verdict[name]["gate_pass"] = bool(verdict[name]["dR2_ok"] and verdict[name]["dQ2_ok"]
                                          and verdict[name]["coef_stable"])
        print(f"GATE {name}: {verdict[name]}")

    preregister = {
        "formula": "dMe = d_traj(anti) - d_traj(syn)  [probe r=2.2/2.5/2.8 A]",
        "expected_coef_ddG": "negative (same direction as ddOOP a < 0)",
        "pathVbur_formula": "Vbur(anti) - Vbur(syn) along template dirs, 20-deg cone, 0.25/0.50/0.25 weights",
        "expected_coef_ddG_pathVbur": "negative",
    }

    out = {
        "fit_ids": FIT_IDS,
        "reproduction": repro,
        "reproduction_ok": repro_ok,
        "constancy": constancy,
        "ext_spread": ext_stats,
        "base": {
            "beta": base["beta"], "ci": base["ci"], "vif": base["vif"],
            "R2": base["R2"], "Q2": base["Q2"],
        },
        "sensitivity": sens,
        "verdict": verdict,
        "preregistered": preregister,
        "tolerance": tol,
    }
    (WORK / "ring_gate_stats.json").write_text(
        json.dumps(json_sanitize(out), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("wrote", WORK / "ring_gate_stats.json")


if __name__ == "__main__":
    main()
