#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training-set inclusion gate for local steric buried-volume descriptors (3a-3l, 1,4-dioxane, 4 h).

Evaluates TS-cone differential buried volume (dVbur_TS at r=2.1, 2.3, 2.6 A) and
in-plane azimuthal buried volume (Vbur_inplane at r=2.4, 2.8 A).

Writes: work/V2B/v2b_gate_stats.json
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "V2B"
WORK.mkdir(parents=True, exist_ok=True)

FIT_IDS = ["3a", "3b", "3c", "3d", "3e", "3g", "3h", "3i", "3j", "3k", "3l"]
TRAIN_ALL = FIT_IDS + ["3f"]
EXT_IDS = [f"3{c}" for c in "mnopqrstuvwxyz"] + ["3aa"]

FEATURES = [
    ("dVbur_TS_r2.1", "A_TS_cone", "coef<0", False),
    ("dVbur_TS_r2.3", "A_TS_cone", "coef<0", False),
    ("dVbur_TS_r2.6", "A_TS_cone", "coef<0", False),
    ("Vbur_inplane_mean_r2.4", "B_inplane", "coef<0", True),
    ("Vbur_inplane_mean_r2.8", "B_inplane", "coef<0", True),
    ("Vbur_inplane_antiwin_r2.4", "B_inplane", "coef<0", True),
    ("Vbur_inplane_antiwin_r2.8", "B_inplane", "coef<0", True),
    ("Vbur_inplane_max_r2.4", "B_inplane", "n/a (max sector = spiro side, not anti channel)", True),
    ("Vbur_inplane_max_r2.8", "B_inplane", "n/a (max sector = spiro side, not anti channel)", True),
]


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
    s2 = float(np.sum(resid ** 2)) / dof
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
    try:
        ci = coef_ci(X, y, beta)
    except np.linalg.LinAlgError:
        ci = [(float("nan"), float("nan"))] * X.shape[1]
    try:
        vif = vif_values(X)
    except np.linalg.LinAlgError:
        vif = [float("inf")] * (X.shape[1] - 1)
    return {
        "terms": terms, "beta": [float(b) for b in beta],
        "ci": ci, "vif": vif,
        "R2": r2_score(y, yhat), "Q2": loo_q2(X, y),
    }


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float(np.sum(rx ** 2) * np.sum(ry ** 2)))
    return float(np.sum(rx * ry) / den) if den else float("nan")


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()
    den = math.sqrt(float(np.sum(x ** 2) * np.sum(y ** 2)))
    return float(np.sum(x * y) / den) if den else float("nan")


def main():
    ma = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "models_MA_Gfull.csv")}
    v2b = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "descriptors_v2b_vbur.csv")
           if r["row_type"] == "ensemble"}
    gf = json.loads((ROOT / "work" / "GFULL" / "ma_gfull_stats.json").read_text(encoding="utf-8"))
    ref = gf["model_MA_Gfull"]

    y = np.array([float(ma[p]["ddG_Y12h"]) for p in FIT_IDS])
    oop = np.array([float(ma[p]["ddOOP_vs_Cy"]) for p in FIT_IDS])
    g = np.array([float(ma[p]["G_nsub"]) for p in FIT_IDS])

    base = fit([oop, g], y, ["ddOOP", "G_nsub"])
    repro_ok = (abs(base["beta"][1] - ref["beta"][1]) < 1e-6
                and abs(base["beta"][2] - ref["beta"][2]) < 1e-6)
    print("base M-A reproduction:", "OK" if repro_ok else "MISMATCH")

    def stats(a):
        return {"mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)),
                "min": float(np.min(a)), "max": float(np.max(a)),
                "range": float(np.max(a) - np.min(a))}

    constancy, ext_spread = {}, {}
    for key, _, _, _ in FEATURES:
        constancy[f"{key}_train12"] = stats(np.array([ffloat(v2b[p][key]) for p in TRAIN_ALL]))
        constancy[f"{key}_fit11"] = stats(np.array([ffloat(v2b[p][key]) for p in FIT_IDS]))
        ext_spread[key] = stats(np.array([ffloat(v2b[p][key]) for p in EXT_IDS]))

    NCUT = {"A_TS_cone": 2.0, "B_inplane": 0.5}

    sens = {}
    for key, fam, expect, _ in FEATURES:
        col = np.array([ffloat(v2b[p][key]) for p in FIT_IDS])
        constant = bool(np.std(col) < 1e-9)
        m = fit([oop, g, col], y, ["ddOOP", "G_nsub", key])
        sp = spearman(col, y)
        pr = pearson(col, y)
        dR2, dQ2 = m["R2"] - base["R2"], m["Q2"] - base["Q2"]
        a_drift = m["beta"][1] - base["beta"][1]
        b_drift = m["beta"][2] - base["beta"][2]
        coef_stable = bool(m["beta"][1] < 0 and m["beta"][2] < 0
                           and abs(a_drift) <= 0.35 * abs(base["beta"][1]) + 0.25
                           and abs(b_drift) <= 0.35 * abs(base["beta"][2]) + 0.25)
        nc = bool(constancy[f"{key}_train12"]["sd"] < NCUT[fam] * 0.15
                  or constancy[f"{key}_train12"]["range"] < NCUT[fam])
        sens[key] = {
            "family": fam, "expect": expect,
            "beta": m["beta"], "ci": m["ci"], "vif": m["vif"],
            "R2": m["R2"], "Q2": m["Q2"], "dR2": dR2, "dQ2": dQ2,
            "a_drift": a_drift, "b_drift": b_drift, "coef_stable": coef_stable,
            "dR2_ok": bool(abs(dR2) <= 0.05), "dQ2_ok": bool(abs(dQ2) <= 0.05),
            "spearman_vs_y": sp, "pearson_vs_y": pr,
            "train_near_constant": nc, "constant_feature": constant,
            "gate_pass": bool(constant or (abs(dR2) <= 0.05 and abs(dQ2) <= 0.05 and coef_stable)),
        }
        print(f"M-A+{key:26s} dR2={dR2:+.4f} dQ2={dQ2:+.4f} pass={sens[key]['gate_pass']}")

    mixing = {
        p: {
            "dV23_ens": ffloat(v2b[p]["dVbur_TS_r2.3"]),
            "dV23_dft": ffloat(v2b[p]["dVbur_TS_r2.3_dft1conf"]),
            "ipmax28_ens": ffloat(v2b[p]["Vbur_inplane_max_r2.8"]),
            "ipmax28_dft": ffloat(v2b[p]["Vbur_inplane_max_r2.8_dft1conf"]),
        }
        for p in ("3a", "3c", "3d", "3g")
    }
    zqa = {p: ffloat(v2b[p]["z_syn_dot_brvinyl_dft"]) for p in TRAIN_ALL + EXT_IDS}
    zqa_ok = all(v > 0 for v in zqa.values() if not math.isnan(v))

    out = {
        "fit_ids": FIT_IDS,
        "reproduction": {
            "beta": base["beta"], "R2": base["R2"], "Q2": base["Q2"],
            "gfull_json_beta": ref["beta"], "ok": repro_ok,
        },
        "constancy": constancy,
        "ext_spread": ext_spread,
        "near_constant_cut": NCUT,
        "sensitivity": sens,
        "level_mixing_audit": mixing,
        "z_qa": {"vals": zqa, "all_positive": zqa_ok},
    }
    (WORK / "v2b_gate_stats.json").write_text(
        json.dumps(json_sanitize(out), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("wrote", WORK / "v2b_gate_stats.json")


if __name__ == "__main__":
    main()
