#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M-A|Gfull dual-descriptor calibration (1,4-dioxane, 4 h, n=11) and frozen-coefficient
extrapolation to MTBE (Scheme 3).

Pre-registered model form:
    ddG = a * ddOOP_vs_Cy + b * G_nsub + c    (expect a < 0, b < 0)

Writes:
  data/models_MA_Gfull.csv
  output/tables/model_results_MA_Gfull.csv
  output/tables/scheme3_extrapolation_MA_Gfull.csv
  output/figures/fig_MAg_full_extrapolation.png
  work/GFULL/ma_gfull_stats.json
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT_T = ROOT / "output" / "tables"
OUT_F = ROOT / "output" / "figures"
OUT_W = ROOT / "work" / "GFULL"
for p in (OUT_T, OUT_F, OUT_W):
    p.mkdir(parents=True, exist_ok=True)

R_GAS = 1.987204258e-3
T_K = 298.15
RT = R_GAS * T_K
RNG_SEED = 20260924
N_PERM = 2000

FIT_IDS = ["3a", "3b", "3c", "3d", "3e", "3g", "3h", "3i", "3j", "3k", "3l"]
Y_DIOXANE_IPR_SYN, Y_DIOXANE_IPR_ANTI = 57.0, 43.0
DDG_DIOXANE_IPR = -RT * math.log(Y_DIOXANE_IPR_SYN / Y_DIOXANE_IPR_ANTI)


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


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ffloat(x, default=np.nan):
    if x is None or x == "":
        return default
    try:
        return float(x)
    except Exception:
        return default


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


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
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        beta = ols(X[mask], y[mask])
        press += (y[i] - float(X[i] @ beta)) ** 2
    tss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - press / tss if tss > 0 else float("nan")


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
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = math.sqrt(float(np.sum(rx**2) * np.sum(ry**2)))
    return float(np.sum(rx * ry) / den) if den else float("nan")


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float(np.sum(x**2) * np.sum(y**2)))
    return float(np.sum(x * y) / den) if den else float("nan")


def coef_ci(X, y, beta, alpha=0.05):
    n, k = X.shape
    if n <= k:
        return [(float("nan"), float("nan"))] * k
    resid = y - X @ beta
    dof = n - k
    s2 = float(np.sum(resid**2)) / dof
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return [(float("nan"), float("nan"))] * k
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
    if X.shape[1] <= 2:
        return [1.0] * (X.shape[1] - 1)
    out = []
    for j in range(1, X.shape[1]):
        yj = X[:, j]
        Xo = np.delete(X, j, axis=1)
        beta = ols(Xo, yj)
        r2j = r2_score(yj, Xo @ beta)
        out.append(float("inf") if r2j >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2j)))
    return out


def perm_p_r2(X, y, obs, rng):
    count = 0
    for _ in range(N_PERM):
        yp = rng.permutation(y)
        r2p = r2_score(yp, X @ ols(X, yp))
        if r2p >= obs - 1e-15:
            count += 1
    return (count + 1) / (N_PERM + 1)


def fit_model(name, formula, terms, X_cols, y, ids, expect, rng, note=""):
    n, k = len(y), len(terms)
    X = np.column_stack([np.ones(n)] + X_cols)
    beta = ols(X, y)
    yhat = X @ beta
    resid = y - yhat
    r2 = r2_score(y, yhat)
    q2 = loo_q2(X, y)
    cis = coef_ci(X, y, beta)
    vifs = vif_values(X)
    p_perm = perm_p_r2(X, y, r2, rng)
    sign_rows = []
    for j, term in enumerate(terms):
        coef = float(beta[j + 1])
        exp_sign = expect.get(term, 0.0)
        if exp_sign < 0:
            chk = "OK a<0" if coef < 0 else f"VIOLATION (expect <0, got {coef:+.4f})"
        elif exp_sign > 0:
            chk = "OK a>0" if coef > 0 else f"VIOLATION (expect >0, got {coef:+.4f})"
        else:
            chk = "n/a"
        sign_rows.append(
            {
                "model": name,
                "formula": formula,
                "term": term,
                "coef": coef,
                "coef_ci_lo": cis[j + 1][0],
                "coef_ci_hi": cis[j + 1][1],
                "expect": "a<0" if exp_sign < 0 else ("a>0" if exp_sign > 0 else "—"),
                "sign_check": chk,
                "VIF": vifs[j] if j < len(vifs) else float("nan"),
                "intercept": float(beta[0]),
                "intercept_ci_lo": cis[0][0],
                "intercept_ci_hi": cis[0][1],
                "n": n,
                "k": k,
                "R2": r2,
                "Q2_LOO": q2,
                "dQ": q2 - r2,
                "Spearman_yhat_y": spearman(yhat, y),
                "Pearson_yhat_y": pearson(yhat, y),
                "p_perm": p_perm,
                "subset_ids": ";".join(ids),
                "note": note,
                "y_protocol": "1,4-dioxane (4 h)",
            }
        )
    return {
        "name": name,
        "formula": formula,
        "terms": terms,
        "ids": ids,
        "n": n,
        "k": k,
        "beta": [float(b) for b in beta],
        "coef_ci": cis,
        "vif": vifs,
        "r2": r2,
        "q2": q2,
        "dq": q2 - r2,
        "rho": spearman(yhat, y),
        "r": pearson(yhat, y),
        "p_perm": p_perm,
        "yhat": [float(v) for v in yhat],
        "resid": [float(v) for v in resid],
        "sign_rows": sign_rows,
        "note": note,
    }


def main() -> None:
    exp_dio = {r["paper_id"]: r for r in read_csv(DATA / "exp_dioxane_Nsub.csv")}
    exp_s3 = {r["paper_id"]: r for r in read_csv(DATA / "exp_scheme3_vs_dioxane.csv")}
    models_b = {r["paper_id"]: r for r in read_csv(DATA / "models_B.csv")}
    gfull = {r["paper_id"]: r for r in read_csv(DATA / "descriptors_Gfull_nsub.csv")}

    y_main = {}
    ratio_main = {}
    for pid in FIT_IDS:
        if pid == "3c":
            y_main[pid] = DDG_DIOXANE_IPR
            ratio_main[pid] = "57:43"
        else:
            y_main[pid] = float(exp_dio[pid]["ddG_exp_kcal"])
            ratio_main[pid] = exp_dio[pid]["ratio_syn_anti"]

    y_s3 = {pid: float(exp_s3[pid]["scheme3_ddG_exp_kcal"]) for pid in FIT_IDS}

    ddOOP = {pid: ffloat(models_b[pid]["ddOOP_vs_Cy"]) for pid in FIT_IDS}
    n_sub = {pid: models_b[pid]["N_sub"] for pid in FIT_IDS}
    n_class = {pid: models_b[pid]["N_class"] for pid in FIT_IDS}

    G_nsub, G_source, G_meta = {}, {}, {}
    for pid in FIT_IDS:
        if pid in gfull:
            G_nsub[pid] = float(gfull[pid]["G_nsub_syn"])
            G_source[pid] = gfull[pid]["G_source"]
            G_meta[pid] = {
                "d_BrX": gfull[pid].get("d_BrX_syn"),
                "theta": gfull[pid].get("theta_syn_deg"),
                "acc": gfull[pid].get("acc_cls_syn"),
                "G_anti": ffloat(gfull[pid].get("G_nsub_anti")),
                "dG": ffloat(gfull[pid].get("dG_G_nsub_syn_minus_anti")),
                "ester_sec": ffloat(gfull[pid].get("G_nsub_ester_secondary_syn")),
                "anti_short": gfull[pid].get("anti_short_contact_flag"),
                "file": gfull[pid].get("radical_file"),
                "level": gfull[pid].get("geom_level"),
            }
        else:
            raw = models_b[pid].get("G_nsub", "")
            src = models_b[pid].get("G_source", "MISSING")
            G_nsub[pid] = ffloat(raw, np.nan)
            G_source[pid] = src
            G_meta[pid] = {
                "d_BrX": "", "theta": "", "acc": "",
                "G_anti": float("nan"), "dG": float("nan"), "ester_sec": float("nan"),
                "anti_short": "", "file": "", "level": "TS_reference",
            }

    bz_g = gfull.get("3f")
    ma_ids = [pid for pid in FIT_IDS if not np.isnan(G_nsub[pid])]
    assert len(ma_ids) == 11, ma_ids

    rng = np.random.default_rng(RNG_SEED)
    y_A = np.array([y_main[p] for p in ma_ids], dtype=float)
    X_oop = np.array([ddOOP[p] for p in ma_ids], dtype=float)
    X_g = np.array([G_nsub[p] for p in ma_ids], dtype=float)

    M_A = fit_model(
        "M-A|Gfull",
        "ddG = a*ddOOP + b*G_nsub + c",
        ["ddOOP", "G_nsub"],
        [X_oop, X_g],
        y_A,
        ma_ids,
        {"ddOOP": -1.0, "G_nsub": -1.0},
        rng,
        note="Dual-descriptor QSSR model; 1,4-dioxane (4 h); n=11",
    )

    OLD_MA = {
        "a": -5.825765688399886, "b": -7.747974923211411, "c": -0.016225277269141265,
        "n": 7, "ids": ["3a", "3b", "3c", "3d", "3e", "3g", "3i"],
    }

    SIGMA_N_MAP = {"alkyl": 0.0, "carbamate": 1.0, "acyl": 1.0, "sulfonyl": 2.0}
    sigma_N = {pid: SIGMA_N_MAP[n_class[pid]] for pid in FIT_IDS}
    y_B = np.array([y_main[p] for p in FIT_IDS], dtype=float)
    X_sig = np.array([sigma_N[p] for p in FIT_IDS], dtype=float)
    M_B2S1 = fit_model(
        "M-B2-S1|refit",
        "ddG = a*sigma_N + c",
        ["sigma_N"],
        [X_sig],
        y_B,
        FIT_IDS,
        {"sigma_N": -1.0},
        rng,
        note="Substituent-class baseline (sigma_N); 1,4-dioxane (4 h); n=11",
    )

    def extrap_rows(model, feat_fn, label):
        beta = model["beta"]
        rows = []
        yhat_cy = None
        if feat_fn("3d") is not None:
            xcy = feat_fn("3d")
            yhat_cy = float(beta[0] + sum(b * xi for b, xi in zip(beta[1:], xcy)))
        for pid in FIT_IDS:
            x = feat_fn(pid)
            if x is None:
                continue
            yhat = float(beta[0] + sum(b * xi for b, xi in zip(beta[1:], x)))
            true = y_s3[pid]
            true_rel = true - y_s3["3d"]
            yhat_rel = (yhat - yhat_cy) if yhat_cy is not None else 0.0
            rows.append(
                {
                    "model": label,
                    "paper_id": pid,
                    "N_sub": n_sub[pid],
                    "yhat_scheme3_abs": yhat,
                    "true_scheme3_abs": true,
                    "resid_abs": yhat - true,
                    "yhat_scheme3_relCy": yhat_rel,
                    "true_scheme3_relCy": true_rel,
                    "resid_relCy": yhat_rel - true_rel,
                    "ddG_Y12h": y_main[pid],
                    "G_nsub": G_nsub[pid],
                    "G_source": G_source[pid],
                    "ipr_condition_sensitive": "Y" if pid == "3c" else "N",
                }
            )
        return rows

    def ext_metrics(rows, rel=True):
        key_y = "true_scheme3_relCy" if rel else "true_scheme3_abs"
        key_p = "yhat_scheme3_relCy" if rel else "yhat_scheme3_abs"
        yt = np.array([r[key_y] for r in rows], dtype=float)
        yp = np.array([r[key_p] for r in rows], dtype=float)
        err = yp - yt
        mare = float(np.mean(np.abs(err) / np.maximum(np.abs(yt), 0.10)))
        return {
            "n": len(rows),
            "MARE_floor0.10": mare,
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err**2))),
            "max_abs_resid": float(np.max(np.abs(err))),
            "Spearman": spearman(yp, yt),
            "Pearson": pearson(yp, yt),
        }

    ext_new = extrap_rows(M_A, lambda pid: (ddOOP[pid], G_nsub[pid]), "M-A|Gfull")
    ext_old = []
    beta_old = [OLD_MA["c"], OLD_MA["a"], OLD_MA["b"]]
    yhat_cy_old = float(beta_old[0] + beta_old[1] * ddOOP["3d"] + beta_old[2] * G_nsub["3d"])
    for pid in OLD_MA["ids"]:
        yhat = float(beta_old[0] + beta_old[1] * ddOOP[pid] + beta_old[2] * G_nsub[pid])
        true = y_s3[pid]
        true_rel = true - y_s3["3d"]
        ext_old.append(
            {
                "model": "M-A|old_n7",
                "paper_id": pid,
                "N_sub": n_sub[pid],
                "yhat_scheme3_abs": yhat,
                "true_scheme3_abs": true,
                "resid_abs": yhat - true,
                "yhat_scheme3_relCy": yhat - yhat_cy_old,
                "true_scheme3_relCy": true_rel,
                "resid_relCy": (yhat - yhat_cy_old) - true_rel,
                "ddG_Y12h": y_main[pid],
                "G_nsub": G_nsub[pid],
                "G_source": G_source[pid],
                "ipr_condition_sensitive": "Y" if pid == "3c" else "N",
            }
        )
    ext_b = extrap_rows(M_B2S1, lambda pid: (sigma_N[pid],), "M-B2-S1")

    ext_stats = {
        "M-A|Gfull_relCy": ext_metrics(ext_new, True),
        "M-A|Gfull_abs": ext_metrics(ext_new, False),
        "M-A|old_n7_relCy": ext_metrics(ext_old, True),
        "M-A|old_n7_abs": ext_metrics(ext_old, False),
        "M-B2-S1_relCy": ext_metrics(ext_b, True),
        "M-B2-S1_abs": ext_metrics(ext_b, False),
        "M-A|Gfull_relCy_drop_iPr": ext_metrics([r for r in ext_new if r["paper_id"] != "3c"], True),
        "M-A|old_n7_relCy_drop_iPr": ext_metrics([r for r in ext_old if r["paper_id"] != "3c"], True),
        "M-B2-S1_relCy_drop_iPr": ext_metrics([r for r in ext_b if r["paper_id"] != "3c"], True),
    }

    ext_all = ext_new + ext_old + ext_b
    write_csv(OUT_T / "scheme3_extrapolation_MA_Gfull.csv", ext_all, list(ext_all[0].keys()))

    mf_rows = []
    for pid in FIT_IDS:
        i = ma_ids.index(pid)
        mf_rows.append(
            {
                "paper_id": pid,
                "N_sub": n_sub[pid],
                "N_class": n_class[pid],
                "ddG_Y12h": y_main[pid],
                "ratio_Y12h": ratio_main[pid],
                "ddG_scheme3": y_s3[pid],
                "ratio_scheme3": exp_s3[pid]["scheme3_ratio_syn_anti"],
                "ddOOP_vs_Cy": ddOOP[pid],
                "G_nsub": G_nsub[pid],
                "G_source": G_source[pid],
                "G_d_BrX_syn": G_meta[pid].get("d_BrX", ""),
                "G_theta_syn_deg": G_meta[pid].get("theta", ""),
                "G_acc_cls_syn": G_meta[pid].get("acc", ""),
                "G_nsub_anti": G_meta[pid].get("G_anti", ""),
                "G_ester_secondary": G_meta[pid].get("ester_sec", ""),
                "anti_short_contact": G_meta[pid].get("anti_short", ""),
                "sigma_N": sigma_N[pid],
                "in_MA_Gfull": "Y",
                "yhat_MA_Gfull": M_A["yhat"][i],
                "resid_MA_Gfull": M_A["resid"][i],
                "yhat_MB2S1": M_B2S1["yhat"][FIT_IDS.index(pid)],
                "resid_MB2S1": M_B2S1["resid"][FIT_IDS.index(pid)],
            }
        )
    if bz_g:
        mf_rows.append(
            {
                "paper_id": "3f",
                "N_sub": "Bz",
                "N_class": "acyl",
                "ddG_Y12h": "",
                "ratio_Y12h": "none",
                "ddG_scheme3": "",
                "ratio_scheme3": "",
                "ddOOP_vs_Cy": ffloat(models_b.get("3f", {}).get("ddOOP_vs_Cy", "")),
                "G_nsub": bz_g["G_nsub_syn"],
                "G_source": bz_g["G_source"],
                "G_d_BrX_syn": bz_g.get("d_BrX_syn", ""),
                "G_theta_syn_deg": bz_g.get("theta_syn_deg", ""),
                "G_acc_cls_syn": bz_g.get("acc_cls_syn", ""),
                "G_nsub_anti": bz_g.get("G_nsub_anti", ""),
                "G_ester_secondary": bz_g.get("G_nsub_ester_secondary_syn", ""),
                "anti_short_contact": bz_g.get("anti_short_contact_flag", ""),
                "sigma_N": 1.0,
                "in_MA_Gfull": "N_no_y",
                "yhat_MA_Gfull": "",
                "resid_MA_Gfull": "",
                "yhat_MB2S1": "",
                "resid_MB2S1": "",
            }
        )
    write_csv(DATA / "models_MA_Gfull.csv", mf_rows, list(mf_rows[0].keys()))

    result_rows = [dict(sr) for sr in M_A["sign_rows"]] + [dict(sr) for sr in M_B2S1["sign_rows"]]
    for label, stats in ext_stats.items():
        result_rows.append(
            {
                "tag": "extrapolation_scheme3",
                "model": label,
                "formula": "frozen 1,4-dioxane (4 h) coeffs -> MTBE/Scheme 3 (no refit)",
                "term": "(summary)",
                "coef": "",
                "coef_ci_lo": "",
                "coef_ci_hi": "",
                "expect": "—",
                "sign_check": f"Spearman={stats['Spearman']:.3f}",
                "VIF": "",
                "intercept": "",
                "intercept_ci_lo": "",
                "intercept_ci_hi": "",
                "n": stats["n"],
                "k": "",
                "R2": "",
                "Q2_LOO": "",
                "dQ": "",
                "Spearman_yhat_y": stats["Spearman"],
                "Pearson_yhat_y": stats["Pearson"],
                "p_perm": "",
                "subset_ids": "",
                "note": f"MARE={stats['MARE_floor0.10']:.3f}; MAE={stats['MAE']:.3f}; RMSE={stats['RMSE']:.3f}; max|e|={stats['max_abs_resid']:.3f}",
                "y_protocol": "scheme3/MTBE extrapolation",
            }
        )
    res_fields = [
        "tag", "model", "formula", "term", "coef", "coef_ci_lo", "coef_ci_hi",
        "expect", "sign_check", "VIF", "intercept", "intercept_ci_lo", "intercept_ci_hi",
        "n", "k", "R2", "Q2_LOO", "dQ", "Spearman_yhat_y", "Pearson_yhat_y", "p_perm",
        "subset_ids", "note", "y_protocol",
    ]
    for r in result_rows:
        r.setdefault("tag", "main")
    write_csv(OUT_T / "model_results_MA_Gfull.csv", result_rows, res_fields)

    stats_out = {
        "model_MA_Gfull": {k: M_A[k] for k in ("name", "formula", "n", "k", "beta", "coef_ci", "vif", "r2", "q2", "dq", "rho", "r", "p_perm", "ids", "yhat", "resid", "note")},
        "model_MB2S1_refit": {k: M_B2S1[k] for k in ("name", "formula", "n", "k", "beta", "coef_ci", "vif", "r2", "q2", "dq", "rho", "r", "p_perm", "ids", "yhat", "resid", "note")},
        "extrapolation_scheme3": ext_stats,
        "G_new_points": {
            pid: {
                "G_nsub_syn": G_nsub[pid],
                "G_source": G_source[pid],
                **{k: v for k, v in G_meta[pid].items() if k != "file"},
                "file": G_meta[pid].get("file"),
            }
            for pid in ("3h", "3j", "3k", "3l")
        },
        "G_bz_store_only": None if not bz_g else {
            "G_nsub_syn": bz_g["G_nsub_syn"],
            "G_nsub_anti": bz_g["G_nsub_anti"],
            "G_source": bz_g["G_source"],
        },
        "y_protocol": "dioxane_4h",
        "seed": RNG_SEED,
        "n_perm": N_PERM,
    }
    (OUT_W / "ma_gfull_stats.json").write_text(
        json.dumps(json_sanitize(stats_out), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------------- SI Figure S10
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), dpi=300, sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    display_names = {
        "3a": "Me (3a)",
        "3b": "nBu (3b)",
        "3c": "iPr (3c)",
        "3d": "Cy (3d)",
        "3e": "Bn (3e)",
        "3g": "Boc (3g)",
        "3h": "Cbz (3h)",
        "3i": "SO2Et (3i)",
        "3j": "Tos (3j)",
        "3k": "4-tBuPhSO2 (3k)",
        "3l": "SO2PhF (3l)",
    }

    offsets_left = {
        "3a": (10, -2),
        "3b": (10, -11),
        "3c": (-56, -11),
        "3d": (9, 7),
        "3e": (-56, 7),
        "3g": (-24, -16),
        "3h": (8, -4),
        "3i": (9, -10),
        "3j": (-62, 8),
        "3k": (-88, 0),
        "3l": (8, 7),
    }
    offsets_right = {
        "3a": (10, -4),
        "3b": (10, -15),
        "3c": (-55, -2),
        "3d": (10, 12),
        "3e": (-55, 8),
        "3g": (8, -3),
        "3h": (8, -3),
        "3i": (11, -11),
        "3j": (11, 4),
        "3k": (11, 13),
        "3l": (11, 12),
    }

    panels = [
        (axes[0], ext_new, ext_stats["M-A|Gfull_relCy"], "M-A|Gfull (dual-descriptor model)", offsets_left),
        (axes[1], ext_b, ext_stats["M-B2-S1_relCy"], "M-B2-S1 (substituent-class baseline)", offsets_right),
    ]
    lim_lo, lim_hi = -1.82, 0.25
    ticks = [-1.5, -1.0, -0.5, 0.0]

    for ax, rows_p, st_p, title, off_map in panels:
        ax.set_facecolor("#FAFAFC")
        ax.grid(True, linestyle=":", color="#CBD5E1", linewidth=0.7, zorder=0)
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color="#94A3B8", linewidth=1.2, zorder=1, label="1:1 reference")
        ax.axhline(0.0, color="#CBD5E1", linewidth=0.8, zorder=1)
        ax.axvline(0.0, color="#CBD5E1", linewidth=0.8, zorder=1)

        for r in rows_p:
            pid = r["paper_id"]
            xv = r["yhat_scheme3_relCy"]
            yv = r["true_scheme3_relCy"]
            if pid == "3c":
                col, mk, sz = "#DC2626", "D", 54
            elif pid in ("3h", "3j", "3k", "3l"):
                col, mk, sz = "#EA580C", "o", 56
            else:
                col, mk, sz = "#2563EB", "o", 56
            ax.scatter(xv, yv, s=sz, c=col, marker=mk, edgecolors="#1E293B", linewidths=0.8, zorder=3)
            dx, dy = off_map[pid]
            ax.annotate(
                display_names[pid],
                xy=(xv, yv),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
                color="#1E293B",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6, shrinkA=0, shrinkB=3),
                zorder=4,
            )

        stats_txt = (
            f"n = {st_p['n']}\n"
            f"Spearman ρ = {st_p['Spearman']:.3f}\n"
            f"MAE = {st_p['MAE']:.3f} kcal/mol\n"
            f"max|e| = {st_p['max_abs_resid']:.3f} kcal/mol\n"
            f"MARE = {st_p['MARE_floor0.10']:.3f}"
        )
        ax.text(
            0.04, 0.96, stats_txt,
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
            zorder=5,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Predicted ΔΔG‡ vs Cy (kcal/mol, frozen 4 h coeffs)", fontsize=9.5, color="#1E293B")

    axes[0].set_ylabel("Experimental ΔΔG‡ vs Cy (kcal/mol, MTBE)", fontsize=9.5, color="#1E293B")

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markeredgecolor="#1E293B", markersize=7, label="Alkyl / Boc / SO2Et"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EA580C", markeredgecolor="#1E293B", markersize=7, label="Cbz / sulfonyl radical-probe G"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#DC2626", markeredgecolor="#1E293B", markersize=6.5, label="N-iPr (3c)"),
        Line2D([0], [0], linestyle="--", color="#94A3B8", linewidth=1.2, label="1:1 parity"),
    ]
    fig.suptitle(
        "Cross-Condition Extrapolation to MTBE (Scheme 3) with Frozen 1,4-Dioxane (4 h) Coefficients",
        fontsize=12, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.93])
    fig.savefig(OUT_F / "fig_MAg_full_extrapolation.png", dpi=300)
    plt.close(fig)

    print("=== M-A|Gfull ===")
    print(f"n={M_A['n']} a={M_A['beta'][1]:.4f} b={M_A['beta'][2]:.4f} R2={M_A['r2']:.4f} Q2={M_A['q2']:.4f} p={M_A['p_perm']:.4f}")
    print("wrote:", DATA / "models_MA_Gfull.csv")
    print("wrote:", OUT_T / "model_results_MA_Gfull.csv")
    print("wrote:", OUT_T / "scheme3_extrapolation_MA_Gfull.csv")
    print("wrote:", OUT_F / "fig_MAg_full_extrapolation.png")


if __name__ == "__main__":
    main()
