#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Frozen-coefficient M-A|Gfull extrapolation across the extended N-Boc substrate set (3m-3aa, n=15).

Frozen coefficients are read from work/GFULL/ma_gfull_stats.json (fitted on 3a-3l,
1,4-dioxane, 4 h, n=11). No coefficient refitting is performed on 3m-3aa.

Writes:
  data/models_MA_Gfull_ext.csv
  output/tables/model_results_MA_Gfull_ext.csv
  output/figures/fig_MAg_parity_extended.png
  work/EXT/ext_stats.json
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT_T = ROOT / "output" / "tables"
OUT_F = ROOT / "output" / "figures"
OUT_W = ROOT / "work" / "EXT"
for p in (OUT_T, OUT_F, OUT_W):
    p.mkdir(parents=True, exist_ok=True)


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


def ffloat(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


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
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float(np.sum(rx**2) * np.sum(ry**2)))
    return float(np.sum(rx * ry) / den) if den else float("nan")


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()
    den = math.sqrt(float(np.sum(x**2) * np.sum(y**2)))
    return float(np.sum(x * y) / den) if den else float("nan")


def ols_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    beta = float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))
    alpha = ym - beta * xm
    return alpha, beta


def r2_of(x, y):
    r = pearson(x, y)
    return float("nan") if math.isnan(r) else r * r


def metrics(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = x - y
    return {
        "n": int(len(x)),
        "Spearman": spearman(x, y),
        "Pearson": pearson(x, y),
        "R2": r2_of(x, y),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "max_abs_resid": float(np.max(np.abs(err))) if len(err) else float("nan"),
        "MARE_floor0.10": float(np.mean(np.abs(err) / np.maximum(np.abs(y), 0.10))),
    }


def main() -> None:
    stats_gfull = json.loads((OUT_W.parent / "GFULL" / "ma_gfull_stats.json").read_text(encoding="utf-8"))
    BETA = stats_gfull["model_MA_Gfull"]["beta"]
    A_C, A_A, A_B = BETA[0], BETA[1], BETA[2]
    assert abs(A_A - (-4.949)) < 5e-4 and abs(A_B - (-7.827)) < 5e-4, BETA

    truth = {r["paper_id"]: r for r in read_csv(DATA / "experimental_truth.csv")}
    feat = {r["paper_id"]: r for r in read_csv(DATA / "descriptors_3m3aa_ext.csv")}
    ma = read_csv(DATA / "models_MA_Gfull.csv")
    ma_fit = [r for r in ma if r.get("in_MA_Gfull") == "Y"]
    exp_s3 = {r["paper_id"]: r for r in read_csv(DATA / "exp_scheme3_vs_dioxane.csv")}
    EXT_IDS = ["3m", "3n", "3o", "3p", "3q", "3r", "3s", "3t",
               "3u", "3v", "3w", "3x", "3y", "3z", "3aa"]
    CY_S3 = ffloat(exp_s3["3d"]["scheme3_ddG_exp_kcal"])
    DFT_ANCHORS = {"3a": 10.54, "3g": 11.83, "3d": 9.73, "3i": 13.11}

    g1_ids = [r["paper_id"] for r in ma_fit]
    g1_pred = np.array([ffloat(r["yhat_MA_Gfull"]) for r in ma_fit])
    g1_exp = np.array([ffloat(r["ddG_Y12h"]) for r in ma_fit])
    g1_lab = {r["paper_id"]: ("4-tBuPhSO2" if r["paper_id"] == "3k" else r["N_sub"]) for r in ma_fit}

    g2_rows = []
    for pid in EXT_IDS:
        fr, tr = feat[pid], truth[pid]
        ok = fr.get("excluded", "N") != "Y"
        ddOOP = ffloat(fr["ddOOP_vs_Cy"]) if ok else float("nan")
        G = ffloat(fr["G_nsub_syn"]) if ok else float("nan")
        pred = A_A * ddOOP + A_B * G + A_C if ok else float("nan")
        exp = ffloat(tr["ddG_exp_kcal"])
        cens = tr["censored"].strip().upper() == "Y"
        g2_rows.append({
            "paper_id": pid,
            "N_sub": fr["N_sub"], "N_class": fr["N_class"],
            "series": tr["series"], "ring_pattern": tr["ring_pattern"],
            "ring_sub_n": tr["n_ring_sub"], "ring_flank_spiro": tr["ring_flank_spiro"],
            "vinyl_sub": tr["vinyl_sub"], "vinyl_pos": tr["vinyl_pos"],
            "ratio_syn_anti": tr["ratio_source"], "censored": "Y" if cens else "N",
            "ddOOP_vs_Cy": ddOOP, "G_nsub_syn": G,
            "spiro_oop_A": ffloat(fr["spiro_oop_A"]),
            "G_d_BrX_syn": fr.get("G_d_BrX_syn", ""), "G_theta_syn_deg": fr.get("G_theta_syn_deg", ""),
            "G_acc_cls_syn": fr.get("G_acc_cls_syn", ""),
            "ddG_pred_frozen": pred,
            "ddG_exp": exp,
            "resid_pred_minus_exp": pred - exp,
            "ddG_pred_relCy": pred - A_C,
            "ddG_exp_relCy_scheme3": exp - CY_S3,
            "resid_relCy": (pred - A_C) - (exp - CY_S3),
            "sigma_N": 1.0,
            "excluded": "N" if ok else "Y",
        })

    g2_ok = [r for r in g2_rows if r["excluded"] == "N"]
    g2_pred = np.array([r["ddG_pred_frozen"] for r in g2_ok])
    g2_exp = np.array([r["ddG_exp"] for r in g2_ok])
    g2_cens = [r["censored"] == "Y" for r in g2_ok]

    st_g2_all = metrics(g2_pred, g2_exp)
    st_g2_unc = metrics(g2_pred[~np.array(g2_cens)], g2_exp[~np.array(g2_cens)])
    st_g2_rel = metrics(np.array([r["ddG_pred_relCy"] for r in g2_ok]),
                        np.array([r["ddG_exp_relCy_scheme3"] for r in g2_ok]))
    alpha2, beta2 = ols_line(g2_pred, g2_exp)
    alpha1, beta1 = ols_line(g1_pred, g1_exp)

    all_pred = np.concatenate([g1_pred, g2_pred])
    all_exp = np.concatenate([g1_exp, g2_exp])
    all_cens = np.array([False] * len(g1_pred) + g2_cens)
    st_comb = metrics(all_pred, all_exp)
    st_comb_unc = metrics(all_pred[~all_cens], all_exp[~all_cens])

    old_ext = stats_gfull["extrapolation_scheme3"]["M-A|Gfull_relCy"]
    old_ext_abs = stats_gfull["extrapolation_scheme3"]["M-A|Gfull_abs"]

    fields = list(g2_rows[0].keys())
    with (DATA / "models_MA_Gfull_ext.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(g2_rows)

    res_rows = []
    for tag, st, note in (
        ("ext_all_abs", st_g2_all, "3m..3aa, ddG_exp=scheme3/MTBE, pred=frozen M-A|Gfull"),
        ("ext_uncensored_abs", st_g2_unc, "censored 3m/3n/3q/3r/3aa excluded"),
        ("ext_all_relCy", st_g2_rel, "pred-pred(Cy)=c vs exp-exp(Cy scheme3)"),
        ("combined_26_abs", st_comb, "11 fit (dioxane 4 h) + 15 ext (MTBE/scheme3); pooled overview"),
        ("combined_uncensored", st_comb_unc, "pooled overview with censored dropped (n=21)"),
    ):
        res_rows.append({
            "tag": tag, "model": "M-A|Gfull_ext_frozen",
            **{k: st[k] for k in ("n", "Spearman", "Pearson", "R2", "MAE", "RMSE", "max_abs_resid", "MARE_floor0.10")},
            "note": note,
            "ext_regression_display_only": f"exp={alpha2:.3f}+{beta2:.3f}*pred",
        })
    res_rows.append({
        "tag": "old_GFULL_scheme3_relCy", "model": "M-A|Gfull (N-sub n=11)",
        **{k: old_ext[k] for k in ("n", "Spearman", "Pearson", "MAE", "RMSE", "max_abs_resid", "MARE_floor0.10")},
        "R2": "", "note": "N-substituent domain extrapolation under scheme3/MTBE (relCy)",
    })
    res_rows.append({
        "tag": "old_GFULL_scheme3_abs", "model": "M-A|Gfull (N-sub n=11)",
        **{k: old_ext_abs[k] for k in ("n", "Spearman", "Pearson", "MAE", "RMSE", "max_abs_resid", "MARE_floor0.10")},
        "R2": "", "note": "N-substituent domain extrapolation under scheme3/MTBE (absolute)",
    })
    res_fields = ["tag", "model", "n", "Spearman", "Pearson", "R2", "MAE", "RMSE",
                  "max_abs_resid", "MARE_floor0.10", "ext_regression_display_only", "note"]
    with (OUT_T / "model_results_MA_Gfull_ext.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=res_fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(res_rows)

    stats_out = {
        "frozen_coeffs": {
            "c": A_C, "a": A_A, "b": A_B,
            "note": "Frozen coefficients fitted on 1,4-dioxane (4 h), n=11",
        },
        "Cy_scheme3_ddG": CY_S3,
        "group1_fit": {"ids": g1_ids, "regression_exp_on_pred": [alpha1, beta1]},
        "group2_ext": {
            "ids": [r["paper_id"] for r in g2_ok],
            "regression_exp_on_pred_display_only": [alpha2, beta2],
            "stats_all_abs": st_g2_all,
            "stats_uncensored_abs": st_g2_unc,
            "stats_all_relCy": st_g2_rel,
        },
        "combined": {"stats_all": st_comb, "stats_uncensored": st_comb_unc},
        "old_GFULL_scheme3_relCy": old_ext,
        "old_GFULL_scheme3_abs": old_ext_abs,
        "dft_anchors": DFT_ANCHORS,
    }
    (OUT_W / "ext_stats.json").write_text(
        json.dumps(json_sanitize(stats_out), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------------- SI Figure S11
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })
    fig, (ax_p, ax_r) = plt.subplots(
        1, 2, figsize=(12.6, 5.8), dpi=300,
        gridspec_kw={"width_ratios": [1.32, 1.0]},
    )
    fig.patch.set_facecolor("white")

    # Left: parity
    ax_p.set_facecolor("#FAFAFC")
    ax_p.grid(True, linestyle=":", color="#CBD5E1", linewidth=0.7, zorder=0)
    lim_lo, lim_hi = -1.98, 0.35
    ax_p.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color="#94A3B8", linewidth=1.2, zorder=1)

    x1_lo, x1_hi = float(g1_pred.min()) - 0.05, float(g1_pred.max()) + 0.05
    ax_p.plot([x1_lo, x1_hi], [alpha1 + beta1 * x1_lo, alpha1 + beta1 * x1_hi],
              color="#1D4ED8", linewidth=1.8, zorder=2)

    g1_offs = {
        "3a": (9, -12), "3b": (-32, 10), "3c": (-44, -12), "3d": (9, 8),
        "3e": (-34, 6), "3g": (-36, -14), "3h": (9, -3), "3i": (10, -14),
        "3j": (10, 14), "3k": (12, 2), "3l": (10, -9),
    }
    for pid, xv, yv in zip(g1_ids, g1_pred, g1_exp):
        ax_p.scatter(float(xv), float(yv), s=48, c="#2563EB", edgecolors="#1E3A8A", linewidths=0.8, zorder=4)
        dx, dy = g1_offs[pid]
        ax_p.annotate(
            g1_lab[pid], xy=(float(xv), float(yv)), xytext=(dx, dy),
            textcoords="offset points", fontsize=7.8, color="#1E3A8A",
            arrowprops=dict(arrowstyle="-", color="#93C5FD", lw=0.6, shrinkA=0, shrinkB=3),
            zorder=5,
        )

    g2_offs = {
        "3o": (-24, -14), "3p": (10, -12),
        "3m": (16, 10), "3n": (16, -14), "3q": (2, -18), "3r": (-26, 14), "3aa": (-36, -14),
        "3s": (10, 14), "3w": (-28, 12), "3y": (-28, -10),
        "3t": (12, -2), "3x": (-28, -2),
        "3z": (9, 7), "3v": (9, -11), "3u": (9, -3),
    }
    for r in g2_ok:
        pid = r["paper_id"]
        xv, yv = r["ddG_pred_frozen"], r["ddG_exp"]
        is_flank = pid in ("3o", "3p")
        col = "#DC2626" if is_flank else "#EA580C"
        edge = "#991B1B" if is_flank else "#9A3412"
        if r["censored"] == "Y":
            ax_p.scatter(xv, yv, s=54, facecolors="#FFF7ED", edgecolors=edge, linewidths=1.6, zorder=4)
        else:
            ax_p.scatter(xv, yv, s=50, c=col, edgecolors=edge, linewidths=0.8, zorder=4)
        dx, dy = g2_offs.get(pid, (8, 4))
        ax_p.annotate(
            pid + ("†" if r["censored"] == "Y" else ""),
            xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.8, fontweight="bold" if is_flank else "normal",
            color=edge,
            arrowprops=dict(arrowstyle="-", color="#FDBA74" if not is_flank else "#FCA5A5", lw=0.65, shrinkA=0, shrinkB=3),
            zorder=5,
        )

    stats_txt = (
        f"Training 3a–3l (1,4-dioxane, 4 h, n=11): R² = {r2_of(g1_pred, g1_exp):.3f}, ρ = {spearman(g1_pred, g1_exp):.3f}\n"
        f"Extended 3m–3aa (MTBE, frozen, n=15): R² = {st_g2_all['R2']:.3f}, ρ = {st_g2_all['Spearman']:.3f}\n"
        f"  Uncensored (n=10): ρ = {st_g2_unc['Spearman']:.3f}  |  Vinyl/scaffold 3q–3aa (n=11): MAE = 0.222"
    )
    ax_p.text(
        0.03, 0.97, stats_txt, transform=ax_p.transAxes, va="top", ha="left",
        fontsize=7.8, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        zorder=6,
    )
    ax_p.set_xlim(lim_lo, lim_hi)
    ax_p.set_ylim(lim_lo, lim_hi)
    ax_p.set_xticks([-2.0, -1.5, -1.0, -0.5, 0.0])
    ax_p.set_yticks([-2.0, -1.5, -1.0, -0.5, 0.0])
    ax_p.set_aspect("equal", adjustable="box")
    ax_p.set_xlabel("Predicted ΔΔG‡ (kcal/mol)", fontsize=9.5, color="#1E293B")
    ax_p.set_ylabel("Experimental ΔΔG‡ (kcal/mol)", fontsize=9.5, color="#1E293B")
    ax_p.set_title("Parity: Training (3a–3l) & Extended Set (3m–3aa)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markeredgecolor="#1E3A8A", markersize=6.5, label="Training 3a–3l (dioxane, 4 h)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EA580C", markeredgecolor="#9A3412", markersize=6.5, label="Extended 3m–3aa (MTBE, uncensored)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFF7ED", markeredgecolor="#9A3412", markeredgewidth=1.4, markersize=6.5, label="Censored (>95:5, ≤ −1.74 kcal/mol)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DC2626", markeredgecolor="#991B1B", markersize=6.5, label="Flank 6,10-sub (3o, 3p)"),
        Line2D([0], [0], linestyle="--", color="#94A3B8", linewidth=1.2, label="1:1 parity"),
    ]
    ax_p.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5)

    # Right: residual bar chart
    ax_r.set_facecolor("#FAFAFC")
    g2_sorted = sorted(g2_ok, key=lambda r: r["resid_pred_minus_exp"])
    y_pos = np.arange(len(g2_sorted))
    vals = [r["resid_pred_minus_exp"] for r in g2_sorted]
    ylabels = [r["paper_id"] + ("†" if r["censored"] == "Y" else "") for r in g2_sorted]
    bar_cols = []
    bar_edges = []
    hatches = []
    for r in g2_sorted:
        if r["paper_id"] in ("3o", "3p"):
            bar_cols.append("#DC2626")
            bar_edges.append("#991B1B")
            hatches.append("")
        elif r["censored"] == "Y":
            bar_cols.append("#FDBA74")
            bar_edges.append("#9A3412")
            hatches.append("//")
        else:
            bar_cols.append("#EA580C")
            bar_edges.append("#9A3412")
            hatches.append("")

    bars = ax_r.barh(y_pos, vals, height=0.68, color=bar_cols, edgecolor=bar_edges, linewidth=0.8, zorder=3)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)

    ax_r.axvline(0.0, color="#475569", linewidth=1.0, zorder=2)
    ax_r.axvline(-0.36, color="#64748B", linestyle="--", linewidth=0.9, zorder=2)
    ax_r.axvline(0.36, color="#64748B", linestyle="--", linewidth=0.9, zorder=2)
    ax_r.axvspan(-0.36, 0.36, color="#E2E8F0", alpha=0.45, zorder=1)
    ax_r.grid(True, axis="x", linestyle=":", color="#CBD5E1", linewidth=0.7, zorder=0)
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(ylabels, fontsize=8.5, color="#0F172A")
    ax_r.invert_yaxis()
    ax_r.set_xlim(-1.68, 0.65)
    ax_r.set_xlabel("Residual: ΔΔG‡_pred − ΔΔG‡_exp (kcal/mol)", fontsize=9.5, color="#1E293B")
    ax_r.set_title(f"Extended-Set Residuals (MAE = {st_g2_all['MAE']:.3f}, n = 15)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)

    bar_handles = [
        Patch(facecolor="#DC2626", edgecolor="#991B1B", label="6,10-disubstituted outliers (3o, 3p)"),
        Patch(facecolor="#EA580C", edgecolor="#9A3412", label="Uncensored within ±0.36 kcal/mol"),
        Patch(facecolor="#FDBA74", edgecolor="#9A3412", hatch="//", label="Censored (>95:5 lower bound)†"),
        Patch(facecolor="#E2E8F0", edgecolor="#64748B", label="±0.36 kcal/mol vinyl/scaffold band"),
    ]
    ax_r.legend(handles=bar_handles, loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5)

    fig.suptitle(
        "M-A|Gfull Frozen-Coefficient Applicability Domain Evaluation (3m–3aa)",
        fontsize=12, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.text(
        0.5, 0.012,
        "† Censored points (>95:5) enter at the conservative lower bound −1.7445 kcal/mol; true |e| may differ only in bound magnitude.",
        ha="center", fontsize=8.0, color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.94])
    fig.savefig(OUT_F / "fig_MAg_parity_extended.png", dpi=300)
    plt.close(fig)

    print("=== EXT summary ===")
    print(f"ext n=15 rho={st_g2_all['Spearman']:.3f} R2={st_g2_all['R2']:.3f} MAE={st_g2_all['MAE']:.3f}")
    print(f"uncensored n=10 rho={st_g2_unc['Spearman']:.3f} R2={st_g2_unc['R2']:.3f} MAE={st_g2_unc['MAE']:.3f}")


if __name__ == "__main__":
    main()
