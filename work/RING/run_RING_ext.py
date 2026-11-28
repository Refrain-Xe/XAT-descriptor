#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ring-trajectory diagnostic (dMe) evaluated on the extended set (3m-3aa, MTBE/Scheme 3).

dMe fails the training inclusion gate (collinearity / sign flip in M-A+dMe) and is
used solely as a non-fitted directional trajectory diagnostic to localize the 6,10-
disubstituted outliers (3o, 3p).

Writes:
  data/models_RING_ext_sidebyside.csv
  output/figures/fig_ring_parity.png
  work/RING/ring_ext_stats.json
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
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_F = ROOT / "output" / "figures"
WORK = ROOT / "work" / "RING"
for p in (OUT_F, WORK):
    p.mkdir(parents=True, exist_ok=True)

EXT_IDS = [f"3{c}" for c in "mnopqrstuvwxyz"] + ["3aa"]
FIT_IDS = ["3a", "3b", "3c", "3d", "3e", "3g", "3h", "3i", "3j", "3k", "3l"]
RING_SUB = ["3m", "3n", "3o", "3p"]
CENSORED = {"3m", "3n", "3q", "3r", "3aa"}
TRAIN_DME_MEAN = 0.0499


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
    den = math.sqrt(float(np.sum(rx**2) * np.sum(ry**2)))
    return float(np.sum(rx * ry) / den) if den else float("nan")


def pearson(x, y):
    x, y = np.asarray(x, float) - np.mean(x), np.asarray(y, float) - np.mean(y)
    den = math.sqrt(float(np.sum(x**2) * np.sum(y**2)))
    return float(np.sum(x * y) / den) if den else float("nan")


def main():
    ext = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "models_MA_Gfull_ext.csv")}
    ring = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "descriptors_ring_traj.csv")}
    ma = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "models_MA_Gfull.csv")}

    rows = []
    for pid in EXT_IDS:
        e, g = ext[pid], ring[pid]
        rows.append({
            "paper_id": pid, "series": e["series"], "ring_pattern": e["ring_pattern"],
            "vinyl_sub": e["vinyl_sub"], "vinyl_pos": e["vinyl_pos"],
            "censored": e["censored"], "ratio": e["ratio_syn_anti"],
            "dMe": float(g["dMe"]), "dMe_traj_syn": float(g["dMe_traj_syn"]),
            "dMe_traj_anti": float(g["dMe_traj_anti"]),
            "dMe_centered_vs_trainH": round(float(g["dMe"]) - TRAIN_DME_MEAN, 4),
            "pathVbur_traj_DISPLAY_ONLY_FAILED_GATE": float(g["pathVbur_traj"]),
            "dVinyl_DISPLAY_ONLY_FAILED_GATE": float(g["dVinyl"]),
            "ddOOP_vs_Cy": float(e["ddOOP_vs_Cy"]), "G_nsub": float(e["G_nsub_syn"]),
            "yhat_MA_frozen": float(e["ddG_pred_frozen"]), "ddG_exp": float(e["ddG_exp"]),
            "resid_exp_minus_pred": float(e["ddG_exp"]) - float(e["ddG_pred_frozen"]),
        })
    out_csv = ROOT / "data" / "models_RING_ext_sidebyside.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    def stats_block(sel):
        d = [r for r in rows if r["paper_id"] in sel]
        if len(d) < 3:
            return None
        dme = np.array([r["dMe"] for r in d])
        dmec = np.array([r["dMe_centered_vs_trainH"] for r in d])
        y = np.array([r["ddG_exp"] for r in d])
        pred = np.array([r["yhat_MA_frozen"] for r in d])
        resid = np.array([r["resid_exp_minus_pred"] for r in d])
        return {
            "n": len(d),
            "spearman_dMe_vs_ddGexp": spearman(dme, y),
            "pearson_dMe_vs_ddGexp": pearson(dme, y),
            "spearman_pred_vs_ddGexp": spearman(pred, y),
            "spearman_residMA_vs_dMe": spearman(resid, dme),
            "pearson_residMA_vs_dMe": pearson(resid, dme),
            "spearman_residMA_vs_dMe_centered": spearman(resid, dmec),
            "mae_MA_frozen": float(np.mean(np.abs(resid))),
            "rmse_MA_frozen": float(np.sqrt(np.mean(resid**2))),
            "ids": [r["paper_id"] for r in d],
        }

    noncens = [p for p in EXT_IDS if p not in CENSORED]
    stats = {
        "ext_all15": stats_block(set(EXT_IDS)),
        "ext_noncensored10": stats_block(set(noncens)),
        "ring_sub_3m3p": stats_block(set(RING_SUB)),
        "ring_sub_noncens_3o3p": stats_block({"3o", "3p"}),
    }
    order = sorted(rows, key=lambda r: r["dMe"])
    rank_check = {
        "dMe_lowest_two": [r["paper_id"] for r in order[:2]],
        "is_3o3p_lowest_two": {r["paper_id"] for r in order[:2]} == {"3o", "3p"},
        "dMe_order": [(r["paper_id"], round(r["dMe"], 3)) for r in order],
    }
    rs = stats["ring_sub_3m3p"]
    sign_note = {
        "pre_registered_coef": "e(dMe) < 0",
        "spearman_resid_vs_dMe_ring4": rs["spearman_residMA_vs_dMe"],
        "direction_consistent": rs["spearman_residMA_vs_dMe"] < 0,
    }
    stats_out = {
        "per_point": rows, "stats": stats, "rank_check": rank_check,
        "sign_check": sign_note, "train_dMe_mean": TRAIN_DME_MEAN,
    }
    (WORK / "ring_ext_stats.json").write_text(
        json.dumps(json_sanitize(stats_out), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------------- SI Figure S12
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15.0, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: parity
    axA.set_facecolor("#FAFAFC")
    axA.grid(True, linestyle=":", color="#CBD5E1", linewidth=0.7, zorder=0)
    xs_t = np.array([float(ma[p]["ddG_Y12h"]) for p in FIT_IDS])
    ys_t = np.array([float(ma[p]["yhat_MA_Gfull"]) for p in FIT_IDS])
    lim_a = (-1.95, 0.25)
    axA.plot(lim_a, lim_a, "--", color="#94A3B8", linewidth=1.1, zorder=1)
    b1, b0 = np.polyfit(xs_t, ys_t, 1)
    xr = np.array([float(xs_t.min()) - 0.05, float(xs_t.max()) + 0.05])
    axA.plot(xr, b0 + b1 * xr, color="#1D4ED8", linewidth=1.6, zorder=2)

    for p, x, y in zip(FIT_IDS, xs_t, ys_t):
        axA.scatter(x, y, s=36, c="#2563EB", edgecolors="#1E3A8A", linewidths=0.7, zorder=3)
    for r in rows:
        is_ring = r["paper_id"] in RING_SUB
        col = "#DC2626" if r["paper_id"] in ("3o", "3p") else ("#EA580C" if not is_ring else "#D97706")
        edge = "#991B1B" if r["paper_id"] in ("3o", "3p") else "#9A3412"
        if r["censored"] == "Y":
            axA.scatter(r["ddG_exp"], r["yhat_MA_frozen"], s=44, facecolors="#FFF7ED", edgecolors=edge, linewidths=1.4, zorder=4)
        else:
            axA.scatter(r["ddG_exp"], r["yhat_MA_frozen"], s=42, c=col, edgecolors=edge, linewidths=0.7, zorder=4)
        if r["paper_id"] in ("3m", "3n", "3o", "3p", "3q", "3z", "3aa"):
            off = {"3o": (-26, 6), "3p": (6, -12), "3m": (6, 4), "3n": (6, -10),
                   "3q": (-24, -12), "3z": (6, 6), "3aa": (-28, 6)}[r["paper_id"]]
            axA.annotate(
                r["paper_id"] + ("†" if r["censored"] == "Y" else ""),
                xy=(r["ddG_exp"], r["yhat_MA_frozen"]), xytext=off,
                textcoords="offset points", fontsize=7.6,
                fontweight="bold" if r["paper_id"] in ("3o", "3p") else "normal",
                color=edge,
            )

    axA.set_xlim(lim_a)
    axA.set_ylim(lim_a)
    axA.set_xticks([-1.5, -1.0, -0.5, 0.0])
    axA.set_yticks([-1.5, -1.0, -0.5, 0.0])
    axA.set_aspect("equal", adjustable="box")
    axA.set_xlabel("Experimental ΔΔG‡ (kcal/mol)", fontsize=9.0)
    axA.set_ylabel("Predicted ΔΔG‡ (kcal/mol)", fontsize=9.0)
    axA.set_title("(a) M-A|Gfull Parity (Train R² = 0.892)", fontsize=10.0, fontweight="bold", pad=8)

    # Panel B: ddG_exp vs dMe
    axB.set_facecolor("#FAFAFC")
    axB.grid(True, linestyle=":", color="#CBD5E1", linewidth=0.7, zorder=0)
    tm, tsd = TRAIN_DME_MEAN, 0.0317
    axB.axvspan(tm - 2 * tsd, tm + 2 * tsd, color="#DBEAFE", alpha=0.7, zorder=1)
    axB.text(tm, 0.16, "Unsubstituted H-baseline\n(train mean ± 2 SD)", ha="center", va="top",
             fontsize=7.3, color="#1E40AF")

    b_offs = {
        "3o": (6, -12), "3p": (6, 6), "3m": (-24, 9), "3n": (-28, 8),
        "3r": (-28, 8), "3q": (-28, -12), "3aa": (8, -14),
        "3y": (-22, -10), "3w": (-22, 6), "3u": (6, -10),
        "3t": (-20, 6), "3s": (6, 5), "3x": (6, -12), "3v": (6, 6), "3z": (6, -10),
    }
    for r in rows:
        pid = r["paper_id"]
        is_ring = pid in RING_SUB
        col = "#DC2626" if is_ring else "#EA580C"
        edge = "#991B1B" if is_ring else "#9A3412"
        if r["censored"] == "Y":
            axB.scatter(r["dMe"], r["ddG_exp"], s=46, facecolors="#FFF7ED", edgecolors=edge, linewidths=1.5, zorder=4)
        else:
            axB.scatter(r["dMe"], r["ddG_exp"], s=44, c=col, edgecolors=edge, linewidths=0.8, zorder=4)
        dx, dy = b_offs.get(pid, (6, 4))
        if pid in ("3m", "3n", "3o", "3p", "3r", "3q", "3aa", "3u", "3z", "3v"):
            axB.annotate(
                pid + ("†" if r["censored"] == "Y" else ""),
                xy=(r["dMe"], r["ddG_exp"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=7.6,
                fontweight="bold" if is_ring else "normal",
                color=edge,
                arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.5, shrinkA=0, shrinkB=3),
                zorder=5,
            )

    s10 = stats["ext_noncensored10"]
    axB.text(
        0.04, 0.58,
        f"3o/3p = lowest dMe\n  (−0.228 / −0.135 Å)\nNon-censored (n=10):\n  ρ = {s10['spearman_dMe_vs_ddGexp']:+.3f}",
        transform=axB.transAxes, va="center", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
    )
    axB.set_xlim(-0.30, 0.30)
    axB.set_ylim(-2.05, 0.25)
    axB.set_xlabel("dMe = d_traj(anti) − d_traj(syn) (Å)", fontsize=9.0)
    axB.set_ylabel("Experimental ΔΔG‡ (MTBE, kcal/mol)", fontsize=9.0)
    axB.set_title("(b) Exp ΔΔG‡ vs Trajectory Diagnostic dMe", fontsize=10.0, fontweight="bold", pad=8)

    # Panel C: residual (exp - pred) vs dMe
    axC.set_facecolor("#FAFAFC")
    axC.grid(True, linestyle=":", color="#CBD5E1", linewidth=0.7, zorder=0)
    axC.axvspan(tm - 2 * tsd, tm + 2 * tsd, color="#DBEAFE", alpha=0.55, zorder=1)
    axC.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=2)

    c_offs = {
        "3o": (7, -4), "3p": (7, -10), "3m": (10, 9), "3n": (-28, -11),
        "3r": (-28, -12), "3q": (-28, 12), "3aa": (10, -15),
        "3y": (-22, 6), "3w": (-22, -10), "3u": (7, 6), "3z": (7, -8),
    }
    for r in rows:
        pid = r["paper_id"]
        is_ring = pid in RING_SUB
        col = "#DC2626" if is_ring else "#EA580C"
        edge = "#991B1B" if is_ring else "#9A3412"
        if r["censored"] == "Y":
            axC.scatter(r["dMe"], r["resid_exp_minus_pred"], s=46, facecolors="#FFF7ED", edgecolors=edge, linewidths=1.5, zorder=4)
        else:
            axC.scatter(r["dMe"], r["resid_exp_minus_pred"], s=44, c=col, edgecolors=edge, linewidths=0.8, zorder=4)
        if pid in c_offs:
            dx, dy = c_offs[pid]
            axC.annotate(
                pid + ("†" if r["censored"] == "Y" else ""),
                xy=(r["dMe"], r["resid_exp_minus_pred"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=7.6,
                fontweight="bold" if is_ring else "normal",
                color=edge,
                arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.5, shrinkA=0, shrinkB=3),
                zorder=5,
            )

    r4 = stats["ring_sub_3m3p"]
    r15 = stats["ext_all15"]
    axC.text(
        0.96, 0.96,
        f"ρ(resid, dMe):\n  Ring 3m–3p (n=4): {r4['spearman_residMA_vs_dMe']:+.3f}\n"
        f"  Non-cens. (n=10): {s10['spearman_residMA_vs_dMe']:+.3f}\n"
        f"  All ext (n=15): {r15['spearman_residMA_vs_dMe']:+.3f}",
        transform=axC.transAxes, va="top", ha="right", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
    )
    axC.set_xlim(-0.30, 0.30)
    axC.set_ylim(-0.65, 1.65)
    axC.set_xlabel("dMe = d_traj(anti) − d_traj(syn) (Å)", fontsize=9.0)
    axC.set_ylabel("Residual: ΔΔG‡_exp − ΔΔG‡_pred (kcal/mol)", fontsize=9.0)
    axC.set_title("(c) M-A|Gfull Residual vs dMe", fontsize=10.0, fontweight="bold", pad=8)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markeredgecolor="#1E3A8A", markersize=6.5, label="Training 3a–3l (1,4-dioxane, 4 h)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DC2626", markeredgecolor="#991B1B", markersize=6.5, label="Ring-substituted 3m–3p (MTBE)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EA580C", markeredgecolor="#9A3412", markersize=6.5, label="Vinyl/scaffold 3q–3aa (MTBE)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFF7ED", markeredgecolor="#9A3412", markeredgewidth=1.3, markersize=6.5, label="Censored (>95:5 lower bound)†"),
    ]
    fig.suptitle(
        "Ring-Position Trajectory Diagnostic (dMe) Localizing 6,10-Disubstituted Outliers (3o, 3p)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.93])
    fig.savefig(OUT_F / "fig_ring_parity.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT_F / "fig_ring_parity.png")


if __name__ == "__main__":
    main()
