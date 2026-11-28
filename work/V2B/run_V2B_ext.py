#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
In-plane steric buried-volume maps and TS-cone %Vbur diagnostic across 3a-3aa.

Writes:
  data/models_V2B_ext_sidebyside.csv
  output/figures/fig_v2b_inplane_map.png
  work/V2B/v2b_ext_stats.json
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "V2B"
OUT_F = ROOT / "output" / "figures"
for p in (WORK, OUT_F):
    p.mkdir(parents=True, exist_ok=True)

EXT_IDS = [f"3{c}" for c in "mnopqrstuvwxyz"] + ["3aa"]
FIT_IDS = ["3a", "3b", "3c", "3d", "3e", "3g", "3h", "3i", "3j", "3k", "3l"]
CENSORED = {"3m", "3n", "3q", "3r", "3aa"}
RING_SUB = ["3m", "3n", "3o", "3p"]
PHI_ANTI = 180.90848887441993
PHI_SYN = 187.63980055350692
AZ_STEP = 22.5
GATE_PASS = {
    "dVbur_TS_r2.6", "Vbur_inplane_mean_r2.4", "Vbur_inplane_mean_r2.8",
    "Vbur_inplane_antiwin_r2.4", "Vbur_inplane_antiwin_r2.8",
    "Vbur_inplane_max_r2.4", "Vbur_inplane_max_r2.8",
}
GATE_FAIL = {"dVbur_TS_r2.1", "dVbur_TS_r2.3"}
LEVEL_BASE = {
    "xtb_relaxed": {
        "Vbur_inplane_mean_r2.4": 93.397, "Vbur_inplane_mean_r2.8": 88.888,
        "Vbur_inplane_antiwin_r2.4": 89.45, "Vbur_inplane_antiwin_r2.8": 76.67,
    },
    "dft_single": {
        "Vbur_inplane_mean_r2.4": 93.397, "Vbur_inplane_mean_r2.8": 88.888,
        "Vbur_inplane_antiwin_r2.4": 89.98, "Vbur_inplane_antiwin_r2.8": 77.15,
    },
}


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
    den = math.sqrt(float(np.sum(rx ** 2) * np.sum(ry ** 2)))
    return float(np.sum(rx * ry) / den) if den else float("nan")


def main():
    ext = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "models_MA_Gfull_ext.csv")}
    v2b = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "descriptors_v2b_vbur.csv")
           if r["row_type"] == "ensemble"}

    rows = []
    for pid in EXT_IDS:
        e, d = ext[pid], v2b[pid]
        lvl = "xtb_relaxed" if d["geom_provider"] in ("H1_ensemble_xtb", "xtb_me_rot") else "dft_single"
        r = {
            "paper_id": pid, "series": e["series"], "ring_pattern": e["ring_pattern"],
            "vinyl_sub": e["vinyl_sub"], "vinyl_pos": e["vinyl_pos"],
            "censored": e["censored"],
            "ratio": e["ratio_syn_anti"], "geom_provider": d["geom_provider"],
            "geom_level_tag": lvl, "n_conf": d["n_conf"],
            "single_conformer": d["single_conformer"],
            "yhat_MA_frozen": float(e["ddG_pred_frozen"]),
            "ddG_exp": float(e["ddG_exp"]),
            "resid_exp_minus_pred": float(e["ddG_exp"]) - float(e["ddG_pred_frozen"]),
            "dVbur_TS_r2.3_DISPLAY_FAILED_GATE": float(d["dVbur_TS_r2.3"]),
            "dVbur_TS_r2.6": float(d["dVbur_TS_r2.6"]),
            "Vbur_inplane_mean_r2.8": float(d["Vbur_inplane_mean_r2.8"]),
            "Vbur_inplane_antiwin_r2.4": float(d["Vbur_inplane_antiwin_r2.4"]),
            "Vbur_inplane_antiwin_r2.8": float(d["Vbur_inplane_antiwin_r2.8"]),
        }
        for k in ("Vbur_inplane_mean_r2.4", "Vbur_inplane_mean_r2.8",
                  "Vbur_inplane_antiwin_r2.4", "Vbur_inplane_antiwin_r2.8"):
            r[f"{k}_above_levbase"] = round(float(d[k]) - LEVEL_BASE[lvl][k], 2)
        rows.append(r)

    with (ROOT / "data" / "models_V2B_ext_sidebyside.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    def block(sel):
        d = [r for r in rows if r["paper_id"] in sel]
        if len(d) < 3:
            return None
        out = {"n": len(d), "ids": [r["paper_id"] for r in d]}
        for key in ("dVbur_TS_r2.6", "Vbur_inplane_mean_r2.8",
                    "Vbur_inplane_antiwin_r2.8", "Vbur_inplane_antiwin_r2.4"):
            f_ = np.array([r[key] for r in d])
            yv = np.array([r["ddG_exp"] for r in d])
            rs = np.array([r["resid_exp_minus_pred"] for r in d])
            out[key] = {"rho_feat_ddG": spearman(f_, yv),
                        "rho_resid_feat": spearman(rs, f_)}
        return out

    def levcentred(sel, key):
        d = [r for r in rows if r["paper_id"] in sel]
        if len(d) < 3:
            return None
        f_ = np.array([r[f"{key}_above_levbase"] for r in d])
        yv = np.array([r["ddG_exp"] for r in d])
        rs = np.array([r["resid_exp_minus_pred"] for r in d])
        return {"n": len(d), "rho_feat_ddG": spearman(f_, yv),
                "rho_resid_feat": spearman(rs, f_)}

    noncens = [p for p in EXT_IDS if p not in CENSORED]
    stats = {
        "ext_all15": block(set(EXT_IDS)),
        "ext_noncensored10": block(set(noncens)),
        "ring_sub_3m3p": block(set(RING_SUB)),
        "antiwin28_levcentred_all15": levcentred(set(EXT_IDS), "Vbur_inplane_antiwin_r2.8"),
        "antiwin28_levcentred_noncens10": levcentred(set(noncens), "Vbur_inplane_antiwin_r2.8"),
        "antiwin28_levcentred_ring4": levcentred(set(RING_SUB), "Vbur_inplane_antiwin_r2.8"),
        "mean28_levcentred_all15": levcentred(set(EXT_IDS), "Vbur_inplane_mean_r2.8"),
        "mean28_levcentred_noncens10": levcentred(set(noncens), "Vbur_inplane_mean_r2.8"),
        "mean28_levcentred_ring4": levcentred(set(RING_SUB), "Vbur_inplane_mean_r2.8"),
    }

    order = sorted(rows, key=lambda r: r["dVbur_TS_r2.6"])
    rank26 = [(r["paper_id"], round(r["dVbur_TS_r2.6"], 2)) for r in order]
    blind = {r["paper_id"]: r["dVbur_TS_r2.6"] for r in rows if r["paper_id"] in ("3o", "3p")}
    train_dv26 = {p: float(v2b[p]["dVbur_TS_r2.6"]) for p in FIT_IDS}

    stats_out = {
        "per_point": rows,
        "stats": stats,
        "rank_dVbur_TS_r2.6": rank26,
        "blind_3o3p_dV26": blind,
        "train_dVbur_TS_r2.6": train_dv26,
        "gate_pass_features": sorted(GATE_PASS),
        "gate_fail_display_only": sorted(GATE_FAIL),
    }
    (WORK / "v2b_ext_stats.json").write_text(
        json.dumps(json_sanitize(stats_out), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------------- SI Figure S13
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })
    fig = plt.figure(figsize=(14.6, 7.6), dpi=300)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.85], hspace=0.52, wspace=0.28,
                  left=0.04, right=0.98, top=0.82, bottom=0.14)

    cmap = plt.get_cmap("RdYlBu_r")
    norm = Normalize(vmin=60.0, vmax=100.0)
    theta_edges = np.radians(np.arange(16) * AZ_STEP - AZ_STEP / 2.0)
    width = np.radians(AZ_STEP)

    polar_specs = [
        (0, 0, "3o", "3o (6,10-diMe)"),
        (0, 1, "3p", "3p (6-Me)"),
        (1, 0, "3g", "3g (N-Boc ref.)"),
        (1, 1, "3d", "3d (N-Cy ref.)"),
    ]
    for r_i, c_i, pid, label_p in polar_specs:
        axp = fig.add_subplot(gs[r_i, c_i], projection="polar")
        d = v2b[pid]
        p24 = np.array([float(d[f"Vbur_ip_r2.4_a{int(k * 22.5 + 0.5):03d}"]) for k in range(16)])
        p28 = np.array([float(d[f"Vbur_ip_r2.8_a{int(k * 22.5 + 0.5):03d}"]) for k in range(16)])
        axp.set_theta_zero_location("N")
        axp.set_theta_direction(-1)
        axp.bar(theta_edges + width / 2.0, np.full(16, 0.30), width=width, bottom=0.38,
                color=cmap(norm(p24)), edgecolor="white", linewidth=0.7, zorder=2)
        axp.bar(theta_edges + width / 2.0, np.full(16, 0.30), width=width, bottom=0.70,
                color=cmap(norm(p28)), edgecolor="white", linewidth=0.7, zorder=2)

        # Anti approach window highlight
        w0 = math.radians(PHI_ANTI - 22.5)
        w1 = math.radians(PHI_ANTI + 22.5)
        axp.plot([math.radians(PHI_ANTI), math.radians(PHI_ANTI)], [0.35, 1.03],
                 "--", color="#0F172A", linewidth=1.4, zorder=4)
        axp.plot([w0, w0], [0.38, 1.0], ":", color="#334155", linewidth=0.9, zorder=4)
        axp.plot([w1, w1], [0.38, 1.0], ":", color="#334155", linewidth=0.9, zorder=4)

        axp.set_ylim(0.0, 1.04)
        axp.set_yticks([])
        axp.set_xticks(np.radians([0, 90, 180, 270]))
        axp.set_xticklabels(["0° (spiro)", "90°", "180° (anti)", "270°"], fontsize=7.6, color="#334155")
        axp.tick_params(axis="x", pad=3)
        axp.grid(color="#CBD5E1", linewidth=0.5)
        axp.spines["polar"].set_color("#94A3B8")
        antiwin28 = float(d["Vbur_inplane_antiwin_r2.8"])
        axp.set_title(f"{label_p}\nanti-window %Vbur(2.8 Å) = {antiwin28:.1f}%",
                      fontsize=8.6, fontweight="bold", color="#0F172A", pad=10)

    # Shared colorbar beneath the 2x2 polar grid
    cax = fig.add_axes([0.07, 0.055, 0.36, 0.022])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("In-plane sector %Vbur (inner ring: r = 2.4 Å; outer ring: r = 2.8 Å)", fontsize=8.0, color="#1E293B")
    cb.ax.tick_params(labelsize=7.5)

    # Right bar chart: dVbur_TS at r=2.6 A across all 27 systems
    axb = fig.add_subplot(gs[:, 2])
    axb.set_facecolor("#FAFAFC")
    all_ids = FIT_IDS + ["3f"] + EXT_IDS
    x_pos = np.arange(len(all_ids))
    dv26 = [float(v2b[pid]["dVbur_TS_r2.6"]) for pid in all_ids]
    short_labs = [pid.replace("3", "") + ("†" if pid in CENSORED else "") for pid in all_ids]

    b_cols, b_edges, b_hatch = [], [], []
    for pid in all_ids:
        if pid in ("3o", "3p"):
            b_cols.append("#DC2626")
            b_edges.append("#991B1B")
            b_hatch.append("")
        elif pid in FIT_IDS or pid == "3f":
            b_cols.append("#2563EB")
            b_edges.append("#1E3A8A")
            b_hatch.append("")
        elif pid in CENSORED:
            b_cols.append("#FFF7ED")
            b_edges.append("#9A3412")
            b_hatch.append("//")
        else:
            b_cols.append("#EA580C")
            b_edges.append("#9A3412")
            b_hatch.append("")

    bars = axb.bar(x_pos, dv26, width=0.72, color=b_cols, edgecolor=b_edges, linewidth=0.9, zorder=3)
    for b, h in zip(bars, b_hatch):
        if h:
            b.set_hatch(h)

    axb.axhline(0.0, color="#475569", linewidth=0.9, zorder=2)
    axb.axvline(11.5, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=2)
    axb.grid(True, axis="y", linestyle=":", color="#CBD5E1", linewidth=0.7, zorder=0)
    axb.set_xticks(x_pos)
    axb.set_xticklabels(short_labs, fontsize=7.6, color="#0F172A")
    axb.set_ylim(-1.5, 22.8)
    axb.set_ylabel("Δ%Vbur_TS (r = 2.6 Å) = %Vbur_anti − %Vbur_syn (%)", fontsize=9.0, color="#1E293B")
    axb.set_xlabel("Substrate index (3a–3l training | 3m–3aa extended N-Boc)", fontsize=9.0, color="#1E293B")
    axb.set_title("TS-Cone Steric Difference Δ%Vbur_TS (r = 2.6 Å) Across 3a–3aa",
                  fontsize=10.2, fontweight="bold", color="#0F172A", pad=10)

    bar_handles = [
        Patch(facecolor="#2563EB", edgecolor="#1E3A8A", label="Training series (3a–3l)"),
        Patch(facecolor="#EA580C", edgecolor="#9A3412", label="Extended N-Boc series (uncensored)"),
        Patch(facecolor="#FFF7ED", edgecolor="#9A3412", hatch="//", label="Extended N-Boc (censored >95:5)†"),
        Patch(facecolor="#DC2626", edgecolor="#991B1B", label="6,10-disubstituted outliers (3o, 3p)"),
    ]
    axb.legend(handles=bar_handles, loc="upper left", ncol=2, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    fig.suptitle(
        "In-Plane Polar Steric Maps at C* and TS-Cone %Vbur_TS Analysis (r = 2.6 Å)",
        fontsize=12.0, fontweight="bold", color="#0F172A", y=0.96,
    )
    fig.savefig(OUT_F / "fig_v2b_inplane_map.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT_F / "fig_v2b_inplane_map.png")


if __name__ == "__main__":
    main()
