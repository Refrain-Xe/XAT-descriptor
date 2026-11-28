# Stratified extrapolation analysis across 3m-3aa (frozen M-A|Gfull coefficients)
# and residual-diagnostic correlation checks for ring-substituted outliers (3o, 3p).
# Inputs: data/models_MA_Gfull_ext.csv, data/descriptors_ring_traj.csv
# Output: stdout + work/STRAT/strat_3o3p_report.txt
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader((ROOT / "data" / "models_MA_Gfull_ext.csv").open(encoding="utf-8-sig")))
traj = {r["paper_id"]: r for r in csv.DictReader((ROOT / "data" / "descriptors_ring_traj.csv").open(encoding="utf-8-sig"))}


def spearman(a, b):
    def rank(x):
        s = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and x[s[j + 1]] == x[s[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[s[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return num / (da * db) if da * db else float("nan")


def stats(rs):
    pred = [float(r["ddG_pred_frozen"]) for r in rs]
    exp = [float(r["ddG_exp"]) for r in rs]
    ae = [abs(float(r["resid_pred_minus_exp"])) for r in rs]
    return len(rs), spearman(pred, exp), sum(ae) / len(ae), max(ae)


groups = {
    "ALL 15 (3m-3aa)": rows,
    "ring_sub (3m-3p)": [r for r in rows if r["series"] == "ring_sub"],
    "vinyl+backbone (3q-3aa)": [r for r in rows if r["series"] != "ring_sub"],
    "drop 3o/3p": [r for r in rows if r["paper_id"] not in ("3o", "3p")],
    "vinyl+bb non-censored": [r for r in rows if r["series"] != "ring_sub" and r["censored"] == "N"],
}

lines = []
lines.append(f"{'group':30s} {'n':>3s} {'Spearman':>9s} {'MAE':>6s} {'max|e|':>7s}")
for name, rs in groups.items():
    n, rho, mae, mx = stats(rs)
    lines.append(f"{name:30s} {n:3d} {rho:9.3f} {mae:6.3f} {mx:7.3f}")

lines.append("")
lines.append("3o/3p (ring 6,10) per-point:")
for r in rows:
    if r["paper_id"] in ("3o", "3p"):
        lines.append(
            f"  {r['paper_id']}: pred={float(r['ddG_pred_frozen']):+.3f} exp={float(r['ddG_exp']):+.3f}"
            f" (ratio {r['ratio_syn_anti']}) e={float(r['resid_pred_minus_exp']):+.3f}"
        )
lines.append("ring in-domain contrast 3m/3n (7,9-sub, censored):")
for r in rows:
    if r["paper_id"] in ("3m", "3n"):
        lines.append(
            f"  {r['paper_id']}: pred={float(r['ddG_pred_frozen']):+.3f} exp={float(r['ddG_exp']):+.3f}"
            f" (>95:5 lower bound) |e|={abs(float(r['resid_pred_minus_exp'])):.3f}"
        )

lines.append("")
lines.append("vinyl+backbone per-point (all 11):")
lines.append(f"  {'id':4s} {'variant':22s} {'ratio':>7s} {'pred':>7s} {'exp':>8s} {'e':>7s} {'censored':>8s}")
for r in rows:
    if r["series"] != "ring_sub":
        var = r["vinyl_sub"] + ("@" + r["vinyl_pos"] if r["vinyl_pos"] != "none" else "")
        if r["series"] == "backbone":
            var = "backbone:" + r["ring_pattern"]
        elif r["series"] == "vinyl_alkyl":
            var = "vinyl->" + r["vinyl_sub"]
        lines.append(
            f"  {r['paper_id']:4s} {var:22s} {r['ratio_syn_anti']:>7s}"
            f" {float(r['ddG_pred_frozen']):+7.3f} {float(r['ddG_exp']):+8.4f}"
            f" {float(r['resid_pred_minus_exp']):+7.3f} {r['censored']:>8s}"
        )

# resid-dMe rank correlation, resid = exp - pred (SI section 9.3.4.2.1)
lines.append("")
lines.append("resid(exp-pred) vs dMe rank checks (SI §9.3.4.2.1):")


def resid_exp_minus_pred(r):
    return float(r["ddG_exp"]) - float(r["ddG_pred_frozen"])


subsets = {
    "ring 4 (3m-3p)": [r for r in rows if r["series"] == "ring_sub"],
    "non-censored 10": [r for r in rows if r["censored"] == "N"],
    "ALL 15": rows,
}
for name, rs in subsets.items():
    rho = spearman([resid_exp_minus_pred(r) for r in rs], [float(traj[r["paper_id"]]["dMe"]) for r in rs])
    lines.append(f"  {name:20s} rho(resid, dMe) = {rho:+.3f}")

dme_sorted = sorted(rows, key=lambda r: float(traj[r["paper_id"]]["dMe"]))
lines.append("")
lines.append("dMe two lowest of the 15 ext members: " + ", ".join(
    f"{r['paper_id']} ({float(traj[r['paper_id']]['dMe']):+.3f})" for r in dme_sorted[:2]))
lines.append("dMe H-baseline band of the other 13: "
             f"[{min(float(traj[r['paper_id']]['dMe']) for r in dme_sorted[2:]):+.3f},"
             f" {max(float(traj[r['paper_id']]['dMe']) for r in dme_sorted[2:]):+.3f}]")

report = "\n".join(lines) + "\n"
print(report)
out = ROOT / "work" / "STRAT" / "strat_3o3p_report.txt"
out.write_text(report, encoding="utf-8")
