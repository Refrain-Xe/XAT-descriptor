#!/usr/bin/env python3
"""End-to-end verification script for the XAT-descriptor QSSR pipeline.

By default, copies ``data/``, ``docs/``, ``output/``, and ``work/`` into a
temporary directory so existing tracked outputs remain untouched. Pass
``--in-place`` to execute directly inside the repository directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PIPELINE_SCRIPTS = [
    "work/GFULL/run_MA_Gfull.py",
    "work/EXT/run_EXT_parity.py",
    "work/RING/run_RING_gate.py",
    "work/RING/run_RING_ext.py",
    "work/V2B/run_V2B_gate.py",
    "work/V2B/run_V2B_ext.py",
    "work/STRAT/strat_3o3p.py",
]

TOL = 1e-4


def check_close(label: str, observed: float, expected: float, tol: float = TOL) -> None:
    """Assert floating-point agreement within ``tol`` and print a pass line."""
    diff = abs(float(observed) - float(expected))
    if diff > tol:
        raise AssertionError(
            f"FAIL [{label}]: observed={observed:.6f}, expected={expected:.6f}, diff={diff:.6e} > {tol}"
        )
    print(f"  PASS  {label:<44s} observed={observed:+.6f}  expected={expected:+.6f}")


def check_true(label: str, condition: bool) -> None:
    """Assert a boolean invariant and print a pass line."""
    if not condition:
        raise AssertionError(f"FAIL [{label}]: condition is False")
    print(f"  PASS  {label}")


def check_strict_json(work_root: Path) -> None:
    """Verify every JSON file parses strictly under RFC 8259 (no NaN/Infinity)."""
    def _reject(const: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {const}")

    json_paths = sorted(work_root.glob("**/*.json"))
    for jp in json_paths:
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=_reject)
    check_true(f"Strict RFC 8259 JSON ({len(json_paths)} files)", len(json_paths) >= 5)


def run_pipeline(work_root: Path) -> None:
    """Run all seven statistical, extrapolation, and diagnostic scripts in order."""
    print(f"Running pipeline in: {work_root}")
    for rel in PIPELINE_SCRIPTS:
        script_path = work_root / rel
        if not script_path.exists():
            raise FileNotFoundError(f"Missing pipeline script: {script_path}")
        print(f"-> python {rel}")
        res = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(work_root),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            raise RuntimeError(f"Script failed ({res.returncode}): {rel}")


def verify_outputs(work_root: Path) -> None:
    """Verify reproduced metrics against SI Tables S12-S18 and validate JSONs."""
    print("\nVerifying reproduced metrics against published SI Tables S12-S18:")

    check_strict_json(work_root)

    gfull = json.loads((work_root / "work/GFULL/ma_gfull_stats.json").read_text(encoding="utf-8"))
    ma = gfull["model_MA_Gfull"]
    mb = gfull["model_MB2S1_refit"]
    ext_s3 = gfull["extrapolation_scheme3"]

    check_true("Permutation settings (seed=20260924, N=2000)", gfull["seed"] == 20260924 and gfull["n_perm"] == 2000)

    # SI Table S12: M-A|Gfull (n=11)
    check_close("M-A|Gfull slope a (ddOOP)", ma["beta"][1], -4.949423)
    check_close("M-A|Gfull slope b (G_nsub)", ma["beta"][2], -7.826699)
    check_close("M-A|Gfull intercept c", ma["beta"][0], -0.095468)
    check_close("M-A|Gfull R2", ma["r2"], 0.891997)
    check_close("M-A|Gfull Q2(LOO)", ma["q2"], 0.802783)
    check_close("M-A|Gfull Spearman rho", ma["rho"], 0.906608)
    check_close("M-A|Gfull p_perm", ma["p_perm"], 0.0009995)
    check_close("M-A|Gfull VIF", ma["vif"][0], 1.889338)

    with (work_root / "output/tables/model_results_MA_Gfull.csv").open(encoding="utf-8-sig") as f:
        res_rows = list(csv.DictReader(f))
    ma_csv = [r for r in res_rows if r["model"] == "M-A|Gfull" and r["term"] == "G_nsub"][0]
    check_close("CSV M-A|Gfull coef b", float(ma_csv["coef"]), -7.826699)
    check_close("CSV M-A|Gfull Q2_LOO", float(ma_csv["Q2_LOO"]), 0.802783)

    # SI Table S12: M-B2-S1 (n=11)
    check_close("M-B2-S1 R2", mb["r2"], 0.780822)
    check_close("M-B2-S1 Q2(LOO)", mb["q2"], 0.719683)
    check_close("M-B2-S1 Spearman rho", mb["rho"], 0.811019)
    check_close("M-B2-S1 p_perm", mb["p_perm"], 0.0029985)

    # SI Table S14: scheme3 / MTBE frozen extrapolation (n=11)
    ma_s3 = ext_s3["M-A|Gfull_relCy"]
    mb_s3 = ext_s3["M-B2-S1_relCy"]
    check_close("MTBE/scheme3 M-A|Gfull Spearman", ma_s3["Spearman"], 0.851938)
    check_close("MTBE/scheme3 M-A|Gfull MAE", ma_s3["MAE"], 0.236671)
    check_close("MTBE/scheme3 M-A|Gfull max|e|", ma_s3["max_abs_resid"], 0.568780)
    check_close("MTBE/scheme3 M-A|Gfull MARE", ma_s3["MARE_floor0.10"], 0.655612)
    check_close("MTBE/scheme3 M-B2-S1 Spearman", mb_s3["Spearman"], 0.811019)
    check_close("MTBE/scheme3 M-B2-S1 max|e|", mb_s3["max_abs_resid"], 1.037640)

    # SI Tables S15 & S17: extended set 3m-3aa (n=15) & stratified vinyl/scaffold (n=11)
    ext = json.loads((work_root / "work/EXT/ext_stats.json").read_text(encoding="utf-8"))
    check_close("Ext 3m-3aa (n=15) Spearman rho", ext["group2_ext"]["stats_all_abs"]["Spearman"], -0.076732)

    with (work_root / "data/models_MA_Gfull_ext.csv").open(encoding="utf-8-sig") as f:
        ext_rows = list(csv.DictReader(f))
    vinyl = [r for r in ext_rows if r["series"] != "ring_sub"]
    vinyl_abs_err = [abs(float(r["resid_pred_minus_exp"])) for r in vinyl]
    by_id = {r["paper_id"]: r for r in ext_rows}
    check_true("Stratified vinyl/scaffold count == 11", len(vinyl) == 11)
    check_close("Stratified 3q-3aa (n=11) MAE (Table S17)", sum(vinyl_abs_err) / len(vinyl_abs_err), 0.221830)
    check_close("Stratified 3q-3aa (n=11) max|e|", max(vinyl_abs_err), 0.353997)
    check_close("Flank 6,10-diMe 3o error (pred - exp)", float(by_id["3o"]["resid_pred_minus_exp"]), -1.374464)
    check_close("Flank 6-Me 3p error (pred - exp)", float(by_id["3p"]["resid_pred_minus_exp"]), -1.387433)

    # SI section 9.3.4.2.1: ring trajectory diagnostic dMe
    ring_ext = json.loads((work_root / "work/RING/ring_ext_stats.json").read_text(encoding="utf-8"))
    ring_gate = json.loads((work_root / "work/RING/ring_gate_stats.json").read_text(encoding="utf-8"))
    check_close("dMe rho(resid_MA, dMe) ring4", ring_ext["stats"]["ring_sub_3m3p"]["spearman_residMA_vs_dMe"], -0.800000)
    check_close("dMe rho(resid_MA, dMe) noncens10", ring_ext["stats"]["ext_noncensored10"]["spearman_residMA_vs_dMe"], -0.781818)
    check_close("dMe rho(resid_MA, dMe) all15", ring_ext["stats"]["ext_all15"]["spearman_residMA_vs_dMe"], -0.460714)
    check_true("dMe inclusion gate fails (diagnostic only)", ring_gate["verdict"]["dMe"]["gate_pass"] is False)
    check_close("dMe sensitivity beta_a sign flip", ring_gate["sensitivity"]["dMe"]["beta"][1], 3.413592)
    check_close("dMe sensitivity VIF_a", ring_gate["sensitivity"]["dMe"]["vif"][0], 49.643051)
    check_close("dMe sensitivity VIF_dMe", ring_gate["sensitivity"]["dMe"]["vif"][2], 53.144079)

    # SI section 9.3.4.2.2: V2B steric gate
    v2b_ext = json.loads((work_root / "work/V2B/v2b_ext_stats.json").read_text(encoding="utf-8"))
    check_true("V2B gate passes dVbur_TS_r2.6", "dVbur_TS_r2.6" in v2b_ext["gate_pass_features"])
    check_true("V2B gate fails r2.1/r2.3", set(v2b_ext["gate_fail_display_only"]) == {"dVbur_TS_r2.1", "dVbur_TS_r2.3"})
    check_true("work/STRAT/strat_3o3p_report.txt generated", (work_root / "work/STRAT/strat_3o3p_report.txt").exists())


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce and verify XAT-descriptor results.")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Execute scripts directly in the repository directory instead of a temporary copy.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    if args.in_place:
        run_pipeline(repo_root)
        verify_outputs(repo_root)
    else:
        with tempfile.TemporaryDirectory(prefix="xat_repro_") as tmp:
            tmp_root = Path(tmp) / "XAT-descriptor"
            for sub in ("data", "docs", "output", "work"):
                shutil.copytree(repo_root / sub, tmp_root / sub)
            run_pipeline(tmp_root)
            verify_outputs(tmp_root)

    print("\nAll checks passed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
