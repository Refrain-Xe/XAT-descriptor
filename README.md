# XAT-descriptor

Curated descriptor datasets, statistical validation scripts, and figure source files accompanying:

> **A catalyst-free visible light-induced dearomatization of *N*-arylpropiolamides with DBDMH**  
> Yilin Gu,‡ Yang Li,‡ Huiling Jiang,‡ Wenkun Luo,\* Yongru Li, Yuanzhuo Ning, Qiumiao Wang, Chao Liu, Weiwei Luo, and Jun Zhou\*  
> *Submitted to Chinese Journal of Chemistry* (**2026**)

---

## Overview

In the visible-light-induced tandem bromination/dearomatization of *N*-arylpropiolamides with 1,3-dibromo-5,5-dimethylhydantoin (DBDMH), product diastereoselectivity (*syn*:*anti*) is governed by the stereochemistry-determining halogen-atom transfer (XAT) step between the dearomatized spiro-cyclohexadienyl radical intermediate and DBDMH.

M06-2X-D3/def2-SVP transition-state analyses reveal that *syn* and *anti* bromination proceed via two distinct three-center C\*···Br···N topologies rather than mirror-image attacks:
- **TS-*syn***: near-collinear XAT approach ($\angle\text{C}\cdots\text{Br}\cdots\text{N} \approx 146^\circ$, $r(\text{C}^*\cdots\text{Br}) \approx 2.11\text{ \AA}$, $r(\text{Br}\cdots\text{N}) \approx 2.26\text{ \AA}$).
- **TS-*anti***: bent side-on approach ($\angle\text{C}\cdots\text{Br}\cdots\text{N} \approx 80^\circ$, $r(\text{C}^*\cdots\text{Br}) \approx 2.53\text{--}2.61\text{ \AA}$, $r(\text{Br}\cdots\text{N}) \approx 2.13\text{ \AA}$).

To quantify *N*-substituent stereocontrol across the series, the interpretable dual-descriptor QSSR model **`M-A|Gfull`** models $\Delta\Delta G^\ddagger = -RT \ln(\textit{syn}/\textit{anti})$ ($T = 298.15\text{ K}$) with two physically grounded, pre-registered geometric descriptors referenced to *N*-cyclohexyl (**3d**, 50:50, $\Delta\Delta\mathrm{OOP} \equiv 0$, $\Delta\Delta G^\ddagger \equiv 0$):

$$\Delta\Delta G^\ddagger = a\,\Delta\Delta\mathrm{OOP} + b\,G_{\mathrm{nsub}} + c$$

1. **$\Delta\Delta\mathrm{OOP}$** (Å): relative signed out-of-plane (OOP) displacement of the spiro carbon from the cyclohexadienyl diene mean plane ($q_{\text{substrate}} - q_{\text{Cy}}$; positive toward the *syn* face), measuring intrinsic conformational pre-bias.
2. **$G_{\mathrm{nsub}}$** (Å⁻¹): directional $\sigma$-hole electrostatic guide-rail descriptor $\cos^2\theta / d(\text{Br}\cdots\text{X})$ ($\text{X} = \text{O}$ on carbamate/sulfonyl *N*-protecting groups; $G_{\mathrm{nsub}} = 0$ for alkyl substituents), measuring electrostatic stabilization along the *syn*-XAT trajectory.

For comparison, **`M-B2-S1`** uses only the topological *N*-substituent class index $\sigma_N \in \{0, 1, 2\}$ (alkyl = 0, carbamate = 1, sulfonyl = 2).

---

## Summary of Published Results

| Model / Evaluation Set | $n$ | Key Statistics | Reference |
|---|---:|---|---|
| **M-A\|Gfull** (1,4-dioxane, 4 h, training) | 11 | $a = -4.949$, $b = -7.827$, $c = -0.095$; $R^2 = 0.892$, $Q^2(\text{LOO}) = 0.803$, $\rho = 0.907$, $p_{\text{perm}} = 0.0010$, $\mathrm{VIF} = 1.89$ | SI Table S12 |
| **M-B2-S1** (1,4-dioxane, 4 h, baseline) | 11 | $a = -0.474$, $c = -0.173$; $R^2 = 0.781$, $Q^2(\text{LOO}) = 0.720$, $\rho = 0.811$, $p_{\text{perm}} = 0.0030$ | SI Table S12 |
| **M-A\|Gfull** (MTBE / Scheme 3 frozen extrapolation, *N*-sub) | 11 | Spearman $\rho = 0.852$, $\mathrm{MAE} = 0.237\text{ kcal mol}^{-1}$, $\max\lvert e\rvert = 0.569\text{ kcal mol}^{-1}$, $\mathrm{MARE} = 0.656$ | SI Table S14 |
| **M-B2-S1** (MTBE / Scheme 3 frozen extrapolation, *N*-sub) | 11 | Spearman $\rho = 0.811$, $\mathrm{MAE} = 0.257\text{ kcal mol}^{-1}$, $\max\lvert e\rvert = 1.038\text{ kcal mol}^{-1}$ | SI Table S14 |
| **M-A\|Gfull** (Extended set **3m–3aa**, all *N*-Boc) | 15 | Whole-group $\rho = -0.077$, $\mathrm{MAE} = 0.393\text{ kcal mol}^{-1}$ (mixing ring & vinyl domains) | SI Table S15 |
| Stratified vinyl/scaffold subfamily (**3q–3aa**) | 11 | $\mathrm{MAE} = 0.222\text{ kcal mol}^{-1}$, $\max\lvert e\rvert = 0.354\text{ kcal mol}^{-1}$ (all $\lvert e\rvert \le 0.36$) | SI Tables S17–S18 |
| Applicability-domain boundary (flank 6,10-sub **3o / 3p**) | 2 | Frozen prediction error $e = -1.374\text{ / }-1.387\text{ kcal mol}^{-1}$; localized via trajectory diagnostic $d_{\text{Me}}$ | SI Table S17, §9.3.4.2 |

All permutation tests use 2,000 label shuffles with fixed RNG seed `20260924`.

---

## Quickstart: Reproducing All Statistical & Extrapolation Results

Requires Python 3.9+ with `numpy` and `matplotlib`:

```bash
pip install -r requirements.txt
python reproduce_all.py
```

By default, `reproduce_all.py` runs in an isolated temporary copy of the repository so tracked outputs are not modified, executes all 7 self-contained statistical/extrapolation/diagnostic scripts in dependency order, validates strict RFC 8259 JSON compliance, and verifies 37 numerical assertions against SI Tables S12–S18 (tolerance $10^{-4}$). Pass `--in-place` to regenerate outputs directly inside the repository tree.

### Pipeline Scripts

- `work/GFULL/run_MA_Gfull.py` — Fits `M-A|Gfull` ($n=11$) and `M-B2-S1`, computes LOO-CV, 2,000-shuffle permutation $p$-values (`seed=20260924`), frozen-coefficient MTBE (Scheme 3) extrapolation, and generates SI Figure S10 (`output/figures/fig_MAg_full_extrapolation.png`).
- `work/EXT/run_EXT_parity.py` — Applies frozen `M-A|Gfull` coefficients across the 15 extended *N*-Boc substrates (**3m–3aa**) and generates SI Figure S11 (`output/figures/fig_MAg_parity_extended.png`).
- `work/RING/run_RING_gate.py` & `work/RING/run_RING_ext.py` — Training-set inclusion gate and extrapolation residual diagnostics for ring-trajectory descriptor $d_{\text{Me}}$ (showing training collinearity / sign flip, restricting $d_{\text{Me}}$ to non-fitted diagnostic use), generating SI Figure S12 (`output/figures/fig_ring_parity.png`).
- `work/V2B/run_V2B_gate.py` & `work/V2B/run_V2B_ext.py` — Training-set inclusion gate and extrapolation diagnostics for TS-cone and in-plane buried volume (`%Vbur_TS`, `%Vbur_inplane`), generating SI Figure S13 (`output/figures/fig_v2b_inplane_map.png`).
- `work/STRAT/strat_3o3p.py` — Stratified extrapolation breakdown separating the vinyl/scaffold subfamily (**3q–3aa**) from lateral 6,10-disubstituted outliers (**3o**, **3p**).

---

## Repository Structure & SI Cross-Reference

```text
XAT-descriptor/
├── README.md
├── LICENSE                          # MIT License
├── requirements.txt
├── reproduce_all.py                 # End-to-end verification against SI Tables S12-S18
├── data/                            # Curated experimental & descriptor CSV datasets
├── docs/                            # Three-center XAT TS geometry templates (ts_templates.json)
├── output/
│   ├── tables/                      # Untruncated regression & extrapolation summary tables
│   └── figures/                     # SI Figures S10-S13 & Scheme 2e-g vector source
└── work/                            # M-A|Gfull fitting, extrapolation & diagnostic modules
```

### Mapping to Manuscript & Supporting Information (§9.3)

| Manuscript / SI Reference | Repository File(s) |
|---|---|
| **Main-text Scheme 2e–g** (vector source) | `output/figures/publication/Scheme2_efg.svg` |
| **SI Table S11** (Condition & response selection) | `data/exp_dioxane_Nsub.csv`, `data/exp_scheme3_vs_dioxane.csv` |
| **SI Table S12** (Untruncated coefficients, 95% CIs, VIF, $R^2$, $Q^2$, $p_{\text{perm}}$) | `output/tables/model_results_MA_Gfull.csv`, `work/GFULL/ma_gfull_stats.json` |
| **SI Table S13** (Point-by-point fitting dataset, $n=11$, incl. `G_source` & residuals) | `data/models_MA_Gfull.csv` |
| **SI Table S14** (Frozen-coefficient MTBE / Scheme 3 extrapolation, *N*-sub domain) | `output/tables/scheme3_extrapolation_MA_Gfull.csv`, `output/tables/model_results_MA_Gfull.csv` |
| **SI Table S15** (Extended set **3m–3aa** extrapolation statistics) | `output/tables/model_results_MA_Gfull_ext.csv`, `data/models_MA_Gfull_ext.csv` |
| **SI Table S16** ($d_{\text{Me}}$ trajectory contacts diagnostic) | `data/descriptors_ring_traj.csv`, `data/models_RING_ext_sidebyside.csv` |
| **SI Tables S17–S18** (Stratified extrapolation & **3q–3aa** point-wise table) | `data/models_MA_Gfull_ext.csv`, `work/STRAT/strat_3o3p.py` |
| **SI §9.3.4.2.2** (In-plane steric `%Vbur_TS` diagnostics) | `data/descriptors_v2b_vbur.csv`, `data/models_V2B_ext_sidebyside.csv` |
| **SI Figure S10** (Frozen-coefficient Scheme 3 extrapolation) | `output/figures/fig_MAg_full_extrapolation.png` |
| **SI Figure S11** (Fitting + extended **3m–3aa** parity & residual plot) | `output/figures/fig_MAg_parity_extended.png` |
| **SI Figure S12** (Ring-position $d_{\text{Me}}$ diagnostic parity & residuals) | `output/figures/fig_ring_parity.png` |
| **SI Figure S13** (In-plane polar steric maps & `%Vbur_TS` bar chart) | `output/figures/fig_v2b_inplane_map.png` |
| **TS Reference Templates** | `docs/ts_templates.json` |

---

## Nomenclature Notes on CSV Identifiers

- **`ddG_Y12h` / `ratio_Y12h`**: In `data/models_MA_Gfull.csv` (and downstream scripts), these column headers denote the primary 1,4-dioxane dataset reported as **4 h** in the published manuscript (Scheme 2a) and SI Table S13 (*N*-iPr **3c** = 57:43; *N*-Cy **3d** = 50:50 as relative zero). The header strings are retained for backward compatibility with downstream analysis scripts.
- **`SO2tBu` for compound 3k**: In `data/exp_dioxane_Nsub.csv`, `data/models_MA_Gfull.csv`, and related CSVs, the short string `SO2tBu` is used as a compact identifier for **3k**, whose full *N*-protecting group is `(4-tert-Bu-C6H4)SO2` (as drawn in Scheme 2a and SI Table S13).

---

## License

Released under the [MIT License](LICENSE).

## Citation

If you use these descriptors, datasets, or validation scripts, please cite:

```bibtex
@article{Gu2026XAT,
  title   = {A catalyst-free visible light-induced dearomatization of N-arylpropiolamides with DBDMH},
  author  = {Gu, Yilin and Li, Yang and Jiang, Huiling and Luo, Wenkun and Li, Yongru and Ning, Yuanzhuo and Wang, Qiumiao and Liu, Chao and Luo, Weiwei and Zhou, Jun},
  journal = {Chinese Journal of Chemistry},
  year    = {2026},
  note    = {Submitted; repository: https://github.com/Refrain-Xe/XAT-descriptor}
}
```
