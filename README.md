# Does histology improve transcriptomic prediction?

Public reproducibility package, audit scripts, and reusable statistical audit CLI for:

> **Does histology improve transcriptomic prediction? A six-cancer audit of multimodal fusion, threshold shift, and triage**  
> Yibo Zhang, Weijun Pan, Kaixiang Sun, Yasi Zou, Heng Yang, Liang Zhao*, Dexing Zhong*, and Yanqing Ding*

## Overview

This public repository provides the **locked cohort/task-level aggregate audit summaries, audit scripts, table/figure builders, and SHA-256 verification manifests** for the six-cancer TCGA audit (nine endpoints: CRC/UCEC MSI, KIRC histologic grade, and six-cancer `log(1+TMB)`) and two exploratory CPTAC external cohorts (COAD, UCEC).

In compliance with institutional data-use policies, **no raw WSIs, bulk RNA expression matrices, model checkpoints, or patient-level predictions/labels are distributed in this public repository** (see [Data Access & Patient-Level Recomputation](#data-access--patient-level-recomputation) below).

Key findings reproduced from the locked aggregate summaries:

1. **Full-capacity RNA baselines vs. multimodal fusion:** Against a 2,000-MAD-gene elastic-net RNA baseline ($R_{2000}$), `0/36` truncated-view fusions ($F1$--$F4$) and `0/18` fold-matched full-RNA late combiners ($\text{Stack}_{2000}$, $\text{Resid}_{2000}$) achieved Holm-corrected superiority (while four truncated fusions were significantly worse). Post-hoc nonlinear full-RNA bottleneck models ($F2_{2000}$, $F3_{2000}$) on the highest-oracle binary endpoint (KIRC grade, `+5.6%`) and highest-oracle continuous endpoint (LUAD TMB, `+7.1%`) likewise showed `0/4` Holm-4 superiority (with LUAD TMB $F2_{2000}$ significantly worse, two-sided Holm-4 $p=0.0256$).
2. **Cross-cohort operating-point shift:** Across exploratory CPTAC cohorts, frozen $R_{2000}$ achieved AUROC `1.000` on COAD MSI (Brier `0.0682`) yet `13/24` sensitivity at threshold `0.5`; intra-sample rank normalisation reduced CPTAC-UCEC MSI Brier by 44.8% relative to the matched expression model (`0.1452` to `0.0801`; separate frozen $R_{2000}$ reference `0.1641`) and raised specificity (`37/48` to `48/48`) while reducing `0.5`-threshold sensitivity (`15/16` to `10/16`).
3. **Protocol-sensitive selective RNA acquisition:** Preset 20%-budget H&E-prioritised RNA acquisition improved TCGA-UCEC MSI ($p_{\mathrm{Holm}}=0.023$), whereas TCGA-CRC MSI depended on the H&E training and calibration protocol ($\Delta\text{Brier} +0.0222$ P2 vs. $+0.0045$ P6).

## Quick Start

Install the tested Python dependencies:

```bash
python -m pip install -r requirements.txt
```

### 1. Verify package integrity and privacy hygiene

```bash
python src/verify_package_sha256.py
python src/audit_package.py
```

### 2. Run the reusable multimodal audit CLI on your own OOF predictions (or synthetic demo)

Any multimodal oncology study can audit its own out-of-fold predictions (`y`, `pred_rna`, `pred_he`, and fusion columns) using `src/multimodal_audit_cli.py`, which computes paired bootstrap Holm tests, fixed 50/50 and 101-point convex-blend Oracle upper bounds, patient-pairing permutation negative controls, label-blind external shift diagnostics (with exact McNemar test), and budgeted selective acquisition:

```bash
# Quick 2-second smoke run on built-in synthetic data
python src/multimodal_audit_cli.py --demo

# Audit your own patient-level OOF CSV (plus optional external cohort CSV)
python src/multimodal_audit_cli.py --input my_oof.csv --task binary --fusion-cols F1,F2,F3,F4 --external my_ext.csv --out-json audit_report.json
```

### 3. Rebuild all manuscript tables, Figure 2, and supplementary tables

On Windows (PowerShell):

```powershell
.\build_all.ps1
```

On Linux / macOS:

```bash
bash ./build_all_server.sh
```

### 3. Reproduction Entry Points by Analysis Track

All three manuscript tracks are regenerated from locked cohort/task-level CSVs in `source_inputs/`:

| Analysis Track | Entry Script | Locked Input Directory (`source_inputs/`) | Regenerated Outputs |
|---|---|---|---|
| **1. TCGA Primary Fusion Audit** (Family A 36, Family B 18, Oracle/Fixed-50/OOF-cal, LUAD negative control, post-hoc Holm-4 nonlinear) | `src/build_main_tables.py`, `src/build_figure2.py`, `src/build_supplementary.py` | `manuscript_prep/ismb_closure_20261128/`, `manuscript_prep/ismb_v2_verified_20261129/`, `manuscript_prep/ismb_v3_diagnostics_20261129/`, `ismb_v4_nonlinear_fullrna_20261207/` | `tables/table1_full.tex`, `figures/pan_cancer_necessity_pub_v2.{pdf,png,svg}`, `tables/supplementary_S1..S3A.csv`, `supplementary.tex` |
| **2. CPTAC Exploratory External Shift** (COAD/UCEC frozen combiners, lineage alignment, single-gene AUROC, UCEC rank panel) | `src/build_main_tables.py`, `src/build_figure2.py`, `src/build_supplementary.py` | `manuscript_prep/ismb_v2_verified_20261129/`, `manuscript_prep/ismb_v3_diagnostics_20261129/`, `p5_pan_cancer_finalized_20261128/figure/` | `tables/table1_full.tex` (CPTAC rows), `figures/pan_cancer_necessity_pub_v2.*` (Panels B–C), `tables/supplementary_S3B..S4B.csv` |
| **3. Selective RNA Acquisition Protocol Re-Evaluation** (Locked 20 binary / 12 TMB, post-hoc splits, CRC 2x2x2, UCEC controls, excluded conformal pilot) | `src/build_main_tables.py`, `src/build_supplementary.py` | `manuscript_prep/ismb_v2_verified_20261129/`, `manuscript_prep/ismb_v3_diagnostics_20261129/`, `p5_pan_cancer_finalized_20261128/conformal_pilot/` | `tables/table2_full.tex`, `tables/supplementary_S5..S8B.csv`, `supplementary.tex` |

## Data Access & Patient-Level Recomputation

- **Primary cohorts:** All primary TCGA and CPTAC cohorts are publicly accessible through the NCI Genomic Data Commons (GDC), NCI Proteomic Data Commons (PDC), and cBioPortal under their respective data-use agreements.
- **No patient-level rows distributed:** No WSIs, bulk RNA matrices, original TCGA/CPTAC participant barcodes, or patient-level prediction/label CSVs are included in this public repository.
- **Authorized patient-level recomputation:** `reproduced_core_statistics/` contains the aggregate outputs verified on our authorized server via `src/recompute_primary_stats.py` (72 TCGA primary metric rows, 36 Family A tests, and 18 Family B tests recomputed from patient-level predictions; point estimates match locked manuscript values to maximum absolute error `4.44e-16`, reproducing `0/36` and `0/18` Holm superiority). Researchers who obtain primary data under GDC/PDC terms and generate per-patient predictions can run `src/build_frozen_prediction_bundle.py` and `src/recompute_primary_stats.py` in their own authorized environment.

## Repository Structure

```text
.
├── build_all.ps1                   # End-to-end Windows table/figure/audit rebuild
├── build_all_server.sh             # End-to-end Linux/macOS rebuild (+ optional patient-level recompute)
├── requirements.txt                # Pinned Python package versions
├── SHA256SUMS.txt                  # Full SHA-256 manifest for all published files
├── LICENSE                         # MIT License
├── src/
│   ├── audit_package.py            # Audits all CSV schemas and verifies zero ID/path leaks
│   ├── build_figure2.py            # Generates Figure 2 (pan-cancer audit + UCEC rank panel)
│   ├── build_frozen_prediction_bundle.py # Helper for authorized-server pseudonymization
│   ├── build_main_tables.py        # Formats LaTeX Tables 1 and 2
│   ├── build_sha256.py             # Generates SHA256SUMS.txt and provenance hashes
│   ├── build_supplementary.py      # Generates supplementary.tex and S1-S8 CSVs
│   ├── make_fig1_overview_refined.py # Generates editable vector Figure 1 (PDF/PNG/SVG)
│   ├── multimodal_audit_cli.py     # Reusable CLI for multimodal fusion, shift & triage audits
│   ├── recompute_primary_stats.py  # Authorized-server primary TCGA recomputation script
│   └── verify_package_sha256.py    # Verifies every published file against SHA256SUMS.txt
├── source_inputs/                  # Locked cohort/task-level aggregate summary CSVs
├── reproduced_core_statistics/     # Server-verified aggregate recomputation outputs (72/36/18 rows)
├── tables/                         # Generated LaTeX tables and S1-S8 CSVs
├── figures/                        # Generated Figures 1 and 2 (PDF/PNG/SVG)
└── provenance/                     # Source input SHA-256 provenance table
```

## License

Code and scripts in this repository are released under the [MIT License](LICENSE).
