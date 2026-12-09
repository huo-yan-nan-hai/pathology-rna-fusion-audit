"""Regenerate Figure 2 from packaged aggregate-only locked CSVs; no fitting or inference."""
from __future__ import annotations

import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source_inputs"
FINAL = SOURCE / "p5_pan_cancer_finalized_20261128"
MANUSCRIPT = SOURCE / "manuscript_prep"
V2 = MANUSCRIPT / "ismb_v2_verified_20261129"
V3 = MANUSCRIPT / "ismb_v3_diagnostics_20261129"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

t1 = pd.read_csv(MANUSCRIPT / "Table1_ismb_final.csv")
full_ctrl = pd.read_csv(V2 / "tcga_full_rna_fusion_controls_9endpoints.csv")
cptac_combiners = pd.read_csv(V3 / "cptac_frozen_combiners_stack_resid_fix50.csv")
figsrc = pd.read_csv(FINAL / "figure" / "figure_source_data.csv")
rp = pd.read_csv(FINAL / "figure" / "ucec_rank_panel_source.csv")

internal = [
    ("CRC", "msi", "CRC · MSI (n=328)"),
    ("UCEC", "msi", "UCEC · MSI (n=136)"),
    ("KIRC", "grade", "KIRC · grade (n=374)"),
    ("CRC", "tmb", "CRC · TMB (n=324)"),
    ("UCEC", "tmb", "UCEC · TMB (n=144)"),
    ("LUAD", "tmb", "LUAD · TMB (n=458)"),
    ("LUSC", "tmb", "LUSC · TMB (n=457)"),
    ("GBM", "tmb", "GBM · TMB (n=94)"),
    ("KIRC", "tmb", "KIRC · TMB (n=381)"),
]
external = [
    ("COAD", "msi", "COAD · MSI (n=104)"),
    ("COAD", "tmb", "COAD · TMB (n=105)"),
    ("UCEC", "msi", "UCEC · MSI (n=64)"),
    ("UCEC", "tmb", "UCEC · TMB (n=64)"),
]

# Columns: [vs matched R1: F1..F4] [vs R3 variant*: F1..F4] [vs full R1_2000: F1..F4, Stk, Res] -> 14 cols.
fusions = ["F1", "F2", "F3", "F4"]
col_labels_A = fusions + fusions + fusions + ["Stk", "Res"]
col_labels_B = fusions + fusions + fusions + ["Stk", "Res"]

def build_mat_A():
    arr = np.full((len(internal), 14), np.nan)
    sig = np.zeros((len(internal), 14), dtype=bool)
    for i, (c, t, _) in enumerate(internal):
        # First 12 cols from frozen figure_source_data
        for j, (ref, model) in enumerate((r, f) for r in ["R1", "R3", "R1_2000"] for f in fusions):
            actual = ("R3_MCAT" if c == "CRC" else "R3_lin") if ref == "R3" else ref
            q = figsrc[(figsrc.cohort == "TCGA") & (figsrc.cancer == c) & (figsrc.endpoint == t) & (figsrc.reference == actual) & (figsrc.model == model)]
            if len(q):
                arr[i, j] = float(q.relative_gain_percent.iloc[0])
        # Cols 12 & 13: fold-matched Stack_2000 and Resid_2000 vs R1_2000.
        for jj, mname in [(12, "Stack_2000"), (13, "Resid_2000")]:
            q = full_ctrl[(full_ctrl.cancer == c) & (full_ctrl.endpoint == t) & (full_ctrl.model == mname)]
            assert len(q) == 1
            arr[i, jj] = float(q.relative_gain_pct.iloc[0])
            sig[i, jj] = float(q.p_holm_18_two.iloc[0]) < 0.05
    return arr, sig

def build_mat_B():
    arr = np.full((len(external), 14), np.nan)
    for i, (c, t, _) in enumerate(external):
        # First 8 cols (vs R1, vs R3) from frozen figure_source_data
        for j, (ref, model) in enumerate((r, f) for r in ["R1", "R3"] for f in fusions):
            actual = ("R3_MCAT" if c == "COAD" else "R3_lin") if ref == "R3" else ref
            q = figsrc[(figsrc.cohort == "CPTAC-exploratory") & (figsrc.cancer == c) & (figsrc.endpoint == t) & (figsrc.reference == actual) & (figsrc.model == model)]
            if len(q):
                arr[i, j] = float(q.relative_gain_percent.iloc[0])
        # Cols 8..11: vs full R1_2000 (directly from updated Table 1, filling COAD!)
        row_t1 = t1[(t1.cohort == "CPTAC-exploratory") & (t1.cancer == c) & (t1.endpoint == t)].iloc[0]
        r1_val = float(row_t1["R1_2000"])
        for j_off, f in enumerate(fusions):
            f_val = float(row_t1[f])
            arr[i, 8 + j_off] = 100.0 * (r1_val - f_val) / r1_val
        # Cols 12..13 show the source-fitted Stack/Resid predictions forwarded unchanged.
        # These exploratory values are compared with the CPTAC full-capacity R1_2000 loss;
        # no combiner was refitted or calibrated on target-cohort data.
        q_comb = cptac_combiners[
            (cptac_combiners.cancer == c) & (cptac_combiners.endpoint == t)
        ]
        assert len(q_comb) == 1
        q_comb = q_comb.iloc[0]
        for j_off, model in enumerate(("Stack_2000", "Resid_2000")):
            arr[i, 12 + j_off] = 100.0 * (r1_val - float(q_comb[model])) / r1_val
    return arr

imat, isig = build_mat_A()
emat = build_mat_B()
sig_full_two = int(full_ctrl.p_holm_18_two.lt(0.05).sum())

CLIP_LIMIT = 80.0
norm = TwoSlopeNorm(vmin=-CLIP_LIMIT, vcenter=0.0, vmax=CLIP_LIMIT)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig = plt.figure(figsize=(10.0, 11.5))
gs = fig.add_gridspec(
    3, 1,
    height_ratios=[4.2, 2.05, 2.35],
    hspace=0.66,
    left=0.175, right=0.965, top=0.915, bottom=0.135,
)
axA = fig.add_subplot(gs[0])
axB = fig.add_subplot(gs[1])

cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#ededed")

for ax, arr, sig_arr, spec, title in [
    (axA, imat, isig, internal, f"A   TCGA · internal out-of-fold (0/36 truncated F1–F4; {sig_full_two}/18 full-RNA controls Holm-significant)"),
    (axB, emat, None, external, "B   CPTAC · exploratory external (source-fitted Stack/Resid forwarded unchanged; no target refit)"),
]:
    im = ax.imshow(arr, cmap=cmap, norm=norm, aspect="auto")
    ax.set_yticks(range(len(spec)), [x[2] for x in spec], fontsize=7.2)
    ax.set_xticks(range(14), col_labels_A, fontsize=6.9)
    ax.tick_params(length=0, pad=4)
    ax.set_title(title, loc="left", fontsize=8.8, fontweight="bold", pad=18)
    ax.axvline(3.5, color="white", linewidth=2.4)
    ax.axvline(7.5, color="white", linewidth=2.4)
    ax.axvline(11.5, color="white", linewidth=1.6, linestyle="--")
    if ax is axA:
        ax.axhline(2.5, color="white", linewidth=1.8)

    ax.text(2 / 14, 1.02, "vs matched R1", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#333333")
    ax.text(6 / 14, 1.02, "vs R3 view", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#333333")
    ax.text(10 / 14, 1.02, "vs full R1_2000 (F1–F4)", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#333333")
    ax.text(13 / 14, 1.02, "Full-RNA\nH1+R1_2000", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1a4e8a")

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=6.4, color="#777777")
            else:
                txt_color = "white" if abs(v) >= CLIP_LIMIT * 0.56 else "#1f1f1f"
                is_star = (sig_arr is not None and sig_arr[i, j])
                weight = "bold" if (abs(v) >= CLIP_LIMIT or is_star) else "normal"
                lbl = f"{v:+.0f}*" if is_star else f"{v:+.0f}"
                ax.text(j, i, lbl, ha="center", va="center", fontsize=6.4, color=txt_color, fontweight=weight)
    for s in ax.spines.values():
        s.set_visible(False)

cax = fig.add_axes([0.26, 0.370, 0.54, 0.013])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
cb.set_ticks([-80, -40, 0, 40, 80])
cb.set_ticklabels(["≤ −80%", "−40%", "0%", "+40%", "≥ +80%"])
cb.set_label("Relative decrease in paired loss vs RNA-only reference (%, clipped at ±80%)", fontsize=7.1, labelpad=3)
cb.ax.tick_params(labelsize=6.6, length=2.5)

# Panel C: UCEC rank-shift diagnostic
gsC = gs[2].subgridspec(1, 3, width_ratios=[0.92, 1.12, 1.16], wspace=0.68)
ax1, ax2, ax3 = [fig.add_subplot(gsC[0, i]) for i in range(3)]
fig.text(0.175, 0.314, "C   UCEC · intra-sample rank transformation diagnostic (ranking/Brier vs fixed-0.5 threshold)", fontsize=8.8, fontweight="bold", ha="left")

colors = {"expression": "#4C78A8", "rank": "#F58518", "R1_2000_frozen": "#72B7B2"}
src = rp[rp.cohort.eq("TCGA-UCEC")].set_index("representation", verify_integrity=True)
ext = rp[rp.cohort.eq("CPTAC-UCEC")].set_index("representation", verify_integrity=True)

source_entries = [("expression", float(src.loc["expression", "Brier"])), ("rank", float(src.loc["rank", "Brier"]))]
external_entries = [
    ("R1_2000_frozen", float(ext.loc["R1_2000_frozen", "Brier"])),
    ("expression", float(ext.loc["expression", "Brier"])),
    ("rank", float(ext.loc["rank", "Brier"])),
]
for ax, entries, title, labels in [
    (ax1, source_entries, "Source OOF (n=136)", ["Matched expr.", "R1_rank"]),
    (ax2, external_entries, "CPTAC-UCEC (n=64)", ["Frozen R1_2000", "Matched expr.", "R1_rank"]),
]:
    yy = np.arange(len(entries))
    ax.barh(yy, [v for _, v in entries], color=[colors[k] for k, _ in entries], height=0.56)
    ax.set_yticks(yy, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Brier score (lower is better)", fontsize=6.9)
    ax.set_title(title, loc="left", fontsize=7.9, fontweight="bold", pad=7)
    ax.grid(axis="x", color="#e0e0e0", linewidth=0.55)
    ax.set_axisbelow(True)
    mx = max(v for _, v in entries)
    ax.set_xlim(0, mx * 1.34)
    for yi, (_, v) in enumerate(entries):
        ax.text(v + mx * 0.03, yi, f"{v:.3f}", va="center", fontsize=6.7, color="#222222")

srows = []
for rep in ["R1_2000_frozen", "expression", "rank"]:
    q = ext.loc[rep]
    ci = ast.literal_eval(q.sensitivity_ci)
    srows.append((rep, float(q.sensitivity), ci, f"{int(q.TP)}/{int(q.TP + q.FN)}"))
yy = np.arange(len(srows))
ax3.barh(yy, [x[1] for x in srows], color=[colors[x[0]] for x in srows], height=0.56)
for i, (rep, v, ci, count) in enumerate(srows):
    ax3.errorbar(v, i, xerr=[[v - ci[0]], [ci[1] - v]], fmt="none", ecolor="#222222", capsize=2.4, linewidth=0.9)
    ax3.text(1.035, i, f"{count} ({v:.1%})", va="center", fontsize=6.5, color="#222222")
ax3.axvline(1.0, color="#aaaaaa", linestyle="--", linewidth=0.7, zorder=0)
ax3.set_yticks(yy, ["Frozen R1_2000", "Matched expr.", "R1_rank"])
ax3.invert_yaxis()
ax3.set_xlim(0.0, 1.48)
ax3.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
ax3.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
ax3.set_xlabel("Sensitivity at fixed 0.5 threshold", fontsize=6.9)
ax3.set_title("CPTAC-UCEC (MSI-H n=16)", loc="left", fontsize=7.9, fontweight="bold", pad=7)
ax3.grid(axis="x", color="#e0e0e0", linewidth=0.55)
ax3.set_axisbelow(True)
for ax in [ax1, ax2, ax3]:
    ax.tick_params(axis="both", labelsize=6.5, length=2, pad=3)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")

fig.text(
    0.175, 0.028,
    "Positive cells (red) indicate lower fusion loss than the RNA-only reference; negative cells (blue) indicate higher loss. Heatmap clipped at ±80%; exact values shown.\n"
    "TCGA Stk / Res = fold-matched late-stacking and ridge-residual H1 + R1_2000 controls, fit on the same fold's inner_val; outer_test was untouched and no other-fold OOF was reused. CPTAC Stk / Res are the corresponding source-fitted combiners forwarded unchanged, with no target refit. Stars use two-sided Holm-18 p-values.\n"
    "LUAD-TMB nominal gains (6.1% / 6.0%) do not survive Holm correction; patient-pairing calibration and shuffled-H1 intervals cross zero. CPTAC outcomes had prior exposure (exploratory only).\n"
    "UCEC R1_rank lowers Brier vs matched expr (0.145 → 0.080; R1_2000 0.164), raises specificity (37/48 → 48/48), yet cuts 0.5 sensitivity (15/16 → 10/16); exact 95% Clopper–Pearson CIs.",
    fontsize=6.1, linespacing=1.35, color="#333333",
)
fig.suptitle("Pan-cancer multimodal necessity audit with full-RNA fusion controls and shift diagnostics", x=0.175, y=0.975, ha="left", fontsize=10.3, fontweight="bold")

plt.rcParams["svg.hashsalt"] = "p5-pan-cancer-figure2"
for ext_name in ("png", "pdf", "svg"):
    p = OUT / f"pan_cancer_necessity_pub_v2.{ext_name}"
    if ext_name == "png":
        fig.savefig(p, dpi=350, bbox_inches="tight")
    elif ext_name == "pdf":
        fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    else:
        fig.savefig(p, bbox_inches="tight", metadata={"Date": None})
plt.close(fig)
print("Wrote pan_cancer_necessity_pub_v2.{png,pdf,svg}")

