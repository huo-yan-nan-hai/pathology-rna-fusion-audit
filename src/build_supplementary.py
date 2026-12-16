"""Build supplementary tables from locked P5 sources and the isolated v4 sensitivity result.

The script writes derived aggregate CSVs, supplementary.tex, and a source-hash
manifest under this manuscript candidate. It never edits input sources or uses
patient-level identifiers in the generated tables.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "source_inputs"
FINAL = LOCK / "p5_pan_cancer_finalized_20261128"
CLOSURE = LOCK / "manuscript_prep" / "ismb_closure_20261128"
V2 = LOCK / "manuscript_prep" / "ismb_v2_verified_20261129"
V3 = LOCK / "manuscript_prep" / "ismb_v3_diagnostics_20261129"
TABLE_DIR = ROOT / "tables"
OUTPUT_TEX = ROOT / "supplementary.tex"
OUTPUT_MANIFEST = ROOT / "supplementary_source_manifest.json"


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fnum(value, digits: int = 4) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value):.{digits}f}"


def fsigned(value, digits: int = 4) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value):+.{digits}f}"


def fp(value, zero_floor: str = "<0.0001") -> str:
    if pd.isna(value):
        return "--"
    v = float(value)
    if v <= 0:
        return "MATH:" + zero_floor
    if v < 0.0001:
        return "MATH:<0.0001"
    return f"{v:.4f}"


def pcell(value) -> str:
    s = str(value)
    if s.startswith("<"):
        return "MATH:" + s
    return s


def holm_pcell(adjusted, raw, family_size: int, two_sided: bool, n_boot: int = 10000) -> str:
    """Display a conservative add-one Monte Carlo upper limit for zero crossings."""
    if pd.isna(adjusted):
        return "--"
    if float(raw) <= 0:
        multiplier = 2 if two_sided else 1
        bound = family_size * multiplier / (n_boot + 1)
        return f"MATH:<{bound:.4f}"
    return fp(adjusted)


def pct(value, digits: int = 1) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value) * 100:.{digits}f}%"


def disp_endpoint(value) -> str:
    return "Gr." if str(value).lower() == "grade" else str(value).upper()


def disp_policy(value) -> str:
    return {
        "HE_entropy": "Entropy",
        "HE_pos_prob": "Pos. prob.",
        "HE_seed_SD": "H1 SD",
        "HE_abs_dev_median": "Abs. dev.",
    }.get(str(value), str(value))


def disp_unselected(value) -> str:
    return {
        "raw_H1": "Raw H1",
        "recal_H1": "Platt H1",
        "const_prev_ranked_by_H1": "Prev. const. (raw rank)",
        "const_prev_ranked_by_recalH1": "Prev. const. (Platt rank)",
    }.get(str(value), str(value))


def disp_reference(value) -> str:
    return {
        "R1_2000_cal": "R2000 cal.",
        "H1_shuffled_plus_R1_2000_same_method": "Shuffled H1 control",
    }.get(str(value), str(value))


def esc(value) -> str:
    s = str(value)
    if s == "--":
        return s
    if s.startswith("RAW:"):
        return s[4:]
    if s.startswith("MATH:"):
        return "$" + s[5:] + "$"
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_\linebreak[0]",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(repl.get(ch, ch) for ch in s)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm adjusted p-values with monotone step-down closure."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]
    sorted_adj = np.maximum.accumulate((m - np.arange(m)) * sorted_p)
    sorted_adj = np.minimum(sorted_adj, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = sorted_adj
    return out.tolist()


def make_longtable(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    *,
    landscape: bool = True,
    size: str = r"\scriptsize",
    arraystretch: float = 1.06,
) -> str:
    if len(headers) != len(widths) or any(len(row) != len(headers) for row in rows):
        raise ValueError(f"Column-count mismatch for {title}")
    total_width = sum(widths)
    if total_width <= 0:
        raise ValueError(f"Invalid column widths: {title}")
    widths = [w * 0.90 / total_width for w in widths]
    base_width = r"\textwidth"
    ncol = len(headers)
    colspec = "@{}" + "".join(
        rf">{{\raggedright\arraybackslash}}p{{{w:.3f}{base_width}}}" for w in widths
    ) + "@{}"
    out = [r"\clearpage"]
    if landscape:
        out.append(r"\begin{landscape}")
    out += [r"\noindent\textbf{" + title + "}", r"\par\smallskip", size,
            r"\setlength{\tabcolsep}{2pt}", rf"\renewcommand{{\arraystretch}}{{{arraystretch:.2f}}}",
            r"\resizebox{0.96\textwidth}{!}{%", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    out.append(" & ".join(r"\textbf{" + h + "}" for h in headers) + r" \\")
    out += [r"\midrule"]
    for row in rows:
        out.append(" & ".join(esc(cell) for cell in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}"]
    if landscape:
        out.append(r"\end{landscape}")
    return "\n".join(out)


def persist_csv(name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(TABLE_DIR / name, index=False, encoding="utf-8-sig")


TABLE_DIR.mkdir(parents=True, exist_ok=True)
for stale_name in (
    "supplementary_S6B_posthoc_TMB_extension_12.csv",
    "supplementary_S6C_posthoc_TCGA_CPTAC_Holm_split.csv",
):
    stale_path = TABLE_DIR / stale_name
    if stale_path.is_file():
        stale_path.unlink()
inputs: dict[str, Path] = {
    "familyA": CLOSURE / "tcga_family36_fusion_vs_R1_2000_holm.csv",
    "familyB": V2 / "tcga_full_rna_fusion_controls_9endpoints.csv",
    "oracle": V3 / "tcga_9endpoints_oracle_fixed50_r1cal.csv",
    "nonlinear_sensitivity": LOCK / "ismb_v4_nonlinear_fullrna_20261207" / "tcga_kirc_luad_nonlinear_fullrna_sensitivity.csv",
    "rna_mlp_ablation": LOCK / "ismb_v5_rna_mlp_ablation_20261214" / "tcga_kirc_luad_rna_mlp_ablation.csv",
    "ucec_mcnemar": LOCK / "ismb_v5_rna_mlp_ablation_20261214" / "cptac_ucec_rank_mcnemar.csv",
    "r410_mad": LOCK / "ismb_v6_extra_controls_20261216" / "tcga_9endpoints_r410_mad_control.csv",
    "kirc_neg_ctrl": LOCK / "ismb_v6_extra_controls_20261216" / "kirc_grade_pairing_negative_control.csv",
    "crc_p2_p6_diff": LOCK / "ismb_v6_extra_controls_20261216" / "crc_msi_p2_vs_p6_paired_diff.csv",
    "cal_slope": LOCK / "ismb_v6_extra_controls_20261216" / "calibration_intercept_slope_summary.csv",
    "luad_negative_control": V2 / "luad_tmb_pairing_negative_control.csv",
    "cptac_combiners": V3 / "cptac_frozen_combiners_stack_resid_fix50.csv",
    "table1_final": LOCK / "manuscript_prep" / "Table1_ismb_final.csv",
    "coad_alignment": V2 / "coad_source_version_alignment.csv",
    "coad_top_genes": V3 / "cptac_coad_msi_top20_single_gene_auroc.csv",
    "crc_factorial": V3 / "crc_msi_2x2x2_decomposition.csv",
    "acquisition_primary": V2 / "unified_R1_2000_selective_acquisition.csv",
    "acquisition_extension": V3 / "tcga_remaining3_tmb_selective_acquisition.csv",
    "uncalibrated_controls": V3 / "binary_recalibrated_H1_control.csv",
    "conformal_metrics": FINAL / "conformal_pilot" / "metrics.csv",
}
data = {key: read_csv(path) for key, path in inputs.items()}

# S1: all 36 locked Family A comparisons.
s1 = data["familyA"].copy()
assert len(s1) == 36 and s1["model"].nunique() == 4
s1_out = s1[["cancer", "endpoint", "n", "metric", "model", "R1_2000_loss", "model_loss", "gain_vs_R1_2000", "rel_gain_pct", "ci_low", "ci_high", "p_one_sided_sup", "p_holm_36_sup_disp", "p_two_sided", "p_holm_36_two_disp"]].copy()
# Preserve the numeric bootstrap estimates but correct display-string fields when a tail count is zero.
s1_out["p_holm_36_sup_disp"] = s1_out["p_holm_36_sup_disp"].astype(object)
s1_out["p_holm_36_two_disp"] = s1_out["p_holm_36_two_disp"].astype(object)
zero_one_sided = s1_out["p_one_sided_sup"].astype(float).le(0)
zero_two_sided = s1_out["p_two_sided"].astype(float).le(0)
s1_out.loc[zero_one_sided, "p_holm_36_sup_disp"] = "<0.0036"
s1_out.loc[zero_two_sided, "p_holm_36_two_disp"] = "<0.0072"
persist_csv("supplementary_S1_familyA_36.csv", s1_out)
s1_rows = [[
    r.cancer, disp_endpoint(r.endpoint), str(int(r.n)), ("Brier" if r.metric == "Brier" else "MSE"), r.model,
    fnum(r.R1_2000_loss), fnum(r.model_loss), fsigned(r.gain_vs_R1_2000),
    f"{float(r.rel_gain_pct):+.1f}%", f"[{fsigned(r.ci_low)}, {fsigned(r.ci_high)}]",
    fp(r.p_one_sided_sup), holm_pcell(r.p_holm_36_sup, r.p_one_sided_sup, 36, False),
    fp(r.p_two_sided, "<0.0002"), holm_pcell(r.p_holm_36_two, r.p_two_sided, 36, True),
] for r in s1.itertuples(index=False)]

# S2A: 18 full-RNA fold-matched combiner comparisons; S2B: all nine controls.
s2a = data["familyB"].copy()
s2b = data["oracle"].copy()
assert len(s2a) == 18 and len(s2b) == 9
persist_csv("supplementary_S2A_full_RNA_fusion_18.csv", s2a)
persist_csv("supplementary_S2B_fixed50_calibration_oracle_9.csv", s2b)
s2a_rows = [[
    r.cancer, disp_endpoint(r.endpoint), str(int(r.n)), ("Brier" if r.metric == "Brier" else "MSE"),
    str(r.model).replace("_2000", "-2000"),
    fnum(r.R1_2000_loss), fnum(r.model_loss), fsigned(r.gain_vs_R1_2000),
    f"[{fsigned(r.ci_low)}, {fsigned(r.ci_high)}]", fp(r.p_one_sided_sup),
    holm_pcell(r.p_holm_18_sup, r.p_one_sided_sup, 18, False), fp(r.p_two_sided, "<0.0002"),
    holm_pcell(r.p_holm_18_two, r.p_two_sided, 18, True),
] for r in s2a.itertuples(index=False)]
s2b_rows = [[
     r.cancer, disp_endpoint(r.endpoint), str(int(r.n)), ("Brier" if r.metric == "Brier" else "MSE"),
    fnum(r.R1_2000), fnum(r.Fixed_50_50), fnum(r.R1_2000_cal),
    fnum(r.Stack_2000), fnum(r.Resid_2000), fnum(r.Oracle_loss),
    f"{float(r.Oracle_w_H1):.2f}", f"{float(r.Oracle_rel_gain_pct):+.1f}%",
    f"{float(r.Fixed50_rel_gain_pct):+.1f}%",
] for r in s2b.itertuples(index=False)]
s2c = data["nonlinear_sensitivity"].copy()
assert len(s2c) == 4 and set(s2c["model"]) == {"F2_2000", "F3_2000"}
assert set(zip(s2c["cancer"], s2c["endpoint"])) == {("KIRC", "grade"), ("LUAD", "tmb")}
persist_csv("supplementary_S2C_nonlinear_fullrna_sensitivity_4.csv", s2c)
s2c_rows = [[
    f"{r.cancer} {str(r.endpoint).upper()} ({r.metric}, n={int(r.n)})", r.model,
    fnum(r.R1_2000_loss), fnum(r.model_loss),
    f"{fsigned(r.gain_vs_R1_2000)} / {float(r.relative_gain_pct):+.1f}%",
    f"[{fsigned(r.ci_low)}, {fsigned(r.ci_high)}]",
    fp(r.p_one_sided_sup), holm_pcell(r.p_holm4_one_sided, r.p_one_sided_sup, 4, False, int(r.bootstrap_n)),
    fp(r.p_two_sided, "<0.0002"), holm_pcell(r.p_holm4_two_sided, r.p_two_sided, 4, True, int(r.bootstrap_n)),
    fnum(r.Stack_2000_loss), fnum(r.Resid_2000_loss),
    f"{fnum(r.Oracle_loss)} ({float(r.Oracle_rel_gain_pct):+.1f}%)",
] for r in s2c.itertuples(index=False)]

# S3: LUAD patient-pairing negative control plus frozen external combiners.
s3a = data["luad_negative_control"].copy()
s3b = data["cptac_combiners"].copy()
assert len(s3a) == 4 and len(s3b) == 4
persist_csv("supplementary_S3A_LUAD_pairing_negative_control.csv", s3a)
persist_csv("supplementary_S3B_CPTAC_frozen_combiners.csv", s3b)
s3a_rows = [[
    str(r.method).replace("_2000", "-2000"), disp_reference(r.reference), str(int(r.n)), fnum(r.reference_loss), fnum(r.method_loss),
    fsigned(r.gain_reference_minus_method),
    f"[{fsigned(r.patient_bootstrap_ci_low)}, {fsigned(r.patient_bootstrap_ci_high)}]",
    str(int(r.shuffle_permutation_n)),
    (f"[{fnum(r.shuffle_reference_loss_p025)}, {fnum(r.shuffle_reference_loss_p975)}]" if pd.notna(r.shuffle_permutation_n) and int(r.shuffle_permutation_n) > 0 else "--"),
] for r in s3a.itertuples(index=False)]
s3b_rows = [[
    r.cohort, r.cancer, r.endpoint.upper(), str(int(r.n)), fnum(r.H1), fnum(r.R1_2000),
    fnum(r.Fixed_50_50), fnum(r.Stack_2000), fnum(r.Resid_2000),
] for r in s3b.itertuples(index=False)]

# S4: all source-version lineage rows and ten highest absolute single-gene AUCs.
s4a = data["coad_alignment"].copy()
s4b = data["coad_top_genes"].sort_values(["abs_auroc", "gene"], ascending=[False, True]).head(10).copy()
assert len(s4a) == 5 and len(s4b) == 10
persist_csv("supplementary_S4A_COAD_lineage.csv", s4a)
persist_csv("supplementary_S4B_COAD_top10_genes.csv", s4b)
s4a_rows = [[
    r.source_protocol, r.model, str(int(r.n)), str(int(r.positive_n)),
    fnum(r.brier_three_seed_patient_mean), fnum(r.auroc_three_seed_patient_mean),
    fnum(r.sensitivity_at_0_5), fnum(r.specificity_at_0_5),
] for r in s4a.itertuples(index=False)]
s4b_rows = [[r.gene, fnum(r.abs_auroc, 3), r.direction_in_MSIH] for r in s4b.itertuples(index=False)]

# S5: full 2 x 2 x 2 CRC-MSI decomposition across bootstrap and budget protocols.
s5 = data["crc_factorial"].copy()
assert len(s5) == 16
persist_csv("supplementary_S5_CRC_MSI_2x2x2.csv", s5)
s5_rows = [[
    r.H1, r.RNA, r.bootstrap, pct(r.budget, 0), fnum(r.H1_loss), fnum(r.RNA_loss),
    fsigned(r.delta), f"[{fsigned(r.ci_low)}, {fsigned(r.ci_high)}]", fp(r.p_sup),
    pct(r.RG, 1),
] for r in s5.itertuples(index=False)]

# S6: locked primary 20 binary + 12 TMB tests and 12 post-hoc extension TMB tests.
acq = data["acquisition_primary"].copy()
assert int(acq["kind"].eq("binary").sum()) == 20
assert int(acq["kind"].eq("tmb").sum()) == 12
ext = data["acquisition_extension"].copy()
assert len(ext) == 12
persist_csv("supplementary_S6A_locked_acquisition_32.csv", acq)
persist_csv("supplementary_S6C_posthoc_TMB_extension_12.csv", ext)

def acq_row(r, is_ext: bool = False) -> list[str]:
    unstable_retained_gain = (
        not is_ext
        and r.kind == "binary"
        and (
            (r.cancer == "KIRC" and str(r.endpoint).lower() == "grade")
            or (
                r.cohort == "CPTAC-exploratory"
                and r.cancer == "UCEC"
                and str(r.endpoint).upper() == "MSI"
            )
        )
    )
    if is_ext:
        n = str(int(r.n))
        ci = f"[{fsigned(r.ci_low)}, {fsigned(r.ci_high)}]"
        p_holm = "not adjusted"
        rg_ci = "--"
    else:
        n = f"{int(r.n_evaluable)}/{int(r.n_enrolled)}"
        ci = f"[{fsigned(r.delta_ci_low)}, {fsigned(r.delta_ci_high)}]"
        raw_holm = r.p_holm_family
        family_size = 20 if r.kind == "binary" else 12
        p_holm = fp(raw_holm, f"<{0.0001*family_size:.4f}")
        rg_ci = "--" if unstable_retained_gain else f"[{fsigned(r.retained_gain_ci_low)}, {fsigned(r.retained_gain_ci_high)}]"
    return [
        r.cohort if not is_ext else "TCGA (post hoc)",
        f"{r.cancer} {disp_endpoint(r.endpoint)}", n, disp_policy(r.policy),
        pct(r.budget, 0), fnum(r.H1_loss), fnum(r.RNA_loss),
        fsigned(r.delta_vs_random), ci, fp(r.p_one_sided_sup), p_holm,
        "--" if unstable_retained_gain else pct(r.retained_gain, 1), rg_ci,
    ]
s6_binary_rows = [acq_row(r, False) for r in acq[acq["kind"].eq("binary")].itertuples(index=False)]
s6_tmb_rows = [acq_row(r, False) for r in acq[acq["kind"].eq("tmb")].itertuples(index=False)]
s6_extension_rows = [acq_row(r, True) for r in ext.itertuples(index=False)]

# Post-hoc TCGA-vs-CPTAC family split for the 20 binary primary tests.
binary = acq[acq["kind"].eq("binary")].copy()
split_parts = []
for cohort, g in binary.groupby("cohort", sort=True):
    g = g.copy()
    g["holm_family_n"] = len(g)
    g["p_holm_posthoc_split"] = holm_adjust(g["p_one_sided_sup"].astype(float).tolist())
    g["p_holm_posthoc_split_display"] = [
        f"<{len(g) / (int(r.bootstrap_n) + 1):.4f}" if float(r.p_one_sided_sup) <= 0 else f"{float(r.p_holm_posthoc_split):.4f}"
        for r in g.itertuples(index=False)
    ]
    split_parts.append(g)
s6_split = pd.concat(split_parts, ignore_index=True)
assert s6_split.groupby("cohort").size().to_dict() == {"CPTAC-exploratory": 8, "TCGA": 12}
persist_csv("supplementary_S6D_posthoc_TCGA_CPTAC_Holm_split.csv", s6_split)
s6c_rows = [[
    r.cohort, f"{r.cancer} {str(r.endpoint).upper()}", r.policy, pct(r.budget, 0),
    fp(r.p_one_sided_sup), holm_pcell(r.p_holm_posthoc_split, r.p_one_sided_sup, int(r.holm_family_n), False, int(r.bootstrap_n)),
] for r in s6_split.itertuples(index=False)]

BOOTSTRAP_NOTE = r"Zero-crossing bootstrap p values use add-one display resolution ($B=10{,}000$): raw one-sided $<0.0001$ and two-sided $<0.0002$; Holm upper limits multiply these bounds by family size ($m=20$: $<0.0020$/$<0.0040$; $m=12$: $<0.0012$/$<0.0024$; $m=8$: $<0.0008$/$<0.0016$; $m=4$: $<0.0004$/$<0.0008$)."

# S7: all saved unselected-patient predictor controls for CRC/UCEC/KIRC.
s7 = data["uncalibrated_controls"].copy()
assert set(s7["cancer"].unique()) == {"CRC", "UCEC", "KIRC"} and len(s7) == 48
persist_csv("supplementary_S7_unselected_H1_controls.csv", s7)
def format_s7_rows(frame: pd.DataFrame) -> list[list[str]]:
    return [[
    r.cancer, disp_endpoint(r.endpoint), disp_unselected(r.unselected_predictor), disp_policy(r.policy), pct(r.budget, 0),
    fnum(r.H1_loss), fnum(r.RNA_loss), fsigned(r.delta_vs_random),
    f"[{fsigned(r.ci_low)}, {fsigned(r.ci_high)}]", fp(r.p_one_sided_sup),
    "--" if r.cancer == "KIRC" and str(r.endpoint).lower() == "grade" else pct(r.retained_gain, 1),
] for r in frame.itertuples(index=False)]

s7_he_rows = format_s7_rows(s7[s7["unselected_predictor"].isin(["raw_H1", "recal_H1"])])
s7_constant_rows = format_s7_rows(s7[s7["unselected_predictor"].isin(["const_prev_ranked_by_H1", "const_prev_ranked_by_recalH1"])])
assert len(s7_he_rows) == 24 and len(s7_constant_rows) == 24

# S8: historic CRC protocol cross and excluded conformal pilot detail.
s8a = s5[(s5["bootstrap"].eq("rerank")) & np.isclose(s5["budget"], 0.20)].copy()
s8b = data["conformal_metrics"].copy()
assert len(s8a) == 4 and len(s8b) == 24
s8b["selected_fraction"] = s8b["n_selected"] / s8b["n_all"]
persist_csv("supplementary_S8A_historical_protocol_cross.csv", s8a)
persist_csv("supplementary_S8B_conformal_pilot.csv", s8b)
s8a_rows = [[
    r.H1, r.RNA, fnum(r.H1_loss), fnum(r.RNA_loss), fsigned(r.delta),
    f"[{fsigned(r.ci_low)}, {fsigned(r.ci_high)}]", fp(r.p_sup), pct(r.RG, 1),
] for r in s8a.itertuples(index=False)]
s8b_rows = [[
    r.cohort, str(r.seed), r.rna_representation,
    str(r.policy).replace("conformal_ambiguous", "Conf. ambig.").replace("entropy_same_budget", "Entropy match"),
    f"{int(r.n_selected)}/{int(r.n_all)}", pct(r.selected_fraction, 1),
    fnum(r.brier), fnum(r.threshold_sensitivity), fnum(r.threshold_specificity),
    str(int(r.missed_positive_n)),
] for r in s8b.itertuples(index=False)]

parts = [r"\documentclass[unnumsec,webpdf,contemporary,large]{oup-authoring-template}",
         r"\makeatletter", r"\let\@unusedoptionlist\@empty", r"\makeatother",
         r"\usepackage{array,booktabs,pdflscape}",
         r"\newcommand{\societylogo}{}",
         r"\hypersetup{pdftitle={Supplementary Material: Does histology improve transcriptomic prediction? A six-cancer audit of multimodal fusion, threshold shift, and triage}, pdfauthor={Yibo Zhang, Weijun Pan, Kaixiang Sun, Yasi Zou, Heng Yang, Liang Zhao, Dexing Zhong, Yanqing Ding}}",
         r"\begin{document}", r"\onecolumn",
         r"\journaltitle{Bioinformatics}", r"\copyrightyear{2027}", r"\pubyear{2027}",
         r"\vol{XX}", r"\issue{ISMB/ECCB 2027}", r"\access{Supplementary material}",
         r"\appnotes{ISMB/ECCB 2027 Proceedings supplement}",
         r"\begin{center}\Large\bfseries Supplementary Tables and Figure\end{center}",
         r"\begin{center}\normalsize\bfseries Does histology improve transcriptomic prediction? A six-cancer audit of multimodal fusion, threshold shift, and triage\end{center}",
         r"\begin{center}\small Yibo Zhang$^{1}$, Weijun Pan$^{2,3}$, Kaixiang Sun$^{3}$, Yasi Zou$^{3}$, Heng Yang$^{3}$, Liang Zhao$^{2,4,*}$, Dexing Zhong$^{1,*}$, and Yanqing Ding$^{2,3,*}$\end{center}",
         r"\begin{center}\footnotesize $^1$School of Automation Science and Engineering, Xi'an Jiaotong University, Xi'an, Shaanxi 710049, China; $^2$Department of Pathology, Nanfang Hospital, Southern Medical University, Guangzhou 510515, China; $^3$Chongqing Institute of Advanced Pathology, Jinfeng Laboratory, Chongqing 401329, China; $^4$Department of Pathology and Guangdong Province Key Laboratory of Molecular Tumor Pathology, School of Basic Medical Sciences, Southern Medical University, Guangzhou 510515, China.\end{center}",
         r"\begin{center}\footnotesize Correspondence: Yanqing Ding (dyqgz@126.com; primary editorial contact); Liang Zhao (liangsmu@foxmail.com); Dexing Zhong (bell@xjtu.edu.cn).\\Public code and locked summaries: \url{https://github.com/huo-yan-nan-hai/pathology-rna-fusion-audit}\end{center}",
         r"\medskip"]
parts.append(make_longtable(
    r"Table S1. Family A: 36 truncated-view fusion comparisons versus the expanded-view 2,000-gene RNA baseline ($R_{2000}$). Zero-crossing bootstrap p values use add-one display resolution ($B=10{,}000$): raw one-sided $<0.0001$ and two-sided $<0.0002$; Family A ($m=36$) Holm upper limits are $<0.0036$ one-sided and $<0.0072$ two-sided.",
     ["Cancer", "Endpt", "N", "Met.", "Model", "$R_{2000}$", "Model loss", "Gain", "Rel. gain", r"95\% CI", "$p_{sup}$", "Holm sup.", "$p_{two}$", "Holm two-sided"],
    s1_rows, [0.060,0.050,0.035,0.050,0.065,0.065,0.070,0.060,0.060,0.125,0.055,0.070,0.055,0.105]))
s1b = data["r410_mad"].copy()
assert len(s1b) == 9
persist_csv("supplementary_S1B_r410_mad_control_9.csv", s1b)
s1b_rows = [[
    r.cancer, disp_endpoint(r.endpoint), str(int(r.n)), ("Brier" if r.metric == "Brier" else "MSE"),
    fnum(r.R1_pathway_loss), fnum(r.R410_MAD_loss), fnum(r.R2000_MAD_loss),
    f"{fsigned(r.gain_R410_over_R1_pathway)} ({float(r.rel_gain_R410_over_R1_pct):+.1f}%)",
    holm_pcell(r.p_holm9_R410_vs_R1, r.p_two_R410_vs_R1, 9, True),
    f"{fsigned(r.gain_R2000_over_R410)} ({float(r.rel_gain_R2000_over_R410_pct):+.1f}%)",
    holm_pcell(r.p_holm9_R2000_vs_R410, r.p_two_R2000_vs_R410, 9, True),
] for r in s1b.itertuples(index=False)]
parts.append(make_longtable(
    r"Table S1B. Matched-dimension 410-gene MAD elastic-net control ($R_{410\text{-}\mathrm{MAD}}$) across all nine TCGA endpoints, disentangling gene dimension (410 vs.\ 2,000 MAD) from gene selection (pathway $R1$ vs.\ 410 MAD). Against $R_{410\text{-}\mathrm{MAD}}$, truncated fusions $F1$--$F4$ achieved 0/36 Holm-36 superiority (1/36 significantly worse). Two-sided zero-crossing bootstrap $p$ values use add-one Holm-9 resolution ($<0.0018$ for $B=10{,}000$).",
    ["Cancer", "Endpt", "n", "Met.", r"$R1_{\mathrm{path}}$", r"$R_{410\text{-}\mathrm{MAD}}$", "$R_{2000}$", r"$R_{410}$ vs.\ $R1$", "Holm-9", r"$R_{2000}$ vs.\ $R_{410}$", "Holm-9"],
    s1b_rows, [0.065,0.055,0.045,0.055,0.085,0.095,0.085,0.160,0.075,0.160,0.075]))
parts.append(make_longtable(
    r"Table S2A. Family B: 18 fold-matched full-RNA combiner comparisons. Zero-crossing bootstrap p values use add-one display resolution ($B=10{,}000$): raw one-sided $<0.0001$ and two-sided $<0.0002$; Family B ($m=18$) Holm upper limits are $<0.0018$ one-sided and $<0.0036$ two-sided.",
     ["Cancer", "Endpt", "N", "Met.", "Model", "$R_{2000}$", "Model loss", "Gain", r"95\% CI", "$p_{sup}$", "Holm sup.", "$p_{two}$", "Holm two-sided"],
    s2a_rows, [0.060,0.050,0.035,0.050,0.080,0.070,0.075,0.060,0.140,0.055,0.070,0.055,0.100]))
parts.append(make_longtable(
    r"Table S2B. Fixed 50/50, cross-fold OOF-recalibrated RNA ($R_{2000}^{\mathrm{OOF\text{-}cal}}$, fitted on other outer folds' OOF predictions), learned combiners, and fixed-weight convex-blend oracle diagnostics (101-point grid, step 0.01) across all nine TCGA endpoints.",
     ["Cancer", "Endpt", "n", "Metric", "$R_{2000}$", "Fixed 50/50", r"$R_{2000}^{\mathrm{OOF\text{-}cal}}$", "Stack", "Resid", "Oracle loss", "Oracle $w_{H1}$", "Oracle rel. gain", "Fixed-50 rel. gain"],
    s2b_rows, [0.055,0.055,0.035,0.055,0.070,0.070,0.075,0.065,0.065,0.070,0.070,0.095,0.100]))
parts.append(make_longtable(
    "Table S2C. Post-hoc nonlinear full-RNA sensitivity analysis for KIRC Grade and LUAD TMB. $F2_{2000}$ and $F3_{2000}$ are compared with $R_{2000}$; Stack, Resid, and Oracle are frozen contextual comparators and are not part of the independent Holm-4 family. " + BOOTSTRAP_NOTE,
    ["Endpoint", "Model", "$R_{2000}$", "Model loss", "Gain / rel. gain", r"95\% CI", "$p_{sup}$", "Holm-4 sup.", "$p_{two}$", "Holm-4 two-sided", "Stack", "Resid", "Oracle loss (rel. gain)"],
    s2c_rows, [0.155,0.065,0.070,0.075,0.105,0.125,0.060,0.080,0.060,0.095,0.070,0.070,0.105]))
s2d = data["rna_mlp_ablation"].copy()
assert len(s2d) == 6
persist_csv("supplementary_S2D_rna_mlp_ablation_6.csv", s2d)
s2d_rows = [[
    f"{r.cancer} {disp_endpoint(r.endpoint)} ({'Brier' if r.metric == 'Brier' else 'MSE'})",
    "RAW:"
    + str(r.candidate_model).replace("RNA_MLP_2000", r"$\mathrm{RNA\_MLP}_{2000}$").replace("F2_2000", r"$F2_{2000}$").replace("F3_2000", r"$F3_{2000}$")
    + " vs.\\ "
    + str(r.reference_model).replace("R1_2000", r"$R_{2000}$").replace("RNA_MLP_2000", r"$\mathrm{RNA\_MLP}_{2000}$"),
    fnum(r.reference_loss), fnum(r.candidate_loss),
    f"{fsigned(r.paired_gain_reference_minus_candidate)} ({float(r.relative_gain_pct):+.1f}%)",
    f"[{fsigned(r.ci95_low)}, {fsigned(r.ci95_high)}]",
    f"{int(r.seedwise_candidate_wins_n)}/3",
    fp(r.p_one_sided_add_one), fp(r.p_holm6_one_sided), fp(r.p_two_sided_add_one), fp(r.p_holm6_two_sided),
] for r in s2d.itertuples(index=False)]
parts.append(make_longtable(
    r"Table S2D. Matched-bottleneck RNA-only MLP ablation ($\mathrm{RNA\_MLP}_{2000}$, 2,000--128--64) for KIRC Grade and LUAD TMB across the same three seeds and five outer folds. Paired gains are reference loss minus candidate loss (10,000 paired bootstraps, add-one $p$ values, Holm-6 family).",
    ["Endpoint", "Contrast", "Ref. loss", "Cand. loss", "Gain / rel.", r"95\% CI", "Seeds", "$p_{sup}$", "Holm-6 sup.", "$p_{two}$", "Holm-6 two."],
    s2d_rows, [0.140,0.175,0.068,0.068,0.115,0.130,0.045,0.060,0.070,0.060,0.069]))
parts.append(make_longtable(
    "Table S3A. LUAD-TMB patient-pairing negative-control comparisons.",
     ["Method", "Reference", "n", "Reference loss", "Method loss", "Gain", r"95\% CI", "Perm. n", "Shuffled loss range"],
    s3a_rows, [0.090,0.180,0.045,0.105,0.105,0.090,0.160,0.090,0.120]))
parts.append(make_longtable(
    "Table S3B. Frozen TCGA combiner results forwarded to CPTAC cohorts.",
    ["Cohort", "Cancer", "Endpoint", "n", "$H1$", "$R_{2000}$", "Fixed 50/50", "Stack", "Resid"],
    s3b_rows, [0.160,0.075,0.075,0.045,0.100,0.100,0.110,0.100,0.100], landscape=False))
s3c = data["table1_final"][data["table1_final"]["cohort"].eq("CPTAC-exploratory")].copy()
assert len(s3c) == 4
s3c_export = s3c[["cohort", "cancer", "endpoint", "n", "metric", "H1", "R1_2000", "R1", "R2", "R3_MCAT", "R3_lin", "F1", "F2", "F3", "F4"]].copy()
persist_csv("supplementary_S3C_cptac_per_model_losses.csv", s3c_export)
s3c_rows = [[
    r.cancer, disp_endpoint(r.endpoint), str(int(r.n)), ("Brier" if r.metric == "Brier" else "MSE"),
    fnum(r.H1), fnum(r.R1_2000), fnum(r.R1), fnum(r.R2),
    fnum(r.R3_MCAT) if not pd.isna(r.R3_MCAT) else fnum(r.R3_lin),
    fnum(r.F1), fnum(r.F2), fnum(r.F3), fnum(r.F4),
] for r in s3c.itertuples(index=False)]
parts.append(make_longtable(
    r"Table S3C. Complete per-model exploratory CPTAC external losses (Brier for MSI; MSE of $\log(1{+}\mathrm{TMB})$ for TMB; lower is better). $R3$ denotes $R3_{\mathrm{MCAT}}$ in COAD and $R3_{\mathrm{lin}}$ in UCEC. No model was refitted or recalibrated on target cohorts.",
    ["Cancer", "Endpt", "n", "Met.", "$H1$", "$R_{2000}$", "$R1$", "$R2$", "$R3$", "$F1$", "$F2$", "$F3$", "$F4$"],
    s3c_rows, [0.068,0.060,0.045,0.060,0.080,0.080,0.080,0.080,0.080,0.080,0.080,0.080,0.080]))
s3d = data["kirc_neg_ctrl"].copy()
assert len(s3d) == 4
persist_csv("supplementary_S3D_KIRC_pairing_negative_control.csv", s3d)
s3d_rows = [[
    r.method.replace("_2000", ""),
    disp_reference(r.reference),
    str(int(r.n)),
    fnum(r.reference_loss), fnum(r.method_loss), fsigned(r.gain_reference_minus_method),
    f"[{fsigned(r.patient_bootstrap_ci_low)}, {fsigned(r.patient_bootstrap_ci_high)}]",
    fp(r.p_two_sided),
    (f"[{fnum(r.shuffle_reference_loss_p025)}, {fnum(r.shuffle_reference_loss_p975)}]" if int(r.shuffle_permutation_n) > 0 else "--"),
] for r in s3d.itertuples(index=False)]
parts.append(make_longtable(
    r"Table S3D. KIRC-grade 100-replicate patient-pairing negative-control comparisons ($R_{2000}^{\mathrm{in\text{-}cal}}$ uses strictly same-fold \texttt{inner\_val} Platt recalibration; class-stratified 10,000 paired bootstraps, unadjusted two-sided $p$).",
    ["Method", "Reference", "n", "Ref. loss", "Method loss", "Gain", r"95\% CI", "$p_{two}$", r"Shuffled 2.5--97.5\%"],
    s3d_rows, [0.090,0.175,0.045,0.095,0.095,0.085,0.160,0.080,0.135]))
parts.append(make_longtable(
    "Table S4A. CPTAC-COAD source-version lineage alignment.",
    ["Source protocol", "Model", "n", "Positives", "Brier", "AUROC", "Sensitivity 0.5", "Specificity 0.5"],
    s4a_rows, [0.240,0.080,0.050,0.070,0.100,0.100,0.150,0.150]))
parts.append(make_longtable(
    "Table S4B. Ten highest locked single-gene absolute AUROCs for CPTAC-COAD MSI.",
    ["Gene", "Absolute AUROC", "Direction in MSI-H"], s4b_rows,
    [0.200,0.200,0.580], landscape=False))
s4c = data["ucec_mcnemar"].copy()
assert len(s4c) == 2
persist_csv("supplementary_S4C_cptac_ucec_rank_mcnemar.csv", s4c)
s4c_rows = [[
    "MSI-H positives" if "MSI_H" in str(r.subgroup) else "MSS/MSI-L negatives",
    str(int(r.n)),
    f"{int(r.matched_expression_correct_n)}/{int(r.n)} ({100*float(r.matched_expression_correct_rate):.1f}%)",
    f"{int(r.R1_rank_correct_n)}/{int(r.n)} ({100*float(r.R1_rank_correct_rate):.1f}%)",
    str(int(r.both_correct_a)), str(int(r.matched_expression_only_correct_b)),
    str(int(r.R1_rank_only_correct_c)), str(int(r.both_incorrect_d)),
    f"{float(r.mcnemar_exact_two_sided_p):.4f}",
] for r in s4c.itertuples(index=False)]
parts.append(make_longtable(
    r"Table S4C. Exact two-sided McNemar paired comparisons of fixed-0.5 threshold classification on CPTAC-UCEC MSI ($n=64$) between matched expression and intra-sample rank transformation ($R1_{\mathrm{rank}}$; identical confusion counts across all three seeds). Post-hoc comparator-source alignment note: the matched-expression arm uses \texttt{representation=expression} from the same fold-bearing frozen UCEC rank prediction file as \texttt{representation=rank} (verified to match the locked 15/16 and 37/48 counts across all three seeds; no model retraining or threshold modification).",
    ["Subgroup", "n", "Matched expr.", r"$R1_{\mathrm{rank}}$", "Both ok ($a$)", "Expr. only ($b$)", "Rank only ($c$)", "Both err ($d$)", "Exact McNemar $p$"],
    s4c_rows, [0.160,0.045,0.135,0.135,0.095,0.110,0.105,0.095,0.120], landscape=False))
parts.append(make_longtable(
    "Table S5. Full 2 x 2 x 2 CRC-MSI acquisition-protocol decomposition. " + BOOTSTRAP_NOTE,
    ["H1 lineage", "RNA target", "Bootstrap", "Budget", "$H1$ loss", "RNA loss", "$\\Delta$", r"95\% CI", "$p_{sup}$", "Retained gain"],
    s5_rows, [0.100,0.085,0.105,0.060,0.080,0.080,0.075,0.175,0.080,0.100]))
s5b_diff = data["crc_p2_p6_diff"].copy()
s5b_cal = data["cal_slope"].copy()
assert len(s5b_diff) == 1 and len(s5b_cal) == 4
persist_csv("supplementary_S5B_calibration_intercept_slope.csv", s5b_cal)
d0 = s5b_diff.iloc[0]
s5b_rows = [[
    r.cohort, r.endpoint, r.model, str(int(r.n)),
    fnum(r.brier), fnum(r.auroc, 3), fsigned(r.cal_in_the_large, 3),
    (fsigned(r.cal_intercept, 3) if not pd.isna(r.cal_intercept) else "sep."),
    (fnum(r.cal_slope, 3) if not pd.isna(r.cal_slope) else "sep."),
] for r in s5b_cal.itertuples(index=False)]
parts.append(make_longtable(
    rf"Table S5B. Logistic calibration-in-the-large (CITL), intercept, and slope diagnostics (sep.\ = complete separation at AUROC 1.000). On TCGA-CRC MSI at 20\% budget (re-ranked 10,000 paired bootstraps), the direct paired acquisition difference $\Delta\mathrm{{Brier}}(\mathrm{{P2}}) - \Delta\mathrm{{Brier}}(\mathrm{{P6}})$ was {float(d0.paired_diff_P2_minus_P6):+.4f} (95\% CI [{float(d0.ci95_low):+.4f}, {float(d0.ci95_high):+.4f}], two-sided $p={float(d0.p_two_sided):.4f}$).",
    ["Cohort", "Endpt", "Model", "n", "Brier", "AUROC", "CITL", "Intercept", "Slope"],
    s5b_rows, [0.130,0.075,0.200,0.055,0.095,0.095,0.110,0.110,0.110], landscape=False))
parts.append(make_longtable(
    "Table S6A. Unified $R_{2000}$ selective-acquisition results: locked binary endpoints. Retained-gain values and intervals are suppressed for KIRC grade and CPTAC-UCEC MSI because the small H\\&E-to-RNA loss gaps make these ratios unstable. " + BOOTSTRAP_NOTE,
     ["Cohort", "Endpt", "n", "Policy", "Bgt", "$H1$ loss", "RNA loss", "$\\Delta$", r"95\% CI", "$p$", "Holm $p$", "Ret. gain", r"RG 95\% CI"],
     s6_binary_rows, [0.105,0.090,0.100,0.100,0.050,0.075,0.075,0.075,0.150,0.055,0.075,0.075,0.125]))
parts.append(make_longtable(
    "Table S6B. Unified $R_{2000}$ selective-acquisition results: locked TMB endpoints. " + BOOTSTRAP_NOTE,
     ["Cohort", "Endpt", "n", "Policy", "Bgt", "$H1$ loss", "RNA loss", "$\\Delta$", r"95\% CI", "$p$", "Holm $p$", "Ret. gain", r"RG 95\% CI"],
    s6_tmb_rows, [0.105,0.090,0.100,0.100,0.050,0.075,0.075,0.075,0.150,0.055,0.075,0.075,0.125]))
parts.append(make_longtable(
    "Table S6C. Post-hoc $R_{2000}$ acquisition results for the three TMB extension cancers. " + BOOTSTRAP_NOTE,
     ["Cohort", "Endpt", "n", "Policy", "Bgt", "$H1$ loss", "RNA loss", "$\\Delta$", r"95\% CI", "$p$", "Holm $p$", "Ret. gain", r"RG 95\% CI"],
    s6_extension_rows, [0.105,0.090,0.100,0.100,0.050,0.075,0.075,0.075,0.150,0.055,0.075,0.075,0.125]))
parts.append(make_longtable(
    "Table S6D. Post-hoc sensitivity split of the 20 binary acquisition tests into TCGA and CPTAC cohorts. " + BOOTSTRAP_NOTE,
    ["Cohort family", "Endpoint", "Policy", "Budget", "$p$", "Split-family Holm $p$"],
    s6c_rows, [0.180,0.180,0.180,0.100,0.150,0.190], landscape=False))
parts.append(make_longtable(
    "Table S7A. Unselected-patient H\\&E predictor controls for TCGA-CRC, UCEC, and KIRC. " + BOOTSTRAP_NOTE,
     ["Cancer", "Endpt", "Unselected predictor", "Policy", "Bgt", "Base loss", "RNA loss", "$\\Delta$", r"95\% CI", "$p$", "Retained gain"],
     s7_he_rows, [0.060,0.070,0.170,0.100,0.060,0.080,0.080,0.075,0.175,0.065,0.095]))
parts.append(make_longtable(
    "Table S7B. Unselected-patient prevalence-constant controls for TCGA-CRC, UCEC, and KIRC. " + BOOTSTRAP_NOTE,
    ["Cancer", "Endpt", "Unselected predictor", "Policy", "Bgt", "Base loss", "RNA loss", "$\\Delta$", r"95\% CI", "$p$", "Retained gain"],
    s7_constant_rows, [0.060,0.070,0.170,0.100,0.060,0.080,0.080,0.075,0.175,0.065,0.095]))
parts.append(make_longtable(
    r"Table S8A. CRC-MSI historical protocol cross at the 20\% re-ranked budget.",
    ["H1 lineage", "RNA target", "$H1$ loss", "RNA loss", "$\\Delta$", r"95\% CI", "$p_{sup}$", "Retained gain"],
    s8a_rows, [0.130,0.130,0.100,0.100,0.100,0.200,0.100,0.120], landscape=False))
parts.append(make_longtable(
    "Table S8B. Excluded conformal-deferral pilot metrics by cohort, seed, and RNA representation.",
    ["Cohort", "Seed", "RNA representation", "Policy", "Selected / total", "Selected rate", "Brier", "Sensitivity", "Specificity", "Missed positives"],
    s8b_rows, [0.085,0.070,0.120,0.150,0.110,0.090,0.080,0.095,0.095,0.095]))
# Figure S1 carries the selective-acquisition result moved out of the 9-page main text.
parts.extend([
    r"\setcounter{figure}{0}",
    r"\renewcommand{\thefigure}{S\arabic{figure}}",
    r"\clearpage",
    r"\begin{landscape}",
    r"\begin{center}",
    r"\begin{minipage}{0.94\textheight}",
    r"\centering",
    r"\includegraphics[width=\linewidth,height=0.80\textwidth,keepaspectratio]{figures/selective_acquisition_R1_2000_pub.pdf}",
    r"\par\medskip",
    r"\end{minipage}",
    r"\end{center}",
    r"\medskip",
    r"\refstepcounter{figure}",
    r"\noindent\textbf{Figure \thefigure.} Protocol re-evaluation of selective RNA acquisition ($R_{2000}$) against analytic same-budget random acquisition under within-bootstrap re-ranking (10,000 replicates, 95\% CIs). Circles indicate the primary 20\% budget; squares indicate 30\%. Asterisks follow the locked Holm families (20 binary tests in \textbf{A}; 12 TMB tests in \textbf{B}). CPTAC cohorts are exploratory; COAD allocates 21/32 slots across all 105 enrolled cases before scoring 104 labelled patients.",
    r"\label{fig:s1_acq}",
    r"\figalttext{Alt text: Paired Brier or TMB mean-squared-error changes versus random RNA acquisition under 20 and 30 percent budgets, shown for binary endpoints in panel A and continuous TMB endpoints in panel B.}",
    r"\end{landscape}",
    r"\clearpage",
])
parts.append(r"\end{document}")
OUTPUT_TEX.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")

manifest = {
    "input_files": {key: {"path": path.relative_to(LOCK).as_posix(), "sha256": file_sha(path)} for key, path in inputs.items()},
    "output_tables": {
        "S1": 36, "S1B_r410_mad": len(s1b_rows), "S2A": 18, "S2B": 9, "S2C_posthoc_nonlinear_fullrna": len(s2c_rows), "S2D_rna_mlp_ablation": len(s2d_rows), "S3A": 4, "S3B": 4, "S3C_cptac_per_model": len(s3c_rows), "S3D_kirc_neg_ctrl": len(s3d_rows),
        "S4A": 5, "S4B": 10, "S4C_ucec_mcnemar": len(s4c_rows), "S5": 16, "S5B_cal_slope": len(s5b_rows),
        "S6A_locked_binary": len(s6_binary_rows), "S6B_locked_TMB": len(s6_tmb_rows),
        "S6C_posthoc_TMB_extension": len(s6_extension_rows), "S6D_posthoc_split": len(s6_split),
        "S7A_HE_controls": len(s7_he_rows), "S7B_constant_controls": len(s7_constant_rows),
        "S8A": 4, "S8B": 24,
    },
    "patient_ids_in_generated_tables": False,
    "zero_bootstrap_p_display": BOOTSTRAP_NOTE,
    "posthoc_holm_split": {str(k): int(v) for k, v in s6_split.groupby("cohort").size().to_dict().items()},
    "note": "Locked tables remain deterministic extracts or arithmetic from their frozen aggregate inputs. Table S2C summarizes the separate post-hoc nonlinear full-RNA sensitivity run; no historical frozen input was modified.",
}
OUTPUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {OUTPUT_TEX}")
print(f"Wrote source hashes {OUTPUT_MANIFEST}")
print("Table row counts:", json.dumps(manifest["output_tables"], sort_keys=True))



