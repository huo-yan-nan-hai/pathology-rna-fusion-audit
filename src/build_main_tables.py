"""Generate complete LaTeX tabular files and copy figures strictly from locked CSV outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "source_inputs" / "manuscript_prep"
OUT = Path(__file__).resolve().parents[1]
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

t1 = pd.read_csv(BASE / "Table1_ismb_final.csv")
orc = pd.read_csv(BASE / "ismb_v3_diagnostics_20261129" / "tcga_9endpoints_oracle_fixed50_r1cal.csv")
cp = pd.read_csv(BASE / "ismb_v3_diagnostics_20261129" / "cptac_frozen_combiners_stack_resid_fix50.csv")
fam36 = pd.read_csv(BASE / "ismb_closure_20261128" / "tcga_family36_fusion_vs_R1_2000_holm.csv")
full = pd.read_csv(BASE / "ismb_v2_verified_20261129" / "tcga_full_rna_fusion_controls_9endpoints.csv")
dec = pd.read_csv(BASE / "ismb_v3_diagnostics_20261129" / "crc_msi_2x2x2_decomposition.csv")
rec = pd.read_csv(BASE / "ismb_v3_diagnostics_20261129" / "binary_recalibrated_H1_control.csv")

assert int((fam36.p_holm_36_sup < 0.05).sum()) == 0
assert int((full.p_holm_18_sup < 0.05).sum()) == 0
assert int((full.p_holm_18_two < 0.05).sum()) == 0

def f4(v):
    return "--" if pd.isna(v) else f"{float(v):.4f}"

t1_rows = []
for r in t1.itertuples(index=False):
    fvals = [float(getattr(r, c)) for c in ("F1", "F2", "F3", "F4")]
    frange = f"{min(fvals):.4f}--{max(fvals):.4f}"
    if r.cohort == "TCGA":
        o = orc[(orc.cancer == r.cancer) & (orc.endpoint == r.endpoint)].iloc[0]
        stk, res, oracle = o.Stack_2000, o.Resid_2000, f"{float(o.Oracle_rel_gain_pct):+.1f}\\%"
    else:
        c = cp[(cp.cancer == r.cancer) & (cp.endpoint == r.endpoint)].iloc[0]
        stk, res, oracle = c.Stack_2000, c.Resid_2000, "--"
        if r.cancer == "COAD" and r.endpoint == "msi":
            res_str = f"{float(res):.4f}$^\\star$"
        else:
            res_str = f4(res)
        coh = "CPTAC$^\\dagger$"
        t1_rows.append(f"{coh} & {r.cancer} {r.endpoint.upper()} & {int(r.n)} & {f4(r.H1)} & {f4(r.R1_2000)} & {frange} & {f4(stk)} & {res_str} & {oracle} \\\\")
        continue
    coh = "TCGA"
    t1_rows.append(f"{coh} & {r.cancer} {r.endpoint.upper()} & {int(r.n)} & {f4(r.H1)} & {f4(r.R1_2000)} & {frange} & {f4(stk)} & {f4(res)} & {oracle} \\\\")

t1_tex = "\n".join([
    r"\begin{tabular}{llrcccccc}",
    r"\toprule",
    r"Cohort & Endpoint & $n$ & $H1$ & $R_{2000}$ & $F1$--$F4$ range & \emph{Stack} & \emph{Resid} & Oracle gain \\",
    r"\midrule",
    *t1_rows[:9],
    r"\midrule",
    *t1_rows[9:],
    r"\bottomrule",
    r"\end{tabular}",
]) + "\n"
with (OUT / "tables" / "table1_full.tex").open("w", encoding="utf-8", newline="\n") as handle:
    handle.write(t1_tex)

# Table 2 full tabular
d20 = dec[(dec.budget == 0.20) & (dec.bootstrap == "rerank")]
pa_rows = []
for r in d20.itertuples(index=False):
    h_lbl = "P2 (Platt)" if r.H1 == "H1_P2" else "P6 (bal.)"
    r_lbl = "P2 $R1$" if r.RNA == "R1_P2" else "$R_{2000}$"
    pa_rows.append(f"{h_lbl} & {r_lbl} & {r.H1_loss:.4f} & {r.RNA_loss:.4f} & {r.delta:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] & {r.RG*100:.1f}\\% \\\\")

u20 = rec[(rec.cancer == "UCEC") & (rec.budget == 0.20)]
panel_b_specs = [
    ("raw_H1", "HE_entropy", "Raw $H1$", "Entropy"),
    ("raw_H1", "HE_pos_prob", "Raw $H1$", "Pos. prob."),
    ("const_prev_ranked_by_H1", "HE_entropy", "Const. prev.", "Raw $H1$ ent."),
    ("const_prev_ranked_by_H1", "HE_pos_prob", "Const. prev.", "Raw $H1$ prob."),
    ("recal_H1", "HE_entropy", "Platt $H1^\\ddagger$", "Entropy"),
    ("recal_H1", "HE_pos_prob", "Platt $H1^\\ddagger$", "Pos. prob."),
]
pb_rows = []
for upred, pol, col1, col2 in panel_b_specs:
    q = u20[(u20.unselected_predictor == upred) & (u20.policy == pol)].iloc[0]
    pb_rows.append(f"{col1} & {col2} & {q.H1_loss:.4f} & {q.RNA_loss:.4f} & {q.delta_vs_random:+.4f} [{q.ci_low:+.4f}, {q.ci_high:+.4f}] & {q.retained_gain*100:.1f}\\% \\\\")

t2_tex = "\n".join([
    r"\resizebox{\columnwidth}{!}{%",
    r"\begin{tabular}{llccrc}",
    r"\toprule",
    r"$H1$ / Base & Score / RNA & Base loss & RNA loss & $\Delta$Brier [95\% CI] & RG \\",
    r"\midrule",
    r"\multicolumn{6}{l}{\textit{Panel A: TCGA-CRC MSI ($n{=}328$), 20\% budget, H\&E entropy, re-ranked bootstrap}} \\",
    *pa_rows,
    r"\midrule",
    r"\multicolumn{6}{l}{\textit{Panel B: TCGA-UCEC MSI ($n{=}136$), 20\% budget, unselected controls (target $R_{2000}$)}} \\",
    *pb_rows,
    r"\bottomrule",
    r"\end{tabular}}",
]) + "\n"
with (OUT / "tables" / "table2_full.tex").open("w", encoding="utf-8", newline="\n") as handle:
    handle.write(t2_tex)

print("Wrote table1_full.tex and table2_full.tex.")

