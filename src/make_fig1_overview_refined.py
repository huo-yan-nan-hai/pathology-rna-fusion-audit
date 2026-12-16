"""Generate 100% editable vector Figure 1 (SVG, PDF, PNG) matching the approved v3
Nature/Bioinformatics 3-column pastel editorial style.

Key design guarantees:
- One cohesive color theme per column:
    Column A (Cohorts & inputs):           Academic Blue
    Column B (Fusion necessity audit):     Academic Teal
    Column C (External shift & RNA triage): Warm Cream-Amber
- Symmetric left-side vector icons on all 3 cards of Column A (exact 6-dot cluster
  for the 6 TCGA cancers, isometric H&E glass slide, 4x4 bulk RNA matrix).
- Matching bottom footer pills aligned cleanly across all 3 columns.
- Scientifically accurate directional connectors:
    A1 -> A2/A3 (TCGA cohorts supply paired WSI & RNA)
    A2 + A3 -> B1, B2, B3 (paired inputs feed all 3 fusion audit arms)
    B -> C1, C2 (audit models feed external transfer & selective RNA triage)
- plt.rcParams["svg.fonttype"] = "none" so every text string stays editable <text>
  in Illustrator, Inkscape, and Figma.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42

fig, ax = plt.subplots(figsize=(13.2, 5.4), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(0, 44.5)
ax.axis("off")

# Column color palettes (strictly one cohesive palette per column)
COL_A = dict(title="#1A4468", fill="#F1F6FA", border="#B4CBE0", accent="#3A75A8", accent_light="#DCE9F5", line="#8AA9C6")
COL_B = dict(title="#14635E", fill="#EDF7F6", border="#A8D5D0", accent="#1E827B", badge_bg="#D6EFEA", badge_txt="#10534E", line="#7AB8B1")
COL_C = dict(title="#944C16", fill="#FDF6EE", border="#E3C39E", accent="#C47435", accent_light="#F5DFC6", inner_bg="#FFFDF9", line="#C99B6B")

def draw_rounded_box(x, y, w, h, fc, ec, lw=1.15, r=1.0, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(patch)
    return patch

def draw_smooth_path(pts, color="#64748B", lw=1.25, arrow=False, z=3):
    """Draw an orthogonal path with smooth rounded corners and optional crisp arrowhead."""
    if len(pts) < 2:
        return
    rad = 0.75
    verts = [pts[0]]
    codes = [MplPath.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = np.array(pts[i - 1], float), np.array(pts[i], float), np.array(pts[i + 1], float)
        v1 = p0 - p1
        v2 = p2 - p1
        d1, d2 = np.linalg.norm(v1), np.linalg.norm(v2)
        rr = min(rad, d1 * 0.45, d2 * 0.45)
        c1 = p1 + v1 / d1 * rr
        c2 = p1 + v2 / d2 * rr
        verts.extend([tuple(c1), tuple(p1), tuple(c2)])
        codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
    verts.append(pts[-1])
    codes.append(MplPath.LINETO)
    path = MplPath(verts, codes)
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, linewidth=lw, capstyle="round", joinstyle="round", zorder=z))
    if arrow:
        p_prev, p_end = np.array(pts[-2], float), np.array(pts[-1], float)
        d = p_end - p_prev
        d = d / max(np.linalg.norm(d), 1e-9)
        ax.annotate(
            "", xy=tuple(p_end), xytext=tuple(p_end - d * 0.9),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=color, lw=lw),
            zorder=z + 1
        )

# ------------------------------------------------------------------
# Column Headers (centered above each column, unified 15 pt Bold)
# ------------------------------------------------------------------
headers = [
    (1.5  + 28.6 / 2.0, "A   Cohorts & inputs",            COL_A["title"]),
    (35.8 + 28.6 / 2.0, "B   Fusion necessity audit",      COL_B["title"]),
    (70.2 + 28.4 / 2.0, "C   External shift & RNA triage", COL_C["title"]),
]
for hx, label, color in headers:
    ax.text(hx, 42.65, label, fontsize=15.0, fontweight="bold", color=color, va="center", ha="center")

# ------------------------------------------------------------------
# COLUMN A: Cohorts & inputs (x = 1.5, w = 28.6)
# ------------------------------------------------------------------
ax_x, ax_w = 1.5, 28.6
# 3 equal-height cards: y = 29.8, 18.2, 6.6 (h = 10.2, gap = 1.4)
a_cards = [
    (29.8, "TCGA cohorts",          ["6 cancers · 9 matched endpoints", "MSI · TMB · Histologic grade"],     "dots"),
    (18.2, "Whole-slide pathology", ["Frozen UNI2-h foundation patches", "Attention multiple-instance learning"], "slide"),
    (6.6,  "Bulk transcriptomics",  ["Top 2,000 variable genes (MAD)", "Regularised elastic-net baseline"],  "matrix"),
]
for cy, title, lines, icon in a_cards:
    ch = 10.2
    draw_rounded_box(ax_x, cy, ax_w, ch, COL_A["fill"], COL_A["border"], lw=1.15, r=1.0)
    # Subtle vertical divider separating left icon zone (w=6.8) from text
    ax.plot([ax_x + 6.9, ax_x + 6.9], [cy + 1.4, cy + ch - 1.4], color=COL_A["border"], lw=0.85, zorder=3)
    # Left symmetric icon (centered at ix, iy)
    ix, iy = ax_x + 3.45, cy + ch / 2.0
    if icon == "dots":
        # Exact 6-dot pan-cancer cluster (6 TCGA cancers)
        dot_specs = [
            (-1.25,  1.15, 0.56, "#2C6394"),
            ( 0.45,  1.50, 0.64, "#1D4E7A"),
            ( 1.55,  0.20, 0.52, "#4B86B8"),
            ( 0.80, -1.25, 0.58, "#2C6394"),
            (-0.90, -1.30, 0.62, "#1D4E7A"),
            (-1.60, -0.15, 0.48, "#679CC8"),
        ]
        # Subtle connecting ring behind dots
        ax.add_patch(Circle((ix, iy), 1.45, facecolor="none", edgecolor="#C5D9EB", lw=0.8, ls="--", zorder=3))
        for dx, dy, rad, col in dot_specs:
            ax.add_patch(Circle((ix + dx, iy + dy), rad, facecolor=col, edgecolor="white", lw=0.7, zorder=4))
    elif icon == "slide":
        # Clean isometric glass histopathology slide
        slide_pts = [(ix - 2.1, iy - 0.5), (ix + 0.5, iy + 1.9), (ix + 2.2, iy + 0.6), (ix - 0.4, iy - 1.8)]
        ax.add_patch(Polygon(slide_pts, closed=True, facecolor="white", edgecolor="#3B6E9C", lw=1.1, zorder=4))
        # Frosted label end on slide
        frost_pts = [(ix - 2.1, iy - 0.5), (ix - 1.35, iy + 0.19), (ix + 0.35, iy - 1.11), (ix - 0.4, iy - 1.8)]
        ax.add_patch(Polygon(frost_pts, closed=True, facecolor="#D6E6F4", edgecolor="#3B6E9C", lw=0.8, zorder=5))
        # Tissue section in center
        tissue_pts = [(ix - 0.45, iy + 0.25), (ix + 0.45, iy + 0.95), (ix + 1.15, iy + 0.35), (ix + 0.25, iy - 0.35)]
        ax.add_patch(Polygon(tissue_pts, closed=True, facecolor="#8FAFD4", edgecolor="#2C6394", lw=0.8, zorder=5))
    elif icon == "matrix":
        # Clean 4x4 blue-shaded RNA expression heatmap
        cell = 0.98
        x0, y0 = ix - 2.0 * cell, iy - 2.0 * cell
        shades = [
            ["#EBF3FA", "#7EAED6", "#CFE2F2", "#2C6394"],
            ["#9AC0E0", "#EBF3FA", "#2C6394", "#B6D3EC"],
            ["#2C6394", "#CFE2F2", "#659BC9", "#EBF3FA"],
            ["#B6D3EC", "#4B86B8", "#EBF3FA", "#7EAED6"],
        ]
        for r_i in range(4):
            for c_i in range(4):
                ax.add_patch(Rectangle(
                    (x0 + c_i * cell, y0 + (3 - r_i) * cell), cell, cell,
                    facecolor=shades[r_i][c_i], edgecolor="#3B6E9C", lw=0.65, zorder=4
                ))

    # Card text (centered in right text zone, unified 11.5 pt / 10.5 pt hierarchy)
    tx_mid = ax_x + 6.9 + (ax_w - 6.9) / 2.0
    ax.text(tx_mid, cy + ch - 2.35, title,    fontsize=11.5, fontweight="bold", color=COL_A["title"], va="center", ha="center", zorder=4)
    ax.text(tx_mid, cy + ch - 5.25, lines[0], fontsize=10.5, color="#1E293B", va="center", ha="center", zorder=4)
    ax.text(tx_mid, cy + ch - 7.65, lines[1], fontsize=10.5, color="#1E293B", va="center", ha="center", zorder=4)

# Subtle internal connector inside Column A (A1 TCGA cohorts -> A2/A3 modalities)
ax.annotate("", xy=(ax_x + 3.45, 28.45), xytext=(ax_x + 3.45, 29.8),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=COL_A["line"], lw=1.15), zorder=3)
ax.plot([ax_x + 3.45, ax_x + 3.45], [16.85, 18.2], color=COL_A["line"], lw=1.15, zorder=3)

# Footer pill A (y = 1.4, h = 3.5)
draw_rounded_box(ax_x, 1.4, ax_w, 3.5, "white", COL_A["border"], lw=1.05, r=0.9)
ax.text(ax_x + ax_w / 2.0, 3.15, "5 outer folds × 3 seeds · train-only scaling",
        fontsize=11.0, color="#334155", va="center", ha="center", zorder=4)

# ------------------------------------------------------------------
# COLUMN B: Fusion necessity audit (x = 35.8, w = 28.6)
# ------------------------------------------------------------------
bx_x, bx_w = 35.8, 28.6
b_cards = [
    (29.8, 10.2, "Truncated-view fusion",        "0/36 superior",
     ["4 multimodal architectures (~400 genes)", "Benchmarked vs. 2,000-gene RNA", "4/36 significantly worse after Holm"]),
    (18.2, 10.2, "Fold-matched full-RNA fusion", "0/18 superior",
     ["Late stacking & residual combiners", "Same-fold validation (outer-test isolated)", "Convex oracle ≤ 1.5% on 6/9 endpoints"]),
    (6.6,  10.2, "Nonlinear full-RNA sensitivity", "0/4 superior",
     ["Bottleneck 2,000-gene deep fusion", "Tested on KIRC grade & LUAD TMB", "No Holm gain; concat MLP worsens LUAD"]),
]
for cy, ch, title, badge, lines in b_cards:
    draw_rounded_box(bx_x, cy, bx_w, ch, COL_B["fill"], COL_B["border"], lw=1.15, r=1.0)
    # Top-right result badge pill
    bw, bh = 8.2, 2.35
    draw_rounded_box(bx_x + bx_w - bw - 0.65, cy + ch - bh - 0.85, bw, bh, COL_B["badge_bg"], COL_B["border"], lw=0.8, r=0.85, z=3)
    ax.text(bx_x + bx_w - bw / 2.0 - 0.65, cy + ch - bh / 2.0 - 0.85, badge,
            fontsize=10.0, fontweight="bold", color=COL_B["badge_txt"], va="center", ha="center", zorder=4)
    # Title + 3 uniform body lines
    tx = bx_x + 0.90
    ax.text(tx, cy + ch - 2.02, title, fontsize=11.5, fontweight="bold", color=COL_B["title"], va="center", ha="left", zorder=4)
    for idx, line in enumerate(lines):
        ax.text(tx, cy + ch - 4.55 - idx * 2.15, line, fontsize=10.5, color="#1E293B", va="center", ha="left", zorder=4)

# Footer pill B (aligned flush with A)
draw_rounded_box(bx_x, 1.4, bx_w, 3.5, "white", COL_B["border"], lw=1.05, r=0.9)
ax.text(bx_x + bx_w / 2.0, 3.15, "10,000 paired bootstraps · Holm control",
        fontsize=11.0, color="#334155", va="center", ha="center", zorder=4)

# ------------------------------------------------------------------
# COLUMN C: External shift & RNA triage (x = 70.2, w = 28.4)
# ------------------------------------------------------------------
cx_x, cx_w = 70.2, 28.4

# Card C1: Frozen external transfer (y = 24.0, h = 16.0)
c1_y, c1_h = 24.0, 16.0
draw_rounded_box(cx_x, c1_y, cx_w, c1_h, COL_C["fill"], COL_C["border"], lw=1.15, r=1.0)
ax.text(cx_x + cx_w / 2.0, c1_y + c1_h - 2.15, "Frozen external transfer",
        fontsize=11.5, fontweight="bold", color=COL_C["title"], va="center", ha="center", zorder=4)
c1_lines = [
    "Exploratory CPTAC-COAD",
    "& CPTAC-UCEC",
    "No target refitting or tuning",
    "Ranking & Brier decouple",
    "from 0.5-threshold recall",
]
c1_ys = [c1_y + 11.15, c1_y + 9.20, c1_y + 6.75, c1_y + 4.35, c1_y + 2.35]
for ly, txt in zip(c1_ys, c1_lines):
    ax.text(cx_x + 1.20, ly, txt, fontsize=10.5, color="#1E293B", va="center", ha="left", zorder=4)

# Minimalist two-bell density-shift curve icon on right side of C1
gx0, gy0, gw, gh = cx_x + 18.1, c1_y + 3.6, 9.0, 7.5
xs = np.linspace(0, 1, 140)
bell1 = np.exp(-0.5 * ((xs - 0.36) / 0.13) ** 2)
bell2 = 0.80 * np.exp(-0.5 * ((xs - 0.66) / 0.14) ** 2)
ax.fill_between(gx0 + xs * gw, gy0, gy0 + bell1 * gh, facecolor="#F5DFC6", alpha=0.80, zorder=3)
ax.plot(gx0 + xs * gw, gy0 + bell1 * gh, color="#B86B2B", lw=1.35, zorder=4)
ax.fill_between(gx0 + xs * gw, gy0, gy0 + bell2 * gh, facecolor="#DFA474", alpha=0.55, zorder=3)
ax.plot(gx0 + xs * gw, gy0 + bell2 * gh, color="#944C16", lw=1.35, zorder=4)
ax.plot([gx0, gx0 + gw], [gy0, gy0], color="#8C5A32", lw=1.0, zorder=5)
# Vertical dashed 0.5 threshold line
ax.plot([gx0 + 0.50 * gw, gx0 + 0.50 * gw], [gy0, gy0 + gh * 1.08], color="#944C16", lw=1.15, ls="--", zorder=5)
ax.text(gx0 + 0.50 * gw, gy0 - 1.45, "0.5", fontsize=10.0, fontweight="bold", color=COL_C["title"], va="center", ha="center", zorder=5)

# Card C2: Selective RNA acquisition (y = 6.6, h = 15.8) — bottom edge aligned with A3 & B3!
c2_y, c2_h = 6.6, 15.8
draw_rounded_box(cx_x, c2_y, cx_w, c2_h, COL_C["fill"], COL_C["border"], lw=1.15, r=1.0)
ax.text(cx_x + cx_w / 2.0, c2_y + c2_h - 2.2, "Selective RNA acquisition",
        fontsize=11.5, fontweight="bold", color=COL_C["title"], va="center", ha="center", zorder=4)
ax.text(cx_x + cx_w / 2.0, c2_y + c2_h - 5.0, "Rank patients by H&E uncertainty",
        fontsize=10.5, color="#1E293B", va="center", ha="center", zorder=4)
ax.text(cx_x + cx_w / 2.0, c2_y + c2_h - 7.3, "Fixed 20% / 30% sequencing budget",
        fontsize=10.5, color="#1E293B", va="center", ha="center", zorder=4)

# Clean branching decision tree inside C2
mid_x = cx_x + cx_w / 2.0
left_pill_x, pill_w, pill_h, pill_y = cx_x + 1.25, 12.25, 3.05, c2_y + 1.45
right_pill_x = cx_x + cx_w - pill_w - 1.25
draw_smooth_path([(mid_x, c2_y + 7.15), (mid_x, c2_y + 5.75), (left_pill_x + pill_w / 2.0, c2_y + 5.75), (left_pill_x + pill_w / 2.0, pill_y + pill_h + 0.1)], color="#9E6230", lw=1.2, arrow=True, z=4)
draw_smooth_path([(mid_x, c2_y + 7.15), (mid_x, c2_y + 5.75), (right_pill_x + pill_w / 2.0, c2_y + 5.75), (right_pill_x + pill_w / 2.0, pill_y + pill_h + 0.1)], color="#9E6230", lw=1.2, arrow=True, z=4)

draw_rounded_box(left_pill_x, pill_y, pill_w, pill_h, COL_C["inner_bg"], COL_C["border"], lw=1.0, r=0.85, z=3)
ax.text(left_pill_x + pill_w / 2.0, pill_y + pill_h / 2.0, "Selected → Bulk RNA",
        fontsize=10.0, fontweight="bold", color=COL_C["title"], va="center", ha="center", zorder=4)

draw_rounded_box(right_pill_x, pill_y, pill_w, pill_h, COL_C["inner_bg"], COL_C["border"], lw=1.0, r=0.85, z=3)
ax.text(right_pill_x + pill_w / 2.0, pill_y + pill_h / 2.0, "Others → H&E only",
        fontsize=10.0, fontweight="bold", color=COL_C["title"], va="center", ha="center", zorder=4)

# Footer pill C (aligned flush with A & B!)
draw_rounded_box(cx_x, 1.4, cx_w, 3.5, "white", COL_C["border"], lw=1.05, r=0.9)
ax.text(cx_x + cx_w / 2.0, 3.15, "Exploratory external · protocol-sensitive",
        fontsize=11.0, color="#334155", va="center", ha="center", zorder=4)

# ------------------------------------------------------------------
# ACCURATE SYMMETRIC INTER-COLUMN CONNECTORS
# ------------------------------------------------------------------
# A -> B: paired WSI (A2) + Bulk RNA (A3) merge at x=32.9 and fan out cleanly to ALL 3 audit arms (B1, B2, B3)!
x_ab_merge = 32.15
x_ab_fork  = 33.45
y_a2, y_a3 = 23.3, 11.7
y_mid_a = 17.5
y_b1, y_b2, y_b3 = 34.9, 23.3, 11.7

draw_smooth_path([(ax_x + ax_w, y_a2), (x_ab_merge, y_a2), (x_ab_merge, y_mid_a)], color="#64748B", lw=1.25, arrow=False)
draw_smooth_path([(ax_x + ax_w, y_a3), (x_ab_merge, y_a3), (x_ab_merge, y_mid_a)], color="#64748B", lw=1.25, arrow=False)
ax.plot([x_ab_merge, x_ab_fork], [y_mid_a, y_mid_a], color="#64748B", lw=1.25, zorder=3)
# Fan out to B1, B2, B3
draw_smooth_path([(x_ab_fork, y_mid_a), (x_ab_fork, y_b1), (bx_x - 0.1, y_b1)], color="#64748B", lw=1.25, arrow=True)
draw_smooth_path([(x_ab_fork, y_mid_a), (x_ab_fork, y_b2), (bx_x - 0.1, y_b2)], color="#64748B", lw=1.25, arrow=True)
draw_smooth_path([(x_ab_fork, y_mid_a), (x_ab_fork, y_b3), (bx_x - 0.1, y_b3)], color="#64748B", lw=1.25, arrow=True)

# B -> C: symmetrical rounded fork from Column B to BOTH C1 (y=32.0) and C2 (y=14.5)
x_bc = 67.3
y_bc_mid = 23.3
y_c1_in, y_c2_in = 32.0, 14.5
ax.plot([bx_x + bx_w, x_bc], [y_bc_mid, y_bc_mid], color="#64748B", lw=1.25, zorder=3)
draw_smooth_path([(x_bc, y_bc_mid), (x_bc, y_c1_in), (cx_x - 0.1, y_c1_in)], color="#64748B", lw=1.25, arrow=True)
draw_smooth_path([(x_bc, y_bc_mid), (x_bc, y_c2_in), (cx_x - 0.1, y_c2_in)], color="#64748B", lw=1.25, arrow=True)

plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
for ext in ("svg", "pdf", "png"):
    out_path = OUT / f"fig1_overview_refined.{ext}"
    if ext == "png":
        fig.savefig(out_path, dpi=350, bbox_inches="tight", pad_inches=0.05)
    elif ext == "pdf":
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05, metadata={"CreationDate": None, "ModDate": None})
    else:
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05, metadata={"Date": None})
plt.close(fig)
print("Wrote editable vector v3 fig1_overview_refined.{svg,pdf,png}")
