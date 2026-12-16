#!/usr/bin/env python3
"""Lightweight Reusable Multimodal Oncology Audit CLI.

Implements a standalone, fixed-weight diagnostic version of the five-part statistical
audit protocol from:
  "Does histology improve transcriptomic prediction? A six-cancer audit of
   multimodal fusion, threshold shift, and triage"

Note: This CLI performs lightweight patient-level OOF diagnostics (fixed-weight convex
blending, oracle bounds, permutation checks, shift diagnostics, and budgeted triage).
Full manuscript fold-matched combiner refitting on inner_val and locked pan-cancer
multiplicity families are run via the primary audit scripts in this repository.

Given any patient-level out-of-fold (OOF) prediction CSV with columns:
  - y: ground-truth binary (0/1) or continuous target
  - pred_rna: expanded-view RNA-only baseline prediction
  - pred_he: histology-only (H&E) prediction
  - fusion columns: optional multimodal fusion prediction(s) (via --fusion-cols)
  - fold: optional outer-fold identifier (if present, H&E permutation is stratified within fold)

Usage examples:
  python src/multimodal_audit_cli.py --demo
  python src/multimodal_audit_cli.py --input my_oof.csv --task binary --fusion-cols F1,F2,F3,F4 --out-json audit_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binomtest


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6))


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, ix in enumerate(order):
        running = max(running, min(1.0, p[ix] * (m - rank)))
        adj[ix] = running
    return adj


def bootstrap_indices(y: np.ndarray, n_boot: int, seed: int, binary: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    if binary:
        g0 = np.flatnonzero(y == 0)
        g1 = np.flatnonzero(y == 1)
        if len(g0) == 0 or len(g1) == 0:
            return rng.integers(0, n, size=(n_boot, n))
        return np.concatenate([
            rng.choice(g0, size=(n_boot, len(g0)), replace=True),
            rng.choice(g1, size=(n_boot, len(g1)), replace=True),
        ], axis=1)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_pvals_add_one(boot: np.ndarray, delta_i: np.ndarray) -> tuple[float, float, int]:
    if np.all(np.abs(delta_i) <= 1e-14):
        return 1.0, 1.0, len(boot)
    n_le = int(np.sum(boot <= 0.0))
    n_ge = int(np.sum(boot >= 0.0))
    b = len(boot)
    p_sup = float((n_le + 1) / (b + 1))
    p_two = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (b + 1)))
    return p_sup, p_two, n_le


def convex_blend(pred_he: np.ndarray, pred_rna: np.ndarray, w: float, binary: bool) -> np.ndarray:
    if binary:
        return expit(w * safe_logit(pred_he) + (1.0 - w) * safe_logit(pred_rna))
    return np.maximum(0.0, w * pred_he + (1.0 - w) * pred_rna)


def audit_fusion_and_oracle(
    df: pd.DataFrame,
    fusion_cols: Sequence[str],
    binary: bool,
    n_boot: int,
    seed: int,
    n_perm: int,
) -> dict:
    y = df["y"].to_numpy(dtype=float)
    r = df["pred_rna"].to_numpy(dtype=float)
    h = df["pred_he"].to_numpy(dtype=float)
    rna_loss = float(np.mean((r - y) ** 2))
    he_loss = float(np.mean((h - y) ** 2))
    ix = bootstrap_indices(y, n_boot, seed, binary)

    # 1. Fusion models vs RNA baseline
    missing_cols = [c for c in fusion_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Requested --fusion-cols not found in input CSV: {missing_cols}")
    rows = []
    for col in fusion_cols:
        p = df[col].to_numpy(dtype=float)
        delta_i = (r - y) ** 2 - (p - y) ** 2
        boot = delta_i[ix].mean(axis=1)
        p_sup, p_two, n_le = bootstrap_pvals_add_one(boot, delta_i)
        rows.append({
            "model": col,
            "rna_loss": rna_loss,
            "model_loss": float(np.mean((p - y) ** 2)),
            "gain": float(delta_i.mean()),
            "rel_gain_pct": float(100.0 * delta_i.mean() / rna_loss) if rna_loss > 0 else 0.0,
            "ci95_low": float(np.quantile(boot, 0.025)),
            "ci95_high": float(np.quantile(boot, 0.975)),
            "p_one_sided_sup": p_sup,
            "p_two_sided": p_two,
            "zero_crossings": n_le == 0,
        })
    if rows:
        p_sup_arr = holm_adjust(np.array([x["p_one_sided_sup"] for x in rows]))
        p_two_arr = holm_adjust(np.array([x["p_two_sided"] for x in rows]))
        for x, ps, pt in zip(rows, p_sup_arr, p_two_arr):
            x["p_holm_sup"] = float(ps)
            x["p_holm_two"] = float(pt)

    # 2. Zero-fit 50/50 blend & 101-point fixed-weight convex-blend Oracle upper bound
    p_fix50 = convex_blend(h, r, 0.5, binary)
    fix50_loss = float(np.mean((p_fix50 - y) ** 2))
    grid = np.linspace(0.0, 1.0, 101)
    losses = [float(np.mean((convex_blend(h, r, float(w), binary) - y) ** 2)) for w in grid]
    best_i = int(np.argmin(losses))
    oracle_w = float(grid[best_i])
    oracle_loss = float(losses[best_i])
    oracle_rel_pct = float(100.0 * (rna_loss - oracle_loss) / rna_loss) if rna_loss > 0 else 0.0

    # 3. Patient-pairing permutation negative control (fixed-weight oracle_w; within-fold if 'fold' column exists)
    rng = np.random.default_rng(seed + 777)
    has_fold = "fold" in df.columns and df["fold"].notna().all()
    fold_groups = [np.flatnonzero(df["fold"].to_numpy() == f) for f in pd.unique(df["fold"])] if has_fold else None
    shuf_losses = []
    for _ in range(n_perm):
        if fold_groups is not None:
            h_perm = h.copy()
            for g in fold_groups:
                h_perm[g] = rng.permutation(h[g])
        else:
            h_perm = rng.permutation(h)
        shuf_losses.append(float(np.mean((convex_blend(h_perm, r, oracle_w, binary) - y) ** 2)))

    return {
        "n": int(len(y)),
        "metric": "Brier" if binary else "MSE",
        "he_loss": he_loss,
        "rna_loss": rna_loss,
        "fixed_50_50_loss": fix50_loss,
        "fixed_50_50_rel_gain_pct": float(100.0 * (rna_loss - fix50_loss) / rna_loss) if rna_loss > 0 else 0.0,
        "convex_oracle_w_he": oracle_w,
        "convex_oracle_loss": oracle_loss,
        "convex_oracle_rel_gain_pct": oracle_rel_pct,
        "pairing_negative_control_mode": "within_fold_fixed_oracle_weight" if has_fold else "global_fixed_oracle_weight",
        "pairing_negative_control_shuffled_loss_mean": float(np.mean(shuf_losses)),
        "pairing_negative_control_shuffled_p025_p975": [
            float(np.quantile(shuf_losses, 0.025)),
            float(np.quantile(shuf_losses, 0.975)),
        ],
        "fusion_comparisons": rows,
    }


def audit_selective_acquisition(
    df: pd.DataFrame,
    binary: bool,
    budgets: Sequence[float],
    n_boot: int,
    seed: int,
) -> list[dict]:
    y = df["y"].to_numpy(dtype=float)
    r = df["pred_rna"].to_numpy(dtype=float)
    h = df["pred_he"].to_numpy(dtype=float)
    n = len(y)
    ix = bootstrap_indices(y, n_boot, seed + 202, binary)
    if binary:
        hc = np.clip(h, 1e-12, 1.0 - 1e-12)
        scores = {"HE_entropy": -(hc * np.log(hc) + (1.0 - hc) * np.log(1.0 - hc)), "HE_pos_prob": h}
    else:
        scores = {"HE_abs_dev_median": np.abs(h - np.median(h))}

    results = []
    for pol, sc in scores.items():
        for bgt in budgets:
            k = max(1, int(round(n * bgt)))
            q = k / n

            def gain_on_idx(idx: np.ndarray) -> float:
                lh = (h[idx] - y[idx]) ** 2
                lr = (r[idx] - y[idx]) ** 2
                rand_loss = (1.0 - q) * lh.mean() + q * lr.mean()
                ord_i = np.argsort(-sc[idx], kind="mergesort")
                pol_l = lh.copy()
                pol_l[ord_i[:k]] = lr[ord_i[:k]]
                return float(rand_loss - pol_l.mean())

            pt = gain_on_idx(np.arange(n))
            boots = np.array([gain_on_idx(ix[b]) for b in range(n_boot)], dtype=float)
            p_sup, p_two, _ = bootstrap_pvals_add_one(boots, np.array([pt]))
            results.append({
                "policy": pol,
                "budget": float(bgt),
                "slots_k": int(k),
                "delta_vs_random": pt,
                "ci95_low": float(np.quantile(boots, 0.025)),
                "ci95_high": float(np.quantile(boots, 0.975)),
                "p_one_sided_sup": p_sup,
                "p_two_sided": p_two,
            })
    if results:
        adj = holm_adjust(np.array([x["p_one_sided_sup"] for x in results]))
        for x, p in zip(results, adj):
            x["p_holm_sup"] = float(p)
    return results


def audit_threshold_shift(
    df_source: pd.DataFrame,
    df_ext: pd.DataFrame,
    threshold: float = 0.5,
    paired_col: str | None = None,
) -> dict:
    p_src = df_source["pred_rna"].to_numpy(dtype=float)
    p_ext = df_ext["pred_rna"].to_numpy(dtype=float)
    l_src = safe_logit(p_src)
    l_ext = safe_logit(p_ext)
    out = {
        "n_source": int(len(p_src)),
        "n_external": int(len(p_ext)),
        "threshold": float(threshold),
        "label_blind_diagnostics": {
            "source_median_logit": float(np.median(l_src)),
            "external_median_logit": float(np.median(l_ext)),
            "source_p95_prob": float(np.quantile(p_src, 0.95)),
            "external_p95_prob": float(np.quantile(p_ext, 0.95)),
        },
    }
    if "y" in df_ext.columns and df_ext["y"].notna().any():
        sub = df_ext[df_ext["y"].notna()]
        y = sub["y"].to_numpy(dtype=int)
        p = sub["pred_rna"].to_numpy(dtype=float)
        yhat = (p >= threshold).astype(int)
        tp = int(np.sum((y == 1) & (yhat == 1)))
        fn = int(np.sum((y == 1) & (yhat == 0)))
        tn = int(np.sum((y == 0) & (yhat == 0)))
        fp = int(np.sum((y == 0) & (yhat == 1)))
        out["external_operating_point"] = {
            "n_labeled": int(len(y)),
            "brier": float(np.mean((p - y) ** 2)),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": float(tp / max(1, tp + fn)),
            "specificity": float(tn / max(1, tn + fp)),
        }
        if paired_col and paired_col in sub.columns:
            p2 = sub[paired_col].to_numpy(dtype=float)
            yhat2 = (p2 >= threshold).astype(int)
            mcn = {}
            for grp, mask in [("positives", y == 1), ("negatives", y == 0)]:
                ok1 = yhat[mask] == y[mask]
                ok2 = yhat2[mask] == y[mask]
                b = int(np.sum(ok1 & ~ok2))
                c = int(np.sum(~ok1 & ok2))
                pval = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
                mcn[grp] = {"b_base_only_ok": b, "c_alt_only_ok": c, "mcnemar_exact_two_sided_p": pval}
            out["paired_mcnemar_vs_" + paired_col] = mcn
    return out


def make_synthetic_demo_df(seed: int = 20261216, n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.4, size=n)
    y = (rng.uniform(size=n) < expit(z - 1.1)).astype(int)
    pred_rna = expit(0.95 * z - 1.05 + rng.normal(0.0, 0.45, size=n))
    pred_he = expit(0.55 * z - 0.95 + rng.normal(0.0, 0.95, size=n))
    pred_f1 = 0.5 * pred_rna + 0.5 * pred_he
    pred_f2 = expit(0.85 * safe_logit(pred_rna) + 0.35 * safe_logit(pred_he) + rng.normal(0.0, 0.35, size=n))
    return pd.DataFrame({
        "y": y,
        "pred_rna": np.round(pred_rna, 6),
        "pred_he": np.round(pred_he, 6),
        "F1_blend": np.round(pred_f1, 6),
        "F2_concat": np.round(pred_f2, 6),
    })


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reusable multimodal oncology statistical audit CLI.")
    ap.add_argument("--input", type=Path, help="Patient-level OOF CSV (columns: y, pred_rna, pred_he, [fusion cols]).")
    ap.add_argument("--external", type=Path, help="Optional external cohort CSV for distribution/threshold shift audit.")
    ap.add_argument("--paired-col", type=str, default=None, help="Optional alternative score column in --external for McNemar test.")
    ap.add_argument("--task", choices=["binary", "continuous"], default="binary")
    ap.add_argument("--fusion-cols", type=str, default="F1_blend,F2_concat", help="Comma-separated fusion columns.")
    ap.add_argument("--budgets", type=str, default="0.20,0.30", help="Comma-separated acquisition budgets.")
    ap.add_argument("--n-boot", type=int, default=None, help="Paired bootstrap replicates (default: 10000; 2000 for --demo).")
    ap.add_argument("--n-perm", type=int, default=100, help="Patient-pairing permutation replicates.")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write full JSON audit report.")
    ap.add_argument("--demo", action="store_true", help="Run end-to-end audit on a built-in synthetic demo dataset.")
    args = ap.parse_args(argv)

    if args.demo:
        df = make_synthetic_demo_df(seed=args.seed)
        fusion_cols = ["F1_blend", "F2_concat"]
        binary = True
        n_boot = args.n_boot if args.n_boot is not None else 2000
    else:
        if not args.input or not args.input.is_file():
            ap.error("Provide --input <oof.csv> or use --demo.")
        df = pd.read_csv(args.input)
        fusion_cols = [c.strip() for c in args.fusion_cols.split(",") if c.strip()]
        binary = args.task == "binary"
        n_boot = args.n_boot if args.n_boot is not None else 10000

    budgets = [float(b.strip()) for b in args.budgets.split(",") if b.strip()]
    report = {
        "fusion_and_oracle_audit": audit_fusion_and_oracle(df, fusion_cols, binary, n_boot, args.seed, args.n_perm),
        "selective_acquisition_audit": audit_selective_acquisition(df, binary, budgets, n_boot, args.seed),
    }
    if args.external and args.external.is_file():
        df_ext = pd.read_csv(args.external)
        if binary:
            report["cross_cohort_shift_audit"] = audit_threshold_shift(df, df_ext, 0.5, args.paired_col)

    text = json.dumps(report, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote audit report to {args.out_json}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
