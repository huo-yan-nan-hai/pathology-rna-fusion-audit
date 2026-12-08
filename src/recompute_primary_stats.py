#!/usr/bin/env python3
"""Recompute primary TCGA P5 metrics and paired fusion audits from frozen predictions.

Run this script on the authorized server. It reads only the pseudonymized frozen
prediction bundle plus locked reference aggregates, performs no fitting or
inference, and writes aggregate-only outputs without case identifiers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_squared_error


SEEDS = (20261026, 20261027, 20261028)
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261128
ENDPOINTS = [
    ("CRC", "msi", "binary", "CRC_MSI"),
    ("UCEC", "msi", "binary", "UCEC_MSI"),
    ("KIRC", "grade", "binary", "KIRC_Grade"),
    ("CRC", "tmb", "tmb", "CRC_TMB"),
    ("UCEC", "tmb", "tmb", "UCEC_TMB"),
    ("LUAD", "tmb", "tmb", "LUAD_TMB"),
    ("LUSC", "tmb", "tmb", "LUSC_TMB"),
    ("GBM", "tmb", "tmb", "GBM_TMB"),
    ("KIRC", "tmb", "tmb", "KIRC_TMB"),
]


def loss(y: np.ndarray, pred: np.ndarray, kind: str) -> float:
    if kind == "binary":
        return float(brier_score_loss(y.astype(int), pred.astype(float)))
    return float(mean_squared_error(y.astype(float), pred.astype(float)))


def bootstrap_indices(y: np.ndarray, n_boot: int, seed: int, binary: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if binary:
        groups = [np.flatnonzero(y == cls) for cls in (0, 1)]
        if any(len(group) == 0 for group in groups):
            raise ValueError("Class-stratified bootstrap requires both binary classes")
        return np.concatenate(
            [rng.choice(group, size=(n_boot, len(group)), replace=True) for group in groups],
            axis=1,
        )
    return rng.integers(0, len(y), size=(n_boot, len(y)))


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, p[index] * (len(p) - rank)))
        adjusted[index] = running
    return adjusted.tolist()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--reference-main-table", type=Path, required=True)
    parser.add_argument("--reference-family-a", type=Path, required=True)
    parser.add_argument("--reference-family-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite-generated", action="store_true", help="Overwrite only the four known generated outputs in an existing output directory")
    args = parser.parse_args()
    if args.output_dir.exists():
        if not args.overwrite_generated or not args.output_dir.is_dir():
            raise FileExistsError(f"Refusing to overwrite output: {args.output_dir}")
        allowed = {"tcga_primary_metrics_recomputed.csv", "family36_recomputed.csv", "family18_recomputed.csv", "recomputation_check.json"}
        existing = {path.name for path in args.output_dir.iterdir()}
        if not existing.issubset(allowed):
            raise RuntimeError(f"Refusing to replace unknown files in output directory: {sorted(existing - allowed)}")

    unified = read_csv(args.bundle_dir / "tcga/unified_fusion_outer_predictions.csv")
    main_ref = read_csv(args.reference_main_table)
    ref_a = read_csv(args.reference_family_a)
    ref_b = read_csv(args.reference_family_b)
    metric_rows: list[dict[str, object]] = []
    family_a: list[dict[str, object]] = []
    family_b: list[dict[str, object]] = []
    reference_differences: list[float] = []

    for cancer, endpoint, kind, stem in ENDPOINTS:
        prediction_col = "probability_1" if kind == "binary" else "tmb_log1p_pred"
        truth_col = "y_true" if kind == "binary" else "tmb_log1p_true"
        r1_loss_frames: list[pd.DataFrame] = []
        unified_frames: list[pd.DataFrame] = []
        model_frames: list[pd.DataFrame] = []

        for seed in SEEDS:
            model_path = args.bundle_dir / f"tcga/{stem}_seed{seed}.csv"
            r1_path = args.bundle_dir / f"tcga/{stem}_R1_2000_seed{seed}.csv"
            raw_models = read_csv(model_path)
            raw_r1 = read_csv(r1_path)
            pred_models = raw_models[raw_models["model"].isin(["H1", "F1", "F2", "F3", "F4"])].copy()
            if pred_models.empty:
                raise ValueError(f"Missing H1/F1-F4 predictions for {cancer}/{endpoint}/{seed}")
            if pred_models.duplicated(["case_key", "model"]).any():
                raise ValueError(f"Duplicate case/model prediction for {cancer}/{endpoint}/{seed}")
            wide = pred_models.pivot(index="case_key", columns="model", values=prediction_col)
            required = {"H1", "F1", "F2", "F3", "F4"}
            if not required.issubset(wide.columns) or wide[list(required)].isna().any().any():
                raise ValueError(f"Incomplete model set for {cancer}/{endpoint}/{seed}")
            consistency = pred_models.groupby("case_key")[[truth_col, "outer_fold"]].nunique()
            if int(consistency.max().max()) != 1:
                raise ValueError(f"Inconsistent labels/folds within model file: {cancer}/{endpoint}/{seed}")
            truth = pred_models[["case_key", truth_col, "outer_fold"]].drop_duplicates("case_key").set_index("case_key").sort_index()
            r1 = raw_r1.set_index("case_key").sort_index()
            if r1.index.has_duplicates or not r1.index.equals(truth.index):
                raise ValueError(f"R1_2000 patient roster mismatch: {cancer}/{endpoint}/{seed}")
            if not np.allclose(r1["y_true"].to_numpy(float), truth[truth_col].to_numpy(float), atol=1e-12, rtol=0):
                raise ValueError(f"R1_2000 labels differ: {cancer}/{endpoint}/{seed}")
            if not np.array_equal(r1["outer_fold"].to_numpy(), truth["outer_fold"].to_numpy()):
                raise ValueError(f"R1_2000 fold assignment differs: {cancer}/{endpoint}/{seed}")
            seed_wide = wide.sort_index().copy()
            seed_wide["R1_2000"] = r1["prediction"].to_numpy(float)
            seed_wide[truth_col] = truth[truth_col].to_numpy(float)
            seed_wide["outer_fold"] = truth["outer_fold"].to_numpy(int)
            seed_wide["seed"] = seed
            model_frames.append(seed_wide.reset_index())

            u = unified[(unified.cancer == cancer) & (unified.endpoint == endpoint) & (unified.seed == seed)].copy()
            u = u.set_index("case_key").sort_index()
            if u.index.has_duplicates or not u.index.equals(truth.index):
                raise ValueError(f"Unified prediction roster mismatch: {cancer}/{endpoint}/{seed}")
            if not np.allclose(u["y"].to_numpy(float), truth[truth_col].to_numpy(float), atol=1e-12, rtol=0):
                raise ValueError(f"Unified target labels differ: {cancer}/{endpoint}/{seed}")
            if not np.array_equal(u["outer_fold"].to_numpy(), truth["outer_fold"].to_numpy()):
                raise ValueError(f"Unified outer folds differ: {cancer}/{endpoint}/{seed}")
            if not np.array_equal(u["outer_fold"].to_numpy(), truth["outer_fold"].to_numpy()):
                raise ValueError(f"Unified outer folds differ: {cancer}/{endpoint}/{seed}")
            if not np.allclose(u["H1"].to_numpy(float), seed_wide["H1"].to_numpy(float), atol=1e-12, rtol=0):
                raise ValueError(f"H1 predictions differ across frozen files: {cancer}/{endpoint}/{seed}")
            if not np.allclose(u["R1_2000"].to_numpy(float), seed_wide["R1_2000"].to_numpy(float), atol=1e-6, rtol=0):
                raise ValueError(f"R1_2000 predictions differ across frozen files: {cancer}/{endpoint}/{seed}")
            unified_frames.append(u.reset_index().assign(seed=seed))

        models_long = pd.concat(model_frames, ignore_index=True)
        unified_long = pd.concat(unified_frames, ignore_index=True)
        model_mean = models_long.groupby("case_key", sort=True)[["H1", "R1_2000", "F1", "F2", "F3", "F4"]].mean()
        y_by_case = models_long.groupby("case_key", sort=True)[truth_col].nunique()
        if int(y_by_case.max()) != 1:
            raise ValueError(f"Target differs across seeds: {cancer}/{endpoint}")
        y = models_long.groupby("case_key", sort=True)[truth_col].first().to_numpy(float)
        model_mean["Stack_2000"] = unified_long.groupby("case_key", sort=True)["Stack_2000"].mean()
        model_mean["Resid_2000"] = unified_long.groupby("case_key", sort=True)["Resid_2000"].mean()
        model_mean = model_mean.sort_index()
        if len(y) != len(model_mean):
            raise ValueError(f"Patient aggregation mismatch: {cancer}/{endpoint}")

        reference_row = main_ref[(main_ref.cohort == "TCGA") & (main_ref.cancer == cancer) & (main_ref.endpoint == endpoint)]
        if len(reference_row) != 1:
            raise ValueError(f"Expected one locked main-table reference row: {cancer}/{endpoint}")
        reference_row = reference_row.iloc[0]
        for method in ["H1", "R1_2000", "F1", "F2", "F3", "F4", "Stack_2000", "Resid_2000"]:
            value = loss(y, model_mean[method].to_numpy(float), kind)
            metric_rows.append({"cohort": "TCGA", "cancer": cancer, "endpoint": endpoint, "n": len(y), "metric": "Brier" if kind == "binary" else "MSE_log1p", "model": method, "loss": value})
            if method in {"H1", "R1_2000", "F1", "F2", "F3", "F4"}:
                error = abs(value - float(reference_row[method]))
                reference_differences.append(error)
                if error > 1e-10:
                    raise AssertionError(f"Frozen metric differs from locked main table: {cancer}/{endpoint}/{method}: {error}")

        baseline = model_mean["R1_2000"].to_numpy(float)
        bootstrap = bootstrap_indices(y, N_BOOT, BOOTSTRAP_SEED, kind == "binary")
        for model in ["F1", "F2", "F3", "F4"]:
            pred = model_mean[model].to_numpy(float)
            delta_i = (baseline - y) ** 2 - (pred - y) ** 2
            boot_gain = delta_i[bootstrap].mean(axis=1)
            family_a.append({
                "cancer": cancer, "endpoint": endpoint, "n": len(y), "metric": "Brier" if kind == "binary" else "MSE_log1p",
                "model": model, "R1_2000_loss": loss(y, baseline, kind), "model_loss": loss(y, pred, kind),
                "gain_vs_R1_2000": float(delta_i.mean()), "ci_low": float(np.quantile(boot_gain, 0.025)),
                "ci_high": float(np.quantile(boot_gain, 0.975)), "p_one_sided_sup": float(np.mean(boot_gain <= 0)),
                "p_two_sided": float(2 * min(np.mean(boot_gain <= 0), np.mean(boot_gain >= 0))),
                "bootstrap_n": N_BOOT, "bootstrap_seed": BOOTSTRAP_SEED,
            })
        for model, reference_name in [("Stack_2000", "Stack_2000"), ("Resid_2000", "Resid_2000")]:
            pred = model_mean[model].to_numpy(float)
            delta_i = (baseline - y) ** 2 - (pred - y) ** 2
            boot_gain = delta_i[bootstrap].mean(axis=1)
            family_b.append({
                "cancer": cancer, "endpoint": endpoint, "n": len(y), "metric": "Brier" if kind == "binary" else "MSE_log1p",
                "model": reference_name, "R1_2000_loss": loss(y, baseline, kind), "model_loss": loss(y, pred, kind),
                "gain_vs_R1_2000": float(delta_i.mean()), "ci_low": float(np.quantile(boot_gain, 0.025)),
                "ci_high": float(np.quantile(boot_gain, 0.975)), "p_one_sided_sup": float(np.mean(boot_gain <= 0)),
                "p_two_sided": float(2 * min(np.mean(boot_gain <= 0), np.mean(boot_gain >= 0))),
                "bootstrap_n": N_BOOT, "bootstrap_seed": BOOTSTRAP_SEED,
            })

    a = pd.DataFrame(family_a)
    a["p_holm_36_sup"] = holm_adjust(a.p_one_sided_sup.tolist())
    a["p_holm_36_two"] = holm_adjust(a.p_two_sided.tolist())
    b = pd.DataFrame(family_b)
    b["p_holm_18_sup"] = holm_adjust(b.p_one_sided_sup.tolist())
    b["p_holm_18_two"] = holm_adjust(b.p_two_sided.tolist())
    metrics = pd.DataFrame(metric_rows)

    # Check point estimates exactly; bootstrap intervals and p-values are Monte Carlo estimates.
    expected_a = ref_a[["cancer", "endpoint", "model", "gain_vs_R1_2000", "ci_low", "ci_high", "p_one_sided_sup", "p_two_sided", "p_holm_36_sup", "p_holm_36_two"]]
    expected_b = ref_b[["cancer", "endpoint", "model", "gain_vs_R1_2000", "ci_low", "ci_high", "p_one_sided_sup", "p_two_sided", "p_holm_18_sup", "p_holm_18_two"]]
    if len(expected_a) != 36 or len(expected_b) != 18:
        raise ValueError("Locked reference family row counts do not match 36/18")
    a_cmp = a.merge(expected_a, on=["cancer", "endpoint", "model"], suffixes=("_new", "_ref"), validate="one_to_one")
    b_cmp = b.merge(expected_b, on=["cancer", "endpoint", "model"], suffixes=("_new", "_ref"), validate="one_to_one")
    for left, right in [("gain_vs_R1_2000_new", "gain_vs_R1_2000_ref")]:
        if not np.allclose(a_cmp[left], a_cmp[right], atol=2e-8, rtol=0) or not np.allclose(b_cmp[left], b_cmp[right], atol=2e-8, rtol=0):
            raise AssertionError("Paired point estimates do not match locked aggregate outputs")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "tcga_primary_metrics_recomputed.csv", index=False)
    a.to_csv(out / "family36_recomputed.csv", index=False)
    b.to_csv(out / "family18_recomputed.csv", index=False)
    check = {
        "status": "TCGA_PRIMARY_PATIENT_LEVEL_RECOMPUTATION_COMPLETE",
        "scope": "TCGA nine-endpoint primary losses and Family A/B paired bootstrap tests from frozen predictions",
        "endpoints": len(ENDPOINTS),
        "patient_model_metrics": len(metrics),
        "family_a_tests": len(a),
        "family_b_tests": len(b),
        "bootstrap_n": N_BOOT,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_order": "case_key lexical order in the pseudonymized bundle; the original patient-ID sort order is intentionally not retained",
        "point_estimates_match_locked_sources": True,
        "max_abs_metric_difference_vs_locked_main_table": max(reference_differences, default=0.0),
        "max_abs_familyA_ci_difference_vs_reference": float(max(np.max(np.abs(a_cmp.ci_low_new - a_cmp.ci_low_ref)), np.max(np.abs(a_cmp.ci_high_new - a_cmp.ci_high_ref)))),
        "max_abs_familyB_ci_difference_vs_reference": float(max(np.max(np.abs(b_cmp.ci_low_new - b_cmp.ci_low_ref)), np.max(np.abs(b_cmp.ci_high_new - b_cmp.ci_high_ref)))),
        "max_abs_familyA_superiority_p_difference_vs_reference": float(np.max(np.abs(a_cmp.p_one_sided_sup_new - a_cmp.p_one_sided_sup_ref))),
        "max_abs_familyA_holm_superiority_p_difference_vs_reference": float(np.max(np.abs(a_cmp.p_holm_36_sup_new - a_cmp.p_holm_36_sup_ref))),
        "familyA_holm_superiority_significant_count_recomputed": int((a.p_holm_36_sup < 0.05).sum()),
        "familyA_holm_superiority_significant_count_locked": int((ref_a.p_holm_36_sup < 0.05).sum()),
        "max_abs_familyB_superiority_p_difference_vs_reference": float(np.max(np.abs(b_cmp.p_one_sided_sup_new - b_cmp.p_one_sided_sup_ref))),
        "max_abs_familyB_holm_superiority_p_difference_vs_reference": float(np.max(np.abs(b_cmp.p_holm_18_sup_new - b_cmp.p_holm_18_sup_ref))),
        "familyB_holm_superiority_significant_count_recomputed": int((b.p_holm_18_sup < 0.05).sum()),
        "familyB_holm_superiority_significant_count_locked": int((ref_b.p_holm_18_sup < 0.05).sum()),
        "case_identifiers_written": False,
        "model_fitting_or_inference_performed": False,
    }
    (out / "recomputation_check.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
