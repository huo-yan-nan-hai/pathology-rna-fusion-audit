#!/usr/bin/env python3
"""Build a pseudonymized copy of frozen P5 prediction outputs on the server.

This script only reads existing prediction CSVs and run summaries. It does not
fit models, run inference, calculate manuscript statistics, or alter sources.
The generated case keys are random per bundle; the source-to-key map is never
written. The bundle is internal staging until data-use and institutional review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SEEDS = ("20261026", "20261027", "20261028")
RUNS = {
    "CRC_MSI": ("p6_msi_balanced_20261107_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2")),
    "CRC_TMB": ("p6_tmb_regression_20261107_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2")),
    "KIRC_Grade": ("p5_kirc_grade_msi_matched_20261127_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2", "R3")),
    "KIRC_TMB": ("p5_kirc_tmb_matched_20261127_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2", "R3")),
    "UCEC_MSI": ("p5_ucec_msi_matched_20261124_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2", "R3")),
    "UCEC_TMB": ("p5_ucec_tmb_matched_20261124_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2", "R3")),
    "LUAD_TMB": ("p5_luad_tmb_matched_20261124_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2", "R3")),
    "LUSC_TMB": ("p5_lusc_tmb_matched_20261124_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2", "R3")),
    "GBM_TMB": ("p5_gbm_tmb_matched_20261127_seed", "P6_INTERNAL_COMPLETE", ("F1", "F2", "F3", "F4", "H1", "R1", "R2", "R3")),
}
R1_RUNS = {
    "CRC_MSI": ("p5_crc_msi_r1_2000_matched_20261124_seed", "P6_MATCHED_FULL_RNA_COMPLETE"),
    "CRC_TMB": ("p5_crc_tmb_r1_2000_matched_20261124_seed", "P6_MATCHED_FULL_RNA_COMPLETE"),
    "KIRC_Grade": ("p5_kirc_grade_r1_2000_20261127_seed", "GRADE_R1_2000_COMPLETE_EXPLORATORY"),
    "KIRC_TMB": ("p5_kirc_tmb_r1_2000_candidate_20261125_seed", "CANDIDATE_METADATA_COHORT_COMPLETE"),
    "UCEC_MSI": ("p5_ucec_msi_r1_2000_candidate_20261124_seed", "CANDIDATE_METADATA_COHORT_COMPLETE"),
    "UCEC_TMB": ("p5_ucec_tmb_r1_2000_candidate_20261124_seed", "CANDIDATE_METADATA_COHORT_COMPLETE"),
    "LUAD_TMB": ("p5_luad_tmb_r1_2000_candidate_20261125_seed", "CANDIDATE_METADATA_COHORT_COMPLETE"),
    "LUSC_TMB": ("p5_lusc_tmb_r1_2000_candidate_20261125_seed", "CANDIDATE_METADATA_COHORT_COMPLETE"),
    "GBM_TMB": ("p5_gbm_tmb_r1_2000_candidate_20261125_seed", "CANDIDATE_METADATA_COHORT_COMPLETE"),
}


@dataclass
class Source:
    logical_name: str
    source: Path
    destination: str
    group: str | None = None
    keep_columns: tuple[str, ...] | None = None
    expected_status: str | None = None
    expected_models: tuple[str, ...] | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path.name}")
        rows = list(reader)
        return list(reader.fieldnames), rows


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True, help="Server experiment root")
    parser.add_argument("--coad-labels", type=Path, required=True, help="Server copy of the CPTAC-COAD patient label table")
    parser.add_argument("--output", type=Path, required=True, help="New, non-existing server output directory")
    args = parser.parse_args()
    root = args.source_root
    out = args.output
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")

    sources: list[Source] = []
    for endpoint, (stem, expected_status, models) in RUNS.items():
        for seed in SEEDS:
            run_name = stem + seed
            run_dir = root / "runs" / run_name
            summary_path = run_dir / "summary.json"
            prediction_path = run_dir / "out_of_fold_predictions.csv"
            if not summary_path.is_file() or not prediction_path.is_file():
                raise FileNotFoundError(f"Required frozen source missing for {endpoint}/{seed}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") != expected_status:
                raise ValueError(f"Unexpected status for {endpoint}/{seed}: {summary.get('status')}")
            sources.append(Source(
                logical_name=f"TCGA_{endpoint}_seed{seed}",
                source=prediction_path,
                destination=f"tcga/{endpoint}_seed{seed}.csv",
                group="TCGA",
                expected_status=expected_status,
                expected_models=models,
            ))
    for endpoint, (stem, expected_status) in R1_RUNS.items():
        for seed in SEEDS:
            run_name = stem + seed
            run_dir = root / "runs" / run_name
            summary_path = run_dir / "summary.json"
            prediction_path = run_dir / "out_of_fold_predictions.csv"
            if not summary_path.is_file() or not prediction_path.is_file():
                raise FileNotFoundError(f"Required R1_2000 frozen source missing for {endpoint}/{seed}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") != expected_status:
                raise ValueError(f"Unexpected R1_2000 status for {endpoint}/{seed}: {summary.get('status')}")
            sources.append(Source(
                logical_name=f"TCGA_{endpoint}_R1_2000_seed{seed}",
                source=prediction_path,
                destination=f"tcga/{endpoint}_R1_2000_seed{seed}.csv",
                group="TCGA",
                expected_status=expected_status,
            ))

    analysis = root / "analyses"
    source_specs = [
        Source("TCGA_unified_fusion_outer_predictions", analysis / "p5_pan_cancer_ismb_v2_verified_20261129/fusion_outer_test_predictions.csv", "tcga/unified_fusion_outer_predictions.csv", "TCGA"),
        Source("TCGA_acquisition_patient_inputs", analysis / "p5_pan_cancer_ismb_v2_verified_20261129/acquisition_patient_inputs.csv", "acquisition/patient_inputs.csv", "TCGA"),
        Source("TCGA_acquisition_selected_patients", analysis / "p5_pan_cancer_ismb_v2_verified_20261129/acquisition_selected_patients.csv", "acquisition/selected_patients.csv", "TCGA"),
        Source("TCGA_LUAD_TMB_pairing_negative_control", analysis / "p5_pan_cancer_ismb_v2_verified_20261129/luad_tmb_pairing_negative_control_patient_summary.csv", "tcga/luad_tmb_pairing_negative_control.csv", "TCGA"),
        Source("TCGA_LUAD_TMB_calibrated_R1", analysis / "p5_pan_cancer_ismb_v2_verified_20261129/luad_r1_calibrated_outer_test_predictions.csv", "tcga/luad_tmb_calibrated_R1.csv", "TCGA"),
        Source("CPTAC_COAD_MSI_frozen_ensemble", root / "runs/cptac_frozen_ensemble_predictions_20261028/cptac_seed_ensemble_predictions_no_labels.csv", "cptac/coad_msi_frozen_ensemble.csv", "COAD"),
        Source("CPTAC_COAD_MSI_balanced_v2", root / "runs/runs/p6_cptac_msi_balanced_resampling_v2_predictions_20261108/cptac_seed_mean_predictions_no_labels.csv", "cptac/coad_msi_balanced_v2.csv", "COAD"),
        Source("CPTAC_COAD_TMB_matched_R3", root / "runs/p6_cptac_tmb_matched_r3_predictions_20261107/cptac_seed_mean_predictions_no_labels.csv", "cptac/coad_tmb_matched_R3.csv", "COAD"),
        Source("CPTAC_COAD_MSI_R1_2000", analysis / "p5_pan_cancer_ismb_closure_20261128/cptac_coad_msi_R1_2000_predictions.csv", "cptac/coad_msi_R1_2000.csv", "COAD"),
        Source("CPTAC_COAD_TMB_R1_2000", analysis / "p5_pan_cancer_ismb_closure_20261128/cptac_coad_tmb_R1_2000_predictions.csv", "cptac/coad_tmb_R1_2000.csv", "COAD"),
        Source("CPTAC_UCEC_multimodal_frozen", analysis / "p5_ucec_frozen_multimodal_consolidated_20261127/seed_predictions_no_target_labels.csv", "cptac/ucec_multimodal_predictions.csv", "UCEC"),
        Source("CPTAC_UCEC_RNA_only_frozen", analysis / "p5_ucec_external_rna_only_labelblind_20261126/seed_predictions_no_target_labels.csv", "cptac/ucec_RNA_only_predictions.csv", "UCEC"),
        Source("CPTAC_UCEC_rank_whole_pool", analysis / "p5_rank_whole_pool_cptac_gate2_20261125/paired_predictions_with_labels.csv", "cptac/ucec_rank_whole_pool.csv", "UCEC"),
        Source("CPTAC_UCEC_R1_rank_labelblind", analysis / "p5_ucec_rank_matched_fit_20261128/predictions_no_target_labels.csv", "cptac/ucec_R1_rank_labelblind_predictions.csv", "UCEC"),
        Source("CPTAC_COAD_endpoint_labels", args.coad_labels, "labels/cptac_coad_labels.csv", "COAD", ("patient_id", "msi_status_label", "tmb_nonsynonymous", "tmb_continuous_label")),
        Source("CPTAC_UCEC_endpoint_labels", analysis / "p5_ucec_endpoint_mapping_audit_20261127/patient_endpoint_mapping.csv", "labels/cptac_ucec_labels.csv", "UCEC", ("patient_id", "MSI_STATUS", "TMB_NONSYNONYMOUS", "tmb_numeric")),
    ]
    sources.extend(source_specs)

    loaded: list[tuple[Source, list[str], list[dict[str, str]]]] = []
    group_ids: dict[str, set[str]] = {"COAD": set(), "UCEC": set(), "TCGA": set()}
    input_manifest: list[dict[str, object]] = []
    for spec in sources:
        if not spec.source.is_file():
            raise FileNotFoundError(f"Required source missing: {spec.logical_name}")
        fields, rows = read_csv(spec.source)
        if "patient_id" not in fields:
            raise ValueError(f"patient_id column missing: {spec.logical_name}")
        if spec.keep_columns:
            missing = set(spec.keep_columns) - set(fields)
            if missing:
                raise ValueError(f"Required columns missing from {spec.logical_name}: {sorted(missing)}")
            fields = list(spec.keep_columns)
            rows = [{key: row.get(key, "") for key in fields} for row in rows]
        ids = {row.get("patient_id", "").strip() for row in rows if row.get("patient_id", "").strip()}
        if any(not row.get("patient_id", "").strip() for row in rows):
            raise ValueError(f"Blank patient_id in {spec.logical_name}")
        if spec.logical_name.startswith("CPTAC_COAD_") and spec.logical_name != "CPTAC_COAD_endpoint_labels":
            group_ids["COAD"].update(ids)
        if spec.logical_name.startswith("CPTAC_UCEC_") and spec.logical_name != "CPTAC_UCEC_endpoint_labels":
            group_ids["UCEC"].update(ids)
        if spec.expected_models:
            if "model" not in fields:
                raise ValueError(f"Model column missing: {spec.logical_name}")
            observed = {row["model"] for row in rows}
            if observed != set(spec.expected_models):
                raise ValueError(f"Model set mismatch for {spec.logical_name}: {sorted(observed)}")
        loaded.append((spec, fields, rows))
        input_manifest.append({
            "logical_name": spec.logical_name,
            "source_sha256": sha256(spec.source),
            "source_rows": len(rows),
            "source_columns": fields,
            "expected_status": spec.expected_status,
            "expected_models": list(spec.expected_models) if spec.expected_models else None,
        })

    # Limit endpoint-label tables to patients represented by frozen predictions.
    group_ids["COAD"].discard("")
    group_ids["UCEC"].discard("")
    selected_rows: list[tuple[Source, list[str], list[dict[str, str]]]] = []
    all_ids: set[str] = set()
    for spec, fields, rows in loaded:
        if spec.logical_name == "CPTAC_COAD_endpoint_labels":
            rows = [row for row in rows if row["patient_id"] in group_ids["COAD"]]
        elif spec.logical_name == "CPTAC_UCEC_endpoint_labels":
            rows = [row for row in rows if row["patient_id"] in group_ids["UCEC"]]
        all_ids.update(row["patient_id"] for row in rows)
        selected_rows.append((spec, fields, rows))
    id_map: dict[str, str] = {value: "case_" + secrets.token_hex(16) for value in sorted(all_ids)}
    if len(set(id_map.values())) != len(id_map):
        raise RuntimeError("Random case-key collision")

    out.mkdir(parents=True)
    output_manifest: list[dict[str, object]] = []
    for spec, original_fields, rows in selected_rows:
        fields = ["case_key" if name == "patient_id" else name for name in original_fields]
        transformed = []
        for row in rows:
            if row["patient_id"] not in id_map:
                raise KeyError(f"Unmapped patient identifier in {spec.logical_name}")
            transformed.append({
                ("case_key" if name == "patient_id" else name): (id_map[row["patient_id"]] if name == "patient_id" else row.get(name, ""))
                for name in original_fields
            })
        dest = out / spec.destination
        n = write_csv(dest, fields, transformed)
        output_manifest.append({
            "logical_name": spec.logical_name,
            "bundle_file": spec.destination,
            "rows": n,
            "columns": fields,
            "sha256": sha256(dest),
        })

    manifest = {
        "status": "INTERNAL_PSEUDONYMIZED_FROZEN_PREDICTION_BUNDLE_COMPLETE",
        "created_by": "build_frozen_prediction_bundle.py",
        "source_scope": "locked P5 outputs only; nine TCGA endpoints, their separate R1_2000 predictions, CPTAC-COAD and CPTAC-UCEC frozen predictions, and acquisition diagnostics",
        "seed_ids": list(SEEDS),
        "unique_case_keys": len(id_map),
        "case_key_policy": "random per bundle; source-to-key mapping and random seed are not retained",
        "source_manifest": input_manifest,
        "bundle_manifest": output_manifest,
        "data_release_status": "internal staging only; public/reviewer distribution requires dataset-term and institutional approval",
        "model_training_or_inference_performed": False,
        "source_files_modified": False,
    }
    (out / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "README.md").write_text(
        "# Frozen prediction bundle (internal staging)\n\n"
        "This directory contains copies of existing frozen patient-level predictions and selected label tables. "
        "Each `case_key` is a random, bundle-local pseudonym. The source mapping is not retained. No WSI, RNA matrix, "
        "model weights, raw slide paths, or original patient identifiers are included.\n\n"
        "The bundle is not approved for public release or reviewer distribution. Confirm dataset terms and institutional "
        "approval first. This builder only reads frozen outputs; it does not train models, run inference, or modify sources.\n",
        encoding="utf-8",
    )

    files = sorted(path for path in out.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt")
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(path)}  {path.relative_to(out).as_posix()}\n" for path in files),
        encoding="utf-8",
    )
    # Check that no source identifier is present in any exported text file.
    raw_ids = set(id_map)
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(value and value in text for value in raw_ids):
            raise RuntimeError(f"Original identifier leaked into bundle: {path.name}")
    print(json.dumps({
        "status": manifest["status"],
        "source_csvs": len(sources),
        "bundle_csvs": sum(path.suffix == ".csv" for path in files),
        "bundle_files": len(files) + 1,
        "unique_case_keys": len(id_map),
        "bundle_bytes": sum(path.stat().st_size for path in out.rglob("*") if path.is_file()),
        "output": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
