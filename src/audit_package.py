#!/usr/bin/env python3
"""Audit the reproduction bundle for identifiers, paths, and expected outputs."""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID_COLUMN = re.compile(r"(^|_)(patient_id|case_id|submitter_id|slide_id|sample_id|barcode|uuid|aliquot_id)(_|$)", re.I)
TCGA_BARCODE = re.compile(r"\bTCGA-[A-Z0-9]{2}-[A-Z0-9]{4,}\b", re.I)
EXTERNAL_BARCODE = re.compile(r"\b(?:C3L|C3N)-\d{4,}\b|\b11CO\d{3,}\b", re.I)
CASE_KEY = re.compile(r"^case_[0-9a-f]{32}$")
LOCAL_PATH = re.compile(
    r"(?:[A-Z]:\\[^\s\"']+|" + "/" + "home" + r"/[^\s\"']+|"
    + "/" + "Us" + "ers" + r"/[^\s\"']+)", re.I
)
BINARY_FIGURE_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}

errors: list[str] = []
csv_count = 0
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts or path.name == "SHA256SUMS.txt":
        continue
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        errors.append(f"could not read {path.relative_to(ROOT)}: {exc}")
        continue
    rel = path.relative_to(ROOT).as_posix()
    # Compressed PDF/PNG image bytes can accidentally resemble drive-path text.
    # Generated figures are aggregate-only; scan paths in text assets and metadata files.
    if path.suffix.lower() not in BINARY_FIGURE_SUFFIXES and LOCAL_PATH.search(text):
        errors.append(f"local machine path found in {rel}")
    if path.suffix.lower() == ".csv":
        csv_count += 1
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            rows = list(reader)
        found = [name for name in header if ID_COLUMN.search(name)]
        if found:
            errors.append(f"identifier-like CSV columns in {rel}: {found}")
        if TCGA_BARCODE.search(text):
            errors.append(f"TCGA participant barcode found in {rel}")
        if EXTERNAL_BARCODE.search(text):
            errors.append(f"external participant barcode found in {rel}")
        if "case_key" in header and any(not CASE_KEY.fullmatch(row.get("case_key", "")) for row in rows):
            errors.append(f"invalid pseudonymous case_key in {rel}")

bundle = ROOT / "frozen_prediction_bundle"
bundle_manifest_path = bundle / "bundle_manifest.json"
bundle_hashes = bundle / "SHA256SUMS.txt"
if bundle.exists():
  if not bundle_manifest_path.is_file() or not bundle_hashes.is_file():
    errors.append("frozen_prediction_bundle manifest or hash list missing")
  else:
    import hashlib
    import json

    try:
        bundle_meta = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
        if bundle_meta.get("status") != "INTERNAL_PSEUDONYMIZED_FROZEN_PREDICTION_BUNDLE_COMPLETE":
            errors.append("frozen prediction bundle does not have the expected completion status")
        if bundle_meta.get("model_training_or_inference_performed") is not False:
            errors.append("frozen prediction bundle reports training or inference")
        listed: set[str] = set()
        for line_number, raw_line in enumerate(bundle_hashes.read_text(encoding="utf-8").splitlines(), start=1):
            parts = raw_line.split("  ", 1)
            if len(parts) != 2:
                errors.append(f"bundle hash line {line_number} malformed")
                continue
            expected_hash, rel = parts
            if rel in listed:
                errors.append(f"duplicate bundle hash path: {rel}")
                continue
            listed.add(rel)
            path = (bundle / rel).resolve()
            if not path.is_relative_to(bundle.resolve()) or not path.is_file():
                errors.append(f"bundle hash path missing or unsafe: {rel}")
                continue
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                errors.append(f"bundle SHA-256 mismatch: {rel}")
        actual_files = {
            p.relative_to(bundle).as_posix() for p in bundle.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.txt"
        }
        if listed != actual_files:
            errors.append("frozen prediction bundle hash list does not match its file inventory")
        if len(bundle_meta.get("source_manifest", [])) != 70:
            errors.append("frozen prediction bundle source count is not 70")
        if len(bundle_meta.get("bundle_manifest", [])) != 70:
            errors.append("frozen prediction bundle CSV count is not 70")
    except Exception as exc:
        errors.append(f"could not verify frozen prediction bundle: {exc}")

core_dir = ROOT / "reproduced_core_statistics"
core_check_path = core_dir / "recomputation_check.json"
if not core_check_path.is_file():
    errors.append("server-recomputed primary statistics are missing")
else:
    import json

    try:
        core = json.loads(core_check_path.read_text(encoding="utf-8"))
        if core.get("status") != "TCGA_PRIMARY_PATIENT_LEVEL_RECOMPUTATION_COMPLETE":
            errors.append("primary-statistics recomputation is not marked complete")
        if core.get("point_estimates_match_locked_sources") is not True:
            errors.append("primary-statistics point estimates do not match locked sources")
        if core.get("case_identifiers_written") is not False or core.get("model_fitting_or_inference_performed") is not False:
            errors.append("primary-statistics recomputation violates the frozen-output-only scope")
        expected_core = {
            "tcga_primary_metrics_recomputed.csv": 72,
            "family36_recomputed.csv": 36,
            "family18_recomputed.csv": 18,
        }
        for name, rows_expected in expected_core.items():
            path = core_dir / name
            if not path.is_file():
                errors.append(f"primary-statistics output missing: {name}")
                continue
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                count = sum(1 for _ in csv.DictReader(handle))
            if count != rows_expected:
                errors.append(f"primary-statistics row count differs for {name}: {count}")
        if int(core.get("familyA_holm_superiority_significant_count_recomputed", -1)) != 0:
            errors.append("recomputed Family A superiority gate is not 0/36")
        if int(core.get("familyB_holm_superiority_significant_count_recomputed", -1)) != 0:
            errors.append("recomputed Family B superiority gate is not 0/18")
    except Exception as exc:
        errors.append(f"could not verify primary-statistics outputs: {exc}")

expected = {
    "S1": 36, "S1B_r410_mad": 9, "S2A": 18, "S2B": 9, "S2C_posthoc_nonlinear_fullrna": 4, "S2D_rna_mlp_ablation": 6, "S3A": 4, "S3B": 4, "S3C_cptac_per_model": 4, "S3D_kirc_neg_ctrl": 4,
    "S4A": 5, "S4B": 10, "S4C_ucec_mcnemar": 2, "S5": 16, "S5B_cal_slope": 4,
    "S6A_locked_binary": 20, "S6B_locked_TMB": 12,
    "S6C_posthoc_TMB_extension": 12, "S6D_posthoc_split": 20,
    "S7A_HE_controls": 24, "S7B_constant_controls": 24, "S8A": 4, "S8B": 24,
}
manifest = ROOT / "supplementary_source_manifest.json"
if not manifest.is_file():
    errors.append("supplementary_source_manifest.json missing; run table builder first")
else:
    import json
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta.get("output_tables") != expected:
        errors.append("supplementary table row counts differ from the locked expected counts")
    if meta.get("patient_ids_in_generated_tables") is not False:
        errors.append("supplementary manifest does not attest identifier-free output tables")

if errors:
    for issue in errors:
        print(f"FAIL: {issue}", file=sys.stderr)
    raise SystemExit(1)
print(f"PASS: {csv_count} CSV files audited; no original participant IDs or local machine paths found")
