#!/usr/bin/env python3
"""Create a portable SHA-256 manifest for the package contents."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS.txt"
SOURCE_MANIFEST = ROOT / "provenance" / "source_input_sha256.tsv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


source_root = ROOT / "source_inputs"
source_rows = ["bundle_path\tlocked_tree_path\tsha256\n"]
for path in sorted(source_root.rglob("*"), key=lambda path: path.relative_to(source_root).as_posix()):
    if not path.is_file():
        continue
    rel = path.relative_to(source_root)
    if rel.parts[0] == "manuscript_prep":
        origin = Path("results/P5_pan_cancer_20261128") / Path(*rel.parts)
    else:
        origin = Path("results/P5_pan_cancer_20261128") / Path(*rel.parts)
    source_rows.append(
        f"source_inputs/{rel.as_posix()}\t{origin.as_posix()}\t{sha256(path)}\n"
    )
with SOURCE_MANIFEST.open("w", encoding="utf-8", newline="\n") as handle:
    handle.write("".join(source_rows))

files = [
    path for path in ROOT.rglob("*")
    if path.is_file()
    and path != MANIFEST
    and ".git" not in path.parts
    and "__pycache__" not in path.parts
    and path.suffix != ".pyc"
]
files.sort(key=lambda path: path.relative_to(ROOT).as_posix())
with MANIFEST.open("w", encoding="utf-8", newline="\n") as handle:
    handle.write("".join(f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in files))
print(f"Wrote {len(files)} entries to {MANIFEST.name}")
