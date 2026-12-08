#!/usr/bin/env python3
"""Verify every file listed in this package's SHA256SUMS.txt."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PACKAGE_ROOT / "SHA256SUMS.txt"


def main() -> int:
    if not MANIFEST.is_file():
        print(f"ERROR: manifest not found: {MANIFEST}", file=sys.stderr)
        return 2

    seen: set[str] = set()
    errors: list[str] = []
    checked = 0
    for line_number, raw_line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or len(fields[0]) != 64:
            errors.append(f"line {line_number}: malformed entry")
            continue
        expected, relative = fields[0].lower(), fields[1]
        if relative in seen:
            errors.append(f"line {line_number}: duplicate path {relative}")
            continue
        seen.add(relative)
        path = (PACKAGE_ROOT / relative).resolve()
        if not path.is_relative_to(PACKAGE_ROOT.resolve()):
            errors.append(f"line {line_number}: path escapes package root: {relative}")
            continue
        if not path.is_file():
            errors.append(f"line {line_number}: missing file {relative}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != expected:
            errors.append(f"line {line_number}: SHA-256 mismatch {relative}")

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        print(f"FAILED: {checked} files checked; {len(errors)} issue(s)", file=sys.stderr)
        return 1

    print(f"PASS: {checked} package files match SHA256SUMS.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
