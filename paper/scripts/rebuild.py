#!/usr/bin/env python3
"""Verify saved inputs, then rebuild every paper exhibit without model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
INPUTS = PAPER / "reference_inputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PAPER,
                        help="Write figures/ and tables/ here (default: paper/)")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(INPUTS):
        parser.error("Choose an output directory outside the saved reference inputs")
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    for name, receipt in manifest["files"].items():
        path = INPUTS / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["public_sha256"]:
            raise SystemExit(f"Saved input checksum mismatch: {name}")
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(output / "figures" / ".mplcache"))
    for script, folder in (("generate_figures.py", "figures"),
                           ("generate_tables.py", "tables"),
                           ("generate_tuning_tables.py", "tables")):
        subprocess.run([sys.executable, str(PAPER / "scripts" / script),
                        "--repo-root", str(INPUTS), "--output-dir", str(output / folder)],
                       check=True, env=env)
    print(f"Rebuilt all 3 paper figures and 13 paper tables in {output}")


if __name__ == "__main__":
    main()
