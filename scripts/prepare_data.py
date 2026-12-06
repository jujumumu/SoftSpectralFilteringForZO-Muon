#!/usr/bin/env python3
"""Fetch the pinned public SST-2 source and verify the frozen split."""

from cs182_project.core import load_config
from cs182_project.data import prepare_task

if __name__ == "__main__":
    manifest = prepare_task("sst2", load_config())
    print("SST-2 split verified:", manifest["manifest_sha256"])
