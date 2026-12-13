#!/usr/bin/env python3
"""Reject backend copies of shared C translation units, even identical ones."""
from pathlib import Path
import sys


def main():
    source = Path(__file__).resolve().parents[1] / "source"
    duplicates = sorted(path for path in (source / "backends/hip/src").glob("*.c")
                        if (source / path.name).is_file())
    for path in duplicates:
        print(f"{path}: keep the shared driver in source/{path.name}", file=sys.stderr)
    print(f"Duplicate CUDA/HIP C translation units: {len(duplicates)}")
    return int(bool(duplicates))


if __name__ == "__main__":
    sys.exit(main())
