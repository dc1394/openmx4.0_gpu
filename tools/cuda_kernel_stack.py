#!/usr/bin/env python3
"""Measure the final stack frames of OpenMX's CUDA kernels, excluding libraries."""
import argparse
from pathlib import Path
import re
import subprocess


def frames(lines, names=None):
    selected = False
    for line in lines:
        match = re.match(r"\s*Function (.*):\s*$", line)
        if match:
            name = match[1]
            selected = names is None or name in names
            if selected:
                yield name, 0
        elif selected:
            for value in re.findall(r"\bSTACK:(\d+)", line):
                yield name, int(value)


def resources(tool, path, allow_host=False):
    result = subprocess.run([tool, "-res-usage", str(path)], text=True, capture_output=True)
    if result.returncode:
        if allow_host and "does not contain device code" in result.stderr:
            return []
        raise SystemExit(f"{tool} failed on {path}\n{result.stderr}")
    return result.stdout.splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("objects", nargs="+")
    args = parser.parse_args()
    names = {name for path in args.objects
             for name, _ in frames(resources(args.tool, path, allow_host=True))}
    maximum = max((n for _, n in frames(resources(args.tool, args.binary), names)), default=0)
    print(f"OpenMX CUDA kernel stack limit: {maximum} bytes per thread")
    header = f"#define OPENMX_GPU_KERNEL_STACK_BYTES {maximum}\n"
    # Also advance the output timestamp when a newly linked probe has
    # the same limit, so Make does not repeat the scan indefinitely.
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(header)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
