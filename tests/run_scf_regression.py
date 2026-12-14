#!/usr/bin/env python3
"""Compare two CPU builds on the same runner, input, physical data and MPI layout."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from run_scf_water import EXAMPLE, compare, read_result, run_water, water_source


def computational_time(stdout):
    # OpenMX prints Min_ID, Min_Time, Max_ID, Max_Time in this order.
    times = re.findall(r"^\s*Total Computational Time\s*=\s*\d+\s+\S+\s+\d+\s+(\S+)\s*$",
                       stdout, re.MULTILINE)
    if len(times) != 1 or not math.isfinite(float(times[0])) or float(times[0]) <= 0:
        raise ValueError("missing, ambiguous or invalid maximum MPI rank time")
    return float(times[0])


def summarize(samples, max_ratio):
    if len(samples["baseline"]) != len(samples["candidate"]) or not samples["baseline"]:
        raise ValueError("missing paired sample")
    medians = {side: {key: median(run[key] for run in runs)
                      for key in ("application_seconds", "wall_seconds")}
               for side, runs in samples.items()}
    ratio = medians["candidate"]["application_seconds"] / medians["baseline"]["application_seconds"]
    return dict(medians=medians, ratio=ratio, limit=max_ratio, passed=ratio <= max_ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--max-ratio", type=float, default=1.30)
    parser.add_argument("--output", type=Path, default=Path("scf-regression.json"))
    args = parser.parse_args()
    if args.samples < 1 or args.ranks < 1 or not math.isfinite(args.max_ratio) or args.max_ratio < 1:
        parser.error("require positive samples and ranks, and a finite ratio >= 1")
    reference = read_result(EXAMPLE / "H2O.out")
    source = water_source("elpa2")
    samples = {"baseline": [], "candidate": []}
    log = dict(input="H2O.dat", solver="elpa2", ranks=args.ranks, threads=1, samples=samples,
               paired_deltas=[], passed=False)
    try:
        for i in range(args.samples + 1):
            pair = {}
            order = ("baseline", "candidate")
            for side in (order[::-1] if i % 2 else order):
                result, stdout, wall = run_water(getattr(args, side), source, args.ranks)
                pair[side] = result
                record = dict(application_seconds=computational_time(stdout), wall_seconds=wall,
                              energies=result[0], forces=result[1], reference_delta=compare(result, reference))
                print(f"{side} {'warm-up' if not i else i} {record['application_seconds']:.3f} s", flush=True)
                if i:
                    samples[side].append(record)
            delta = compare(pair["candidate"], pair["baseline"])
            if i:
                log["paired_deltas"].append(delta)
        log.update(summarize(samples, args.max_ratio))
        print(f"Application time ratio {log['ratio']:.3f} (limit {args.max_ratio:.3f})")
    except Exception as exc:
        log["error"] = str(exc)
        raise
    finally:
        args.output.write_text(json.dumps(log, indent=2, allow_nan=False) + "\n")
    if not log["passed"]:
        raise SystemExit("Median SCF application time exceeded the regression limit")


if __name__ == "__main__":
    main()
