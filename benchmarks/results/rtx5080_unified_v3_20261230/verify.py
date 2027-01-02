"""Read-only verification and timing summary for the compact v3 release.
Run with Python 3.9 or later in this directory. No third-party modules needed.
"""
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files():
    found = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        p = ROOT / name
        require(p.resolve().is_relative_to(ROOT) and not p.is_symlink(), name)
        require(name not in found and p.is_file() and sha(p) == digest, name)
        found.add(name)
    print(f"SHA-256 OK for {len(found)} files")


def readable(name):
    path = ROOT / name
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8", newline="")


def jsonl(name):
    with readable(name) as f:
        for line in f:
            yield json.loads(line)


def table(name):
    with readable(name) as f:
        yield from csv.DictReader(f)


def obj(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def eq(a, b):
    require(math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=1e-15),
            f"{a} differs from {b}")


def compare(a, b, row):
    require(a["atoms"] == b["atoms"] and len(a["force"]) == len(b["force"]), row)
    de = abs(a["energy"] - b["energy"])
    df = max(abs(u - v) for u, v in zip(a["force"], b["force"]))
    eq(de, row["dE"])
    eq(df, row["dF"])
    require(a["converged"] and b["converged"], row)
    return de, df


def check_scf():
    m = {j["id"]: j for j in jsonl("data/launches.jsonl.gz")}
    a = {j["id"]: j["stats"] for j in jsonl("data/stats.jsonl.gz")}
    info = {r["run_id"]: r for r in table("data/runs.csv")}
    term = {r["id"]: r for r in table("result/termination.csv")}
    require(len(m) == 517 and m.keys() == info.keys(), "launch count")
    require(len(a) == 516 and a.keys() == term.keys(), "SCF count")
    require(m.keys() - a.keys() == {"inspect-Co4-mix"}, "input errors")
    binaries = Counter((r["tag"], r["binary_sha256"]) for r in info.values())
    recorded = {(r["tag"], r["openmx_sha256"]): int(r["launches"])
                for r in table("versions.csv") if r["openmx_sha256"]}
    require(len(binaries) == 18 and binaries == recorded, "measured binaries")
    order = sorted(m.values(), key=lambda v: v["start_ns"])
    require(all(u["stop_ns"] <= v["start_ns"] for u, v in zip(order, order[1:])), "overlap")
    inputs, counts = {}, Counter()
    for k, r in info.items():
        require(m[k]["tag"] == r["tag"] and m[k]["config"] == r["config"], k)
        path = r["input_file"]
        inp = ROOT / "data" / path
        require(inp.resolve().is_relative_to(ROOT / "data" / "inputs"), k)
        if path not in inputs:
            inputs[path] = hashlib.sha256(gzip.decompress(inp.read_bytes())).hexdigest()
        require(inputs[path] == r["input_sha256"] == m[k]["input_sha256"], k)
        require(r["binary_sha256"] == m[k]["binary_sha256"], k)
        counts[r["status"]] += 1
        if k not in a:
            require(m[k]["returncode"] != 0 and r["status"] == "input_error", k)
            continue
        st, t = a[k], term[k]
        require(m[k]["returncode"] == 0 and not st["incidents"], k)
        require(st["steps"] == len(st["du"]) == len(st["norms"]) == int(t["steps"]), k)
        require(st["steps"] == int(r["steps"]) and st["confirmations"] == int(t["n64"]), k)
        ok = st["converged"] and st["steps"] < int(t["limit"])
        require(ok == (t["accepted"] == "True") == (r["status"] == "converged"), k)
        for key, val, detail in [("energy_Ha", st["energy"], "energy"),
                                ("Tcalc_s", st["rank_max_s"], "Tcalc"),
                                ("Tjob_s", m[k]["wall"], "Tjob")]:
            eq(r[key], val)
            eq(t[detail], val)
    require(len(inputs) == 57 and counts == {"converged": 511, "scf_limit": 5, "input_error": 1}, counts)
    per = Counter()
    for row in table("data/iterations.csv.gz"):
        k = row["run_id"]
        i = per[k]
        require(int(row["step"]) == i + 1, k)
        eq(row["NormRD"], a[k]["norms"][i])
        eq(row["abs_dUele_Ha"], a[k]["du"][i])
        per[k] += 1
    require(all(per[k] == st["steps"] for k, st in a.items()) and sum(per.values()) == 17515, "SCF steps")
    atoms = Counter()
    for row in table("data/atoms.csv.gz"):
        k = row["run_id"]
        i = atoms[k]
        st = a[k]
        require(int(row["atom"]) == i+1 and row["symbol"] == st["atoms"][i][1], k)
        for j, axis in enumerate("xyz"):
            eq(row[axis+"_A"], st["atoms"][i][2+j])
            eq(row["F"+axis+"_Ha_per_bohr"], st["force"][3*i+j])
            eq(row["M"+axis+"_muB"], st["spins"][i][j])
        atoms[k] += 1
    require(all(atoms[k] == len(st["atoms"]) for k, st in a.items()) and sum(atoms.values()) == 158209, "atom count")
    components = Counter()
    for row in table("data/component_times.csv.gz"):
        k = row["run_id"]
        components[k] += 1
        if row["component"] == "Total Computational Time":
            eq(row["max_s"], a[k]["rank_max_s"])
            eq(row["min_s"], a[k]["rank_min_s"])
    require(len(components) == len(a) and set(components.values()) == {23}, "timers")
    coverage = Counter(x["run_id"] for x in table("diagnostics/steps.csv.gz"))
    require(len(coverage) == 188 and all(coverage[k] == a[k]["steps"] for k in coverage), "diagnostics")
    require(sum(1 for _ in table("result/paired-density.csv")) == 462, "density comparisons")
    print("517 launches, 57 inputs, 511 converged, 5 hit limit, 1 input error")
    print("17,515 SCF steps, 158,209 atom records and 11,868 component timings OK")
    return m, a


def check_pairs(meta, data):
    sums = obj("result/final-check.json")["pairs"]
    seen, ref_count, trial_count = set(), 0, 0
    print("series                A(s)   B(s)    A/B      gain    wins   same SCF")
    for entry in sums:
        key = entry["label"]
        name = key.split("-")[1]
        seq = list(table("result/" + key + "-pairs.csv"))
        plan = obj("freeze/" + key + ".json")
        jobs = [j["id"] for j in plan]
        for job in plan:
            run = meta[job["id"]]
            require(run["tag"] == job["binary"] and run["config"] == job["config"], job)
            require(all(run["env"].get(k) == str(v) for k, v in job["envx"].items()), job)
        require(len(seq) == 11 and len(jobs) == len(set(jobs)) == 22 and not seen.intersection(jobs), key)
        seen.update(jobs)
        require(len({meta[k]["input_sha256"] for k in jobs}) == 1, key)
        require(all(meta[k]["np"] == 18 and meta[k]["nt"] == 2 and
                    not meta[k]["profile"] and meta[k]["kind"] == "timed" for k in jobs), key)
        require(all(meta[l]["stop_ns"] <= meta[r]["start_ns"] for l, r in zip(jobs, jobs[1:])), key)
        xs, ys, es, fs, same = [], [], [], [], 0
        for i, row in enumerate(seq):
            order = "BA" if i and i % 2 == 0 else "AB"
            require(int(row["i"]) == i and row["order"] == order, key)
            require([row[s] for s in order] == jobs[2*i:2*i+2], key)
            a, b = data[row["A"]], data[row["B"]]
            de, df = compare(a, b, row)
            require(de <= 1e-7 and df <= 1e-7 and row["match"] == "True", row)
            if not i:  # one warm-up per arm
                continue
            xs.append(a["rank_max_s"])
            ys.append(b["rank_max_s"])
            es.append(de)
            fs.append(df)
            same += a["steps"] == b["steps"]
            trial_count += 1
        ratios = [x/y for x, y in zip(xs, ys)]
        speed = median(ratios)
        gain = median(1-y/x for x, y in zip(xs, ys))
        wins = sum(t > 1 for t in ratios)
        raw = obj("result/"+key+"-stats.json")
        require(raw["pass_all"] and same == entry["same_steps"] and raw["calc"]["win"] == wins, key)
        for col, val in [("speed", speed), ("gain", gain), ("maxE", max(es)), ("maxF", max(fs))]:
            eq(entry[col], val)
        eq(raw["calc"]["median_A"], median(xs))
        eq(raw["calc"]["median_B"], median(ys))
        fast = key.startswith("pairF-")
        target = ({f"ref{i}-{name}-R" for i in (1, 2, 3)} if fast else
                  {"untouched-"+name+"-auto", "control-"+name+"-FP"})
        references = list(table("result/"+key+"-checks.csv"))
        require(len(references) == 22 * len(target), key)
        require({(r["test"], r["base"]) for r in references} == {(k, f) for k in jobs for f in target}, key)
        for row in references:
            de, df = compare(data[row["test"]], data[row["base"]], row)
            if fast:
                require(de <= 1e-10 and df <= 1e-6 and float(row["dP"]) <= 1e-8, row)
            else:
                require(de <= 1e-7 and df <= 1e-7, row)
            ref_count += 1
        print(f"{key:<17} {median(xs):8.3f} {median(ys):8.3f} {speed:7.4f} {gain:8.2%} {wins:4}/10 {same:6}/10")
    require(len(sums) == 8 and len(seen) == 176 and trial_count == 80 and ref_count == 374, "paired coverage")
    print("PASS: 80 pairs, 16 warm-ups and 374 comparisons to controls")



def check_summary():
    rows = list(table("result/timing_80_pairs.csv"))
    summary = list(table("result/timing_comparison.csv"))
    density = list(table("result/paired-density.csv"))
    require(len(rows) == 80 and len(summary) == 8, "paired summaries")
    require({t["series"] for t in summary} ==
            {t["label"] for t in obj("result/final-check.json")["pairs"]}, "series")
    for x in summary:
        key = x["series"]
        points = [r for r in rows if r["series"] == key]
        original = list(table("result/" + key + "-pairs.csv"))[1:]
        require(len(points) == len(original) == 10, key)
        for p, q in zip(points, original):
            require(all(p[k] == q[k] for k in p if k != "series"), key)
        a = [float(r["A_calc"]) for r in points]
        b = [float(r["B_calc"]) for r in points]
        eq(x["A_median_s"], median(a))
        eq(x["B_median_s"], median(b))
        eq(x["median_saved_s"], median(u-v for u, v in zip(a, b)))
        eq(x["median_speed"], median(u/v for u, v in zip(a, b)))
        eq(x["median_gain_pct"], 100*median(1-v/u for u, v in zip(a, b)))
        eq(x["faster"], sum(u > v for u, v in zip(a, b)))
        eq(x["same_SCF"], sum(t["A_steps"] == t["B_steps"] for t in points))
        eq(x["max_dE_Ha"], max(float(t["dE"]) for t in points))
        eq(x["max_dF_Ha_per_bohr"], max(float(t["dF"]) for t in points))
        d = [r for r in density if r["label"] == key and r["kind"] == "direct" and int(r["i"])]
        require(len(d) == 10, key)
        eq(x["max_dP_relative"], max(float(r["relative_check"]) for r in d))
        require((x["P_complete"] == "True") == all(r["complete"] == "True" for r in d), key)
    require(max(abs(float(r["relative_check"])-float(r["relative_original"])) for r in density)
            <= 1.755e-22, "density comparison reports")
    print("Published summary tables agree with all 80 pairs and saved density comparisons")


def check_diagnostics():
    controls = {r["run_id"]: r for r in table("data/runs.csv")
                if r["kind"] == "diagnostics" and r["status"] != "input_error"}
    summary = {r["run_id"]: r["record"] for r in jsonl("diagnostics/summary.jsonl.gz")}
    require(len(controls) == 188 and controls.keys() == summary.keys(), "diagnostic runs")
    index = {r["file"]: r for r in table("diagnostics/index.csv")}
    products, shapes = Counter(), Counter()
    for filename, info in index.items():
        rows = Counter()
        for row in (summary.values() if filename == "summary.jsonl.gz"
                    else table("diagnostics/" + filename)):
            k = row["id"] if filename == "summary.jsonl.gz" else row["run_id"]
            require(k in controls, k)
            rows[k] += 1
            if filename == "shapes.csv.gz":
                shapes[k] += int(row["gemmul"])
                products[k] += int(row["gemmul"]) + int(row["native"])
        require(sum(rows.values()) == int(info["rows"]) and len(rows) == int(info["trials"]),
                filename)
    for k, rec in summary.items():
        require(rec["coverage"] == int(controls[k]["steps"]), k)
        require(products[k] == rec["counts"].get("product", 0), k)
        require(shapes[k] == rec["counts"].get("shape", 0), k)
    require(sum(products.values()) == 562323 and sum(shapes.values()) == 334506, "products")
    print("188 diagnostic runs, 562,323 products including 334,506 GEMMul8 products OK")


if __name__ == "__main__":
    check_files()
    check_pairs(*check_scf())
    check_summary()
    check_diagnostics()
