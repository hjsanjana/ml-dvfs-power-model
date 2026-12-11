#!/usr/bin/env python3
"""Simulate every workload at one operating point and write one CSV row per
slice of 1 million instructions: performance counters from Sniper, power from
McPAT.

    collect.py --freq 2.0 --sniper ~/sniper --out data/f2.0.csv
"""
import argparse
import csv
import os
import re
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from vf_points import UNCORE_GHZ, UNCORE_V, VF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLICE = 1_000_000
# Sniper's McPAT keeps a cache of its circuit-level results on disk that is not
# safe to write from several processes: run in parallel it crashes.
MCPAT_LOCK = threading.Lock()

# column name -> Sniper statistic
COUNTERS = {
    "instructions": "performance_model.instruction_count",
    "cycles": "performance_model.cycle_count",
    "time_fs": "performance_model.elapsed_time",
    "uops": "rob_timer.uops_total",
    "loads": "rob_timer.uop_load",
    "stores": "rob_timer.uop_store",
    "branches": "rob_timer.uop_branch",
    "fp_add": "rob_timer.uop_fp_addsub",
    "fp_mul": "rob_timer.uop_fp_muldiv",
    "branch_misses": "branch_predictor.num-incorrect",
    "l1d_load_misses": "L1-D.load-misses",
    "l1d_store_misses": "L1-D.store-misses",
    "l2_load_misses": "L2.load-misses",
    "l2_store_misses": "L2.store-misses",
    "l3_load_misses": "L3.load-misses",
    "l3_store_misses": "L3.store-misses",
    "dram_reads": "dram.reads",
    "dram_writes": "dram.writes",
    "dtlb_misses": "mmu.tlb_misses_data",
}


def simulate(a, name, rounds):
    d = os.path.join(ROOT, "runs", f"{name}-{a.freq}")
    cmd = [os.path.join(a.sniper, "run-sniper"), "-n", "1", "-c", "gainestown",
           "--roi", "--no-cache-warming",
           "-g", f"perf_model/core/frequency={UNCORE_GHZ}",
           "-g", f"perf_model/core/frequency[]={a.freq}",
           "-g", f"power/vdd={UNCORE_V}",
           "-g", f"power/vdd[]={VF[a.freq]}",
           "-s", f"periodicins-stats:{SLICE}",
           "-d", d, "--", os.path.join(ROOT, "build", "work"), name, str(rounds)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
    if p.returncode or f"{name} checksum" not in p.stdout + p.stderr:
        raise RuntimeError(f"{name}: simulation failed\n{(p.stdout + p.stderr)[-3000:]}")
    checksum = re.search(rf"{name} checksum (\d+)", p.stdout + p.stderr).group(1)
    return d, checksum


def slices(a, d):
    """Consecutive pairs of the periodic snapshots inside the region of interest."""
    sys.path.insert(0, os.path.join(a.sniper, "tools"))
    import sniper_lib
    db = sqlite3.connect(os.path.join(sniper_lib.resolve_resultsdir(d), "sim.stats.sqlite3"))
    marks = [r[0] for r in db.execute("select prefixname from prefixes order by prefixid")]
    db.close()
    marks = [m for m in marks if m.startswith("periodicins-")]
    return list(zip(marks, marks[1:]))


def measure(a, d, i, pair):
    import sniper_lib
    s = sniper_lib.get_results(resultsdir=d, partial=pair)["results"]
    row = {}
    for col, key in COUNTERS.items():
        v = s[key]
        row[col] = int(v[0] if isinstance(v, list) else v)

    out = os.path.join(d, f"power{i}")
    with MCPAT_LOCK:
        p = subprocess.run([os.path.join(a.sniper, "tools", "mcpat.py"), "-d", d,
                            f"--partial={pair[0]}:{pair[1]}", "-o", out, "--no-graph", "--no-text"],
                           capture_output=True, text=True, timeout=900)
    if p.returncode:
        raise RuntimeError(f"McPAT failed on {d} slice {i}\n{p.stderr[-2000:]}")
    ns = {}
    with open(out + ".py") as f:
        exec(f.read(), ns)       # McPAT's results are written as a Python dict
    chip, dram = ns["power"]["Processor"], ns["power"]["DRAM"]
    leak = lambda c: c["Subthreshold Leakage with power gating"] + c["Gate Leakage"]
    row["p_dynamic_w"] = chip["Runtime Dynamic"]
    row["p_leakage_w"] = leak(chip)
    row["p_dram_w"] = dram["Runtime Dynamic"] + leak(dram)
    return row


def check_against_uncached(a, xml):
    """The cached McPAT must report exactly what the plain one does."""
    sys.path.insert(0, os.path.join(a.sniper, "tools"))
    import mcpat
    env = dict(os.environ, LD_LIBRARY_PATH=mcpat.mcpat_path())
    results = []
    for binary in (mcpat.mcpat_bin(), os.path.join(mcpat.mcpat_path(), "mcpat-1.0")):
        p = subprocess.run([binary, "-print_level", "5", "-opt_for_clk", "1", "-infile", xml],
                           capture_output=True, text=True, env=env, timeout=1800, check=True)
        chip = p.stdout[p.stdout.index("Processor:"):].split("*" * 20)[0]
        results.append([float(v) for v in re.findall(r"(?:Leakage|Runtime Dynamic)[^=\n]*= ([\d.e+-]+) W", chip)])
    cached, plain = results
    if not cached or len(cached) != len(plain) or any(abs(x - y) > 1e-3 * max(abs(y), 1e-3) for x, y in zip(cached, plain)):
        raise RuntimeError(f"cached and plain McPAT disagree on {xml}: {cached} vs {plain}")
    print(f"cached McPAT matches plain McPAT ({len(plain)} chip power figures)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=float, required=True, choices=sorted(VF))
    ap.add_argument("--sniper", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    with open(os.path.join(ROOT, "workloads", "list.txt")) as f:
        work = [(n, int(r)) for n, r in (line.split() for line in f if line.strip())]

    sys.path.insert(0, os.path.join(a.sniper, "tools"))
    with ThreadPoolExecutor(a.jobs) as pool:
        sims = list(pool.map(lambda w: simulate(a, *w), work))
        print("simulations done", flush=True)
        rows = []
        for (name, _), (d, checksum) in zip(work, sims):
            pairs = slices(a, d)
            got = list(pool.map(lambda ip: measure(a, d, *ip), enumerate(pairs)))
            for i, r in enumerate(got):
                rows.append({"workload": name, "freq_ghz": a.freq, "vdd": VF[a.freq],
                             "slice": i, "checksum": checksum, **r})
            t = sum(r["time_fs"] for r in got) * 1e-15
            print(f"{name:20s} {len(got):3d} slices  {t * 1000:8.2f} ms simulated", flush=True)
    check_against_uncached(a, os.path.join(sims[-1][0], "power0.xml"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
