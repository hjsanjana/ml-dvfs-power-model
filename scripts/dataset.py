"""Load the per-slice CSV files, check them, and derive model features."""
import glob
import os

import numpy as np
import pandas as pd

from vf_points import VF

# events per instruction: properties of the program, (almost) the same at every
# clock frequency
RATES = ["uops", "loads", "stores", "branches", "fp_add", "fp_mul", "branch_misses",
         "l1d_misses", "l2_misses", "l3_misses", "dram_accesses", "dtlb_misses"]


def load(directory):
    files = sorted(glob.glob(os.path.join(directory, "*.csv")))
    if not files:
        raise SystemExit(f"no data in {directory}")
    d = pd.concat([pd.read_csv(f, dtype={"checksum": str}) for f in files], ignore_index=True)
    d["l1d_misses"] = d.l1d_load_misses + d.l1d_store_misses
    d["l2_misses"] = d.l2_load_misses + d.l2_store_misses
    d["l3_misses"] = d.l3_load_misses + d.l3_store_misses
    d["dram_accesses"] = d.dram_reads + d.dram_writes
    for r in RATES:
        d["r_" + r] = d[r] / d.instructions
    d["ipc"] = d.instructions / d.cycles
    d["time_s"] = d.time_fs * 1e-15
    d["power_w"] = d.p_dynamic_w + d.p_leakage_w      # the processor chip
    check(d)
    return d


def check(d):
    """Refuse to train on data that is incomplete or inconsistent."""
    freqs = sorted(d.freq_ghz.unique())
    if freqs != sorted(VF):
        raise SystemExit(f"expected operating points {sorted(VF)}, got {freqs}")
    for w, g in d.groupby("workload"):
        if g.freq_ghz.nunique() != len(freqs):
            raise SystemExit(f"{w}: missing an operating point")
        if g.checksum.nunique() != 1:
            raise SystemExit(f"{w}: the program's output changed with clock frequency")
        n = g.groupby("freq_ghz").size()
        if n.max() - n.min() > 2:
            raise SystemExit(f"{w}: slice counts differ too much: {n.to_dict()}")
    if (d.power_w <= 0).any() or (d.time_s <= 0).any() or d[["power_w", "ipc"]].isna().any().any():
        raise SystemExit("non-positive or missing values")


def features(rates, ipc, freq):
    """Model inputs: what the program does per instruction, how fast it gets
    through instructions, and the operating point."""
    freq = np.asarray(freq, dtype=float)
    vdd = np.vectorize(VF.get)(freq)
    ipc = np.asarray(ipc, dtype=float)
    per_cycle = rates * ipc[:, None]
    return np.column_stack([rates, per_cycle, ipc, freq, vdd])


FEATURE_NAMES = ([f"{r} per instruction" for r in RATES] + [f"{r} per cycle" for r in RATES]
                 + ["IPC", "frequency", "voltage"])
