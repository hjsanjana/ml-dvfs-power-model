#!/usr/bin/env python3
"""Check that freshly simulated data agrees with the data in the repository.

    compare.py data data-fresh
"""
import sys

from dataset import load

old, new = load(sys.argv[1]), load(sys.argv[2])


def summary(d):
    d = d.assign(energy=d.power_w * d.time_s)
    g = d.groupby(["workload", "freq_ghz"])[["time_s", "energy", "instructions"]].sum()
    return g.assign(power=g.energy / g.time_s, tpi=g.time_s / g.instructions)[["power", "tpi"]]


a, b = summary(old), summary(new)
if list(a.index) != list(b.index):
    sys.exit("different workloads or operating points")
diff = ((b - a) / a).abs()
print(f"largest difference: power {100 * diff.power.max():.2f}%, time per instruction {100 * diff.tpi.max():.2f}%")
if diff.max().max() > 0.03:
    print(diff[(diff > 0.03).any(axis=1)])
    sys.exit("fresh simulation does not match the committed data")
print("fresh simulation matches the committed data")
