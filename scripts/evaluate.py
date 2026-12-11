#!/usr/bin/env python3
"""Train the models, test them on unseen workloads, then use them to run DVFS.

    evaluate.py --data data --out results
"""
import argparse
import os

import numpy as np
import pandas as pd

from dataset import FEATURE_NAMES, features, load
from models import POWER_MODELS, RATE_COLS, ForestPower, LinearPower, SpeedModel, X_of
from vf_points import VF

FREQS = sorted(VF)
FMAX = FREQS[-1]
SWITCH_S = 2e-6          # time lost per frequency change (Sniper's Nehalem value)
SLOWDOWN = 0.10          # the governor may lose at most this much speed


def mape(true, pred):
    return 100 * np.mean(np.abs(pred - true) / true)


def power_accuracy(d):
    rows, preds = [], {m.name: np.zeros(len(d)) for m in POWER_MODELS}
    for w in d.workload.unique():
        train, test = d[d.workload != w], d[d.workload == w]
        row = {"workload": w, "mean_w": test.power_w.mean()}
        for M in POWER_MODELS:
            p = M().fit(train).predict(X_of(test))
            preds[M.name][test.index] = p
            row[M.name] = mape(test.power_w.to_numpy(), p)
        rows.append(row)
    # for contrast: a random split, where the test programs have been seen
    rng = np.random.default_rng(0)
    held = rng.random(len(d)) < 0.2
    seen = {M.name: mape(d[held].power_w.to_numpy(), M().fit(d[~held]).predict(X_of(d[held])))
            for M in POWER_MODELS}
    return pd.DataFrame(rows), preds, seen


def tables(d):
    """(workload) -> arrays [slice, frequency] of true time, chip power, DRAM power."""
    out = {}
    for w, g in d.groupby("workload", sort=False):
        n = g.groupby("freq_ghz").size().min()
        g = g[g["slice"] < n]
        cube = {c: g.pivot(index="slice", columns="freq_ghz", values=c)[FREQS].to_numpy()
                for c in ("time_s", "power_w", "p_dram_w", "instructions")}
        cube["rows"] = g.set_index(["slice", "freq_ghz"]).sort_index()
        cube["n"] = n
        out[w] = cube
    return out


def choose(time, power, goal):
    """Pick a frequency from predicted (or, for the oracle, true) time and power."""
    energy = time * power
    if goal == "edp":
        return int(np.argmin(energy * time))
    ok = time <= (1 + SLOWDOWN) * time[-1]       # within the slowdown limit
    return int(np.flatnonzero(ok)[np.argmin(energy[ok])])


def replay(cube, picks):
    """Total true time and energy when slice i runs at FREQS[picks[i]]."""
    i = np.arange(cube["n"])
    t = cube["time_s"][i, picks]
    p = cube["power_w"][i, picks]
    switches = int(np.sum(np.diff(picks) != 0))
    time = t.sum() + switches * SWITCH_S
    energy = (t * p).sum() + switches * SWITCH_S * p.mean()
    dram = (t * cube["p_dram_w"][i, picks]).sum()
    return {"time_s": time, "energy_j": energy, "dram_j": dram, "switches": switches}


def govern(cube, power_model, speed_model, goal):
    """Reactive governor: look at the slice that just ran, predict every
    frequency, pick one for the next slice. It never sees the future."""
    picks = np.zeros(cube["n"], dtype=int)
    picks[0] = len(FREQS) - 1                     # nothing known yet: full speed
    # predictions for every (slice, frequency it ran at), computed in one batch
    keys = [(s, f) for s in range(cube["n"]) for f in FREQS]
    r = cube["rows"].loc[keys]
    rates, ipc = r[RATE_COLS].to_numpy(), r.ipc.to_numpy()
    cur = np.array([f for _, f in keys])
    K = len(FREQS)
    X = features(np.repeat(rates, K, 0), np.repeat(ipc, K), np.repeat(cur, K))
    to = np.tile(FREQS, len(keys))
    ratio = speed_model.predict(np.column_stack([X, to]))          # time(to) / time(cur)
    ipc_to = np.repeat(ipc, K) * np.repeat(cur, K) / (to * ratio)  # IPC it would have there
    power = power_model.predict(features(np.repeat(rates, K, 0), ipc_to, to))
    ratio = ratio.reshape(cube["n"], K, K)
    power = power.reshape(cube["n"], K, K)
    for s in range(1, cube["n"]):
        c = picks[s - 1]
        picks[s] = choose(ratio[s - 1, c], power[s - 1, c], goal)
    return picks


def train_per_workload(d):
    """For each workload, models trained only on the other workloads."""
    out = {}
    for w in d.workload.unique():
        train = d[d.workload != w]
        out[w] = {"forest": ForestPower().fit(train), "linear": LinearPower().fit(train),
                  "speed": SpeedModel().fit(SpeedModel.pairs(train))}
    return out


def score(result, base):
    return {"energy": 100 * (1 - result["energy_j"] / base["energy_j"]),
            "slowdown": 100 * (result["time_s"] / base["time_s"] - 1),
            "edp": 100 * (1 - result["energy_j"] * result["time_s"] / (base["energy_j"] * base["time_s"])),
            "energy_with_dram": 100 * (1 - (result["energy_j"] + result["dram_j"])
                                       / (base["energy_j"] + base["dram_j"]))}


# policies compared; the first two use the models, the oracle uses the truth
POLICIES = {"forest": "Random Forest governor", "linear": "Linear model governor",
            "oracle": "Oracle", "fixed2.4": "Always 2.4 GHz", "fixed2.0": "Always 2.0 GHz"}


def dvfs(d, models, goal):
    rows, traces = [], {}
    for w, cube in tables(d).items():
        n = cube["n"]
        picks = {
            "forest": govern(cube, models[w]["forest"], models[w]["speed"], goal),
            "linear": govern(cube, models[w]["linear"], models[w]["speed"], goal),
            "oracle": np.array([choose(cube["time_s"][s], cube["power_w"][s], goal) for s in range(n)]),
            "fixed2.4": np.full(n, FREQS.index(2.4)),
            "fixed2.0": np.full(n, FREQS.index(2.0)),
        }
        base = replay(cube, np.full(n, len(FREQS) - 1))
        row = {"workload": w}
        for name, p in picks.items():
            for k, v in score(replay(cube, p), base).items():
                row[f"{name}_{k}"] = v
        row["forest_switches"] = replay(cube, picks["forest"])["switches"]
        rows.append(row)
        traces[w] = (picks["forest"], picks["oracle"])
    return pd.DataFrame(rows), traces


def speed_accuracy(d, models):
    """Error in predicted run time at another frequency, on unseen workloads,
    against the naive assumption that time scales with 1/f."""
    forest_err, naive_err = [], []
    for w in d.workload.unique():
        p = SpeedModel.pairs(d[d.workload == w])
        other = p["from"] != p["to"]
        forest_err.append(mape(p["ratio"][other], models[w]["speed"].predict(p["X"][other])))
        naive_err.append(mape(p["ratio"][other], (p["from"] / p["to"])[other]))
    return float(np.mean(forest_err)), float(np.mean(naive_err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.data)
    L = [f"{len(d)} slices of 1 M instructions, {d.workload.nunique()} workloads, "
         f"{len(FREQS)} operating points. Chip power ranges from {d.power_w.min():.2f} W "
         f"to {d.power_w.max():.2f} W.", ""]

    acc, preds, seen = power_accuracy(d)
    names = [M.name for M in POWER_MODELS]
    L += ["## Power model error (mean absolute percentage error)", "",
          "Each workload is predicted by a model trained only on the other workloads.", "",
          "| left-out workload | mean power (W) | " + " | ".join(names) + " |",
          "|---|---:|" + "---:|" * len(names)]
    for _, r in acc.iterrows():
        L.append(f"| {r.workload} | {r.mean_w:.1f} | " + " | ".join(f"{r[n]:.1f}%" for n in names) + " |")
    L.append("| **average** | | " + " | ".join(f"**{acc[n].mean():.1f}%**" for n in names) + " |")
    L.append("| **median** | | " + " | ".join(f"**{acc[n].median():.1f}%**" for n in names) + " |")
    L.append("| random split (programs seen in training) | | " + " | ".join(f"{seen[n]:.1f}%" for n in names) + " |")

    models = train_per_workload(d)
    f_err, n_err = speed_accuracy(d, models)
    L += ["", "## Performance model", "",
          f"Error in predicted run time at a different frequency, on unseen workloads: "
          f"**{f_err:.1f}%** (assuming time scales with 1/f: {n_err:.1f}%).", ""]

    all_traces = {}
    for goal, title in (("limit", f"Lowest energy with at most {SLOWDOWN:.0%} slowdown"),
                        ("edp", "Lowest energy-delay product (EDP)")):
        r, traces = dvfs(d, models, goal)
        all_traces[goal] = traces
        r.to_csv(os.path.join(a.out, f"dvfs_{goal}.csv"), index=False, float_format="%.3f")
        m = r.mean(numeric_only=True)
        L += [f"## DVFS: {title}", "",
              f"Compared with always running at {FMAX} GHz, averaged over the workloads. The oracle "
              "knows the true time and power of the next slice at every frequency.", "",
              "| policy | energy saved | slowdown | EDP gain | energy saved incl. DRAM |",
              "|---|---:|---:|---:|---:|"]
        for key, label in POLICIES.items():
            L.append(f"| {label} | {m[key + '_energy']:.1f}% | {m[key + '_slowdown']:.1f}% | "
                     f"{m[key + '_edp']:.1f}% | {m[key + '_energy_with_dram']:.1f}% |")
        L += ["", "Per workload, Random Forest governor against the oracle:", "",
              "| workload | energy saved | slowdown | EDP gain | oracle energy saved | oracle slowdown | oracle EDP gain |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for _, x in r.iterrows():
            L.append(f"| {x.workload} | {x.forest_energy:.1f}% | {x.forest_slowdown:.1f}% | {x.forest_edp:.1f}% | "
                     f"{x.oracle_energy:.1f}% | {x.oracle_slowdown:.1f}% | {x.oracle_edp:.1f}% |")
        L.append("")

    # which inputs the forest relies on
    pm = ForestPower().fit(d)
    top = sorted(zip(pm.m.feature_importances_, FEATURE_NAMES), reverse=True)[:8]
    L += ["## What the power model looks at", "", "| input | importance |", "|---|---:|"]
    L += [f"| {n} | {v:.2f} |" for v, n in top]

    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))

    import plots
    plots.draw(a.out, d, preds, all_traces)


if __name__ == "__main__":
    main()
