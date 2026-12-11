"""Figures for the results folder."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from vf_points import VF          # noqa: E402

BLUE, ORANGE, GREY = "#2f7fb5", "#e0883a", "#8b8f98"


def finish(fig, path):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def draw(out, d, preds, traces):
    # predicted against true power, every prediction made for an unseen workload
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    top = d.power_w.max() * 1.08
    for ax, name in zip(axes, ["Linear regression", "Random Forest"]):
        ax.scatter(d.power_w, preds[name], s=6, alpha=0.35, color=BLUE, linewidths=0)
        ax.plot([0, top], [0, top], color="black", lw=1, ls="--")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("McPAT power (W)")
        ax.set_xlim(0, top)
        ax.set_ylim(min(0, preds[name].min()), top)
    axes[0].set_ylabel("predicted for an unseen workload (W)")
    finish(fig, os.path.join(out, "power_model.png"))

    # DVFS result per workload
    r = pd.read_csv(os.path.join(out, "dvfs_limit.csv"))
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    x = np.arange(len(r))
    a.bar(x - 0.2, r.forest_energy, 0.4, label="Random Forest governor", color=BLUE)
    a.bar(x + 0.2, r.oracle_energy, 0.4, label="oracle", color=GREY)
    a.set_ylabel("energy saved (%)")
    a.legend(frameon=False, fontsize=9)
    b.bar(x - 0.2, r.forest_slowdown, 0.4, color=BLUE)
    b.bar(x + 0.2, r.oracle_slowdown, 0.4, color=GREY)
    b.axhline(10, color="black", lw=1, ls="--")
    b.set_ylabel("slowdown (%)")
    b.set_xticks(x)
    b.set_xticklabels(r.workload, rotation=35, ha="right", fontsize=9)
    finish(fig, os.path.join(out, "dvfs.png"))

    # the governor following a program that changes phase
    w = "phase_int_mem"
    picks, oracle = traces["edp"][w]
    freqs = np.array(sorted(VF))
    top = d[(d.workload == w) & (d.freq_ghz == freqs[-1])].sort_values("slice")
    s = np.arange(len(picks))
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
    a.step(s, top.ipc.to_numpy()[:len(s)], where="mid", color=ORANGE)
    a.set_ylabel(f"IPC at {freqs[-1]} GHz")
    b.step(s, freqs[picks], where="mid", color=BLUE, label="governor", lw=2)
    b.step(s, freqs[oracle], where="mid", color="black", label="oracle", lw=1, ls="--")
    b.set_ylabel("chosen GHz")
    b.set_xlabel(f"slice of {w} (1 M instructions)")
    b.legend(frameon=False, fontsize=9)
    finish(fig, os.path.join(out, "trace.png"))
