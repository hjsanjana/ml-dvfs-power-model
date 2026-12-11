# ML-guided power modelling and DVFS

[![ci](https://github.com/hjsanjana/ml-dvfs-power-model/actions/workflows/ci.yml/badge.svg)](https://github.com/hjsanjana/ml-dvfs-power-model/actions/workflows/ci.yml)

Can a processor choose its own clock speed using only its performance counters?
This project simulates 16 programs with [SniperSim](https://snipersim.org) and
[McPAT](https://github.com/HewlettPackard/mcpat), trains a Random Forest to
predict power and run time, and uses those predictions to drive dynamic voltage
and frequency scaling (DVFS).

**Headline results**, all on programs the models never saw in training:

| | |
|---|---|
| Power prediction error | Random Forest **6.6%**, linear regression **3.8%** |
| Run-time prediction error at another clock speed | **1.3%** (assuming time ∝ 1/f gives 8.5%) |
| Energy saved with a 10% slowdown limit | **9.6%** at 4.3% actual slowdown (oracle: 9.9%) |
| Energy-delay product improvement | **12.1%** (oracle: 15.4%) |

## How it works

```mermaid
flowchart LR
    W[16 workloads<br/>work.c] --> S[SniperSim<br/>5 clock speeds]
    S -->|counters per<br/>1 M instructions| D[(2,717 samples)]
    S --> M[McPAT] -->|power| D
    D --> P[Power model<br/>Random Forest]
    D --> T[Speed model<br/>Random Forest]
    P --> G[Governor]
    T --> G
    G -->|next clock speed| R[Replay against<br/>measured time and energy]
```

1. **Simulate.** Each program runs at five voltage/frequency points on a model of
   an Intel Nehalem core (45 nm). Every million instructions, Sniper's counters
   and McPAT's power estimate become one sample.

   | GHz | 1.2 | 1.6 | 2.0 | 2.4 | 2.66 |
   |---|---|---|---|---|---|
   | Volts | 0.85 | 0.95 | 1.05 | 1.15 | 1.20 |

2. **Model.** The inputs are things a real chip can count: IPC, instruction mix,
   branch and cache misses, DRAM accesses, plus the frequency and voltage.
3. **Govern.** After each slice, the governor predicts the run time and power of
   the next one at all five speeds and picks one. It only sees the past.
4. **Score.** Because every slice was simulated at every speed, the true time and
   energy of any sequence of choices can be added up, including 2 µs for each
   speed change.

## Power model

Every number comes from leaving one program out, training on the other 15, and
predicting the one left out.

![predicted against McPAT power](results/power_model.png)

| model | average error | median error | error on a random split |
|---|---:|---:|---:|
| Linear regression | 3.8% | 2.1% | 0.6% |
| Random Forest | 6.6% | 5.3% | 0.2% |

**The simpler model generalises better.** On a random split, where every program
has been seen, the forest looks almost perfect (0.2%). On a new program it is
worse than linear regression. A forest can only interpolate between programs it
knows, while McPAT's power is close to a sum of activity counts times energy per
event, scaled by V²f, which is exactly the form the linear model has. A random
split would have hidden this.

The forest's worst cases are `crc` (16.4%), `fp_poly` (14.9%) and
`matmul_large` (12.0%): programs unlike anything else in the set.

## DVFS results

### Lowest energy with at most 10% slowdown

Averages over the 16 programs, compared with always running at 2.66 GHz.

| policy | energy saved | slowdown | EDP gain |
|---|---:|---:|---:|
| **Random Forest governor** | **9.6%** | **4.3%** | **6.0%** |
| Linear model governor | 9.6% | 4.3% | 6.0% |
| Oracle (knows the next slice) | 9.9% | 3.3% | 7.4% |
| Always 2.4 GHz | 8.3% | 7.9% | 1.0% |
| Always 2.0 GHz | 24.5% | 24.1% | 5.8% |

The governor saves more than a fixed 2.4 GHz with about half the slowdown,
because it slows down only where that is cheap:

![energy saved and slowdown per program](results/dvfs.png)

- Memory-bound programs (`chase_dram`, `stream`, `lookup`) save 27–30%: the
  processor is waiting for DRAM, so a slower clock costs little.
- Compute-bound programs (`int_mix`, `branchy`, `divide`) stay at full speed.
  The next step down, 2.4 GHz, is already 10.8% slower.
- It broke the limit once: `chase_l3` ran 10.2% slower.

### Lowest energy-delay product

| policy | energy saved | slowdown | EDP gain |
|---|---:|---:|---:|
| **Random Forest governor** | **20.8%** | **14.1%** | **12.1%** |
| Linear model governor | 19.4% | 12.1% | 12.3% |
| Oracle | 22.2% | 12.9% | 15.4% |
| Always 2.4 GHz | 8.3% | 7.9% | 1.0% |
| Always 2.0 GHz | 24.5% | 24.1% | 5.8% |

Here is the governor following a program that alternates between arithmetic and
pointer chasing:

![chosen frequency follows program phase](results/trace.png)

It trails the oracle by one slice, because it can only react to what has already
happened. On this program that lag costs it: 32% EDP gain against the oracle's
49%. It also gets some programs wrong: `fp_poly` loses 5% EDP where staying at
full speed was right.

The two governors end up nearly equal although their power errors differ.
Choosing a speed depends mostly on how run time changes, and both use the same
speed model.

Full per-program tables are in [`results/summary.md`](results/summary.md).

## Running it

The models and DVFS evaluation run from the committed data in a few minutes, with
no simulator needed:

```bash
pip install -r requirements.txt
```

```bash
python scripts/evaluate.py --data data --out results
```

```bash
python -m unittest tests/test_governor.py
```

To regenerate the data (Linux x86-64; the package list is in
[`ci.yml`](.github/workflows/ci.yml)):

```bash
scripts/build_sniper.sh ~/sniper
```

```bash
make -C workloads
```

```bash
for f in 1.2 1.6 2.0 2.4 2.66; do python3 scripts/collect.py --freq $f --sniper ~/sniper --out data/f$f.csv; done
```

CI does all of this on every code change: it builds Sniper, simulates all 80
program and speed combinations, checks the result against the committed data, and
reruns the evaluation.

A fresh simulation is not bit-identical: in one CI run it matched the committed
data within 0.15%, and retraining on it moved the Random Forest's error from 6.6%
to 6.8% and the energy saved under the slowdown limit from 9.6% to 9.2%. Read the
headline figures as good to about half a point.

## Checks, and one trap

- A program must print the same result at every clock speed.
- `int_mix` does identical work in every slice, so McPAT must report identical
  power for each; the run fails otherwise.
- Training stops if an operating point or slice is missing.

The second check exists because of a real problem. Sniper by default runs a
version of McPAT that caches intermediate results on disk. When several copies ran
at once it sometimes crashed, and sometimes silently returned wrong values:
identical slices read anywhere from 12 W to 45 W. This project calls the uncached
binary instead ([`mcpat_plain.py`](scripts/mcpat_plain.py)).

## Layout

```
workloads/   16 kernels in one C file
scripts/     data collection, models, governor, plots
data/        one CSV per clock speed, from the simulator
results/     tables and figures
tests/       tests of the governor's decision and accounting logic
```

## Limitations

- "Power" is McPAT's estimate for a simulated chip, not a measurement. The models
  learn McPAT, including its simplifications.
- The workloads are small synthetic kernels, chosen to differ from each other.
  With 16 of them, one unusual program moves the averages noticeably.
- DVFS is replayed from separate fixed-speed runs, not switched live inside the
  simulator. Cache state carried across a speed change is ignored.
- One core, and one clock for the core and all caches. DRAM does not scale.
- The headline energy figures are for the processor only. Counting DRAM, whose
  power barely changes with CPU speed, the savings fall to 4.3% (slowdown-limit
  policy) and 8.7% (EDP policy).

## License

MIT
