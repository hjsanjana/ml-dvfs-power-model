2717 slices of 1 M instructions, 16 workloads, 5 operating points. Chip power ranges from 2.11 W to 21.16 W.

## Power model error (mean absolute percentage error)

Each workload is predicted by a model trained only on the other workloads.

| left-out workload | mean power (W) | Linear regression | Random Forest |
|---|---:|---:|---:|
| int_mix | 11.3 | 0.5% | 4.0% |
| fp_poly | 9.6 | 2.2% | 14.9% |
| divide | 5.1 | 2.2% | 10.7% |
| branchy | 7.8 | 0.4% | 7.4% |
| chase_l2 | 5.3 | 11.9% | 4.4% |
| chase_l3 | 4.8 | 1.2% | 6.1% |
| chase_dram | 4.6 | 0.8% | 0.6% |
| stream | 7.6 | 3.5% | 7.1% |
| lookup | 6.6 | 0.4% | 1.9% |
| crc | 9.8 | 9.6% | 16.4% |
| matmul_small | 12.9 | 2.0% | 7.1% |
| matmul_large | 12.3 | 8.0% | 12.0% |
| sort | 12.1 | 11.3% | 3.9% |
| phase_int_mem | 8.7 | 0.6% | 2.7% |
| phase_fp_stream | 8.7 | 5.4% | 3.3% |
| phase_branch_lookup | 7.0 | 0.4% | 3.7% |
| **average** | | **3.8%** | **6.6%** |
| **median** | | **2.1%** | **5.3%** |
| random split (programs seen in training) | | 0.6% | 0.2% |

## Performance model

Error in predicted run time at a different frequency, on unseen workloads: **1.3%** (assuming time scales with 1/f: 8.5%).

## DVFS: Lowest energy with at most 10% slowdown

Compared with always running at 2.66 GHz, averaged over the workloads. The oracle knows the true time and power of the next slice at every frequency.

| policy | energy saved | slowdown | EDP gain | energy saved incl. DRAM |
|---|---:|---:|---:|---:|
| Random Forest governor | 9.6% | 4.3% | 6.0% | 4.3% |
| Linear model governor | 9.6% | 4.3% | 6.0% | 4.3% |
| Oracle | 9.9% | 3.3% | 7.4% | 4.8% |
| Always 2.4 GHz | 8.3% | 7.9% | 1.0% | 3.5% |
| Always 2.0 GHz | 24.5% | 24.1% | 5.8% | 10.3% |

Per workload, Random Forest governor against the oracle:

| workload | energy saved | slowdown | EDP gain | oracle energy saved | oracle slowdown | oracle EDP gain |
|---|---:|---:|---:|---:|---:|---:|
| int_mix | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| fp_poly | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| divide | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| branchy | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| chase_l2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| chase_l3 | 5.5% | 10.2% | -4.2% | 0.0% | 0.0% | 0.0% |
| chase_dram | 27.3% | 6.6% | 22.5% | 34.1% | 8.2% | 28.7% |
| stream | 28.2% | 9.7% | 21.3% | 14.4% | 3.4% | 11.5% |
| lookup | 29.9% | 9.2% | 23.4% | 30.4% | 9.3% | 23.9% |
| crc | 4.1% | 5.7% | -1.3% | 4.2% | 5.7% | -1.3% |
| matmul_small | 1.4% | 2.3% | -0.8% | 1.5% | 2.2% | -0.7% |
| matmul_large | 6.8% | 9.6% | -2.1% | 1.1% | 1.0% | 0.1% |
| sort | 0.0% | 0.0% | 0.0% | 0.9% | 1.9% | -1.0% |
| phase_int_mem | 22.2% | 5.7% | 17.8% | 33.0% | 8.1% | 27.6% |
| phase_fp_stream | 6.5% | 2.6% | 4.1% | 16.9% | 4.7% | 13.0% |
| phase_branch_lookup | 21.9% | 8.0% | 15.6% | 22.0% | 7.5% | 16.2% |

## DVFS: Lowest energy-delay product (EDP)

Compared with always running at 2.66 GHz, averaged over the workloads. The oracle knows the true time and power of the next slice at every frequency.

| policy | energy saved | slowdown | EDP gain | energy saved incl. DRAM |
|---|---:|---:|---:|---:|
| Random Forest governor | 20.8% | 14.1% | 12.1% | 8.7% |
| Linear model governor | 19.4% | 12.1% | 12.3% | 8.0% |
| Oracle | 22.2% | 12.9% | 15.4% | 9.5% |
| Always 2.4 GHz | 8.3% | 7.9% | 1.0% | 3.5% |
| Always 2.0 GHz | 24.5% | 24.1% | 5.8% | 10.3% |

Per workload, Random Forest governor against the oracle:

| workload | energy saved | slowdown | EDP gain | oracle energy saved | oracle slowdown | oracle EDP gain |
|---|---:|---:|---:|---:|---:|---:|
| int_mix | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| fp_poly | 20.2% | 31.8% | -5.1% | 0.0% | 0.0% | 0.0% |
| divide | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| branchy | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| chase_l2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| chase_l3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| chase_dram | 49.7% | 23.5% | 38.0% | 62.2% | 29.3% | 51.1% |
| stream | 57.9% | 18.7% | 50.0% | 59.8% | 19.4% | 52.0% |
| lookup | 56.3% | 34.2% | 41.4% | 57.3% | 34.8% | 42.5% |
| crc | 12.6% | 17.3% | -2.5% | 0.0% | 0.0% | 0.0% |
| matmul_small | 4.9% | 7.9% | -2.6% | 0.0% | 0.0% | 0.0% |
| matmul_large | 5.3% | 9.3% | -3.5% | 6.4% | 11.0% | -3.9% |
| sort | 0.0% | 0.0% | 0.0% | 23.5% | 28.8% | 1.5% |
| phase_int_mem | 44.8% | 22.9% | 32.2% | 60.2% | 29.0% | 48.7% |
| phase_fp_stream | 37.1% | 27.0% | 20.2% | 40.6% | 24.3% | 26.1% |
| phase_branch_lookup | 44.0% | 32.8% | 25.6% | 44.7% | 30.2% | 28.0% |

## What the power model looks at

| input | importance |
|---|---:|
| voltage | 0.33 |
| frequency | 0.30 |
| uops per cycle | 0.12 |
| IPC | 0.12 |
| branches per cycle | 0.05 |
| loads per cycle | 0.01 |
| stores per cycle | 0.01 |
| uops per instruction | 0.01 |
