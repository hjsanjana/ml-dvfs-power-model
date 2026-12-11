"""The voltage/frequency operating points of the core (45 nm).

The core, L1 and L2 scale together. The L3, memory controller and DRAM stay at
2.66 GHz / 1.2 V, as on a chip with a separate uncore clock.
"""
VF = {1.2: 0.85, 1.6: 0.95, 2.0: 1.05, 2.4: 1.15, 2.66: 1.20}
UNCORE_GHZ, UNCORE_V = 2.66, 1.20
