"""The voltage/frequency operating points (45 nm).

The whole processor chip (core and all three cache levels) shares one clock and
one supply voltage. DRAM does not scale: its latency is fixed in nanoseconds.
"""
VF = {1.2: 0.85, 1.6: 0.95, 2.0: 1.05, 2.4: 1.15, 2.66: 1.20}
