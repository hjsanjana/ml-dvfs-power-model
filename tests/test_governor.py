"""Checks of the DVFS decision and replay logic on hand-made numbers."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from evaluate import FREQS, SWITCH_S, choose, replay  # noqa: E402


class Choose(unittest.TestCase):
    def test_compute_bound_stays_fast_under_a_slowdown_limit(self):
        time = np.array([FREQS[-1] / f for f in FREQS])       # time scales with 1/f
        power = np.array([4.0, 6.0, 9.0, 14.0, 18.0])
        self.assertEqual(FREQS[choose(time, power, "limit")], 2.66)   # 2.4 GHz is 10.8% slower

    def test_memory_bound_drops_to_the_slowest(self):
        time = np.array([1.05, 1.04, 1.02, 1.01, 1.00])
        power = np.array([4.0, 6.0, 9.0, 14.0, 18.0])
        self.assertEqual(choose(time, power, "limit"), 0)
        self.assertEqual(choose(time, power, "edp"), 0)

    def test_limit_picks_lowest_energy_among_allowed(self):
        time = np.array([1.50, 1.30, 1.09, 1.05, 1.00])
        power = np.array([1.0, 2.0, 5.0, 8.0, 10.0])
        self.assertEqual(choose(time, power, "limit"), 2)


class Replay(unittest.TestCase):
    def cube(self):
        n, k = 3, len(FREQS)
        return {"n": n, "time_s": np.ones((n, k)), "power_w": np.full((n, k), 10.0),
                "p_dram_w": np.full((n, k), 2.0)}

    def test_totals_without_switching(self):
        r = replay(self.cube(), np.zeros(3, dtype=int))
        self.assertEqual((r["time_s"], r["energy_j"], r["dram_j"], r["switches"]), (3.0, 30.0, 6.0, 0))

    def test_each_switch_costs_time_and_energy(self):
        r = replay(self.cube(), np.array([0, 1, 0]))
        self.assertEqual(r["switches"], 2)
        self.assertAlmostEqual(r["time_s"], 3 + 2 * SWITCH_S)
        self.assertAlmostEqual(r["energy_j"], 30 + 2 * SWITCH_S * 10)


if __name__ == "__main__":
    unittest.main()
