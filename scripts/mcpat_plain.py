#!/usr/bin/env python3
"""Sniper's mcpat.py, but calling the plain McPAT binary.

By default Sniper uses `mcpat-1.0.cache`, which saves circuit-level results on
disk and reuses them. While building this project that cache crashed when
several runs wrote to it, and also returned wrong numbers without any error:
slices with identical activity got anywhere from 12 W to 45 W. The plain binary
keeps no state.

    mcpat_plain.py <sniper dir> <results dir> <from mark> <to mark> <output prefix>
"""
import os
import sys

sniper, results, begin, end, out = sys.argv[1:]
sys.path.insert(0, os.path.join(sniper, "tools"))
import mcpat  # noqa: E402

mcpat.mcpat_bin = lambda: os.path.join(mcpat.mcpat_path(), "mcpat-1.0")
mcpat.main(jobid=0, resultsdir=results, outputfile=out, powertype="total",
           no_graph=True, print_stack=False, partial=[begin, end])
