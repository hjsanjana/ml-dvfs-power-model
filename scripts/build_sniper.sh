#!/bin/sh
# Fetch and build the pinned Sniper release (it downloads SDE and McPAT itself).
#   scripts/build_sniper.sh <dir>
set -eu
DIR=$1
SHA=7500506e593f316f751d52008679a0eefec534d7
git init -q "$DIR"
git -C "$DIR" fetch -q --depth 1 https://github.com/snipersim/snipersim.git "$SHA"
git -C "$DIR" checkout -q FETCH_HEAD
make -C "$DIR" -j"$(nproc)" RISCV=OFF
