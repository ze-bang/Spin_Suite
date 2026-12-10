#!/usr/bin/env bash
# The worked example at laptop size (README.md in this folder): the square-lattice Heisenberg model on a cylinder of
# 3 x 4 = 12 sites. Plan, run, compare, figure; a few minutes on one laptop core.
#
#   SPIN_SUITE_PROFILE=~/my-profile.toml ./run_small.sh [OUT_DIR]      (default OUT_DIR: ./out)
#
# CODES (default qmc_suite,dmrg_suite) picks the codes asked; the exact answer comes from the suite's own reference
# exact diagonalization (--reference), which needs nothing beyond the suite itself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(mkdir -p "${1:-$HERE/out}" && cd "${1:-$HERE/out}" && pwd)
CODES=${CODES:-qmc_suite,dmrg_suite}
MODEL=$HERE/model.json

echo "== 1. plan: which methods can do each task on this model, and why the others cannot"
spin-suite plan "$MODEL" --task all --codes "$CODES" --json "$OUT/plan.json"

echo "== 2a. run: the ground state (energy per site; S^zz(q) at the Neel wavevector and at q = 0)"
spin-suite run "$MODEL" --codes "$CODES" --reference --out "$OUT/ground_state" \
  --task ground_state \
  --params '{"observables": ["energy", "structure_factor"], "wavevectors": [[0.5, 0.5], [0.0, 0.0]]}' \
  --option qmc_suite.ground_engine=qmc-gsse --option qmc_suite.seeds=16

echo "== 2b. run: thermodynamics (energy and heat capacity per site at four temperatures), quantum Monte Carlo only"
spin-suite run "$MODEL" --codes qmc_suite --reference --out "$OUT/thermodynamics" \
  --task thermodynamics \
  --params '{"observables": ["energy", "heat_capacity"], "temperatures": [0.5, 1.0, 2.0, 4.0]}' \
  --option qmc_suite.seeds=16

echo "== 3. compare: every method against the exact answer; table and figure"
spin-suite compare "$OUT"/ground_state/*.h5 "$OUT"/thermodynamics/*.h5 --model "$MODEL" --out "$OUT/compare"
echo "table: $OUT/compare.csv   figure: $OUT/compare.png"
