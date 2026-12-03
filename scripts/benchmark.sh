#!/usr/bin/env bash
# Run every world for the given seeds (default: 1 2) and write results/summary.md.
#   scripts/benchmark.sh [seed ...]
# WORLDS="intel fr079" scripts/benchmark.sh 1   runs a subset of worlds.
set -uo pipefail
cd "$(dirname "$0")/.."
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(1 2)
read -ra WORLD_LIST <<< "${WORLDS:-apartment office warehouse rooms intel fr079}"
for world in "${WORLD_LIST[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "=== ${world} seed ${seed} ($(date +%T))"
    scripts/run_mission.sh "$world" "$seed" | grep -E "coverage|distance_to_home|elapsed_s|success" | tr '\n' ' '
    echo
  done
done
python3 scripts/summarize.py results > results/summary.md
cat results/summary.md
