#!/usr/bin/env bash
# Run one explore-and-return mission in a fresh Docker container.
#   scripts/run_mission.sh <world> [seed] [time_limit_s]
# The default time limit is 900 s, longer for the large real-building worlds.
# MEM_LIMIT=3g caps the container's memory (default: no cap).
# Results land in results/<world>_seed<seed>/ (report.yaml, coverage.png,
# exploration.gif, slam_map.*), the full log in results/<world>_seed<seed>.log.
# If the stack has not started exploring within STARTUP_TIMEOUT seconds
# (rare DDS/lifecycle start-up stalls on loaded machines), the run is retried once.
set -uo pipefail
cd "$(dirname "$0")/.."
WORLD=${1:-apartment}
SEED=${2:-1}
case "$WORLD" in
  intel|fr079) DEFAULT_LIMIT=1800 ;;
  *) DEFAULT_LIMIT=900 ;;
esac
LIMIT=${3:-$DEFAULT_LIMIT}
OUT="${WORLD}_seed${SEED}"
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-150}
mkdir -p results

attempt() {
  local name="fe_${OUT}"
  docker rm -f "$name" > /dev/null 2>&1
  # Earlier runs may have left root-owned files; delete them from inside a container.
  docker run --rm -v "$PWD/results:/ws/results" frontier-exploration:latest \
    rm -rf "/ws/results/${OUT}" > /dev/null 2>&1
  docker run --rm --name "$name" --device /dev/dri ${MEM_LIMIT:+--memory="$MEM_LIMIT" --memory-swap="$MEM_LIMIT"} \
    -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}" \
    -v "$PWD/src:/ws/src" -v "$PWD/results:/ws/results" \
    frontier-exploration:latest bash -c "
      cd /ws && colcon build --symlink-install > /dev/null && source install/setup.bash &&
      ros2 launch exploration_bringup explore.launch.py \
        world:=${WORLD} seed:=${SEED} time_limit_s:=${LIMIT} results_dir:=/ws/results/${OUT}
      status=\$?
      # Hand the results back to the host user (the container runs as root).
      chown -R $(id -u):$(id -g) /ws/results/${OUT} 2>/dev/null
      exit \$status" \
    > "results/${OUT}.log" 2>&1 &
  local pid=$!
  local waited=0
  until grep -q "exploring" "results/${OUT}.log" 2>/dev/null; do
    sleep 5; waited=$((waited + 5))
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    if [ "$waited" -ge "$STARTUP_TIMEOUT" ]; then
      echo "start-up stalled after ${waited}s" >&2
      docker rm -f "$name" > /dev/null 2>&1; wait "$pid"; return 1
    fi
  done
  wait "$pid"
  [ -f "results/${OUT}/report.yaml" ]
}

attempt || { echo "retrying ${OUT}" >&2; attempt; } || { echo "no report for ${OUT}" >&2; exit 1; }
echo "--- results/${OUT}/report.yaml"
cat "results/${OUT}/report.yaml"
