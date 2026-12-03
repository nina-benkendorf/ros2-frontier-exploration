#!/usr/bin/env bash
# Rebuild occupancy maps of real buildings from public laser logs.
#   scripts/build_real_maps.sh [intel] [fr079]
#
# 1. downloads the raw CARMEN logs from the Freiburg SLAM benchmark page
#    (data from Radish, CC BY: see docs/DATA_SOURCES.md) into data/
# 2. builds the map with one of two mappers (override with MAPPER=slam|posegraph):
#    - posegraph (default for intel): offline pose graph from odometry plus the
#      benchmark's .relations file, see realmaps/posegraph.py. Deterministic and
#      independent of CPU speed; used for Intel, where slam_toolbox gave no
#      consistent map with the settings tried.
#    - slam (default for fr079): converts the log to a ROS 2 bag and replays it
#      through slam_toolbox
# 3. saves the map to src/exploration_sim/real_maps/<name>_slam.{pgm,yaml}
#
# Afterwards run the world generator to turn the SLAM maps into Gazebo worlds:
#   PYTHONPATH=src/exploration_sim python -m exploration_sim.worldgen --out src/exploration_sim
set -euo pipefail
cd "$(dirname "$0")/.."
BASE_URL=http://ais.informatik.uni-freiburg.de/slamevaluation/datasets
RATE=${RATE:-3}
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=(intel fr079)
mkdir -p data src/exploration_sim/real_maps

for name in "${NAMES[@]}"; do
  [ -s "data/${name}.clf" ] || curl -fL -o "data/${name}.clf" "${BASE_URL}/${name}.clf"
  mapper=${MAPPER:-$([ "$name" = intel ] && echo posegraph || echo slam)}
  if [ "$mapper" = posegraph ]; then
    [ -s "data/${name}.relations" ] || curl -fL -o "data/${name}.relations" "${BASE_URL}/${name}.relations"
    echo "=== mapping ${name} (offline pose graph)"
    docker run --rm --name "fe_map_${name}" --user "$(id -u):$(id -g)" \
      -v "$PWD/src:/ws/src" -v "$PWD/data:/data" -v "$PWD/src/exploration_sim/real_maps:/out" \
      -e PYTHONPATH=/ws/src/exploration_sim frontier-exploration:latest \
      python3 -m exploration_sim.realmaps.posegraph "/data/${name}.clf" "/data/${name}.relations" "/out/${name}_slam"
    continue
  fi
  echo "=== mapping ${name} (replay rate ${RATE}x)"
  docker run --rm --name "fe_map_${name}" \
    -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}" \
    -v "$PWD/src:/ws/src" -v "$PWD/data:/data" -v "$PWD/src/exploration_sim/real_maps:/out" \
    frontier-exploration:latest bash -c "
      set -e
      cd /ws && colcon build --symlink-install --packages-select exploration_sim > /dev/null && source install/setup.bash
      rm -rf /tmp/bag && python3 -m exploration_sim.realmaps.log_to_bag /data/${name}.clf /tmp/bag
      ros2 run slam_toolbox sync_slam_toolbox_node --ros-args \
        --params-file /ws/src/exploration_sim/config/log_mapping.yaml > /tmp/slam.log 2>&1 &
      sleep 3
      ros2 lifecycle set /slam_toolbox configure && ros2 lifecycle set /slam_toolbox activate
      ros2 bag play /tmp/bag --clock 50 -r ${RATE} > /tmp/play.log 2>&1
      # let the sync node drain its queue and publish the final map
      sleep 30
      ros2 run nav2_map_server map_saver_cli -f /out/${name}_slam --ros-args -p save_map_timeout:=20.0
      cp /tmp/slam.log /data/${name}_slam.log
      chown $(id -u):$(id -g) /out/${name}_slam.* /data/${name}_slam.log
    "
done
ls -l src/exploration_sim/real_maps
