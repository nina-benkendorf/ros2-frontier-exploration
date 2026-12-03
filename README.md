# Frontier Exploration: Autonomous Explore-and-Return for ROS 2

[![CI](https://github.com/nina-benkendorf/ros2-frontier-exploration/actions/workflows/ci.yml/badge.svg)](https://github.com/nina-benkendorf/ros2-frontier-exploration/actions/workflows/ci.yml)

A mobile robot is dropped somewhere inside a building it has never seen. Using
only a 2D lidar and wheel odometry, it has to **map as much of the building as
possible, decide on its own when the map is good enough, and drive back to
where it started**. No human help and no prior floor plan.

This repository is a complete, reproducible ROS 2 Jazzy / Gazebo Harmonic stack for that
mission. It includes generated indoor worlds, two real buildings rebuilt from public
laser logs, a lidar robot, slam_toolbox,
Nav2, an information-gain frontier explorer and a ground-truth referee that scores every
run.

**Results:** 8/8 missions successful in the Gazebo simulation across four worlds, 99.9% mean floor coverage,
≤ 10 cm homing error and zero collisions ([details](#results)).

<p align="center">
  <img src="docs/media/rooms.gif" width="49%" alt="Exploring the rooms world"/>
  <img src="docs/media/office.gif" width="49%" alt="Exploring the office world"/>
</p>
<p align="center"><sub>Green: floor area the robot has observed (scored against ground truth).
Blue: driven path. Star: start and home.</sub></p>

## Implementation Details

**Autonomous exploration and decision-making**
- Frontier-based exploration with **information-gain** viewpoint scoring and a
  utility function that trades expected new area against path cost
  (`U = G·e^(−λd)`, after González-Baños & Latombe).
- Mission **state machine** (`WAITING → EXPLORING → RETURNING → DONE`) with an
  automatic stopping rule (the map is complete when there is no more worthwhile gain)
  and a time-budgeted **return-to-home**. The budget uses the path distance through
  known space, not the straight line, so it holds up in multi-room layouts.
- **Fault tolerance**: stuck detection, a per-location goal blacklist with escalating
  radius and TTL, hysteresis against oscillating between goals, and recovery behaviours.

**SLAM and localization**
- Online 2D **lidar SLAM** with slam_toolbox (graph-based, scan matching, loop
  closure). The robot builds its occupancy grid while it explores.
- Home pose kept in the SLAM `map` frame, so loop closures correct it.
  **Odometry drift** does not affect it. In early tests the odometry origin drifted
  0.3–0.4 m over a 90 m run, enough to miss the 0.3 m docking tolerance.
- **TF2** frame handling throughout (`map → odom → base_link`).

**Motion planning and navigation**
- **Nav2** integration via ROS 2 actions (`NavigateToPose`, `BackUp`), with
  Regulated Pure Pursuit control and costmap-based global planning.
- Two custom **behaviour trees** (BehaviorTree.CPP XML): fail-fast for exploration,
  precise (8 cm goal checker) for docking at home.
- Own graph search: a **Dijkstra** cost field over a sparse grid graph with clearance-aware
  edge costs. It checks reachability before handing a goal to Nav2.

**Occupancy-grid processing (image-processing techniques on maps)**
- Morphological **dilation** and **connected-component labelling** to extract
  frontier clusters.
- **Euclidean distance transforms** for robot-footprint clearance and traversability.
- Vectorised **ray casting** with occlusion to predict what the lidar would see from
  a candidate viewpoint.

**Simulation and evaluation**
- **Gazebo Harmonic** simulation of a differential-drive robot with a GPU-rendered 360°
  lidar and a contact bumper, bridged to ROS 2 with `ros_gz_bridge`.
- **Procedural world generation**: one geometry source produces both the SDF world and
  a pixel-exact **ground-truth map**.
- Ground-truth **referee node** with quantitative metrics (coverage, homing error,
  path length, collisions, success rate). Automated multi-seed **benchmarking** and
  coverage plots and GIFs for every run.

**Real-world data**
- Two real buildings (Intel Research Lab, Freiburg building 079) rebuilt from
  **public robot laser logs** of the Radish / Freiburg SLAM benchmark.
- Parser for **CARMEN** logs, and conversion to **rosbag2** for replaying them through
  slam_toolbox.
- Own **pose-graph optimiser** (sparse Gauss-Newton on SE(2), Huber-weighted) with an
  **odometry correction**: a heading offset per metre driven (2.1° for Intel, 0.9° for
  FR079), fitted to the short-range relations. Without it the optimiser converges to a
  wrong solution on the Intel log.
- Map cleaning into a simulatable floor plan: wall-axis alignment, morphological
  opening and closing to remove noise and window ray fans, hole filling. A greedy
  **box cover** then turns the walls into Gazebo collision geometry that matches the
  ground-truth grid cell for cell.

**Software engineering**
- ROS-independent algorithm core (numpy/scipy) with **pytest** unit tests.
- **Docker** dev and run environment, with headless rendering through EGL.
- **GitHub Actions CI**: unit tests, a `colcon` build and a check that the generated
  worlds are up to date.

### Tech stack

| Area | Tools |
|---|---|
| Middleware | ROS 2 Jazzy (rclpy, actions, services, QoS, launch, TF2), CycloneDDS |
| Autonomy | Nav2, BehaviorTree.CPP, slam_toolbox (Karto/Ceres graph SLAM) |
| Simulation | Gazebo Harmonic, SDF, ros_gz_bridge |
| Algorithms | Python, NumPy, SciPy (`ndimage`, `sparse.csgraph`), Matplotlib |
| Tooling | Docker / Compose, GitHub Actions, pytest, colcon, Bash |

## Architecture

<p align="center">
  <img src="docs/media/architecture.svg" width="100%" alt="System architecture: Gazebo and ros_gz_bridge feed slam_toolbox; the frontier explorer reads the SLAM map and drives Nav2 through actions; a ground-truth evaluator scores the mission"/>
</p>

| Package | Contents |
|---|---|
| [`frontier_explorer`](src/frontier_explorer) | Exploration algorithms (`core/`) and the ROS 2 node with its state machine: `WAITING → EXPLORING → RETURNING → DONE`. |
| [`exploration_sim`](src/exploration_sim) | World generator, generated worlds and ground-truth maps, the `scout` robot model, the bridge config and the mission evaluator. |
| [`exploration_bringup`](src/exploration_bringup) | Top-level launch, Nav2 and slam_toolbox configs, behaviour trees, RViz layout. |

## Quick Start

Requirements: Docker. A GPU is optional; the lidar renders headless through EGL.

```bash
docker compose -f docker/compose.yaml build
scripts/run_mission.sh office 3          # world, seed [, time limit s]
# -> results/office_seed3/{report.yaml, coverage.png, exploration.gif, slam_map.pgm}
```

Benchmark every world over several seeds:

```bash
scripts/benchmark.sh 1 2 3               # writes results/summary.md
```

Watch it live (X11):

```bash
xhost +local:docker
docker compose -f docker/compose.yaml up -d
docker exec -it frontier_exploration bash
ros2 launch exploration_bringup explore.launch.py world:=rooms seed:=2 rviz:=true gui:=true
```

Run the algorithm tests without ROS:

```bash
pip install numpy scipy matplotlib pyyaml pytest pillow
PYTHONPATH=src/frontier_explorer:src/exploration_sim pytest src/*/test
```

### Launch arguments

| Argument | Default | Meaning |
|---|---|---|
| `world` | `apartment` | `apartment`, `office`, `warehouse`, `rooms`, `intel`, `fr079` |
| `seed` | `1` | Deterministic spawn pose (different seeds give different start rooms) |
| `time_limit_s` | `900` | Simulated-time budget. The explorer plans its return against it. `scripts/run_mission.sh` uses 1800 s for `intel` and `fr079`. |
| `sim_rate` | `250` | Physics updates/s; 250 is real time, higher runs faster if the CPU allows |
| `results_dir` | `/ws/results/<world>_seed<seed>_<stamp>` | Where the report is written |
| `rviz`, `gui` | `false` | RViz and Gazebo client |

## Worlds

The worlds are generated by [`worldgen.py`](src/exploration_sim/exploration_sim/worldgen.py)
from wall rectangles. The same geometry produces the Gazebo SDF and the ground-truth map,
so the scoring is exact. Generation is deterministic, and CI checks that the committed
worlds match the generator.

| World | Size | Character |
|---|---|---|
| `apartment` | 11 × 8 m | BSP rooms, furniture |
| `office` | 20 × 11 m | Long corridor, 10 offices, desks |
| `warehouse` | 18 × 13 m | Open hall, shelving aisles, side office |
| `rooms` | 15 × 13 m | Deep BSP: many small rooms and dead ends |

```bash
python -m exploration_sim.worldgen --out src/exploration_sim   # regenerate
```

### Real Buildings

Two worlds are rebuilt from laser logs that real robots recorded in real buildings. They
are much larger than the generated worlds and have the clutter, odd angles and
irregular rooms that generated floor plans lack.

| World | Size | Building |
|---|---|---|
| `intel` | 31 × 31 m | Intel Research Lab, Seattle: ring corridor around a central block, many small offices |
| `fr079` | 42 × 17 m | Building 079, University of Freiburg: one long corridor with offices on both sides |

[`scripts/build_real_maps.sh`](scripts/build_real_maps.sh) produces them in three steps:

1. Download the raw CARMEN log (`.clf`: laser scans plus wheel odometry) and the
   benchmark's `.relations` file.
2. Build an occupancy map and save it to [`real_maps/`](src/exploration_sim/real_maps):
   - [`posegraph.py`](src/exploration_sim/exploration_sim/realmaps/posegraph.py)
     corrects the odometry's heading drift and optimises a pose graph over the
     benchmark's hand-checked scan relations: 2,984 for Intel (1,210 of them loop
     closures, between scans more than a minute apart) and 1,685 for FR079 (577 loop
     closures). The result is deterministic and takes less than a minute per building.
   - The alternative, `MAPPER=slam`, converts the log to a ROS 2 bag
     ([`log_to_bag.py`](src/exploration_sim/exploration_sim/realmaps/log_to_bag.py), with
     `/scan` and the `odom → base_link → laser` transforms) and replays it through
     slam_toolbox. With the settings tried here it gave no consistent map of either
     building (Intel: doubled corridor and misplaced rooms; FR079: bent corridors).
3. The world generator cleans the map into a closed floor plan
   ([`import_map.py`](src/exploration_sim/exploration_sim/realmaps/import_map.py)) and
   writes the Gazebo world and the ground-truth map from it, just as for the generated
   worlds.

```bash
scripts/build_real_maps.sh intel fr079                         # steps 1–2, needs Docker
python -m exploration_sim.worldgen --out src/exploration_sim   # step 3
```

The raw data comes from [Radish](http://radish.sourceforge.net/) via the
[Freiburg SLAM benchmark](http://ais.informatik.uni-freiburg.de/slamevaluation/datasets.php)
and is licensed CC BY. The derived maps and worlds are shared under the same terms. See
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for the full attribution.

## The Explorer's Decision Making

Each planning cycle (1 Hz) the explorer does the following:

1. **Frontiers.** It finds free cells with an unknown 4-neighbour and groups them into
   8-connected clusters, so a frontier bending round a corner stays one target. Clusters
   shorter than 0.3 m are dropped as scan speckle.
2. **Reachability.** It runs Dijkstra from the robot over cells where the footprint fits.
   Edge costs grow near walls, mimicking the inflated costmap Nav2 will plan on.
3. **Viewpoints.** For each cluster it samples up to six reachable cells next to the
   frontier and ray-casts 72 beams (4 m) to count the unknown cells each would reveal. The
   best viewpoint represents the cluster.
4. **Utility.** It ranks clusters by `gain · exp(−0.15 · path_cost) · heading_bonus`.
   Blacklisted and trivially close candidates are skipped.
5. **Commitment.** The current goal is kept unless a rival is 40% better (hysteresis).
   It is dropped immediately when its frontier disappears, i.e. when the area was already
   seen on the way.
6. **Termination.** It starts the return when no candidate is worth more than 0.4 m² of
   new area (three cycles in a row), or when
   `remaining_time ≤ 1.5 · path_home / v_nominal + reserve`.

Returning home uses the precise behaviour tree, and the explorer retries with a back-up
manoeuvre on failure. "Home" is the start pose in the SLAM `map` frame, and the 15 cm
arrival check uses the SLAM-corrected pose. Once within that distance, the explorer calls
`/mission/complete`.

> **Lessons from debugging.** Early runs failed for two reasons:
> 1. Regulated Pure Pursuit switches to "rotate to goal heading" whenever its carrot is
>    closer than the goal checker's xy tolerance. With `min_lookahead_dist` below that
>    tolerance, the robot spun in place forever. The config documents this.
> 2. Treating the odometry origin as home looks right, because odometry starts at the
>    spawn point. But odometry drifts, so the robot reported 5 cm from home while really
>    being 40 cm away.

## Results

Every world was run with two spawn seeds (900 s budget, real-time physics, CycloneDDS),
on a 4-core laptop with 8 GB of RAM:

```bash
scripts/benchmark.sh 1 2
```

| World | Seed | Coverage | Home error [m] | Time [s] | Path [m] | Collisions | Success |
|---|---|---|---|---|---|---|---|
| apartment | 1 | 99.9% | 0.09 | 147 | 39.7 | 0 | yes |
| apartment | 2 | 99.8% | 0.07 | 148 | 41.0 | 0 | yes |
| office | 1 | 100.0% | 0.10 | 415 | 122.1 | 0 | yes |
| office | 2 | 99.8% | 0.07 | 383 | 111.7 | 0 | yes |
| rooms | 1 | 100.0% | 0.08 | 373 | 109.0 | 0 | yes |
| rooms | 2 | 99.4% | 0.10 | 406 | 119.4 | 0 | yes |
| warehouse | 1 | 100.0% | 0.08 | 317 | 91.3 | 0 | yes |
| warehouse | 2 | 100.0% | 0.09 | 300 | 90.1 | 0 | yes |

**8/8 successful**, mean coverage 99.9%, mean time 311 s

**Success** means all of these held: the mission finished before the time limit,
coverage was at least 85% of the reachable floor area, and the robot ended within 0.3 m of
its true start pose. All three are measured with ground truth the robot never sees.
Coverage counts a floor cell when it appears in the SLAM map, which is the information a
survey actually delivers.

| apartment | office |
|---|---|
| ![Coverage map of the apartment world after exploration](docs/media/apartment_coverage.png) | ![Coverage map of the office world after exploration](docs/media/office_coverage.png) |
| **warehouse** | **rooms** |
| ![Coverage map of the warehouse world after exploration](docs/media/warehouse_coverage.png) | ![Coverage map of the rooms world after exploration](docs/media/rooms_coverage.png) |

## Limitations and Next Steps

- Information gain assumes unknown space is transparent. That is optimistic for
  frontiers that open into closets. Learning a prior over room shapes, or using a
  map-completion network, would sharpen it.
- Planning is single-robot and greedy (one goal ahead). A TSP over frontier clusters
  (as in TARE or FUEL) would reduce back-tracking on large maps.
- The return-time budget uses a nominal speed. Fitting it online from the robot's
  achieved average speed would make it tighter.
- Wheel odometry in simulation is near-perfect. Adding slip and noise would stress the
  SLAM-drift handling of the home pose.

## License

Apache-2.0, see [LICENSE](LICENSE).
