# Frontier Exploration: autonomous explore-and-return for ROS 2

A mobile robot is dropped somewhere inside a building it has never seen. Using
only a 2D lidar and wheel odometry, it has to **map as much of the building as
possible, decide on its own when the map is good enough, and drive back to
where it started**. No human help and no prior floor plan.

This repository is a complete, reproducible ROS 2 Jazzy / Gazebo Harmonic stack for that
mission. It includes generated indoor worlds, a lidar robot, slam_toolbox,
Nav2, an information-gain frontier explorer and a ground-truth referee that scores every
run.

<p align="center">
  <img src="docs/media/rooms.gif" width="49%" alt="Exploring the rooms world"/>
  <img src="docs/media/office.gif" width="49%" alt="Exploring the office world"/>
</p>
<p align="center"><sub>Green: floor area the robot has observed (scored against ground truth).
Blue: driven path. Star: start and home.</sub></p>

## Highlights

| | |
|---|---|
| **Information-gain frontier selection** | Frontiers are scored by the unknown area a 360° lidar would actually see from a reachable viewpoint (ray-cast, walls occlude), discounted by true path cost, with a heading-continuity bonus. Uses the `U = G·e^(−λd)` trade-off from González-Baños & Latombe. |
| **Reachability before Nav2** | One Dijkstra field per planning cycle (sparse graph, `scipy.sparse.csgraph`) gives the path cost to every frontier *and* to home. Unreachable frontiers are discarded without first spending a failed Nav2 action on them. |
| **Path-aware return budget** | Exploration stops while there is still time to get home. The estimate uses the path distance through known space, not the straight line, so it holds up in multi-room layouts. |
| **Home anchored in the SLAM map, not odometry** | The start pose is stored in the `map` frame, which is anchored to the first scan. Loop closures correct the robot relative to it. The odometry origin, in contrast, drifted 0.3–0.4 m over a 90 m run in early tests, enough to miss a 0.3 m docking tolerance. |
| **Robust goal management** | Hysteresis against frontier ping-pong. Goals are abandoned as soon as their frontier is observed en route. A stuck watchdog, a per-location blacklist with escalating radius and TTL, and Nav2 `BackUp` recovery. |
| **Two behaviour trees** | A fail-fast exploration BT with a loose goal checker, and a patient return-home BT with a precise (8 cm) goal checker. |
| **Ground-truth referee** | The evaluator knows the true floor plan and pose (the robot does not). It writes `report.yaml` and a coverage figure for every run. |
| **Tested core** | All exploration logic is ROS-free numpy/scipy with unit tests. CI runs them on plain Python and builds the ROS workspace. |

## Architecture

```
            ┌──────────────── exploration_sim ────────────────┐
            │  Gazebo Harmonic world (procedural floor plan)   │
            │  scout robot: diff drive, 360° lidar, bumper     │
            │  ros_gz_bridge  ─ /scan /odom /tf /clock         │
            │  mission_evaluator  (ground truth, report)  ◄────┼── /mission/complete
            └─────────────┬───────────────────────────────────┘                ▲
                          │ /scan, odom→base_link                              │
                ┌─────────▼─────────┐  /map, map→odom  ┌───────────────────────┴──┐
                │   slam_toolbox    ├─────────────────►│     frontier_explorer     │
                └───────────────────┘                  │  core/ (numpy, no ROS)    │
                ┌───────────────────┐ navigate_to_pose │   frontiers · reachability│
                │ Nav2: planner,    │◄─────────────────┤   information gain        │
                │ RPP controller,   │      backup      │   blacklist · budget      │
                │ behaviours, BTs   │                  │  explorer_node (FSM)      │
                └───────────────────┘                  └───────────────────────────┘
```

| Package | Contents |
|---|---|
| [`frontier_explorer`](src/frontier_explorer) | Exploration algorithms (`core/`) and the ROS 2 node with its state machine: `WAITING → EXPLORING → RETURNING → DONE`. |
| [`exploration_sim`](src/exploration_sim) | World generator, generated worlds and ground-truth maps, the `scout` robot model, the bridge config and the mission evaluator. |
| [`exploration_bringup`](src/exploration_bringup) | Top-level launch, Nav2 and slam_toolbox configs, behaviour trees, RViz layout. |

## Quick start

Requirements: Docker. A GPU is optional; the lidar renders headless through EGL.

```bash
docker compose -f docker/compose.yaml build
scripts/run_mission.sh office 3          # world, seed [, time limit s]
# -> results/office_seed3/{report.yaml, coverage.png, slam_map.pgm}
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
| `world` | `apartment` | `apartment`, `office`, `warehouse`, `rooms` |
| `seed` | `1` | Deterministic spawn pose (different seeds give different start rooms) |
| `time_limit_s` | `900` | Simulated-time budget. The explorer plans its return against it. |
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

## How the explorer decides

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

> **Lessons from debugging.** Early runs failed for two reasons that are easy to get wrong:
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
| ![](docs/media/apartment_coverage.png) | ![](docs/media/office_coverage.png) |
| **warehouse** | **rooms** |
| ![](docs/media/warehouse_coverage.png) | ![](docs/media/rooms_coverage.png) |

## Limitations and next steps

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
