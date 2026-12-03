# Data sources

The `intel` and `fr079` worlds are reconstructed from laser logs recorded by real
robots in real buildings. The raw logs are not part of this repository;
`scripts/build_real_maps.sh` downloads them, rebuilds an occupancy map (slam_toolbox
for `fr079`; for `intel` an offline pose graph over the benchmark's `intel.relations`,
see `exploration_sim/realmaps/posegraph.py`) and stores it in `src/exploration_sim/real_maps/`. The world
generator then cleans that map into a closed floor plan and a Gazebo world
(`exploration_sim/realmaps/import_map.py`).

| World | Building | Raw data recorded by | Source |
|---|---|---|---|
| `intel` | Intel Research Lab, Seattle | Dirk Hähnel | Radish, via the Freiburg SLAM benchmark |
| `fr079` | Building 079, University of Freiburg | Cyrill Stachniss | Radish, via the Freiburg SLAM benchmark |

* Radish: The Robotics Data Set Repository, Andrew Howard and Nicholas Roy, 2003.
  <http://radish.sourceforge.net/>. Datasets are licensed under the
  [Creative Commons Attribution License](http://creativecommons.org/licenses/by/1.0/).
* Logs and the `intel.relations` reference relations as distributed by the SLAM benchmark of R. Kümmerle, B. Steder, C. Dornhege,
  M. Ruhnke, G. Grisetti, C. Stachniss and A. Kleiner, "On measuring the accuracy of SLAM
  algorithms", Autonomous Robots 27(4), 2009.
  <http://ais.informatik.uni-freiburg.de/slamevaluation/datasets.php>

The derived maps in `src/exploration_sim/real_maps/`, `src/exploration_sim/maps/{intel,fr079}.*`
and `src/exploration_sim/worlds/{intel,fr079}.sdf` are adaptations of these datasets,
shared under the same terms with the attribution above. Changes: SLAM reconstruction from
the raw logs (for `intel` using the benchmark relations), axis alignment, removal of noise and of space seen through windows, and
closing of the building outline.
