"""Return-home time budgeting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ReturnBudget:
    """Decides when exploration must stop so the robot can still get home.

    The estimate uses the *path* distance home from the reachability field
    (not the straight line, which is badly optimistic in multi-room layouts),
    a nominal average speed well below the robot's maximum (Nav2 slows down
    in turns and near walls), a multiplicative safety factor for replanning
    and recoveries, and a fixed reserve.
    """

    time_limit_s: float
    nominal_speed_mps: float = 0.2
    safety_factor: float = 1.5
    reserve_s: float = 45.0

    def eta_home_s(self, home_path_m: float) -> float:
        return home_path_m / self.nominal_speed_mps

    def remaining_s(self, elapsed_s: float) -> float:
        return self.time_limit_s - elapsed_s

    def must_return(self, elapsed_s: float, home_path_m: float) -> bool:
        if home_path_m == float("inf"):
            # Home is not reachable through known space right now (usually a
            # transient SLAM artefact). Fall back to a conservative fraction
            # of the budget rather than never returning.
            return elapsed_s > 0.7 * self.time_limit_s
        needed = self.eta_home_s(home_path_m) * self.safety_factor + self.reserve_s
        return self.remaining_s(elapsed_s) <= needed
