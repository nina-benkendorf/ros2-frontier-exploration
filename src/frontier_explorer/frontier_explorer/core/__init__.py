"""ROS-independent exploration logic (numpy/scipy only).

Everything in this sub-package operates on plain numpy arrays so it can be
unit-tested and benchmarked without a running ROS graph.
"""

from .grid import CellState, GridMap
from .frontiers import Frontier, find_frontiers
from .reachability import ReachabilityField, compute_reachability
from .information_gain import RayCaster
from .blacklist import GoalBlacklist
from .budget import ReturnBudget
from .escape import EscapeConfig, EscapePlanner, Motion, WedgeExcuses
from .planner import Candidate, ExplorationPlanner, PlannerConfig, PlanResult

__all__ = [
    "CellState",
    "GridMap",
    "Frontier",
    "find_frontiers",
    "ReachabilityField",
    "compute_reachability",
    "RayCaster",
    "GoalBlacklist",
    "ReturnBudget",
    "EscapeConfig",
    "EscapePlanner",
    "Motion",
    "WedgeExcuses",
    "Candidate",
    "ExplorationPlanner",
    "PlannerConfig",
    "PlanResult",
]
