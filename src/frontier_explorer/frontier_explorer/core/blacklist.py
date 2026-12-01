"""Spatial goal blacklist with per-location escalation and expiry.

When a navigation goal fails, the area around it is suppressed for a while.
Each location keeps its own strike count: repeated failures at the same
place widen the suppressed radius and lengthen its lifetime, while a success
somewhere else does not reset it. Entries expire because "unreachable" is
often temporary in exploration: the map around a doorway keeps improving and
a goal that failed early can be perfectly reachable later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class _Entry:
    x: float
    y: float
    strikes: int
    radius_m: float
    expires_at: float


@dataclass
class GoalBlacklist:
    base_radius_m: float = 0.5
    max_radius_m: float = 1.2
    base_ttl_s: float = 60.0
    max_ttl_s: float = 600.0
    merge_distance_m: float = 0.6
    _entries: list[_Entry] = field(default_factory=list)

    def add_failure(self, x: float, y: float, now: float) -> _Entry:
        self.prune(now)
        entry = self._nearest(x, y, self.merge_distance_m)
        if entry is None:
            entry = _Entry(x, y, 0, self.base_radius_m, now)
            self._entries.append(entry)
        entry.strikes += 1
        entry.radius_m = min(self.max_radius_m, self.base_radius_m * (1.0 + 0.4 * (entry.strikes - 1)))
        ttl = min(self.max_ttl_s, self.base_ttl_s * 2 ** (entry.strikes - 1))
        entry.expires_at = now + ttl
        return entry

    def is_blocked(self, x: float, y: float, now: float) -> bool:
        return any(
            e.expires_at > now and math.hypot(e.x - x, e.y - y) <= e.radius_m for e in self._entries
        )

    def prune(self, now: float) -> None:
        # Expired entries keep their strike history for a while so a location
        # that keeps failing escalates; they are forgotten after max_ttl.
        self._entries = [e for e in self._entries if e.expires_at + self.max_ttl_s > now]

    def active(self, now: float) -> list[_Entry]:
        return [e for e in self._entries if e.expires_at > now]

    def _nearest(self, x: float, y: float, within: float) -> "_Entry | None":
        best, best_d = None, within
        for e in self._entries:
            d = math.hypot(e.x - x, e.y - y)
            if d <= best_d:
                best, best_d = e, d
        return best
