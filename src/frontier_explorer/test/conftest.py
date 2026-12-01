import numpy as np
import pytest

from frontier_explorer.core import GridMap


def make_grid(ascii_rows, resolution=0.1):
    """Build a GridMap from ASCII art; first string is the TOP row (max y).

    '.' free, '#' occupied, '?' unknown.
    """
    lut = {".": 0, "#": 100, "?": -1}
    rows = [[lut[ch] for ch in line] for line in ascii_rows]
    data = np.array(rows[::-1], dtype=np.int16)
    return GridMap(data, resolution, 0.0, 0.0)


def room(width=40, height=30, unknown_from_col=None):
    """A walled rectangular room; columns >= unknown_from_col are unknown."""
    data = np.zeros((height, width), dtype=np.int16)
    data[0, :] = data[-1, :] = 100
    data[:, 0] = data[:, -1] = 100
    if unknown_from_col is not None:
        data[:, unknown_from_col:] = -1
    return GridMap(data, 0.1, 0.0, 0.0)


@pytest.fixture
def grid_factory():
    return make_grid
