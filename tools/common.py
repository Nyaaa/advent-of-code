"""A collection of common functions for AoC."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator

    from numpy.typing import NDArray

_ADJACENT = ((-1, 0), (0, -1), (0, 1), (1, 0))
_ADJACENT_WITH_CORNERS = (*_ADJACENT, (-1, -1), (-1, 1), (1, -1), (1, 1))
_DIRS = {
    (False, False): _ADJACENT,
    (True, False): _ADJACENT_WITH_CORNERS,
    (False, True): (*_ADJACENT, (0, 0)),
    (True, True): (*_ADJACENT_WITH_CORNERS, (0, 0)),
}


def get_adjacent(
        array: NDArray,
        position: tuple[int, int],
        with_corners: bool = False,
        with_self: bool = False) -> Generator[tuple[tuple[int, int], Any]]:
    """
    Get adjacent cells in NumPy 2d array.
    Args:
        array (NDArray): NumPy array
        position (tuple): cell (row, col) position
        with_corners (bool): include corner cells
        with_self (bool): include center cell

    Returns:
        (adjacent_row, adjacent_col), adjacent_value
    """

    r, c = position
    max_rows, max_cols = array.shape

    for dr, dc in _DIRS[with_corners, with_self]:
        adj_row = r + dr
        adj_col = c + dc
        if 0 <= adj_row < max_rows and 0 <= adj_col < max_cols:
            yield (adj_row, adj_col), array[adj_row, adj_col]


def trim_array(array: NDArray) -> NDArray:
    """
    Remove empty borders (all zero) from an oversized Numpy array.

    Args:
        array: Numpy array, dtype=int

    Returns:
        Numpy array of the minimal size that fits non-zero areas.
    """
    rows = np.flatnonzero(array.any(axis=1))
    cols = np.flatnonzero(array.any(axis=0))
    return array[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def convert_to_image(array: NDArray) -> NDArray:
    """
    Convert ones and zeroes to a more readable form.

    Args:
        array: Numpy array, dtype=int

    Returns:
        Numpy array, dtype=str
    """
    return np.where(array, '█', ' ')


class Point(NamedTuple):
    """A point in a 2d space."""
    row: int
    col: int

    def __add__(self, other: Point) -> Point:
        return Point(self.row + other.row, self.col + other.col)

    def __sub__(self, other: Point) -> Point:
        return Point(self.row - other.row, self.col - other.col)

    def __radd__(self, other: Point) -> Point:
        if other == 0:
            other = Point(0, 0)
        return self.__add__(other)

    def __repr__(self) -> str:
        return f'({self.row}, {self.col})'

    def manhattan_distance(self, other: Point) -> int:
        return abs(self.row - other.row) + abs(self.col - other.col)

    def is_on_grid(self, max_rows: int, max_cols: int | None = None) -> bool:
        if max_cols is None:
            max_cols = max_rows
        return 0 <= self.row < max_rows and 0 <= self.col < max_cols
