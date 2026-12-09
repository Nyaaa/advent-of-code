from collections.abc import Callable

from networkx.utils import UnionFind

from tools import loader, parsers
from tools.common import Point

UP = Point(-1, 0)
DOWN = Point(1, 0)
LEFT = Point(0, -1)
RIGHT = Point(0, 1)
DIRS = frozenset([UP, DOWN, LEFT, RIGHT])
OPPOSITE = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}

CONNECTIONS = {
    '-': frozenset([LEFT, RIGHT]),
    '|': frozenset([UP, DOWN]),
    'F': frozenset([RIGHT, DOWN]),
    'J': frozenset([LEFT, UP]),
    '7': frozenset([LEFT, DOWN]),
    'L': frozenset([RIGHT, UP]),
}
REV_CONNECTIONS = {dirs: ch for ch, dirs in CONNECTIONS.items()}
COSTS = {'|': 2, '-': 3, 'F': 5, '7': 7, 'L': 11, 'J': 13}


def parse(data: list[str]) -> dict[Point, str]:
    return {Point(r, c): ch for r, row in enumerate(data) for c, ch in enumerate(row)}


def score(grid: dict[Point, str]) -> int:
    return sum(
        COSTS[ch] * (1 + p.row + 1000 * p.col)
        for p, ch in grid.items()
        if ch in COSTS
    )


def propagate(
    grid: dict[Point, str],
    forbid: Callable[[Point, Point], bool] | None = None,
    on_deduce: Callable[[Point], None] | None = None,
) -> bool:
    frontier = {p for p, ch in grid.items() if ch == '.'}
    changed = False

    while frontier:
        p = frontier.pop()
        if grid[p] != '.':
            continue

        conn, no_conn = set(), set()
        for d in DIRS:
            n = p + d
            ch = grid.get(n, '#')
            if ch == '#':
                no_conn.add(d)
            elif ch in CONNECTIONS:
                (conn if OPPOSITE[d] in CONNECTIONS[ch] else no_conn).add(d)
            elif forbid and ch == '.' and forbid(p, n):
                no_conn.add(d)

        if len(conn) == 2:
            grid[p] = REV_CONNECTIONS[frozenset(conn)]
        elif len(no_conn) == 2:
            grid[p] = REV_CONNECTIONS[DIRS - no_conn]
        else:
            continue

        changed = True
        if on_deduce:
            on_deduce(p)

        for d in DIRS:
            m = p + d
            if grid.get(m) == '.':
                frontier.add(m)

    return changed


def part1(data: list[str]) -> int:
    """
    >>> print(part1(parsers.lines('test.txt')))
    290521
    >>> print(part1(parsers.lines('test2.txt')))
    1853455
    """
    grid = parse(data)
    propagate(grid)
    return score(grid)


def part2(data: list[str]) -> int:
    """
    >>> print(part2(parsers.lines('test.txt')))
    662985
    >>> print(part2(parsers.lines('test2.txt')))
    2663193
    """
    grid = parse(data)
    traces = [p for p, ch in grid.items() if ch != '#']
    uf = UnionFind(traces)
    total_traces = len(traces)

    def connect(p: Point) -> None:
        for d in CONNECTIONS[grid[p]]:
            nb = p + d
            if grid.get(nb, '#') != '#':
                uf.union(p, nb)

    for t in traces:
        if grid[t] in CONNECTIONS:
            connect(t)

    def forbid(p: Point, n: Point) -> bool:
        return uf[n] == uf[p] and uf.weights[uf[p]] < total_traces

    while propagate(grid, forbid=forbid, on_deduce=connect):
        pass

    return score(grid)


print(part1(parsers.lines(loader.get())))  # 8026956382
print(part2(parsers.lines(loader.get())))  # 8673738992
