from itertools import batched

import networkx as nx

from tools import loader, parsers

type Grid = dict[complex, str]
type DoorDists = dict[complex, dict[complex, int]]
type Adj = dict[str, DoorDists]

DIRS = (L, R, U, D) = (-1, 1, -1j, 1j)


def parse_grid(lines: list[str]) -> Grid:
    return {
        c + r*1j: ch
        for r, row in enumerate(lines)
        for c, ch in enumerate(row)
        if ch != '#'
    }


def build_graph(grid: Grid, adj: Adj) -> nx.Graph:
    g = nx.Graph()
    g.add_weighted_edges_from(
        ((z, d), (z, e), w)
        for z, ch in grid.items()
        for d, nbrs in adj[ch].items()
        for e, w in nbrs.items()
    )
    g.add_weighted_edges_from(
        ((z, d), (z + d, -d), 1) for z in grid for d in DIRS if z + d in grid
    )
    return g


def collapse(grid: Grid, adj: Adj, size: int) -> DoorDists:
    g = build_graph(grid, adj)
    mid = size // 2
    doors = {d: (mid * (1 + 1j + d), d) for d in DIRS}
    paths = {}
    for d, start in doors.items():
        if start in g:
            dist = nx.single_source_dijkstra_path_length(g, start)
            paths[d] = {q: dist[v] for q, v in doors.items() if q != d and v in dist}
    return paths


def workshop(data: list[list[str]], expansions: int = 8) -> float | int:
    """
    >>> print(workshop(parsers.blocks('test.txt'), expansions=0))
    40
    >>> print(workshop(parsers.blocks('test.txt')))
    19472200
    """
    rec = {}
    mun = {}
    size = 0
    for header, rec_lines, mun_lines in batched(data, 3, strict=True):
        name = header[0].split('"')[1]
        size = len(rec_lines)
        rec[name] = parse_grid(rec_lines)
        mun[name] = parse_grid(mun_lines)

    adj = {'.': {d: dict.fromkeys(DIRS, 0) for d in DIRS}}
    for grids in [mun, *([rec] * expansions)]:
        adj = {name: collapse(grid, adj, size) for name, grid in grids.items()}

    g = build_graph(rec['T'], adj)
    starts = [(r*1j, L) for r in range(size) if (r*1j, L) in g]
    dist = nx.multi_source_dijkstra_path_length(g, starts)
    return min(cost for (z, side), cost in dist.items() if side == R and z.real == size - 1)


print(workshop(parsers.blocks(loader.get())))  # 960306442706122
