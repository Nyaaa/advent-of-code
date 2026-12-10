import heapq
from collections import deque
from itertools import product
from math import prod

import numpy as np

from tools import loader, parsers
from tools.common import Point, get_adjacent

DIRECTIONS = {Point(0, 1), Point(0, -1), Point(1, 0), Point(-1, 0)}


def _parse_input(data: list[str]) -> tuple[set[Point], tuple[Point], set[Point]]:
    graph = set()
    arr = np.genfromtxt(data, dtype=str, delimiter=1, comments=None)
    robots = set()
    shelters = set()
    for loc, val in np.ndenumerate(arr):
        if val != '#':
            if val == 'S':
                shelters.add(Point(*loc))
            elif val == '@':
                robots.add(Point(*loc))
            for loc_a, val_a in get_adjacent(arr, loc):
                if val_a != '#':
                    graph.add(Point(*loc_a))
    return graph, tuple(robots), shelters


def _shelter_distances(graph: set[Point], shelters: set[Point]) -> dict[Point, int]:
    dist = dict.fromkeys(shelters, 0)
    q = deque(shelters)
    while q:
        curr = q.popleft()
        for d in DIRECTIONS:
            nxt = curr + d
            if nxt in graph and nxt not in dist:
                dist[nxt] = dist[curr] + 1
                q.append(nxt)
    return dist


def solve_broadcast(data: list[str]) -> int:
    """
    >>> print(solve_broadcast(parsers.blocks('test.txt')[0]))
    21
    >>> print(solve_broadcast(parsers.blocks('test.txt')[1]))
    16
    >>> print(solve_broadcast(parsers.blocks('test.txt')[2]))
    34
    """
    graph, start, shelters = _parse_input(data)
    dist = _shelter_distances(graph, shelters)
    frontier = [(max(dist[r] for r in start), 0, start)]
    seen = {start: 0}
    while frontier:
        _, steps, state = heapq.heappop(frontier)
        if steps > seen.get(state, float('inf')):
            continue
        if set(state).issubset(shelters):
            return steps
        next_steps = steps + 1
        for d in DIRECTIONS:
            next_state = tuple(u if (u := r + d) in graph else r for r in state)
            if (len(set(next_state)) == len(next_state)
                    and next_steps < seen.get(next_state, float('inf'))):
                seen[next_state] = next_steps
                heapq.heappush(
                    frontier,
                    (next_steps + max(dist[r] for r in next_state), next_steps, next_state),
                )
    raise ValueError('Path not found.')


def solve_independent(data: list[str]) -> int:
    """
    >>> print(solve_independent(parsers.blocks('test.txt')[0]))
    28
    >>> print(solve_independent(parsers.blocks('test.txt')[1]))
    36
    >>> print(solve_independent(parsers.blocks('test.txt')[2]))
    48
    """
    graph, start, shelters = _parse_input(data)
    dist = _shelter_distances(graph, shelters)

    frontier = [(sum(dist[r] for r in start), 0, start)]
    seen = {start: 0}
    while frontier:
        _, cost, state = heapq.heappop(frontier)
        if cost > seen.get(state, float('inf')):
            continue
        if set(state).issubset(shelters):
            return cost

        step_cost = sum(1 for r in state if r not in shelters)
        options = [
            [r] if r in shelters else [u for d in DIRECTIONS if (u := r + d) in graph]
            for r in state
        ]
        for next_state in product(*options):
            if len(set(next_state)) == len(next_state):
                next_cost = cost + step_cost
                if next_cost < seen.get(next_state, float('inf')):
                    seen[next_state] = next_cost
                    heapq.heappush(
                        frontier,
                        (next_cost + sum(dist[r] for r in next_state), next_cost, next_state),
                    )
    raise ValueError('Path not found.')


print(prod(solve_independent(b) for b in parsers.blocks(loader.get())))  # 52201304064
print(prod(solve_broadcast(b) for b in parsers.blocks(loader.get())))  # 1094862744
