import networkx as nx

from tools import loader, parsers
from tools.common import Point

LOCATIONS = {
    1: Point(47, 30),
    2: Point(29, 59),
    3: Point(56, 35)
}

TEST_LOCATIONS = {
    1: Point(11, 20),
    2: Point(10, 22),
    3: Point(12, 20),
}


def build_graph(data: list[str]) -> nx.Graph:
    return nx.parse_adjlist((line.replace('-', ',') for line in data), delimiter=',', nodetype=int)


def part1(data: list[str]) -> int:
    """
    >>> print(part1(parsers.lines('test.txt')))
    6
    """
    graph = build_graph(data)
    center = nx.center(graph)
    return center[0]


def part2(data: list[str], locations: dict, target: int) -> Point:
    """
    >>> print(part2(parsers.lines('test.txt'), locations=TEST_LOCATIONS, target = 7))
    (12, 22)
    """
    graph = build_graph(data)
    s1, s2, s3 = locations.keys()
    p1, p2, p3 = locations[s1], locations[s2], locations[s3]
    dists = {s: nx.single_source_shortest_path_length(graph, s) for s in locations}

    def get_candidates(node: int) -> list[Point]:
        d1, d2, d3 = dists[s1][node], dists[s2][node], dists[s3][node]
        result = []
        for dx in range(-d1, d1 + 1):
            dy = d1 - abs(dx)
            for sy in {-dy, dy}:
                c = Point(p1.row + dx, p1.col + sy)
                if c.manhattan_distance(p2) == d2 and c.manhattan_distance(p3) == d3:
                    result.append(c)
        return result

    candidates = get_candidates(target)

    if len(candidates) > 1:
        for u in graph.nodes:
            u_candidates = get_candidates(u)
            if len(u_candidates) == 1:
                p4 = u_candidates[0]
                d4 = nx.shortest_path_length(graph, u, target)
                candidates = [c for c in candidates if c.manhattan_distance(p4) == d4]
                if len(candidates) == 1:
                    break

    return candidates[0]


print(part1(parsers.lines(loader.get())))  # 680
print(part2(parsers.lines(loader.get()), locations=LOCATIONS, target=2026))  # (31, 49)
