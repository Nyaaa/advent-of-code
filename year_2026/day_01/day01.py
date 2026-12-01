from collections import Counter
from math import prod

from tools import loader, parsers


def dial(data: list[str]) -> tuple[int, int]:
    """
    >>> print(dial(parsers.lines('test.txt')))
    (186276, 193050)"""
    common = Counter(list(map(int, data))).most_common()
    part_1 = prod(i[0] for i in common[:3])
    part_2 = prod(i[0] for i in common[-3:])

    return part_1, part_2


print(dial(parsers.lines(loader.get())))  # (100387260, 259561484)
