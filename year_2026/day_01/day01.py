from collections import Counter
from math import prod

from tools import loader, parsers


def sorter(data: list[str]) -> tuple[int, int]:
    """
    >>> print(sorter(parsers.lines('test.txt')))
    (186276, 193050)"""
    common = [i[0] for i in Counter(map(int, data)).most_common()]
    return prod(common[:3]), prod(common[-3:])


print(sorter(parsers.lines(loader.get())))  # (100387260, 259561484)
