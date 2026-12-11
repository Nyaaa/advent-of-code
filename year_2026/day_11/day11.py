from heapq import merge

from tools import loader, parsers

type Cond = tuple[str, int]
type Instr = tuple[str, int, Cond | None]
type Interval = tuple[int, int]


def parse(data: list[str]) -> list[Instr]:
    instr = []
    for line in data:
        expr, *cond_part = line.removeprefix('acc = ').split(' if acc ')
        left, op, right = expr.split()
        num = int(right if op == '+' else left)
        if cond_part:
            cmp_op, lim = cond_part[0].split()
            cond = (cmp_op, int(lim))
        else:
            cond = None
        instr.append((op, num, cond))
    return instr


def condition(val: int, cond: Cond) -> bool:
    cmp_op, lim = cond
    return val < lim if cmp_op == '<' else val > lim


def merge_sorted(a: list[Interval], b: list[Interval]) -> list[Interval]:
    merged = []
    for lo, hi in merge(a, b):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def part_1(data: list[str]) -> int:
    """
    >>> print(part_1(parsers.lines('test.txt')))
    3545
    """
    instr = parse(data)
    acc = 2026
    for op, num, cond in instr:
        if cond is None or condition(acc, cond):
            acc = acc + num if op == '+' else num - acc
    return acc


def part_2(data: list[str]) -> int:
    """
    >>> print(part_2(parsers.lines('test.txt')))
    40
    """
    instr = parse(data)
    intervals = [(2026, 2026)]
    for op, num, cond in reversed(instr):
        taken_src = (
            ((lo - num, hi - num) for lo, hi in intervals)
            if op == '+'
            else ((num - hi, num - lo) for lo, hi in reversed(intervals))
        )
        if cond is None:
            intervals = list(taken_src)
            continue

        cmp_op, lim = cond
        if cmp_op == '<':
            taken = [(lo, min(hi, lim - 1)) for lo, hi in taken_src if lo <= lim - 1]
            not_taken = [(max(lo, lim), hi) for lo, hi in intervals if hi >= lim]
        else:
            taken = [(max(lo, lim + 1), hi) for lo, hi in taken_src if hi >= lim + 1]
            not_taken = [(lo, min(hi, lim)) for lo, hi in intervals if lo <= lim]
        intervals = merge_sorted(taken, not_taken)
    return sum(hi - lo + 1 for lo, hi in intervals)


print(part_1(parsers.lines(loader.get())))  # 87339902
print(part_2(parsers.lines(loader.get())))  # 128465305240422
