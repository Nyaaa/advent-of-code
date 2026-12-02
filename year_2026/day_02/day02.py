from tools import loader, parsers

FLAGS = 'roygbv'
FLAG_COUNT = len(FLAGS)


def part1(data: str) -> int:
    """
    >>> print(part1('obbvb'))
    16
    >>> print(part1('roygbv'))
    11
    >>> print(part1('vbgyor'))
    30
    >>> print(part1('vvvvvv'))
    35
    """
    steps = 0
    for char in data:
        while True:
            steps += 1
            if FLAGS[steps % FLAG_COUNT] == char:
                break
    return steps


def part2(data: str) -> int:
    """
    >>> print(part2('rybryb'))
    32
    >>> print(part2('vrvbvg'))
    33
    >>> print(part2('groovyyoyo'))
    55
    >>> print(part2('roygbvroygbvroygbv'))
    103
    """
    longest = sorted(data, key=part1, reverse=True)
    return part1(''.join(longest))


print(part1(parsers.string(loader.get())))  # 3384
print(part2(parsers.string(loader.get())))  # 5587
