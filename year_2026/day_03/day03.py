import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tools import loader, parsers


def count_squares(data: list[str], tilted: bool) -> int:
    """
    >>> print(count_squares(parsers.lines('test.txt'), tilted=False))
    30
    >>> print(count_squares(parsers.lines('test2.txt'), tilted=True))
    196
    """
    arr = np.array([[1 if i == '#' else 0 for i in row] for row in data],
                   dtype=np.dtype('u1'))
    total_squares = 0
    for s in range(2, len(arr) + 1):
        w = sliding_window_view(arr, (s, s))
        for a in range(s - 1 if tilted else 1):
            total_squares += int(np.count_nonzero(
                w[..., 0, a]
                & w[..., a, s - 1]
                & w[..., s - 1 - a, 0]
                & w[..., s - 1, s - 1 - a]
            ))
    return total_squares


print(count_squares(parsers.lines(loader.get()), tilted=False))  # 384
print(count_squares(parsers.lines(loader.get()), tilted=True))  # 1785
