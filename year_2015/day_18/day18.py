import numpy as np
from scipy.signal import convolve2d

from tools import loader, parsers

KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


def animation(data: tuple[str], steps: int, part2: bool) -> int:
    """
    >>> print(animation(tuple(parsers.lines('test.txt')), steps=4, part2=False))
    4
    >>> print(animation(tuple(parsers.lines('test.txt')), steps=5, part2=True))
    17"""
    arr = np.array([[1 if i == '#' else 0 for i in row] for row in data],
                   dtype=np.dtype('u1'))
    m, n = arr.shape
    if part2:
        arr[::m - 1, ::n - 1] = 1
    for _ in range(steps):
        adj = convolve2d(arr, KERNEL, mode='same')
        arr = ((adj == 3) | ((arr == 1) & (adj == 2))).astype(np.uint8)
        if part2:
            arr[::m - 1, ::n - 1] = 1
    return np.count_nonzero(arr)


print(animation(tuple(parsers.lines(loader.get())), steps=100, part2=False))  # 821
print(animation(tuple(parsers.lines(loader.get())), steps=100, part2=True))  # 886
