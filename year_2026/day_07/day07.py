import re

import numpy as np

from tools import loader, parsers


def shovel(data: list[str], target: str = 'SHOVEL') -> tuple[int, int]:
    """
    >>> print(shovel(parsers.lines('test.txt')))
    (10185, 13797)
    """
    equations = []

    for line in data:
        name, description = line.split(' is ')
        if between := re.search(r'(\w+) and (\w+)', description):
            first, second = between.groups()
            equations.append(([(name, 2.0), (first, -1.0), (second, -1.0)], 0, 0))
            continue

        row, col = map(int, re.findall(r'[+-]?\d+', description))
        if 'at' in description:
            equations.append(([(name, 1.0)], row, col))
        elif origin := re.search(r'from (\w+)', description):
            equations.append(([(name, 1.0), (origin.group(1), -1.0)], row, col))

    names = {name for terms, _, _ in equations for name, _ in terms}
    var_indices = {name: idx for idx, name in enumerate(names)}

    matrix = np.zeros((len(equations), len(var_indices)))
    constants = np.zeros((len(equations), 2))
    for eq_idx, (terms, row, col) in enumerate(equations):
        for var_name, coeff in terms:
            matrix[eq_idx, var_indices[var_name]] += coeff
        constants[eq_idx] = (row, col)

    solution, *_ = np.linalg.lstsq(matrix, constants, rcond=None)
    row, col = solution[var_indices[target]]
    return round(row), round(col)


print(shovel(parsers.lines(loader.get())))  # (10044, 11358)
print(shovel(parsers.lines(loader.get()), target='X'))  # (10292, 14807)
