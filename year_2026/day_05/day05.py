from tools import loader, parsers


def push(button: str, value: str = '0') -> str | None:
    if button.isnumeric():
        result = button if value == '0' else value + button
    elif button[0] == '*':
        result = str(int(value) * int(button[1:]))
    elif button[0] == '/':
        result = str(int(value) // int(button[1:]))
    elif '->' in button:
        left, right = button.split('->')
        result = value.replace(left, right)
    elif button == 'oct':
        result = f'{int(value):o}'
    elif button == 'bksp':
        result = '0' if len(value) == 1 else value[:-1]
    else:
        raise NotImplementedError
    return result if len(result) <= 4 else value


def microwave(data: str, limit: int | float) -> int:
    """
    >>> print(microwave('[9] [*9] [/2] [1->9] [oct] [bksp]', limit=3))
    4268
    >>> print(microwave('[9] [*9] [/2] [1->9] [oct] [bksp]', limit=float('inf')))
    35332647
    """
    buttons = data.replace('[', '').replace(']', '').split(' ')
    seen = {'0'}
    frontier = {'0'}
    steps = 0

    while frontier and steps < limit:
        frontier = {push(b, v) for v in frontier for b in buttons} - seen
        seen |= frontier
        steps += 1

    return sum(int(v) for v in seen)


print(microwave(parsers.string(loader.get()), limit=3))  # 23815
print(microwave(parsers.string(loader.get()), limit=float('inf')))  # 38437889
