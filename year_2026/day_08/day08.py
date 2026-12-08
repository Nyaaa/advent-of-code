from tools import loader, parsers


def char_at(seed: str, index: int, step: int, total: int) -> str:
    while index >= len(seed):
        while total <= index:
            step += 1
            total += step
        block_start = total - step
        pos_in_block = index - block_start
        index = (step - 1) + (step - 1 - pos_in_block)
        step, total = 0, len(seed)
    return seed[index]


def password(data: list[str], offset: int) -> str:
    """
    >>> print(password(parsers.lines('test.txt'), offset=0))
    dceacbed
    >>> print(password(parsers.lines('test.txt'), offset=100000000000000))
    edebcaac
    """
    vals = [i.split(': ')[-1] for i in data]
    seed = vals[0]
    start = int(vals[1]) + offset
    length = int(vals[2])
    total = len(seed)
    step = 0
    result = ''

    for index in range(start - 1, start - 1 + length):
        while total <= index:
            step += 1
            total += step
        result += (char_at(seed, index, step, total))

    return result


print(password(parsers.lines(loader.get()), offset=0))  # dqgcpfcbfqgcbvdq
print(password(parsers.lines(loader.get()), offset=100000000000000))  # pfvdqgbcpfvdqqfb
