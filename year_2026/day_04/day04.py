from tools import loader, parsers


def barcodes(data: list[str], part2: bool) -> int:
    """
    >>> print(barcodes(parsers.lines('test.txt'), part2=False))
    16
    >>> print(barcodes(parsers.lines('test2.txt'), part2=True))
    16
    """
    w = {'?'}
    if part2:
        data = [''.join(data)]
    count = 0
    for word in data:
        for step in range(1, len(word) + 1):
            if all(len(set(word[i::step]) - w) <= 1 for i in range(step)):
                count += step
                break

    return count


print(barcodes(parsers.lines(loader.get()), part2=False))  # 7862
print(barcodes(parsers.lines(loader.get()), part2=True))  # 1749
