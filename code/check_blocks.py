"""Integer determinant checks for cutting several intervals or squares."""

from fractions import Fraction as F
from itertools import combinations, product
from math import prod


def integer_det(matrix):
    """Bareiss elimination on a symmetric positive definite integer matrix."""
    rows = [row[:] for row in matrix]
    previous = 1
    for j in range(len(rows) - 1):
        pivot = rows[j][j]
        assert pivot > 0
        for i in range(j + 1, len(rows)):
            for k in range(j + 1, len(rows)):
                value = rows[i][k] * pivot - rows[i][j] * rows[j][k]
                rows[i][k], remainder = divmod(value, previous)
                assert remainder == 0
        previous = pivot
    return rows[-1][-1] if rows else 1


def matrix(shape, labels):
    sites = list(product(*(range(n) for n in shape)))
    return [[2 * len(shape) if x == y else
             -int(labels.get(x) == labels.get(y) and
                  sum(abs(a - b) for a, b in zip(x, y)) == 1)
             for y in sites] for x in sites]


def selected_blocks(n):
    for k in range(1, n + 1):
        yield from combinations(range(n), k)


def check_intervals():
    checked = 0
    for n in (2, 3, 4, 5):
        for length in (1, 2, 4):
            size = n * length
            uncut = integer_det(matrix((size,), {}))
            for chosen in selected_blocks(n):
                k = len(chosen)
                labels = {(i * length + r,): i for i in chosen for r in range(length)}
                ratio = F(integer_det(matrix((size,), labels)), uncut)
                cuts = [-1, *chosen, n]
                gaps = [(b - a - 1) * length for a, b in zip(cuts, cuts[1:])]
                exact = F((length + 1)**k * prod(g + 1 for g in gaps), size + 1)
                assert ratio == exact <= ((length + 1) * (1 + F(size, k)))**k
                checked += 1
    return checked


def check_squares():
    checked = 0
    for n, length in [(2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (2, 3)]:
        width = n * length
        shape = (width, width)
        uncut = integer_det(matrix(shape, {}))
        row = (width - length) // 2
        boundary_size = length**2 - max(0, length - 2)**2
        for chosen in selected_blocks(n):
            labels = {(i*length + a, row + b): i for i in chosen
                      for a, b in product(range(length), repeat=2)}
            ratio = F(integer_det(matrix(shape, labels)), uncut)
            k = len(chosen)
            assert ratio <= (4**boundary_size * F(width, k))**k
            checked += 1
    return checked


if __name__ == "__main__":
    print(f"interval families: {check_intervals()} exact ratios and AM-GM bounds")
    print(f"square families: {check_squares()} determinant bounds")
