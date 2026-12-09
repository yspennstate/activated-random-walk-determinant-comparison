"""Exact rational absorbing-chain checks for the ARW jump-kernel comparison."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from random import Random


def elimination(matrix, rhs=None):
    """Return determinant and, if requested, solution to matrix * x = rhs."""
    rows = [list(map(F, row)) for row in matrix]
    if rhs is not None:
        for row, value in zip(rows, rhs):
            row.append(F(value))
    n = len(rows)
    determinant = F(1)
    for j in range(n):
        i = next((i for i in range(j, n) if rows[i][j]), None)
        if i is None:
            return 0, None
        if i != j:
            rows[j], rows[i] = rows[i], rows[j]
            determinant *= -1
        pivot = rows[j][j]
        determinant *= pivot
        for i in range(j + 1, n):
            if rows[i][j]:
                factor = rows[i][j] / pivot
                for k in range(j, len(rows[i])):
                    rows[i][k] -= factor * rows[j][k]
    solution = None
    if rhs is not None:
        solution = [F(0)] * n
        for i in reversed(range(n)):
            solution[i] = (rows[i][-1] - sum(rows[i][j] * solution[j]
                           for j in range(i + 1, n))) / rows[i][i]
    return determinant, solution


def killed_laplacian(kernel):
    return [[(i == j) - prob for j, prob in enumerate(row)]
            for i, row in enumerate(kernel)]


def transitions(state, kernel, sleep):
    # Select the last active site. Skip all failed sleep attempts at piles.
    i = max(j for j, count in enumerate(state) if count > 0)
    q = sleep[i] if state[i] == 1 else F(0)
    if q:
        child = list(state)
        child[i] = -1
        yield tuple(child), q
    targets = list(enumerate(kernel[i])) + [(None, 1 - sum(kernel[i]))]
    for j, prob in targets:
        if prob:
            child = list(state)
            child[i] -= 1
            if j is not None:
                child[j] = 1 + abs(child[j])
            yield tuple(child), (1 - q) * prob


@lru_cache(maxsize=None)
def law(kernel, sleep):
    n = len(kernel)
    initial = (1,) * n
    states = [initial]
    index = {initial: 0}
    edges = []
    for state in states:
        outgoing = list(transitions(state, kernel, sleep))
        edges.append(outgoing)
        for child, _ in outgoing:
            if max(child) > 0 and child not in index:
                index[child] = len(states)
                states.append(child)
    m = len(states)
    coefficients = [[F(i == j) for j in range(m)] for i in range(m)]
    for i, outgoing in enumerate(edges):
        for child, prob in outgoing:
            if max(child) > 0:
                coefficients[index[child]][i] -= prob
    _, visits = elimination(coefficients, [1] + [0] * (m - 1))
    atoms = {}
    for weight, outgoing in zip(visits, edges):
        for child, prob in outgoing:
            if max(child) <= 0:
                atoms[child] = atoms.get(child, F(0)) + weight * prob
    assert sum(atoms.values()) == 1
    a = killed_laplacian(kernel)
    determinant, _ = elimination(a)
    full_bound = F(1)
    for i, q in enumerate(sleep):
        minor = [row[:i] + row[i + 1:] for j, row in enumerate(a) if i != j]
        diagonal_green = elimination(minor)[0] / determinant
        full_bound *= q * diagonal_green / (1 - q + q * diagonal_green)
    full = atoms[(-1,) * n]
    assert full <= full_bound
    for state, prob in atoms.items():
        mass = prob
        for occupancy, q in zip(state, sleep):
            if occupancy == 0:
                mass *= q
        assert mass <= full
    return determinant, atoms


def check(p, q, sleep):
    det_p, pi_p = law(p, sleep)
    det_q, pi_q = law(q, sleep)
    for state, prob in pi_p.items():
        assert det_p * prob <= det_q * pi_q.get(state, 0)
    return len(pi_p)


if __name__ == "__main__":
    rows = [tuple(F(v, 2) for v in r) for r in product(range(3), repeat=2) if sum(r) <= 2]
    kernels = [p for p in product(rows, repeat=2) if elimination(killed_laplacian(p))[0]]
    count = atoms = 0
    for p, q in product(kernels, repeat=2):
        if all(a >= b for row_p, row_q in zip(p, q) for a, b in zip(row_p, row_q)):
            atoms += check(p, q, (F(1, 3), F(3, 4)))
            count += 1
    print(f"two vertices: {len(kernels)} absorbing kernels, {count} ordered pairs, {atoms} atom inequalities", flush=True)
    rng = Random(38303)
    atoms = 0
    for _ in range(40):
        p_rows, q_rows = [], []
        for i in range(3):
            draws = [rng.randrange(4) for _ in range(4)]
            # The unassigned fifth unit of mass always goes to the sink.
            p_rows.append(tuple(F(draws.count(j), 5) for j in range(3)))
            q_rows.append(tuple(F(rng.randint(0, draws.count(j)), 5) for j in range(3)))
        atoms += check(tuple(p_rows), tuple(q_rows), (F(1, 5), F(1, 2), F(4, 5)))
    print(f"three vertices: 40 ordered pairs, {atoms} atom inequalities")
    print(f"full-atom and hole-filling inequalities also passed on {law.cache_info().currsize} kernel/sleep-rate inputs")
