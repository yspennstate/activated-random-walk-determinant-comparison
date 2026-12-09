"""Independent exact checks for the determinant comparison and the tile constants.

Pure standard library.  Run from any directory:  python3 -B check_independent.py
Output is written to standard output; the recorded run is data/independent.txt.

Part 1 computes the exact-sampler law pi_P (stabilize one active particle per
site, killed jump matrix P, site-dependent sleep probabilities q_x) by solving
the absorbing Markov chain of the stack dynamics in exact rational arithmetic.
Unlike check_kernels.py, the lowest-index unstable site is toppled and a sleep
instruction read at a site carrying two or more particles is consumed without
effect (a self-loop of the chain), so the abelian property is exercised through
a different legal toppling order.  It checks, atom by atom,
  (a) stationarity of pi_P under one addition at every site (Levine-Liang Thm 1),
  (b) det(I-P) pi_P <= det(I-Q) pi_Q for random 0 <= Q <= P (Theorem A),
      including reducible and directed kernels,
  (c) the full-atom bound and the hole-filling bound.

Part 2 evaluates the constants of the planar tiling argument at sleep rate 1.
"""

from fractions import Fraction as F
from math import cos, log, sin, pi
from random import Random


def det(matrix):
    a = [list(map(F, row)) for row in matrix]
    n = len(a)
    d = F(1)
    for j in range(n):
        p = next((i for i in range(j, n) if a[i][j] != 0), None)
        if p is None:
            return F(0)
        if p != j:
            a[j], a[p] = a[p], a[j]
            d = -d
        d *= a[j][j]
        for i in range(j + 1, n):
            if a[i][j] != 0:
                f = a[i][j] / a[j][j]
                for k in range(j, n):
                    a[i][k] -= f * a[j][k]
    return d


def laplacian(kernel):
    n = len(kernel)
    return [[F(int(i == j)) - kernel[i][j] for j in range(n)] for i in range(n)]


def step(state, kernel, q):
    """Topple the lowest-index unstable site.  State entries: -1 sleeping,
    0 empty, k>0 active particles.  Yields (next_state, probability)."""
    i = next(j for j, c in enumerate(state) if c > 0)
    s = list(state)
    if state[i] == 1:
        s[i] = -1
    yield tuple(s), q[i]                      # sleep instruction (no effect at piles)
    out = F(1) - sum(kernel[i])
    for j, pj in enumerate(kernel[i]):
        if pj:
            s = list(state)
            s[i] -= 1
            s[j] = abs(s[j]) + 1
            yield tuple(s), (1 - q[i]) * pj
    if out:
        s = list(state)
        s[i] -= 1
        yield tuple(s), (1 - q[i]) * out


def stabilize_law(start, kernel, q):
    """Exact law of the stabilization of `start` (distribution over stable states)."""
    if max(start) <= 0:
        return {start: F(1)}
    states, index, rows = [start], {start: 0}, []
    for s in states:
        row = {}
        for t, p in step(s, kernel, q):
            row[t] = row.get(t, 0) + p
            if max(t) > 0 and t not in index:
                index[t] = len(states)
                states.append(t)
        rows.append(row)
    m = len(states)
    # Solve h = e_start^T (I - T)^{-1} restricted to transient states (visit counts),
    # by sparse Gauss-Seidel-free exact elimination on the transposed system.
    A = [dict() for _ in range(m)]          # A[col][row] for system (I - T)^T h = e
    for i, row in enumerate(rows):
        A[i][i] = A[i].get(i, 0) + 1
        for t, p in row.items():
            if t in index:
                j = index[t]
                A[j][i] = A[j].get(i, 0) - p
    b = [F(0)] * m
    b[0] = F(1)
    # Gaussian elimination on equations indexed by j (row dicts A[j] over unknowns i).
    eq = [dict(A[j]) for j in range(m)]
    order = []
    for col in range(m):
        piv = next((r for r in range(col, m) if eq[r].get(col, 0) != 0), None)
        eq[col], eq[piv] = eq[piv], eq[col]
        b[col], b[piv] = b[piv], b[col]
        pv = eq[col][col]
        for r in range(col + 1, m):
            f = eq[r].get(col, 0)
            if f:
                f = f / pv
                for k, v in eq[col].items():
                    eq[r][k] = eq[r].get(k, 0) - f * v
                    if eq[r][k] == 0:
                        del eq[r][k]
                b[r] -= f * b[col]
    h = [F(0)] * m
    for col in reversed(range(m)):
        acc = b[col] - sum(v * h[k] for k, v in eq[col].items() if k > col)
        h[col] = acc / eq[col][col]
    law = {}
    for i, row in enumerate(rows):
        for t, p in row.items():
            if max(t) <= 0:
                law[t] = law.get(t, 0) + h[i] * p
    assert sum(law.values()) == 1
    return law


def exact_sampler(kernel, q):
    return stabilize_law(tuple([1] * len(kernel)), kernel, q)


def add_and_stabilize(law, site, kernel, q):
    out = {}
    for s, p in law.items():
        t = list(s)
        t[site] = abs(t[site]) + 1
        for u, r in stabilize_law(tuple(t), kernel, q).items():
            out[u] = out.get(u, 0) + p * r
    return out


def green_diag(kernel, x):
    a = laplacian(kernel)
    minor = [[a[i][j] for j in range(len(a)) if j != x] for i in range(len(a)) if i != x]
    return det(minor) / det(a)


def irreducible(kernel):
    n = len(kernel)
    for s in range(n):
        seen, todo = {s}, [s]
        while todo:
            i = todo.pop()
            for j in range(n):
                if kernel[i][j] and j not in seen:
                    seen.add(j)
                    todo.append(j)
        if len(seen) < n:
            return False
    return True


def random_pair(rng, n, denom):
    """Random substochastic P with killing reachable, and Q <= P entrywise."""
    while True:
        P, Q = [], []
        for _ in range(n):
            cuts = sorted(rng.randrange(denom + 1) for _ in range(n + 1))
            row = [F(cuts[j + 1] - cuts[j], denom) for j in range(n)]
            P.append(row)
            Q.append([F(rng.randint(0, int(v * denom)), denom) if rng.random() < 0.6 else v
                      for v in row])
        if det(laplacian(P)) > 0:
            return P, Q


def part1():
    rng = Random(20261208)
    pairs = atoms = stationarity = reducible = 0
    min_ratio = None
    for trial in range(60):
        n = 3 if trial < 48 else 4
        P, Q = random_pair(rng, n, 4 if n == 4 else 6)
        q = [F(rng.randint(1, 5), 6) for _ in range(n)]
        lp, lq = exact_sampler(P, q), exact_sampler(Q, q)
        dp, dq = det(laplacian(P)), det(laplacian(Q))
        assert 0 < dp <= dq
        for s, p in lp.items():
            rhs = dq * lq.get(s, 0)
            assert dp * p <= rhs, (P, Q, s)
            if p:
                r = rhs / (dp * p)
                min_ratio = r if min_ratio is None or r < min_ratio else min_ratio
            atoms += 1
        pairs += 1
        reducible += not irreducible(Q)
        if trial < 12:
            for site in range(n):
                assert add_and_stabilize(lp, site, P, q) == lp
                stationarity += 1
        full = tuple([-1] * n)
        bound = F(1)
        for x in range(n):
            g = green_diag(P, x)
            lam = q[x] / (1 - q[x])
            bound *= lam * g / (1 + lam * g)
        assert lp.get(full, 0) <= bound
        for s, p in lp.items():
            w = p
            for x, c in enumerate(s):
                if c == 0:
                    w *= q[x]
            assert w <= lp.get(full, 0)
    print(f"Theorem A: {pairs} random pairs Q<=P (n=3,4; {reducible} with Q reducible), {atoms} atoms, 0 violations, "
          f"min ratio rhs/lhs = {float(min_ratio):.6f}")
    print(f"Levine-Liang stationarity: {stationarity} (kernel, addition site) pairs exact")
    print("full-atom bound and hole-filling bound: passed on all 60 kernels")


def part2(lam=1.0):
    # Green bound on the k x k square via the sine spectral formula.
    worst = 0.0
    for k in range(2, 41):
        s = [[sin(pi * i * x / (k + 1)) for x in range(1, k + 1)] for i in range(1, k + 1)]
        c = [cos(pi * i / (k + 1)) for i in range(1, k + 1)]
        ev = [[1 - 0.5 * (ci + cj) for cj in c] for ci in c]
        gmax = 0.0
        for x1 in range(k):
            for x2 in range(k):
                g = 0.0
                for i in range(k):
                    for j in range(k):
                        g += (4 / (k + 1) ** 2) * s[i][x1] ** 2 * s[j][x2] ** 2 / ev[i][j]
                gmax = max(gmax, g)
        worst = max(worst, gmax / (8 * (1 + log(k))))
    print(f"max_x G_[1,k]^2(x,x) / (8(1+log k)) over 2<=k<=40: {worst:.4f} (<= 1)")
    b = lambda k: log(1 + 1 / (8 * lam * (1 + log(k))))
    k0 = next(k for k in range(2, 10**6) if k * b(k) > 4 * log(4))
    c_at_k0 = (b(k0) - 4 * log(4) / k0) / 4
    best = max(range(k0, 200000), key=lambda k: b(k) - 4 * log(4) / k)
    c_best = (b(best) - 4 * log(4) / best) / 4
    print(f"lambda={lam}: smallest tile side k with k b_k > 4 log 4 is {k0}; "
          f"c0 = (b_k - 4 log4/k)/4 = {c_at_k0:.3e}; best k = {best}, c0 = {c_best:.3e}")
    qq = lam / (1 + lam)
    h = lambda d: -d * log(d) - (1 - d) * log(1 - d)
    lo, hi = 1e-15, 0.5
    for _ in range(200):
        mid = (lo + hi) / 2
        if h(mid) + mid * log(1 / qq) < c_best / 2:
            lo = mid
        else:
            hi = mid
    print(f"largest delta with h(delta)+delta log(1/q) < c0/2 at best k: {lo:.3e}")


if __name__ == "__main__":
    part1()
    part2()
