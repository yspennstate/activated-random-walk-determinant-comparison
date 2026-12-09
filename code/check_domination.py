"""Certify the one-entry bound on all atoms of small intervals by integer arithmetic."""

from collections import defaultdict
from fractions import Fraction


def terminal_distribution(n, q_numerator, tolerance_bits=65):
    """Sleep probability q_numerator/4. Return bounds with denominator 8^steps."""
    initial = (1,) * n
    active = {initial: 1}
    stable = {}
    denominator = 1
    transitions = {}
    steps = 0
    while (sum(active.values()) << tolerance_bits) > denominator:
        upcoming = defaultdict(int)
        stable = {x: 8 * weight for x, weight in stable.items()}
        for state, weight in active.items():
            if state not in transitions:
                i = next(i for i, count in enumerate(state) if count > 0)
                sleeping = list(state)
                if state[i] == 1:
                    sleeping[i] = -1
                moves = [(tuple(sleeping), 2 * q_numerator)]
                for j in (i - 1, i + 1):
                    landing = list(state)
                    landing[i] -= 1
                    if 0 <= j < n:
                        landing[j] = abs(landing[j]) + 1
                    moves.append((tuple(landing), 4 - q_numerator))
                transitions[state] = [(x, p, max(x) > 0) for x, p in moves]
            for new_state, p, is_active in transitions[state]:
                target = upcoming if is_active else stable
                target[new_state] = target.get(new_state, 0) + p * weight
        active = upcoming
        denominator *= 8
        steps += 1
    residual = sum(active.values())
    assert residual + sum(stable.values()) == denominator
    return stable, residual, denominator, steps


def check(n, length, q_num, laws):
    full, residual, den, steps = laws[n]
    block, _, block_den, _ = laws[length]
    marginal = defaultdict(int)
    for state, weight in full.items():
        marginal[state[:length]] += weight
    assert len(block) == 2 ** length
    # Upper-bound each numerator with the total unresolved mass; lower-bound
    # each denominator with the mass already absorbed in that atom.
    largest = max(Fraction((marginal[x] + residual) * block_den, den * block[x])
                  for x in block)
    bound = Fraction((length + 1) * (n + 1 - length), n + 1)
    assert largest <= bound
    print(n, length, q_num / 4, steps, len(block), f"{float(largest):.9f}",
          f"{float(bound):.9f}", sep="\t", flush=True)


if __name__ == "__main__":
    print("n\tlength\tsleep_probability\tfull_steps\tatoms\tcertified_ratio_upper_rounded\tbound_rounded")
    for q_num in (1, 2, 3):
        laws = {}
        for n in range(1, 7):
            laws[n] = terminal_distribution(n, q_num)
            for length in range(1, n):
                check(n, length, q_num, laws)
