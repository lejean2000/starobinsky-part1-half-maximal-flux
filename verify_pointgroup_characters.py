#!/usr/bin/env python3
"""Check the charge conditions used in the untwisted point-group bounds."""

from itertools import combinations, product

# Each row gives the cyclic orders and the three characters in their dual group.
GROUPS = {
    "Z2 x Z2": ((2, 2), ((1, 0), (1, 1), (0, 1))),
    "Z2 x Z4": ((2, 4), ((1, 0), (1, 1), (0, 3))),
    "Z2 x Z6": ((2, 6), ((1, 0), (1, 1), (0, 5))),
    "Z2 x Z6 prime": ((2, 6), ((1, 1), (1, 4), (0, 1))),
    "Z3 x Z3": ((3, 3), ((1, 0), (2, 1), (0, 2))),
    "Z3 x Z6": ((3, 6), ((1, 0), (2, 1), (0, 5))),
    "Z4 x Z4": ((4, 4), ((1, 0), (3, 1), (0, 3))),
    "Z6 x Z6": ((6, 6), ((1, 0), (5, 1), (0, 5))),
    "Z3": ((3,), ((1,), (1,), (1,))),
    "Z6-I": ((6,), ((1,), (1,), (4,))),
    "Z8-I": ((8,), ((1,), (2,), (5,))),
    "Z8-II": ((8,), ((1,), (3,), (4,))),
    "Z12-I": ((12,), ((1,), (4,), (7,))),
    "Z12-II": ((12,), ((1,), (5,), (6,))),
}

SIGN_SUBGROUP = {"Z2 x Z2", "Z2 x Z4", "Z2 x Z6", "Z2 x Z6 prime",
                 "Z4 x Z4", "Z6 x Z6"}
VANISHING = {"Z2 x Z6 prime", "Z3 x Z3", "Z3 x Z6", "Z4 x Z4", "Z6 x Z6",
             "Z3", "Z6-I", "Z12-I"}
ACYCLIC = {"Z8-I", "Z8-II", "Z12-II"}


def difference(a, b, orders):
    return tuple((x - y) % order for x, y, order in zip(a, b, orders))


def check_characters():
    for name, (orders, charges) in GROUPS.items():
        rank = len(orders)
        zero = (0,) * rank
        assert zero not in charges
        assert tuple(sum(column) % order for column, order in zip(zip(*charges), orders)) == zero
        conjugates = tuple(difference(zero, q, orders) for q in charges)
        tangent = set(charges + conjugates)
        real = {a for a in range(3) if charges[a] == conjugates[a]}
        differences = {(a, b): difference(charges[a], charges[b], orders)
                       for a, b in combinations(range(3), 2)}

        if name in SIGN_SUBGROUP:
            assert all(order % 2 == 0 for order in orders)
            involutions = product((0, 1), repeat=rank)
            signs = {
                tuple(sum(qi * gi for qi, gi in zip(q, g)) % 2 for q in charges)
                for g in involutions
            }
            assert signs == {(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)}
            assert len(real) <= 1 or name == "Z2 x Z2"
            print(f"{name}: all three sign characters, {len(real)} real planes")

        if name in VANISHING:
            assert not real and all(dq not in tangent for dq in differences.values())
            print(f"{name}: no compensating difference character")

        if name in ACYCLIC:
            blocked = {(a, b) for (a, b), dq in differences.items()
                       if a not in real and b not in real and dq not in tangent}
            assert blocked
            assert len(tangent) == 6 - len(real)
            for a, b in differences.keys() - blocked:
                c, = set(range(3)) - {a, b}
                if real:
                    # Only edges with one real endpoint remain. Their complex
                    # middle leg is unique and the reverse-edge QC uses stack
                    # orthogonality at the real endpoint.
                    assert len({a, b} & real) == 1
                else:
                    # The swapped contraction is absent for at least one choice
                    # of outer endpoint in the proposed two-cycle.
                    assert any(difference(charges[c], charges[end], orders) not in tangent
                               for end in (a, b))
            print(f"{name}: missing complex edge and all two-cycles excluded")


if __name__ == "__main__":
    check_characters()
