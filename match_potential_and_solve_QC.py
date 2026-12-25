#!/usr/bin/env python3
"""Check the parent potential against solution A of BBDFS, table 5."""
import numpy as np
from verify_nilpotent_warped import V_parent_15, V_N1_aniso, build_f_from_Ltilde, parent_qcs


def set_sym(Lam, al, i, j, k, val):
    for p in [(i,j,k),(i,k,j),(j,i,k),(j,k,i),(k,i,j),(k,j,i)]:
        Lam[al, p[0], p[1], p[2]] = val


def benchmark():
    # Benchmark 1: Solution A of arXiv:2406.15310 Table 5 at the origin
    Lam_solA = np.zeros((2, 5, 5, 5))
    set_sym(Lam_solA, 0, 2, 2, 2, -1.0)
    set_sym(Lam_solA, 0, 3, 3, 3, (np.sqrt(5) + 3 * np.sqrt(13)) / 14.0)
    set_sym(Lam_solA, 1, 2, 2, 3, -(11.0 + np.sqrt(65)) / 14.0)
    set_sym(Lam_solA, 0, 1, 2, 3, -1.0)
    set_sym(Lam_solA, 0, 0, 2, 2, -1.0)
    set_sym(Lam_solA, 0, 2, 2, 4, (5 * np.sqrt(10) + np.sqrt(26)) / 14.0)
    f = build_f_from_Ltilde(Lam_solA)
    assert max(parent_qcs(f)) < 1e-13
    V_A = V_parent_15(f)
    assert abs(V_N1_aniso(Lam_solA) - V_A) < 1e-14
    V_A_exact = -3.0 * (61.0 + 3.0 * np.sqrt(65.0)) / 1568.0
    assert abs(V_A - V_A_exact) < 1e-14
    print(f"BBDFS solution A at unit scale: V = {V_A:.12f}, QC1 = QC2 = 0")


if __name__ == "__main__":
    benchmark()
