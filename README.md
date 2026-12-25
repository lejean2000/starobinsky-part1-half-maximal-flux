# Reproducing the checks

Use this directory as the working directory. The scripts need only the files
here and the four packages in `requirements.txt`. The versions listed there
were tested with Python 3.13.5. To install them in a fresh environment and
run the checks sequentially on a POSIX shell, use

```sh
set -e
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for script in *.py; do
    python "$script"
done
```

For a single calculation, run e.g. `python kk_window.py`. Keep assertions
enabled. Each script prints its results to standard output. Failed checks
give a nonzero exit status. No run depends on output from an earlier run.

## Results and approximate wall times

Equation numbers follow the paper. Times in seconds include imports and use
one BLAS thread. Allow about six minutes for the full set on a comparable
machine. The numerical surveys use fixed seeds. Solver trajectories and the
last digits can vary across platforms.

| Script | Equations and checks | Seconds |
|---|---|---:|
| `verify_cecotti.py` | (2.1)–(2.3) Cecotti potential and covariant masses | 1 |
| `verify_alignment_scope.py` | (1.2), (2.4) and Remark 2.3, exact powers and frame dependence | <1 |
| `match_potential_and_solve_QC.py` | (3.2), (A.4) parent normalisation on solution A | <1 |
| `verify_nilpotent_warped.py` | (3.2), (3.5)–(3.7), (4.1), (4.13), (A.4)–(A.5) cyclic and single-open dictionaries | <1 |
| `verify_three_plane.py` | (A.6) exact potential difference for 250 independent coefficients and 20 numerical checks away from the constraint surface | 2 |
| `verify_slice_spectrum.py` | (4.5)–(4.12), (5.9) potential, transverse masses and goldstino | 9 |
| `verify_pointgroup_characters.py` | Theorem 4.3 and (D.1)–(D.2) exact character tests | <1 |
| `verify_nonfactorisable_orbifolds.py` | Appendix D, lattice map, graph bound (D.3) and seven numerical cases | 131 |
| `verify_multistack_theorem.py` | (5.4)–(5.5), (B.3)–(B.4), (C.1)–(C.9) component identities and witnesses | 14 |
| `verify_sgoldstino_trace.py` | (5.6) trace for different choices of held moduli | 5 |
| `verify_A_spectrum.py` | (5.7)–(5.8) open masses with free and held spectators | 172 |
| `verify_z3_stabilisation.py` | (5.9)–(5.13) and Section 5.4, spectator valleys and sampled endpoints | 17 |
| `verify_weight_deficit.py` | (6.1)–(6.3) tilt, mass thresholds and racetrack barrier | 11 |
| `verify_string_order.py` | (7.1)–(7.3) and Corollary 7.2, dilaton order and frame maps | 3 |
| `verify_loop_boost.py` | (7.1)–(7.2) and Proposition 7.3, radius and dilaton powers | <1 |
| `verify_slice_frames.py` | (8.1)–(8.2) geometric polarisations | <1 |
| `verify_tfold_global.py` | (8.3)–(8.5), (8.7) twist algebra, base scale and conditional packing bound | 6 |
| `kk_window.py` | (5.13), (6.3), (8.5)–(8.6) and Corollary 8.5, covariant doublets and mass ratios | 10 |

Keep the files together. The parent normalisation and the numerical part of
the three-plane check import the cyclic dictionary. The symbolic part of
the three-plane check derives the chiral and parent potentials independently.
The deficit and KK calculations both import the spectator model. The twist
calculation imports the frame basis.

The endpoint and point-group surveys test finite samples only. In the mass
tables, H₀ denotes the asymptotic unperturbed Hubble scale and H∗ its value
at horizon exit on the unperturbed slice. The covariant doublet masses use
the local Hubble scale on the displaced valley.
