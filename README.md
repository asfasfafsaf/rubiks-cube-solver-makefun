# Rubik's Cube Solver (make.fun — rubiks-cube-solver-01)

A deterministic Kociemba two-phase solver in a single TypeScript file
(`main.ts`, Node 22, built-ins only, no installs). Successor of the
solver2 entry (practice 746,360); this version scores **792,704** on
the official practice set.

## Usage

```
node main.ts
```

Reads `/input/<id>/cube.txt` for `i001`..`i010` (54 facelets, Kociemba
order U1..U9 R1..R9 F1..F9 D1..D9 L1..L9 B1..B9) and writes
`/output/<id>/solution.txt` (space-separated moves, standard notation).
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories.

## How it works

- **Two-phase core** with full coordinates (phase 1: twist/flip/slice;
  phase 2: corner permutation, UD-edge permutation, slice position).
  All move and pruning tables are generated at runtime by BFS — the
  pairwise phase-1 tables (twist×slice, flip×slice, twist×flip),
  strong phase-2 tables (corner×slicepos, edge×slicepos), plus a
  (cornerPerm × slice) table used as a total-length bound.
- **Exact phase-1 bound (the new lever)**: a symmetry-reduced
  flipSlice×twist distance table. flipSlice has 1,013,760 states,
  which collapse to **64,430 classes** under the 16 symmetries of the
  UD axis; a BFS over the reduced (class, twist) space — 64,430 ×
  2,187 ≈ 140.9M entries, nibble-packed to ~70 MB, built at runtime —
  gives the *exact* phase-1 distance up to depth 9 and a capped value
  of 10 beyond it (the true maximum is 12). The bound is admissible
  and dominates the pairwise bound everywhere (mean ≈ 9.50 vs ≈ 7.42),
  which cuts phase-1 enumeration by orders of magnitude at depths
  10–12. Conjugation is computed on facelet label strings, which is
  exact for the mirror symmetries too; self-symmetric classes are
  handled by stamping all equivalent twist conjugates during the BFS.
  Correctness is verified by a built-in dev mode (`SOLVER3_VERIFY=1`):
  class count, invariance of the bound under all 16 conjugations,
  dominance over the pairwise bound on 50k samples, and IDA*
  ground-truth equality/admissibility checks.
- **Search order**: for a total length L, phase-1 depths 8–11 are
  tried before the remaining depths; phase-1 children near the root
  are visited loose-bound-first (two-bucket ordering, depths ≤ 6).
- **Optimal-seeking loop**: exact-length searches (total L, descending
  from the incumbent) enumerate phase-1 prefixes per (L, p) and
  complete each with an optimal phase 2; phase-2 results are cached by
  G1 state (only proven failures are cached).
- **Variants**: every cube is also attacked as its inverse and under
  the diagonal-axis rotations (S_URF3 family); solutions are mapped
  back.
- **Budgeting is node-count only** (never wall-clock), so two runs are
  byte-identical. Budgets were re-tuned around the exact bound: every
  observed success costs ≤ ~3.1M nodes, so slices are small
  (Phase D: 3.5M-node slices, 14M per job, 45M total; Phase C: rounds
  of 2.5M / 6M slices, 16M per job per round, 68M total) and the money
  goes to breadth across variants and cubes instead of futile
  50M-node proofs.
- Every candidate is reduced (merge/cancel, incl. commuting opposite
  faces) and **verified in memory against the input facelets** before
  being accepted.

See `TESTING.md` for measured results.
