# Rubik's Cube Solver (make.fun — rubiks-cube-solver-01)

A deterministic Kociemba two-phase solver in a single TypeScript file
(`main.ts`, Node 22, built-ins only, no installs).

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
  All move and pruning tables are generated at runtime by BFS — all
  pairwise phase-1 tables (twist×slice, flip×slice, twist×flip), strong
  phase-2 tables (corner×slicepos, edge×slicepos), plus a
  (cornerPerm × slice) table used as a total-length bound.
- **Optimal-seeking loop**: exact-length searches (total L, descending
  from the incumbent) enumerate many phase-1 prefixes per (L, p) and
  complete each with an optimal phase 2; phase-2 results are cached by
  G1 state (only proven failures are cached).
- **Variants**: every cube is also attacked as its inverse and under
  the diagonal-axis rotations (S_URF3 family); solutions are mapped
  back. The inverse variant is tried first in the deep-dive phase —
  empirically it yields the deepest descents.
- **Budgeting is node-count only** (never wall-clock), so two runs are
  byte-identical: Phase A exhaustive classic enumeration, Phase D
  concentrated deep dives (50M-node slices, chained descent, per-job
  cap) on the worst cubes, Phase C broad shallow descent rounds over
  all six variants.
- Every candidate is reduced (merge/cancel, incl. commuting opposite
  faces) and **verified in memory against the input facelets** before
  being accepted.

See `TESTING.md` for measured results.
