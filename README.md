# Rubik's Cube Solver — make.fun entry

A from-scratch Kociemba two-phase solver for make.fun's "Build the best Rubik's Cube solver, 29 November 2026" bounty.

`main.ts` (Node 22, no dependencies) reads each instance's `cube.txt` (54 facelets, Kociemba order) from the input directory and writes `solution.txt` per instance. It builds its move and pruning tables at startup, searches with deterministic node budgets (identical bytes on every run), and combines a continued two-phase search over multiple cube orientations to keep solutions short.

Licensed under MIT.
