# Nonogram Solver — BP + Decimation

![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/kansudo/nonogram-solver-01-run-20261202/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/kansudo/nonogram-solver-01-run-20261202/reward.svg)

Entry for [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202).

## How it works

`main.ts` (Node 22, no dependencies) solves all 10 puzzles of a set in one run:

1. **Exact line solving** — each row/column clue is a finite automaton; a
   forward-backward DP over it finds every cell all valid arrangements agree
   on. This alone barely moves random planted grids (~91% of a 60×70 grid's
   cells stay unknown), so it is used as a checker and cascade, not the solver.
2. **Loopy belief propagation** — row and column clue factors exchange
   messages (same DP, soft weights, damping 0.5) until convergence. On the
   practice set the marginals are near-certain for ~99% of cells.
3. **Decimation** — fix the most certain cells (belief beyond 0.45 from 0.5),
   each checked against its row and column by an exact forward DP (the
   opposite value is tried when the preferred one is infeasible), then cascade
   with exact line solving and repeat.
4. **Repair** — a fix that later exposes a contradiction is repaired by
   flipping or unfixing a cell of the line that exposes it; a last-resort
   repair unfixes the least-certain 10% of fixed cells.
5. **Budget** — work is counted in line-DP calls (never wall time), with a
   per-puzzle and a global cap, so two runs write identical bytes and a run
   always finishes inside the 60 s wall. A puzzle that runs out of budget is
   still answered with a valid-format grid (unknown cells as `.`).

## Results (local)

| set | score | time |
| --- | --- | --- |
| practice (kit) | 900,000 (9/10) | ~15 s |
| fresh set 1 (same generator, new seed) | 1,000,000 (10/10) | ~7 s |
| fresh set 2 | 800,000 (8/10) | ~13 s |
| fresh set 3 | 800,000 (8/10) | ~10 s |

House baseline `line-guess 1.0.0` scores 200,000 (2/10) on the practice set.
