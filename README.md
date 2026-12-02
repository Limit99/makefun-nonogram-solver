# Nonogram Solver

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Limit99/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Limit99/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty on make.fun. One program, `main.ts` (plain JavaScript, Node 22), answers all 10 instances of a set in one run: it reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for each instance.

## Design

The puzzles are random grids at ~50% density, and the generator keeps only
puzzles that line solving alone cannot finish — so exact line solving leaves
~99% of the cells unknown on the big instances. The solver is layered:

1. **Exact line solving.** A forward/backward placement DP (`lineDeduce`)
   propagated to a fixed point, plus single-cell probing and a bounded
   depth-first search that branches on the most constrained line
   (`solveExact`). This alone solves the 15–30/side puzzles.
2. **Row DFS (the main engine).** Places one row at a time. Each column
   clue is a small DFA; suffix log-completion counts say how many ways
   each column can still finish from any DFA state. Row placements are
   sampled weighted by those counts, tried best-first, and the search
   backtracks on dead ends with seeded restarts. A one-row lookahead —
   the number of feasible placements of the next row, counted by DP —
   prunes placements that strand the next row. This is what solves the
   15–30/side puzzles that exact DFS misses, and the 40–50/side puzzle
   the exact DFS catches in 109 nodes.
3. **Best-effort fallback.** The leftmost valid placement of every row,
   so every instance always gets a well-formed `solution.txt` (rows
   satisfy their clues; columns may not).

Every budget is a fixed count of work (DFS nodes, probe trials, sampled
placements) — never wall-clock time — and every random draw comes from a
xoshiro128\*\* stream seeded by an FNV-1a hash of the puzzle text, so two
runs on the same set produce byte-identical output (verified: two runs on
the practice set diff clean).

## Files

- `main.ts` — the whole solver, no dependencies, no network, no clock reads
- `README.md` — this file
- `LICENSE` — MIT

## How to run locally

```sh
# From the kit's practice set (or any set laid out as <dir>/<id>/puzzle.txt):
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output node main.ts
```

No build step and no dependencies — `main.ts` is plain JavaScript and runs
directly on Node 22+. Without the environment variables it reads `/input`
and writes `/output`, as the grader does.

## Local results

Practice set (kit `practice/`, drawn from drand round 34439915), Node 24,
pinned to 1 CPU with `taskset -c 0`:

| instance | size | result |
|---|---|---|
| i001 | 22×17 | solved (row DFS) |
| i002 | 23×20 | solved (row DFS) |
| i003 | 30×24 | solved (row DFS) |
| i004 | 26×21 | solved (row DFS) |
| i005 | 44×43 | unsolved |
| i006 | 49×40 | solved (exact DFS, 109 nodes) |
| i007 | 61×66 | unsolved |
| i008 | 60×67 | unsolved |
| i009 | 65×69 | unsolved |
| i010 | 65×68 | unsolved |

**Practice score: 500,000 / 1,000,000** (5 of 10 solved). House baseline
(line-guess 1.0.0) scores **200,000** on the same set (i001, i003 only).

Two fresh sets drawn from the kit generator with different seeds, same
conditions:

| set | solved | score | time (1 CPU) |
|---|---|---|---|
| fresh-aa | i001–i004 | 400,000 | ~4.9 s |
| fresh-bb | i001–i004 | 400,000 | ~4.2 s |

**Practice-set time: ~6.5 s on 1 CPU** (two runs: 6.4 s, 6.6 s). The
grading pod is ~3.4× slower than this VM, so the projected pod time is
~22 s — comfortably inside the 60 s wall budget. The 40–70/side puzzles
stay unsolved: their first rows admit only ~1% of placements that keep
the next row feasible, and per-column completion counts do not predict
that joint feasibility — that is the open problem for this entry.

## License

MIT — see [LICENSE](LICENSE).
