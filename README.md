# nonogram-solver-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![make.fun · rank](https://make.fun/badge/nonogram-solver-01-run-20261202/xuqian193/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![make.fun · reward](https://make.fun/badge/nonogram-solver-01-run-20261202/xuqian193/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202) ($150 prize pool). It answers a whole set of 10 nonogram puzzles in one run, writing one `solution.txt` per puzzle.

## Results

| Set | Score | Notes |
| --- | --- | --- |
| Practice (kit) | **1,000,000** (10/10 instances) | `grade-local`, ~4.5 s, byte-identical outputs across two runs |
| House baseline line-guess 1.0.0 (practice) | 200,000 (2/10) | `grade-local`, same kit |
| Generated robustness sets (kit generator, fresh drand rounds) | 700,000 / 900,000 / 900,000 / 800,000 | final set is drawn fresh, so practice alone does not prove generality |

The solver beats the house baseline by 5x on the practice set. The remaining failures on generated sets are all 60–70-side puzzles whose hard core resists belief-propagation decimation; see "Method" for what was tried.

## Method

Pure JavaScript, no dependencies, no network, deterministic (no wall clock, no randomness — work is counted in line solves, and all budgets are work-based).

1. **Exact line solving.** Forward/backward dynamic programming over block placements, iterated to a fixed point over dirty rows and columns, with reused scratch buffers.
2. **Belief propagation.** A factor graph (one row factor + one column factor per cell) with weighted forward/backward DP per line, damped messages, cold-started every round. Measured on generated sets with ground truth: 12 sweeps over-converges loopy BP to confidently-wrong cells in later rounds, while 8 sweeps keeps decimation batches near error-free; warm-starting BP from the previous round was also measured to amplify errors, so every round starts cold.
3. **Agreement decimation.** Cells whose combined row+column belief is ≥ 0.99 are set in one batch, then propagation repeats. A contradiction retries at a stricter threshold (0.999).
4. **Portfolio over sweep counts.** Neither 8 nor 12 sweeps dominates (12 solves puzzles 8 fails; 8 solves puzzles 12 contradicts on), so the solver tries 12 sweeps first, then 8, each with half the per-puzzle work budget.
5. **Endgame.** For a small remainder (≤ 400 unknowns): a probing pass, then a belief-guided probing DFS, then a whole-line placement DFS that branches on the line with the fewest consistent placements. For a large remainder the probe search is skipped (measured: it barely moves a 60–70 remainder) and the placement DFS gets a modest cap — it solves a tractable remainder in a few thousand work and wastes the rest on an intractable one.

Every solution is verified against all row and column clues before it is returned; an unsolved puzzle is answered with its propagated partial grid (unknowns written as `.`).

## How to run

```sh
# The grader runs: node /bot/main.ts  (repo root, Node 22)
# Locally, with a kit practice set:
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` for each puzzle id and writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`#` filled, `.` empty, one line per row). Defaults are `/input` and `/output`.

## Files

- `main.ts` — the whole solver (904 lines, no dependencies)
- `LICENSE` — MIT
- `NOTICE` — algorithmic inspirations and attributions (no upstream code copied)

## Sources and credit

The solver was written from scratch for this competition. Its design was informed by studying the kit's own reference solver and the public nonogram solvers named in the competition rules (nonosolve / FastNonogramSolver, pbnsolve, LalaFrogKK) — their algorithms were studied, none of their code was copied. See `NOTICE` for details.
