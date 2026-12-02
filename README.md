# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/dickiyudi/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/dickiyudi/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver in a single `main.ts` — exact line solving (forward/backward DP over block placements) + propagation + exhaustive cell probing to a fixpoint + cell-branching DFS on the residual. Deterministic (fixed work budgets, no clock, no unseeded randomness), Node 22, no dependencies, no model calls.

## Practice results

| Puzzle | Size | Solved |
|--------|------|--------|
| i001 | 22×17 | ✅ |
| i002 | 23×20 | ✅ |
| i003 | 30×24 | ✅ |
| i004 | 26×21 | ✅ |
| i005 | 44×43 | ✅ |
| i006 | 49×40 | ✅ |
| i007 | 61×66 | ❌ |
| i008 | 60×67 | ❌ |
| i009 | 65×69 | ❌ |
| i010 | 65×68 | ❌ |

**Practice score: 6/10 = 600,000 / 1,000,000.** Total wall ~17.6 s locally (limit 60 s). Two full runs produce byte-identical outputs.

## Does it beat the baseline?

Yes, decisively. Head-to-head on the same practice set vs the house baseline line-guess 1.0.0 (line solving only, no search): **baseline 2/10 = 200,000 — this solver 6/10 = 600,000.**

## Run

`node main.ts` — reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt` (creating the directory), smallest puzzle first. 60 s wall for all 10 puzzles; budgets are counted in deterministic work units, never wall-clock time, so two executions are byte-identical.

## How it works

- **Exact line solver**: forward/backward DP over block placements; a cell is forced only if every consistent placement agrees. Verified against brute-force enumeration on 4,000 random lines (0 mismatches).
- **Propagation**: queue of rows/columns; seeded propagation after each change.
- **Exhaustive cell probing**: every unknown cell is tried both ways with propagation; a value that contradicts is ruled out, forcing the other. Repeated to a fixpoint — this is what cracks the loose 40–50 puzzles (e.g. i005 goes from 1,874 unknowns to 26 in ~7 rounds).
- **DFS**: cell branching on the small residual (first unknown cell of the line with the fewest unknowns, filled first, then empty), with probing at every node.
- **Work budgets** (deterministic): ≤900 cells → 60,000; ≤2,500 → 250,000; larger → 100,000. The 60–70 puzzles are extremely loose (cheapest line has ≥5,000 consistent placements) and resist this approach even at 6,000,000 work — hence the hard cap, to keep the total wall time far under the limit.

Bounty: https://make.fun/bounty/nonogram-solver-01-run-20261202 — $150 USDC, 50 paid places, 1st $30, ends 4 Dec 2026 19:00 WIB.
