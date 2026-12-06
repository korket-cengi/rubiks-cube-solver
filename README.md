# Rubik's Cube Solver — Two-Phase, Written From Scratch

[![make.fun](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)

An original two-phase Rubik's Cube solver for the [make.fun bounty](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206) "Build the best Rubik's Cube solver, 6 December 2026" ($150, 50 paid places).

## How it works

`main.ts` (Node 22, standard library only) reads the 10 scrambled cubes of a set from `/input/<id>/cube.txt` and writes a move string for each to `/output/<id>/solution.txt`.

- **Phase 1** — an IDA* search over the twist / flip / slice coordinates brings the cube into the subgroup G1 (all corners and edges oriented, slice edges inside the UD slice), guided by pruning tables built at run time by BFS, including a combined twist+flip table (2,187 × 2,048 states) that makes the search affordable.
- **Phase 2** — an IDA* inside G1 over the corner / UD-edge / slice-edge permutation coordinates (only U/D quarter turns and R/L/F/B half turns).
- **Improvement loop** — many phase-1 solutions are enumerated; for each G1 state, phase 2 runs only when it can still beat the best total found so far, and each phase-2 attempt is capped in nodes so one bad state cannot eat the cube's budget.

Everything is deterministic: all searches are bounded by node counts, never by the clock, so two runs write byte-identical output. No network, no randomness, no clock reads.

## Results (practice set)

| | Score |
|---|---|
| This solver | **636,474** |
| House baseline (two-phase 1.0.0) | 585,405 |

Practice solutions average 20.4 moves (19–22 per cube). Runtime ~8.5 s for the whole set on the practice run (limit 60 s). Repository is a single 21 KB source file plus this README and the MIT license.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see [LICENSE](LICENSE).
