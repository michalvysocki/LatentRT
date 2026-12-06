# AGENTS.md — LatentRT

LatentRT is a lightweight execution engine for predictive world models. It runs a learned
dynamics model `z_{t+1} = f(z_t, a_t)` as multi-step rollouts of N candidate action sequences.
Each candidate is scored by an application cost function, and the engine reports the best
completed candidate. Execution happens in budgeted chunks, without heap allocation, and
targets both microcontrollers and host machines.

## Roles

- **Architecture and contracts** are decided by the project owner with Claude. They live in
  `core/include/latentrt/lrt.h` (the public API contract), in this file and in the nested
  `AGENTS.md` files.
- **Implementation** is done by Codex, one task at a time, from a spec in `tasks/`.
- If a task seems to conflict with the contract, or the contract seems wrong or incomplete,
  **do not change the contract and do not work around it**. Implement what you can and
  describe the problem under "Contract questions" in your report.

## Files you must not change unless the task explicitly says so

- `core/include/latentrt/lrt.h`. Function signatures, public structs and documented semantics
  are the contract. Private fields of `lrt_job_t` may change only when a task allows it.
- `AGENTS.md`, `core/AGENTS.md`, `CLAUDE.md`, `LICENSE`, `README.md`
- `tasks/` specs, except appending your report to the task you are working on.

## Repository layout

```
core/include/latentrt/lrt.h   public C11 API (contract)
core/src/                     core implementation (C11)
tests/core/                   core tests (C)
tests/lrt_test.h              minimal test helper header
cmake/                        toolchain files (arm-none-eabi.cmake)
scripts/check.sh              the single "is it done?" check
tasks/                        task specs (git-ignored, local)
```

Planned later, do not create them until a task asks: `plan/` (planner library),
`python/` (exporter, reference models; uv + pytest), `examples/`, `benchmarks/`.

## Build and test

Requirements (Homebrew): `cmake`, `ninja`, `clang-format`, `llvm` (for `clang-tidy`, which
lives at `/opt/homebrew/opt/llvm/bin` and is not on PATH), and `gcc-arm-embedded` (cask).
Presets use Ninja. Do not use Unix Makefiles: macOS make 3.81 compares file times at
1-second resolution and can skip rebuilds after quick edits.

```bash
scripts/check.sh               # everything: format, clang-tidy, 3 host presets, Cortex-M4 build + guards
scripts/check.sh --fix-format  # apply clang-format to core/ and tests/
```

Single presets, for a faster loop while working:

```bash
cmake --preset debug && cmake --build --preset debug && ctest --preset debug
cmake --preset asan-ubsan && cmake --build --preset asan-ubsan && ctest --preset asan-ubsan
cmake --preset release && cmake --build --preset release && ctest --preset release
cmake --preset lint && cmake --build --preset lint              # clang-tidy on core
cmake --preset cortex-m4 && cmake --build --preset cortex-m4    # cross build of core
```

The host presets come from task M1-01, and `lint`, `cortex-m4` and `scripts/check.sh` come
from task M1-01b. A command does not work until its task is done.

## Architecture rules (summary of closed decisions)

1. **The core executes and does not plan.** A job evaluates the N candidate action sequences it
   is given, strictly in index order. Generating candidates (CEM/MPPI, randomness) belongs to a
   separate `plan/` library that depends on core. The core never depends on the planner.
2. **Model is a static-shape fp32 MLP.** Its input is `[z, a]`, each layer has activation
   NONE/RELU/TANH, and the `residual` flag gives `z' = z + out`. Weights are `W[out][in]`
   row-major (the `nn.Linear` layout). There are no other operators.
3. **Cost comes from callbacks.** `stage_cost(z_next, a, t, ctx)` runs after each step and the
   optional `terminal_cost(z_H, ctx)` runs at the end. A candidate's cost is their float sum.
   A non-finite cost marks the candidate INVALID. The best candidate wins by strict `<`, so on
   a tie the lower index wins.
4. **Budget is weighted work.** One unit is one layer of one step of one candidate, and its
   work is `in*out + out`. Execution may stop only between units. The first unit always runs
   when `max_work > 0`.
5. **Memory comes from the caller.** The core has no heap, no globals, no mutable `static`
   variables and no OS calls. The arena layout is defined by `LRT_JOB_ARENA_SIZE` in `lrt.h`.
6. **Determinism.** Outputs must be bit-identical regardless of how work is split across
   `lrt_job_step` calls. Summation order is fixed as documented in `lrt.h`. Never use
   `-ffast-math`. The core is built with `-ffp-contract=off`.
7. **Prediction only.** LatentRT never commands actuators.

## Definition of done (every task)

- **`scripts/check.sh` passes.** It covers formatting, clang-tidy, warning-free builds and tests
  in `debug` / `asan-ubsan` / `release`, the Cortex-M4 cross build, and the no-allocation and
  no-double guards. (Before M1-01b exists, the three host presets must build and pass `ctest`.)
- New behaviour has tests, and every edge case named in the task has a test.
- The code follows `core/AGENTS.md` for anything under `core/`.
- A report is appended to the task file (see below).

## Task workflow

1. Read the task file in `tasks/`, the contract (`lrt.h`) and the relevant `AGENTS.md` files.
2. Stay within the task's scope, and touch only the files it lists as in scope.
3. Do not commit. Leave changes in the working tree for review.
4. Append a `## Report` section to the task file with these parts:
   - **Done**: what was implemented, file by file.
   - **Commands run**: the exact build and test commands with a pass/fail summary.
   - **Deviations**: anything that differs from the spec, and why.
   - **Contract questions**: problems with `lrt.h` or the spec. Write "none" if there are none.
