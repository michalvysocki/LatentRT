# AGENTS.md — core/ (C11 runtime)

These rules add to the root `AGENTS.md` and apply to everything under `core/`. They also apply
to code in `tests/` where it is noted.

## Language and portability

- Use strict C11 (`-std=c11`) with no compiler extensions. The code must also compile for
  Cortex-M (arm-none-eabi-gcc), so do not use anything host-only.
- Only these headers are allowed in core sources: `<stdint.h>`, `<stddef.h>`, `<stdbool.h>`,
  `<string.h>` (`memcpy`, `memset`), `<math.h>` (`tanhf`, `isfinite`), and the project's own
  headers.
- **Forbidden in core:** `malloc`, `calloc`, `realloc`, `free`, `<stdio.h>`, `<stdlib.h>`,
  `<assert.h>`, `<time.h>`, threads, and any OS or platform header. Errors are reported only
  through `lrt_status_t`. The no-allocation guard test checks the compiled library for these
  symbols.
- No global or `static` mutable variables. `static const` tables and `static` functions are
  fine.

## Numerics

- Use `float` only. Write float literals with an `f` suffix (`0.0f`), use `tanhf`, not `tanh`,
  and make sure nothing promotes to `double` (`-Wdouble-promotion` is on). On Cortex-M4 any
  `double` becomes a soft-float call, and the ARM guard in `scripts/check.sh` rejects those
  calls.
- The dense kernel must follow the exact summation order in `lrt.h`: `acc = b[j]`, then
  `acc += W[j*in+i] * x[i]` for i ascending. Do not reorder, unroll into multiple
  accumulators, or vectorise in a way that changes the order.
- ReLU is `x < 0.0f ? 0.0f : x`: NaN passes through, so a broken candidate still ends up
  INVALID. Keep it the same everywhere. Only NaN is guaranteed to reach the cost: ReLU maps -inf
  to 0 and tanh maps +-inf to +-1, as in PyTorch.
- Determinism across chunking is the central property. A chunked run and a single-call run must
  produce identical bits.

## API implementation rules

- Every public function checks its pointer arguments and returns `LRT_ERR_ARG` rather than
  dereferencing NULL. On error it has no side effects (as documented in `lrt.h`).
- Integer arithmetic on sizes uses `size_t` / `uint32_t` with explicit overflow checks. Never
  rely on signed overflow.
- The model descriptor and actions are read-only. Never cast away `const`.
- Internal helpers are `static` in their `.c` file, or are declared in
  `core/src/lrt_internal.h` with the prefix `lrt__` (double underscore). Public symbols use
  the `lrt_` prefix only.

## Style

- Format with `.clang-format` (4 spaces, 100 columns).
- Start each source file with:
  ```c
  /* SPDX-License-Identifier: Apache-2.0
   * Copyright 2026 The LatentRT Authors
   */
  ```
- Comments explain *why* (invariants, contract references), not *what*.

## Tests (`tests/core/`)

- Use plain C with `tests/lrt_test.h`. There is no external framework.
- Tests may use `<stdio.h>`, `<stdlib.h>` and `<math.h>`. Only the core library is restricted.
- Use small hand-written models (`lrt_model_t` literals) with weights chosen so results can be
  checked by hand.
- Compare floats bit-exactly (`memcmp`) whenever determinism is the property being tested.
  Use a tolerance only for checks against mathematically exact values.
- Some bugs show only in one build: a lost `-ffp-contract=off` only in `release`, `double` only
  in the Cortex-M4 symbol guard. Never drop a preset from `scripts/check.sh`.
