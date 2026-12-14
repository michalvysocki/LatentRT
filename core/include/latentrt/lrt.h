/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 *
 * LatentRT core API. A job rolls out N candidate action sequences through a
 * dynamics model z' = f(z, a), scores them with a cost callback and reports
 * the best completed one. No heap, no globals, no OS; work is done in budgeted
 * chunks and results are bit-identical however the work is chunked.
 *
 * Conventions:
 *   - Negative lrt_status_t values are errors; an erroring call has no effect.
 *   - Query functions return 0 / NULL for a NULL or invalid argument.
 *   - "Never begun" means a zero-initialised lrt_job_t (lrt_job_t job = {0};).
 */
#ifndef LATENTRT_LRT_H
#define LATENTRT_LRT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LRT_ABI_VERSION 1u          /* must match lrt_model_t.abi_version */
#define LRT_ARENA_ALIGN 16u         /* required arena alignment, bytes    */
#define LRT_NO_CANDIDATE UINT32_MAX /* best_index when there is none      */

typedef enum lrt_status {
    LRT_OK = 0,
    LRT_RUNNING = 1, /* work left                       */
    LRT_DONE = 2,    /* all candidates evaluated        */
    LRT_CANCELLED = 3,
    LRT_NO_RESULT = 4, /* no valid completed candidate yet */

    LRT_ERR_ARG = -1,   /* NULL or out-of-range argument          */
    LRT_ERR_STATE = -2, /* not allowed now (never begun, or called
                           from the job's own cost callback)      */
    LRT_ERR_ARENA = -3, /* arena NULL, misaligned or too small    */
    LRT_ERR_MODEL = -4  /* invalid descriptor or abi_version      */
} lrt_status_t;

/* ---- Model -------------------------------------------------------------- */

/* RELU: x < 0 ? 0 : x, so NaN and -0.0 pass and -inf becomes +0. TANH: tanhf, so +-inf becomes
 * +-1; the last bit may differ between platforms. Only NaN is sure to reach the cost. */
typedef enum lrt_act { LRT_ACT_NONE = 0, LRT_ACT_RELU = 1, LRT_ACT_TANH = 2 } lrt_act_t;

/* Dense layer y = act(W x + b). W is [out][in] row-major (nn.Linear layout).
 * Fixed evaluation order, required for determinism:
 *     acc = b[j]; for i in 0..in-1: acc += W[j*in + i] * x[i]; y[j] = act(acc);
 * Work of a layer = in*out + out. */
typedef struct lrt_layer {
    uint16_t in;
    uint16_t out;
    lrt_act_t act;
    const float *W;
    const float *b;
} lrt_layer_t;

/* Static-shape MLP. Input of layers[0] is [z, a] (in == state_dim + action_dim),
 * layers chain (in == previous out), last out == state_dim.
 * residual = 0: z' = out;  residual = 1: z' = z + out.
 * Read-only and shareable; must outlive every job that uses it. */
typedef struct lrt_model {
    uint32_t abi_version;
    uint16_t state_dim;  /* Z > 0  */
    uint16_t action_dim; /* A > 0  */
    uint16_t num_layers; /* >= 1   */
    uint8_t residual;    /* 0 or 1 */
    const lrt_layer_t *layers;
} lrt_model_t;

/* LRT_OK, LRT_ERR_MODEL (any rule above broken, bad act/residual, NULL
 * pointer, zero dim, or step work > UINT32_MAX), LRT_ERR_ARG if NULL. */
lrt_status_t lrt_model_validate(const lrt_model_t *model);

uint32_t lrt_model_max_width(const lrt_model_t *model);     /* max(Z+A, every out) */
uint32_t lrt_model_step_work(const lrt_model_t *model);     /* sum of layer work   */
uint32_t lrt_model_max_unit_work(const lrt_model_t *model); /* max layer work      */

/* ---- Cost callbacks ----------------------------------------------------- */

/* stage_cost runs after each step t = 0..H-1 with z_next = z_{t+1} and the
 * action a_t; terminal_cost (optional) runs once on z_H. Candidate cost = their
 * float sum in that order. Pointers are valid only during the call. Callbacks
 * must be deterministic, must not mutate the job (see LRT_ERR_STATE), and their
 * run time is not counted as work. */
typedef float (*lrt_stage_cost_fn)(const float *z_next, const float *a, uint32_t t, void *ctx);
typedef float (*lrt_terminal_cost_fn)(const float *z_final, void *ctx);

/* ---- Job ---------------------------------------------------------------- */

typedef enum lrt_cand_status {
    LRT_CAND_PENDING = 0, /* not started (or abandoned by cancel) */
    LRT_CAND_RUNNING = 1,
    LRT_CAND_DONE = 2,   /* finite cost                          */
    LRT_CAND_INVALID = 3 /* non-finite cost; never best          */
} lrt_cand_status_t;

/* Copied by lrt_job_begin, except `actions`, which is borrowed. */
typedef struct lrt_job_config {
    const lrt_model_t *model;
    const float *initial_state;         /* [Z], copied into the arena               */
    const float *actions;               /* [N][H][A]; unchanged until the job ends   */
    uint32_t num_candidates;            /* N >= 1                                    */
    uint32_t horizon;                   /* H >= 1                                    */
    lrt_stage_cost_fn stage_cost;       /* required */
    lrt_terminal_cost_fn terminal_cost; /* optional */
    void *cost_ctx;
} lrt_job_config_t;

typedef struct lrt_result {
    uint32_t best_index;    /* LRT_NO_CANDIDATE if none                */
    float best_cost;        /* 0.0f if none                            */
    uint32_t num_completed; /* DONE + INVALID                          */
    uint32_t num_invalid;
    bool is_final; /* DONE or CANCELLED: result won't change  */
} lrt_result_t;

typedef struct lrt_stats {
    uint64_t work_total;
    uint32_t units_total;
    uint32_t step_calls;    /* lrt_job_step calls that ran >= 1 unit */
    uint32_t max_step_work; /* most work done by one lrt_job_step    */
    uint32_t candidates_completed;
    uint32_t candidates_invalid;
} lrt_stats_t;

/* Public only so it can be allocated statically. Fields are private.
 * One job per thread at a time; jobs with separate arenas may share a model. */
typedef struct lrt_job {
    const lrt_model_t *model;
    const float *actions;
    uint32_t num_candidates;
    uint32_t horizon;
    lrt_stage_cost_fn stage_cost;
    lrt_terminal_cost_fn terminal_cost;
    void *cost_ctx;

    float *buf_a; /* arena segments */
    float *buf_b;
    float *z;
    float *z0;
    float *costs;
    uint8_t *cand_status;

    uint32_t cand; /* cursor: next unit = (cand, t, layer) */
    uint32_t t;
    uint16_t layer;
    float cost_acc;

    uint32_t best_index;
    float best_cost;

    uint8_t state; /* 0 = never begun */
    uint8_t in_callback;

    lrt_stats_t stats;
} lrt_job_t;

/* ---- Arena -------------------------------------------------------------- */

#define LRT_ALIGN_UP(x)                                                                            \
    ((((size_t)(x)) + ((size_t)LRT_ARENA_ALIGN - 1u)) & ~((size_t)LRT_ARENA_ALIGN - 1u))

/* Arena bytes, usable in static array sizes. Segments in order, each aligned:
 * buf_a[W], buf_b[W], z[Z], z0[Z] (float), costs[N] (float), status[N] (uint8),
 * where W = lrt_model_max_width(model). */
#define LRT_JOB_ARENA_SIZE(max_width, state_dim, num_candidates)                                   \
    (2u * LRT_ALIGN_UP((size_t)(max_width) * sizeof(float)) +                                      \
     2u * LRT_ALIGN_UP((size_t)(state_dim) * sizeof(float)) +                                      \
     LRT_ALIGN_UP((size_t)(num_candidates) * sizeof(float)) +                                      \
     LRT_ALIGN_UP((size_t)(num_candidates) * sizeof(uint8_t)))

/* Same value as LRT_JOB_ARENA_SIZE; 0 if invalid, N == 0 or overflow. */
size_t lrt_job_arena_size(const lrt_model_t *model, uint32_t num_candidates);

/* ---- Job lifecycle ------------------------------------------------------ */

/* Validate and start; no model compute. Allowed in any state (discards the
 * previous job); the arena may be reused. Errors: ARG (NULL pointer or
 * stage_cost, N or H == 0), MODEL, ARENA, STATE (from own callback). */
lrt_status_t lrt_job_begin(lrt_job_t *job, const lrt_job_config_t *cfg, void *arena,
                           size_t arena_size);

/* Run units (one layer of one step of one candidate) while the next unit fits
 * the remaining max_work; if max_work > 0 the first unit always runs, so
 * work_used <= max_work + lrt_model_max_unit_work(model).
 * Candidates run in index order. A finished candidate is DONE or INVALID; the
 * best is the DONE one with the strictly lowest cost (ties: lower index).
 * Returns RUNNING (also for max_work == 0), DONE, CANCELLED (idempotent, no
 * work), ERR_ARG, ERR_STATE. work_used may be NULL. */
lrt_status_t lrt_job_step(lrt_job_t *job, uint32_t max_work, uint32_t *work_used);

/* Stop now; completed results stay readable, the running candidate returns to
 * PENDING. No-op on DONE/CANCELLED. */
lrt_status_t lrt_job_cancel(lrt_job_t *job);

lrt_status_t lrt_job_status(const lrt_job_t *job); /* RUNNING, DONE or CANCELLED */

/* Best completed candidate so far (anytime). LRT_OK, or LRT_NO_RESULT with
 * best_index = LRT_NO_CANDIDATE. Partial candidates never count. */
lrt_status_t lrt_job_result(const lrt_job_t *job, lrt_result_t *out);

/* Per-candidate views, N entries, valid until the next begin. costs[c] is set
 * when c finishes (non-finite for INVALID), 0.0f before. */
const float *lrt_job_costs(const lrt_job_t *job);
const uint8_t *lrt_job_candidate_status(const lrt_job_t *job); /* lrt_cand_status_t */

lrt_status_t lrt_job_stats(const lrt_job_t *job, lrt_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* LATENTRT_LRT_H */
