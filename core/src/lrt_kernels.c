/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#include "lrt_internal.h"

#include <math.h>

static float activate(lrt_act_t act, float v) {
    if (act == LRT_ACT_RELU) {
        /* Preserve NaN so cost evaluation can detect invalid predictions; keep -0.0 unchanged. */
        return v < 0.0f ? 0.0f : v;
    }
    if (act == LRT_ACT_TANH) {
        /* tanhf, not tanh: Cortex-M4 has no double FPU. It comes from the platform libm, so the
         * last bit may differ between host and target; determinism holds per platform. */
        return tanhf(v);
    }
    return v;
}

void lrt__dense(const lrt_layer_t *layer, const float *restrict x, float *restrict y) {
    const uint32_t in = layer->in;
    for (uint32_t j = 0; j < layer->out; ++j) {
        const float *w = layer->W + (size_t)j * in;
        float acc = layer->b[j];
        for (uint32_t i = 0; i < in; ++i) {
            acc += w[i] * x[i];
        }
        y[j] = activate(layer->act, acc);
    }
}
