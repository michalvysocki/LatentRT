/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#include "lrt_internal.h"

void lrt__dense(const lrt_layer_t *layer, const float *restrict x, float *restrict y) {
    const uint32_t in = layer->in;
    for (uint32_t j = 0; j < layer->out; ++j) {
        const float *w = layer->W + (size_t)j * in;
        float acc = layer->b[j];
        for (uint32_t i = 0; i < in; ++i) {
            acc += w[i] * x[i];
        }
        y[j] = acc;
    }
}
