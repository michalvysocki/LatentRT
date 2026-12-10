/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#include "lrt_internal.h"
#include "lrt_test.h"

static void hand_computed(void) {
    const float W[6] = {1.0f, 2.0f, 3.0f, -1.0f, 0.5f, 0.0f};
    const float b[2] = {0.5f, -1.0f};
    const lrt_layer_t layer = {3, 2, LRT_ACT_NONE, W, b};
    const float x[3] = {1.0f, 2.0f, -1.0f};
    float y[2];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 2.5f);  /* 0.5 + 1 + 4 - 3 */
    LRT_CHECK_FLOAT_BITS_EQ(y[1], -1.0f); /* -1 - 1 + 1 + 0 */
}

/* 1e8 + 1 rounds back to 1e8 in float, so the result depends on the order of the additions. */
static void bias_comes_first(void) {
    const float W[2] = {1.0f, 1.0f};
    const float b[1] = {1e8f};
    const lrt_layer_t layer = {2, 1, LRT_ACT_NONE, W, b};
    const float x[2] = {-1e8f, 1.0f};
    float y[1];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 1.0f); /* bias added last would give 0 */
}

static void inputs_in_index_order(void) {
    const float W[3] = {1.0f, 1.0f, 1.0f};
    const float b[1] = {0.0f};
    const lrt_layer_t layer = {3, 1, LRT_ACT_NONE, W, b};
    const float x[3] = {1e8f, 1.0f, -1e8f};
    float y[1];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 0.0f); /* x0 + x2 first (e.g. two accumulators) would give 1 */
}

/* (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24. Rounded to float it is 1 + 2^-11, so a separate multiply
 * and add gives 0; a fused multiply-add keeps the 2^-24. Fails if -ffp-contract=off is lost. */
static void no_fused_multiply_add(void) {
    const float W[1] = {0x1.001p0f};
    const float b[1] = {-0x1.002p0f};
    const lrt_layer_t layer = {1, 1, LRT_ACT_NONE, W, b};
    const float x[1] = {0x1.001p0f};
    float y[1];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 0.0f);
}

/* Job buffers are max_width long, so the kernel must not touch y past layer->out. */
static void writes_only_out_elements(void) {
    const float W[2] = {1.0f, 1.0f};
    const float b[2] = {0.0f, 0.0f};
    const lrt_layer_t layer = {1, 2, LRT_ACT_NONE, W, b};
    const float x[1] = {3.0f};
    float y[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 3.0f);
    LRT_CHECK_FLOAT_BITS_EQ(y[1], 3.0f);
    LRT_CHECK_FLOAT_BITS_EQ(y[2], -7.0f);
    LRT_CHECK_FLOAT_BITS_EQ(y[3], -7.0f);
}

int main(void) {
    LRT_RUN(hand_computed);
    LRT_RUN(bias_comes_first);
    LRT_RUN(inputs_in_index_order);
    LRT_RUN(no_fused_multiply_add);
    LRT_RUN(writes_only_out_elements);
    LRT_TEST_MAIN_END();
}
