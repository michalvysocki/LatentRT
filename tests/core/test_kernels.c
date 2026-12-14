/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#include "lrt_internal.h"
#include "lrt_test.h"
#include <math.h>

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
 * and add gives 0; a fused multiply-add keeps the 2^-24. Fails if -ffp-contract=off is lost,
 * but only in an optimised build: at -O0 nothing is fused, so the release preset catches it. */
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

static void relu_clamps_negative_sum_and_preserves_positive_sum(void) {
    const float W[2] = {-1.0f, 1.0f};
    const float b[2] = {0.0f, 0.0f};
    const lrt_layer_t layer = {1, 2, LRT_ACT_RELU, W, b};
    const float x[1] = {2.0f};
    float y[2];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 0.0f);
    LRT_CHECK_FLOAT_BITS_EQ(y[1], 2.0f);
}

static void relu_passes_nan(void) {
    const float W[1] = {1.0f};
    const float b[1] = {0.0f};
    const lrt_layer_t layer = {1, 1, LRT_ACT_RELU, W, b};
    const float nan_input[1] = {NAN};
    float y[1];
    lrt__dense(&layer, nan_input, y);
    LRT_CHECK(isnan(y[0]));
}

static void relu_keeps_negative_zero(void) {
    const float W[1] = {1.0f};
    /* A negative-zero bias keeps the sum negative zero: -0 + -0 = -0. */
    const float b[1] = {-0.0f};
    const lrt_layer_t layer = {1, 1, LRT_ACT_RELU, W, b};
    const float negative_zero[1] = {-0.0f};
    float y[1];
    lrt__dense(&layer, negative_zero, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], -0.0f);
}

static void relu_applies_to_sum(void) {
    const float W[2] = {1.0f, 1.0f};
    const float b[1] = {0.0f};
    const lrt_layer_t layer = {2, 1, LRT_ACT_RELU, W, b};
    const float x[2] = {-1.0f, 3.0f};
    float y[1];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 2.0f);
}

static void tanh_exact_values(void) {
    const float W[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float b[4] = {0.0f, -0.0f, 20.0f, -20.0f};
    const lrt_layer_t layer = {1, 4, LRT_ACT_TANH, W, b};
    const float x[1] = {-0.0f};
    float y[4];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 0.0f);  /* 0 + -0 = +0 */
    LRT_CHECK_FLOAT_BITS_EQ(y[1], -0.0f); /* -0 + -0 = -0, tanh keeps the sign */
    LRT_CHECK_FLOAT_BITS_EQ(y[2], 1.0f);  /* saturated: 1 - tanh(20) is far below float eps */
    LRT_CHECK_FLOAT_BITS_EQ(y[3], -1.0f);
}

/* The bit-exact symmetry checks the platform libm, not the kernel: C does not require tanhf to be
 * exactly odd. It holds for the libm we test on; on another one this may fail with a correct
 * kernel. */
static void tanh_is_odd(void) {
    const float W[2] = {1.0f, -1.0f};
    const float b[2] = {0.0f, 0.0f};
    const lrt_layer_t layer = {1, 2, LRT_ACT_TANH, W, b};
    const float x[1] = {0.5f};
    float y[2];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[1], -y[0]);
    LRT_CHECK_NEAR(y[0], 0.46211715726f, 1e-6f); /* tanh(0.5) */
}

/* Like ReLU, tanh acts on the whole sum: tanh(0.25 + 0.25), not tanh(0.25) + tanh(0.25). */
static void tanh_applies_to_sum(void) {
    const float W[2] = {1.0f, 1.0f};
    const float b[1] = {0.0f};
    const lrt_layer_t layer = {2, 1, LRT_ACT_TANH, W, b};
    const float x[2] = {0.25f, 0.25f};
    float y[1];
    lrt__dense(&layer, x, y);
    LRT_CHECK_NEAR(y[0], 0.46211715726f, 1e-6f);
}

static void tanh_passes_nan(void) {
    const float W[1] = {1.0f};
    const float b[1] = {0.0f};
    const lrt_layer_t layer = {1, 1, LRT_ACT_TANH, W, b};
    const float x[1] = {NAN};
    float y[1];
    lrt__dense(&layer, x, y);
    LRT_CHECK(isnan(y[0]));
}

/* As in PyTorch, overflow to +-inf may be masked by ReLU/tanh; only NaN always passes. */
static void relu_infinities(void) {
    const float W[2] = {1.0f, -1.0f};
    const float b[2] = {0.0f, 0.0f};
    const lrt_layer_t layer = {1, 2, LRT_ACT_RELU, W, b};
    const float x[1] = {INFINITY};
    float y[2];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], INFINITY);
    LRT_CHECK_FLOAT_BITS_EQ(y[1], 0.0f);
}

static void tanh_infinities(void) {
    const float W[2] = {1.0f, -1.0f};
    const float b[2] = {0.0f, 0.0f};
    const lrt_layer_t layer = {1, 2, LRT_ACT_TANH, W, b};
    const float x[1] = {INFINITY};
    float y[2];
    lrt__dense(&layer, x, y);
    LRT_CHECK_FLOAT_BITS_EQ(y[0], 1.0f);
    LRT_CHECK_FLOAT_BITS_EQ(y[1], -1.0f);
}

int main(void) {
    LRT_RUN(hand_computed);
    LRT_RUN(bias_comes_first);
    LRT_RUN(inputs_in_index_order);
    LRT_RUN(no_fused_multiply_add);
    LRT_RUN(writes_only_out_elements);
    LRT_RUN(relu_clamps_negative_sum_and_preserves_positive_sum);
    LRT_RUN(relu_passes_nan);
    LRT_RUN(relu_keeps_negative_zero);
    LRT_RUN(relu_applies_to_sum);
    LRT_RUN(tanh_exact_values);
    LRT_RUN(tanh_is_odd);
    LRT_RUN(tanh_applies_to_sum);
    LRT_RUN(tanh_passes_nan);
    LRT_RUN(relu_infinities);
    LRT_RUN(tanh_infinities);
    LRT_TEST_MAIN_END();
}
