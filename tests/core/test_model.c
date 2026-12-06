/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#include "latentrt/lrt.h"
#include "lrt_test.h"

static const float weights0[12] = {0};
static const float weights1[8] = {0};
static const float biases0[4] = {0};
static const float biases1[2] = {0};
static const lrt_layer_t layers[] = {
    {3, 4, LRT_ACT_RELU, weights0, biases0},
    {4, 2, LRT_ACT_NONE, weights1, biases1},
};
static const lrt_model_t reference = {
    .abi_version = LRT_ABI_VERSION,
    .state_dim = 2,
    .action_dim = 1,
    .num_layers = 2,
    .layers = layers,
};

static void check_zero_queries(const lrt_model_t *model) {
    LRT_CHECK_EQ_SIZE(lrt_model_max_width(model), 0);
    LRT_CHECK_EQ_SIZE(lrt_model_step_work(model), 0);
    LRT_CHECK_EQ_SIZE(lrt_model_max_unit_work(model), 0);
}

static void valid_model(void) {
    LRT_CHECK_EQ_INT(lrt_model_validate(&reference), LRT_OK);
    LRT_CHECK_EQ_SIZE(lrt_model_max_width(&reference), 4);
    LRT_CHECK_EQ_SIZE(lrt_model_step_work(&reference), 26);
    LRT_CHECK_EQ_SIZE(lrt_model_max_unit_work(&reference), 16);
}

static void input_is_widest(void) {
    const float weights[32] = {0};
    const lrt_layer_t layer = {8, 4, LRT_ACT_TANH, weights, biases0};
    const lrt_model_t model = {LRT_ABI_VERSION, 4, 4, 1, 0, &layer};
    LRT_CHECK_EQ_SIZE(lrt_model_max_width(&model), 8);
}

static void null_model(void) {
    LRT_CHECK_EQ_INT(lrt_model_validate(NULL), LRT_ERR_ARG);
    check_zero_queries(NULL);
}

static void bad_abi(void) {
    lrt_model_t model = reference;
    model.abi_version = LRT_ABI_VERSION + 1;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
    check_zero_queries(&model);
}

static void zero_dims(void) {
    lrt_model_t model = reference;
    model.state_dim = 0;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
    model = reference;
    model.action_dim = 0;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
}

static void no_layers(void) {
    lrt_model_t model = reference;
    model.num_layers = 0;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
    model = reference;
    model.layers = NULL;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
}

static void bad_layer_fields(void) {
    const lrt_layer_t invalid[] = {
        {0, 4, LRT_ACT_RELU, weights0, biases0}, {3, 0, LRT_ACT_RELU, weights0, biases0},
        {3, 4, LRT_ACT_RELU, NULL, biases0},     {3, 4, LRT_ACT_RELU, weights0, NULL},
        {3, 4, (lrt_act_t)3, weights0, biases0},
    };
    lrt_layer_t test_layers[] = {layers[0], layers[1]};
    lrt_model_t model = reference;
    model.layers = test_layers;
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        test_layers[0] = invalid[i];
        LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
    }
}

static void bad_residual(void) {
    lrt_model_t model = reference;
    model.residual = 2;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
}

static void shape_chain(void) {
    lrt_layer_t test_layers[] = {layers[0], layers[1]};
    lrt_model_t model = reference;
    model.layers = test_layers;

    test_layers[0].in = 2;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
    test_layers[0] = layers[0];
    test_layers[1].in = 3;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
    test_layers[1] = layers[1];
    test_layers[1].out = 1;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
}

static void dim_sum_no_wrap(void) {
    lrt_layer_t layer = {0, UINT16_MAX, LRT_ACT_NONE, weights0, biases0};
    lrt_model_t model = {LRT_ABI_VERSION, UINT16_MAX, 1, 1, 0, &layer};
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);

    /* A nonzero wrapped input would otherwise pass the other field checks. */
    model.action_dim = 2;
    layer.in = 1;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
}

static void step_work_overflow(void) {
    /* The shape is valid; these backing arrays must never be read. */
    const lrt_layer_t test_layers[] = {
        {UINT16_MAX, UINT16_MAX, LRT_ACT_NONE, weights0, biases0},
        {UINT16_MAX, UINT16_MAX - 1, LRT_ACT_NONE, weights1, biases1},
    };
    const lrt_model_t model = {LRT_ABI_VERSION, UINT16_MAX - 1, 1, 2, 0, test_layers};
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_ERR_MODEL);
    check_zero_queries(&model);
}

static void residual_valid(void) {
    lrt_model_t model = reference;
    model.residual = 1;
    LRT_CHECK_EQ_INT(lrt_model_validate(&model), LRT_OK);
}

int main(void) {
    LRT_RUN(valid_model);
    LRT_RUN(input_is_widest);
    LRT_RUN(null_model);
    LRT_RUN(bad_abi);
    LRT_RUN(zero_dims);
    LRT_RUN(no_layers);
    LRT_RUN(bad_layer_fields);
    LRT_RUN(bad_residual);
    LRT_RUN(shape_chain);
    LRT_RUN(dim_sum_no_wrap);
    LRT_RUN(step_work_overflow);
    LRT_RUN(residual_valid);
    LRT_TEST_MAIN_END();
}
