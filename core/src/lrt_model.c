/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#include "latentrt/lrt.h"

typedef struct {
    uint32_t max_width;
    uint32_t step_work;
    uint32_t max_unit_work;
} model_metrics_t;

static lrt_status_t inspect_model(const lrt_model_t *model, model_metrics_t *metrics) {
    if (model == NULL) {
        return LRT_ERR_ARG;
    }
    if (model->abi_version != LRT_ABI_VERSION || model->state_dim == 0 || model->action_dim == 0 ||
        model->num_layers == 0 || model->layers == NULL || model->residual > 1) {
        return LRT_ERR_MODEL;
    }

    uint32_t expected_in = (uint32_t)model->state_dim + model->action_dim;
    model_metrics_t result = {.max_width = expected_in};
    for (uint32_t i = 0; i < model->num_layers; ++i) {
        const lrt_layer_t *layer = &model->layers[i];
        if (layer->in == 0 || layer->out == 0 || layer->W == NULL || layer->b == NULL ||
            (layer->act != LRT_ACT_NONE && layer->act != LRT_ACT_RELU &&
             layer->act != LRT_ACT_TANH) ||
            layer->in != expected_in) {
            return LRT_ERR_MODEL;
        }

        /* One unit fits in uint32_t because both dimensions are uint16_t. */
        const uint32_t work = (uint32_t)layer->in * layer->out + layer->out;
        if (work > UINT32_MAX - result.step_work) {
            return LRT_ERR_MODEL;
        }
        result.step_work += work;
        if (work > result.max_unit_work) {
            result.max_unit_work = work;
        }
        if (layer->out > result.max_width) {
            result.max_width = layer->out;
        }
        expected_in = layer->out;
    }

    if (expected_in != model->state_dim) {
        return LRT_ERR_MODEL;
    }
    *metrics = result;
    return LRT_OK;
}

lrt_status_t lrt_model_validate(const lrt_model_t *model) {
    model_metrics_t metrics;
    return inspect_model(model, &metrics);
}

uint32_t lrt_model_max_width(const lrt_model_t *model) {
    model_metrics_t metrics;
    return inspect_model(model, &metrics) == LRT_OK ? metrics.max_width : 0;
}

uint32_t lrt_model_step_work(const lrt_model_t *model) {
    model_metrics_t metrics;
    return inspect_model(model, &metrics) == LRT_OK ? metrics.step_work : 0;
}

uint32_t lrt_model_max_unit_work(const lrt_model_t *model) {
    model_metrics_t metrics;
    return inspect_model(model, &metrics) == LRT_OK ? metrics.max_unit_work : 0;
}
