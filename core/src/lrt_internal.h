/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#ifndef LRT_INTERNAL_H
#define LRT_INTERNAL_H

#include "latentrt/lrt.h"

/* One unit of work: y = act(W x + b) in the order fixed by lrt.h. No checks: the caller passes
 * a layer of a validated model, x with layer->in elements and y with layer->out elements, and
 * x and y must not overlap. */
void lrt__dense(const lrt_layer_t *layer, const float *restrict x, float *restrict y);

#endif
