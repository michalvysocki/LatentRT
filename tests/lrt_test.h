/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 The LatentRT Authors
 */
#ifndef LRT_TEST_H
#define LRT_TEST_H

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int lrt_test_failures;

#define LRT_CHECK_VALUE(type, format, actual, expected, compare)                                   \
    do {                                                                                           \
        const type lrt_actual = (actual);                                                          \
        const type lrt_expected = (expected);                                                      \
        if (!(compare)) {                                                                          \
            fprintf(stderr, "%s:%d: %s vs %s (got " format ", expected " format ")\n", __FILE__,   \
                    __LINE__, #actual, #expected, lrt_actual, lrt_expected);                       \
            ++lrt_test_failures;                                                                   \
        }                                                                                          \
    } while (0)

#define LRT_CHECK(cond) LRT_CHECK_EQ_INT(!!(cond), 1)
#define LRT_CHECK_EQ_INT(a, b)                                                                     \
    LRT_CHECK_VALUE(intmax_t, "%" PRIdMAX, (intmax_t)(a), (intmax_t)(b), lrt_actual == lrt_expected)
#define LRT_CHECK_EQ_SIZE(a, b)                                                                    \
    LRT_CHECK_VALUE(size_t, "%zu", (size_t)(a), (size_t)(b), lrt_actual == lrt_expected)

static inline uint32_t lrt_test_float_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

#define LRT_CHECK_FLOAT_BITS_EQ(a, b)                                                              \
    LRT_CHECK_VALUE(uint32_t, "0x%08" PRIx32, lrt_test_float_bits(a), lrt_test_float_bits(b),      \
                    lrt_actual == lrt_expected)

#define LRT_CHECK_NEAR(a, b, tol)                                                                  \
    do {                                                                                           \
        const float lrt_actual = (a);                                                              \
        const float lrt_expected = (b);                                                            \
        const float lrt_tolerance = (tol);                                                         \
        if (!(fabsf(lrt_actual - lrt_expected) <= lrt_tolerance)) {                                \
            fprintf(stderr, "%s:%d: %s vs %s (got %g, expected %g, tolerance %g)\n", __FILE__,     \
                    __LINE__, #a, #b, (double)lrt_actual, (double)lrt_expected,                    \
                    (double)lrt_tolerance);                                                        \
            ++lrt_test_failures;                                                                   \
        }                                                                                          \
    } while (0)

#define LRT_RUN(test_fn)                                                                           \
    do {                                                                                           \
        const int lrt_before = lrt_test_failures;                                                  \
        test_fn();                                                                                 \
        if (lrt_test_failures != lrt_before) {                                                     \
            fprintf(stderr, "%s failed\n", #test_fn);                                              \
        }                                                                                          \
    } while (0)

#define LRT_TEST_MAIN_END() return lrt_test_failures != 0

#endif
