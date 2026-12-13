#ifndef OPENMX_FORCE_CHECKED_H
#define OPENMX_FORCE_CHECKED_H

#include "openmx_gpu_error.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline void *Force_checked_malloc(size_t size, const char *file, int line)
{
    void *ptr = malloc(size ? size : 1);
    if (!ptr) {
        char message[128];
        snprintf(message, sizeof(message), "Force: failed to allocate %zu bytes", size);
        openmx_gpu_fatal(message, file, line);
    }
    return ptr;
}

static inline void Force_size_overflow(const char *label)
{
    char message[512];
    snprintf(message, sizeof(message), "Force: size overflow for %s", label);
    openmx_gpu_fatal(message, __FILE__, __LINE__);
}

static inline size_t Force_checked_mul_count(size_t a, size_t b, const char *label)
{
    if (a && b > SIZE_MAX / a) Force_size_overflow(label);
    return a * b;
}

static inline size_t Force_checked_add_count(size_t a, size_t b, const char *label)
{
    if (a > SIZE_MAX - b) Force_size_overflow(label);
    return a + b;
}

#endif
