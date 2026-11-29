// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <errno.h>
#include <stddef.h>
/* Used only as a best-effort discard hint for GPU mirrors. UCRT heap
   allocations are not VirtualAlloc reservations; retain the host contents. */
#define MADV_DONTNEED 4
static inline int madvise(void *addr, size_t bytes, int advice) {
    (void)addr; (void)bytes; (void)advice; errno=ENOTSUP; return -1;
}
