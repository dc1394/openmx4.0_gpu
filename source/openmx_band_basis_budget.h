/* Per-node host-storage budget for two-pass Band basis slots. The caller
   supplies a conservative MemAvailable sample and the number of owners
   with a nonzero demand, both agreed on by the node's ranks. */
#ifndef OPENMX_BAND_BASIS_BUDGET_H
#define OPENMX_BAND_BASIS_BUDGET_H
#include <stddef.h>
#include <stdint.h>

static inline size_t openmx_band_basis_share(uint64_t available_kib, unsigned owners,
                                              size_t cap, size_t slot_bytes, unsigned needed)
{
    const uint64_t scale = 1024u / 64u;
    if (!owners || !needed || !cap || !slot_bytes || available_kib > UINT64_MAX / scale) return 0;
    /* Equal owner shares. Do not reserve a fraction of a slot; it cannot be
       used and must not turn into a partial allocation. */
    const uint64_t fair = (available_kib/owners) * scale;
    const size_t limit = (fair < cap) ? (size_t)fair : cap;
    const size_t slots = limit / slot_bytes;
    return (needed < slots ? (size_t)needed : slots) * slot_bytes;
}
#endif
