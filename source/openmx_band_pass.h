/* Device-independent contract for reusing the last owner between the two
   staged Band passes. A token never outlives one solver invocation. */
#ifndef OPENMX_BAND_PASS_H
#define OPENMX_BAND_PASS_H

#include <math.h>
#include <stdint.h>

enum {
    OPENMX_PASS_REORDER = -1,
    OPENMX_PASS_NONE = 0,
    OPENMX_PASS_X = 1,
    OPENMX_PASS_BASIS = 2,
    OPENMX_PASS_A = 3
};

typedef struct {
    const void *cycle;             /* one Band state and one invocation */
    uint64_t generation;           /* invalidated also at geometry changes */
    int step, device, owner, k, spin, n, maxn;
    const void *x;
    const void *q;
    const void *lambda;
    const void *a;
    double delta_cold;
    int x_ready, basis_ready, a_ready;
} OpenMXBandPass;

static inline int openmx_band_pass_mode(int level, int staged, int step, int spin_flag,
                                        int all_knum, int owners, int simultaneous)
{
    return (level >= OPENMX_PASS_REORDER && level <= OPENMX_PASS_A &&
            staged && step >= 2 && spin_flag == 0 &&
            all_knum == 1 && owners == 2 && simultaneous == 1) ? level : OPENMX_PASS_NONE;
}

/* Reorder the solves only. The communication order and reduction over
   k points remain that of the unmodified solver. */
static inline int openmx_band_pass_owner(int mode, int ordinal)
{
    return (mode == OPENMX_PASS_NONE) ? ordinal : 1-ordinal;
}

/* Each successive retention level requires the preceding one to be valid.
   Missing outputs or a stale owner fall back to the unchanged calculation.
   In particular, a preserved X never implies a preserved Hamiltonian. */
static inline int openmx_band_pass_level(int wanted, const OpenMXBandPass *held,
                                          const OpenMXBandPass *now)
{
    if (wanted < OPENMX_PASS_X || wanted > OPENMX_PASS_A ||
        !now->cycle || held->cycle != now->cycle || held->generation != now->generation ||
        now->step < 2 || held->step != now->step ||
        now->device < 0 || held->device != now->device ||
        now->owner != 1 || held->owner != now->owner ||
        now->k != 1 || held->k != now->k || now->spin != 0 || held->spin != now->spin ||
        now->n <= 0 || now->maxn <= 0 || now->maxn > now->n ||
        held->n != now->n || held->maxn != now->maxn ||
        !held->x_ready || !now->x_ready || !now->x || held->x != now->x) return OPENMX_PASS_NONE;
    if (wanted < OPENMX_PASS_BASIS || !held->basis_ready || !now->basis_ready ||
        !now->q || held->q != now->q || !now->lambda || held->lambda != now->lambda ||
        !isfinite(now->delta_cold) || !(now->delta_cold > 0.0) ||
        held->delta_cold != now->delta_cold) return OPENMX_PASS_X;
    if (wanted < OPENMX_PASS_A || !held->a_ready || !now->a_ready ||
        !now->a || held->a != now->a) return OPENMX_PASS_BASIS;
    return OPENMX_PASS_A;
}

#endif
