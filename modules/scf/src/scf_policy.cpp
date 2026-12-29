#include <openmx/scf/scf_policy.h>
#include <cmath>
#include <limits>

extern "C" int openmx_scf_grid_sample(double r2, int valid)
{
    if (!valid || !std::isfinite(r2) || r2 < 0) return -1;
    return r2 <= 1.e-12;
}

extern "C" int openmx_scf_grid_advance(OpenMXScfGridHistory* h, int mode, int step, int sample)
{
    if (!h || step < 1 || mode < OPENMX_SCF_GRID_H || mode > OPENMX_SCF_GRID_BOTH || h->first)
        return 0;
    if (h->observed != step - 1) h->consecutive = 0;
    // A repeated step is a retry, not an independent observation.
    if (step <= h->observed) sample = -1;
    h->observed = step;
    h->consecutive = sample == 1 ? h->consecutive + 1 : 0;
    if (h->consecutive < 2 || step == std::numeric_limits<int>::max()) return 0;
    h->first = step + 1;
    return h->first;
}

extern "C" int openmx_scf_grid_mask(const OpenMXScfGridHistory* h, int mode, int step)
{
    if (!h || step < 1) return 0;
    if (mode == OPENMX_SCF_GRID_ALWAYS) return OPENMX_SCF_GRID_BOTH;
    if (!h->first || step < h->first || mode < OPENMX_SCF_GRID_H || mode > OPENMX_SCF_GRID_BOTH)
        return 0;
    return mode;
}

extern "C" int openmx_scf_basis_select(const OpenMXScfBasisHistory* h, int mode, int available,
    int owner, int k, int spin, int n, int step, double r2)
{
    if (mode == OPENMX_WARM_COLD || !available || !h || n < 1 || step <= 1 ||
        h->owner != owner || h->kpoint != k || h->spin != spin || h->n != n ||
        h->generation != step - 1) return OPENMX_BASIS_COLD;
    if (mode == OPENMX_WARM_SELECT && h->rejected && std::isfinite(r2) && r2 > 1.e-8)
        return OPENMX_BASIS_SKIP;
    return OPENMX_BASIS_TEST;
}

extern "C" void openmx_scf_basis_record(OpenMXScfBasisHistory* h, int owner, int k, int spin,
    int n, int step, int action, int rejected)
{
    if (h) *h = {owner, k, spin, n, step, action == OPENMX_BASIS_TEST && rejected};
}
