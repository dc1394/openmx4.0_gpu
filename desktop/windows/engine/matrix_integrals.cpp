// SPDX-License-Identifier: GPL-3.0-or-later
#include "windows_matrix.h"
#include <algorithm>
#include <climits>
#include <vector>
#include <stdexcept>

namespace {
// Each column of A contains the weighted radial products for one quadrature
// point. Each column of B supplies one Bessel order and derivative/kinetic
// factor. The FP64 GEMM returns every combination of orbitals and orders.
int radial(OpenMXWindowsStage stage, int points, int orders, int combos, bool onsite,
           double step, const double *k, const double *left, const double *right, size_t stride,
           const double *sb, const double *dsb, size_t sbStride, double *const *out, size_t outStride) {
    if (!openmx_windows_stage_enabled(stage)) return 0;
    const bool kinetic = stage == OMX_OVERLAP;
    const int values = kinetic ? 2 : 1;
    const int terms = onsite ? values : values * 2;
    if (points < 1 || orders < 1 || orders > INT_MAX / terms || combos < 1) return 0;
    const int columns = orders * terms;
    try {
        std::vector<double> a(size_t(points)*combos), b(size_t(columns)*points), c(size_t(columns)*combos);
        for (int i=0; i<points; ++i) {
            const double edge = (i==0 || i==points-1) ? 0.5 : 1.0;
            const double k2 = k[i]*k[i];
            const double weight = kinetic ? (edge*step)*k2 : ((edge*step)*k[i])*k[i];
            for (int j=0; j<combos; ++j) {
                const size_t ix=size_t(i)*stride+j;
                a[size_t(i)*combos+j] = (weight*left[ix])*right[ix];
            }
            for (int l=0; l<orders; ++l) {
                const size_t src=size_t(l)*sbStride+i, pos=size_t(l)*points+i;
                const size_t block=size_t(orders)*points;
                b[pos]=sb[src];
                if (kinetic) b[block+pos]=sb[src]*k2;
                if (!onsite) {
                    b[values*block+pos]=dsb[src]*k[i];
                    if (kinetic) b[3*block+pos]=b[2*block+pos]*k2;
                }
            }
        }
        if (!openmx_windows_product(stage,combos,columns,points,a.data(),combos,b.data(),points,c.data(),combos)) return 0;
        for (int term=0; term<values*2; ++term) {
            for (int l=0; l<orders; ++l) {
                double *row=out[term]+size_t(l)*outStride;
                if (term<terms) std::copy_n(c.data()+(size_t(term)*orders+l)*combos,combos,row);
                else std::fill_n(row,combos,0.0);
            }
        }
    } catch (const std::bad_alloc &) { return 0; }
      catch (const std::length_error &) { return 0; }
    openmx_windows_stage_used(stage);
    return 1;
}
}
extern "C" int openmx_windows_overlap(const OpenMXVnaOverlapRadial *q) {
    return radial(OMX_OVERLAP,q->points,q->orders,q->combos,q->onsite,q->h,q->k,q->rf0t,q->rf1t,
                  q->table_stride,q->sb,q->sbp,q->sb_stride,q->out,q->out_stride);
}
extern "C" int openmx_windows_nonlocal(const OpenMXVnaNonlocalRadial *q) {
    return radial(OMX_NONLOCAL,q->points,q->orders,q->combos,q->onsite,q->h,q->k,q->rft,q->nlrft,
                  q->table_stride,q->sb,q->sbp,q->sb_stride,q->out,q->out_stride);
}
extern "C" int openmx_windows_vna(const OpenMXVnaContract *q) {
    if (q->count<1 || q->rows<1 || q->points<1 || q->table_stride>INT_MAX ||
        q->weight_stride>INT_MAX || q->out_stride>INT_MAX) return 0;
    // Both contractions use the original Gauss-Legendre projector table.
    // The caller recomputes both outputs on the CPU if either product fails.
    for (int derivative=0; derivative<2; ++derivative)
        if (!openmx_windows_product(OMX_VNA,q->rows,q->count,q->points,q->table,int(q->table_stride),
                                    derivative ? q->w1 : q->w0,int(q->weight_stride),
                                    derivative ? q->out1 : q->out0,int(q->out_stride))) return 0;
    openmx_windows_stage_used(OMX_VNA);
    return 1;
}
