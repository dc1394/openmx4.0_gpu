#ifndef OPENMX_NONLOCAL_RADIAL_H
#define OPENMX_NONLOCAL_RADIAL_H

#include <stddef.h>

typedef struct {int lmax,l,diag,rf,nlrf;double radius;} SetNLCapacityRow;
typedef struct {int grid;double step;} SetNLCapacityParameters;

void SetNL_capacity_kernel(size_t first,size_t rows,const void *parameters,void *const v[],int gpu);
void SetNL_bessel_chunk(int p0, int p1, int grid_dim, size_t sph_stride,
    const int *d_pair_nLL, const double *d_normk, const double *d_pair_r,
    double *d_SphB, double *d_SphBp);
void SetNL_integrate_chunk(int p0, int row0, int row1, int grid_dim, double grid_h,
    size_t sph_stride, const int *d_row_pair, const int *d_row_sph_off,
    const int *d_row_rf_base, const int *d_row_nlrf_base, const int *d_pair_diag,
    const double *d_normk, const double *d_rf_all, const double *d_nlrf_all,
    const double *d_SphB, const double *d_SphBp, double *d_sums0, double *d_sums1);

#endif
