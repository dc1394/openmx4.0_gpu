#include "openmx_gpu_runtime.h"
#include <cuda_runtime.h>
#include "openmx_env.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <algorithm>
#include <vector>
#include <new>
#include "openmx_gpu_workers.h"
#include "openmx_gpu_views.h"
#include "openmx_seth_pipeline_cuda.h"

#include "openmx_stdout_level.h"

namespace {

constexpr int kThreads = 256;
constexpr int kPreferredGridTile = 32;

/* FP32: the weighted orbital tile is float, the products are FP32 and the
   sum is compensated (Neumaier), so the result is within a few FP32 ulps
   of the exact sum of the FP32 products; the FP64 base of the block is
   kept apart.  __fmul_rn / __fadd_rn keep the compiler from fusing the
   product into the sum, which the compensation relies on. */
/* MODE 2 (double-float): the weighted orbital is split into two floats
   (hi + lo = the FP64 value to 1e-14), each product with the FP32 orbital
   is formed exactly (TwoProd through FMA): the hi parts of a tile are
   summed with Neumaier's compensation and the lo parts (2^-24 smaller)
   plainly; the tile's (sum, compensation, lo sum) go into the FP64
   accumulator.  The error per tile is of order 32 x eps32^2, so the
   result is FP64-grade at FP32 cost.  The potential of a tile's points
   is split once into (hi, lo) (the kernel's only FP64 arithmetic: on a
   GeForce, with FP64 at 1/64 of the FP32 rate, the former FP64
   weighting of every orbital of every point by every y-block bounded
   the kernel). */
__device__ __forceinline__ void neumaier_add(float &s, float &c, float t)
{
    const float u = __fadd_rn(s, t);
    if (fabsf(s) >= fabsf(t)) c = __fadd_rn(c, __fadd_rn(__fadd_rn(s, -u), t));
    else c = __fadd_rn(c, __fadd_rn(__fadd_rn(t, -u), s));
    s = u;
}

template <int MODE>
__global__ void matrix_elements_kernel(
    int pair_count,
    int spin_count,
    std::size_t vpot_len,
    double grid_vol,
    int max_no,
    int grid_tile,
    const int *__restrict__ pair_NO0,
    const int *__restrict__ pair_NO1,
    const int *__restrict__ pair_NOLG,
    const int *__restrict__ nolg_MN,
    const int *__restrict__ nolg_Nc,
    const std::size_t *__restrict__ pair_h_offset,
    const std::size_t *__restrict__ pair_nolg_offset,
    const std::size_t *__restrict__ pair_orbs0_offset,
    const std::size_t *__restrict__ pair_orbs1_offset,
    const float *__restrict__ orbs0buf,
    const float *__restrict__ orbs1buf,
    const double *__restrict__ vpotgrid,
    double *__restrict__ hbuf)
{
    const int pair = static_cast<int>(blockIdx.x);
    const int NO0 = pair_NO0[pair];
    const int NO1 = pair_NO1[pair];
    const int NOLG = pair_NOLG[pair];
    const std::size_t mat_size = static_cast<std::size_t>(NO0) * static_cast<std::size_t>(NO1);
    const std::size_t output_count = static_cast<std::size_t>(spin_count) * mat_size;
    const std::size_t e = static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;

    if (output_count <= static_cast<std::size_t>(blockIdx.y) * blockDim.x) return;

    extern __shared__ __align__(8) unsigned char shared_bytes[];
    const std::size_t weighted_count =
        static_cast<std::size_t>(spin_count) * static_cast<std::size_t>(grid_tile) * static_cast<std::size_t>(max_no);
    double *weighted0 = reinterpret_cast<double *>(shared_bytes);
    float *weighted0f = reinterpret_cast<float *>(shared_bytes);
    float2 *weighted0d = reinterpret_cast<float2 *>(shared_bytes);
    // Keep both float2 arrays aligned even for an odd grid_tile * max_no.
    float2 *vtile = (MODE == 2) ? weighted0d + weighted_count : nullptr;
    float *tile1 = (MODE == 1) ? (weighted0f + weighted_count)
                 : (MODE == 2) ? reinterpret_cast<float *>(vtile + static_cast<std::size_t>(grid_tile) * spin_count)
                 : reinterpret_cast<float *>(weighted0 + weighted_count);

    const bool active = e < output_count;
    int spin = 0;
    int i = 0;
    int j = 0;
    double sum = 0.0;
    float sumf = 0.0f, compf = 0.0f;
    const std::size_t h_off = pair_h_offset[pair];
    const std::size_t nolg_off = pair_nolg_offset[pair];
    const std::size_t orbs0_off = pair_orbs0_offset[pair];
    const std::size_t orbs1_off = pair_orbs1_offset[pair];

    if (active) {
        spin = static_cast<int>(e / mat_size);
        const std::size_t ij = e - static_cast<std::size_t>(spin) * mat_size;
        i = static_cast<int>(ij / static_cast<std::size_t>(NO1));
        j = static_cast<int>(ij - static_cast<std::size_t>(i) * static_cast<std::size_t>(NO1));
        sum = hbuf[h_off + e];
    }

    for (int base = 0; base < NOLG; base += grid_tile) {
        const int count = (base + grid_tile <= NOLG) ? grid_tile : (NOLG - base);
        const int weighted0_count = spin_count * count * NO0;
        const int tile1_count = count * NO1;

        if (MODE == 2) {
            for (int index = static_cast<int>(threadIdx.x); index < spin_count * count; index += blockDim.x) {
                const int s = index / count;
                const int grid = index - s * count;
                const std::size_t pt = nolg_off + static_cast<std::size_t>(base + grid);
                const double v = grid_vol * vpotgrid[static_cast<std::size_t>(s) * vpot_len +
                                                     static_cast<std::size_t>(nolg_MN[pt])];
                const float hi = static_cast<float>(v);
                vtile[static_cast<std::size_t>(s) * grid_tile + grid] =
                    make_float2(hi, static_cast<float>(v - static_cast<double>(hi)));
            }
            __syncthreads();
        }
        for (int index = static_cast<int>(threadIdx.x); index < weighted0_count; index += blockDim.x) {
            const int spin_grid_size = count * NO0;
            const int s = index / spin_grid_size;
            const int spin_index = index - s * spin_grid_size;
            const int grid = spin_index / NO0;
            const int orbital = spin_index - grid * NO0;
            const std::size_t pt = nolg_off + static_cast<std::size_t>(base + grid);
            if (MODE == 2) {
                /* (v.x + v.y) * phi0 as (hi, lo): the product exact through an FMA */
                const float2 v = vtile[static_cast<std::size_t>(s) * grid_tile + grid];
                const float p0 = orbs0buf[orbs0_off + static_cast<std::size_t>(nolg_Nc[pt]) * NO0 + orbital];
                const float hi = __fmul_rn(v.x, p0);
                const float lo = __fadd_rn(__fmaf_rn(v.x, p0, -hi), __fmul_rn(v.y, p0));
                weighted0d[(static_cast<std::size_t>(s) * grid_tile + grid) * max_no + orbital] = make_float2(hi, lo);
                continue;
            }
            const double w =
                (grid_vol * vpotgrid[static_cast<std::size_t>(s) * vpot_len +
                                     static_cast<std::size_t>(nolg_MN[pt])]) *
                static_cast<double>(orbs0buf[
                    orbs0_off + static_cast<std::size_t>(nolg_Nc[pt]) * NO0 + orbital]);
            if (MODE == 1) {
                weighted0f[(static_cast<std::size_t>(s) * grid_tile + grid) * max_no + orbital] = static_cast<float>(w);
            }
            else {
                weighted0[(static_cast<std::size_t>(s) * grid_tile + grid) * max_no + orbital] = w;
            }
        }
        for (int index = static_cast<int>(threadIdx.x); index < tile1_count; index += blockDim.x) {
            const int grid = index / NO1;
            const int orbital = index - grid * NO1;
            tile1[static_cast<std::size_t>(grid) * max_no + orbital] =
                orbs1buf[orbs1_off + static_cast<std::size_t>(base + grid) * NO1 + orbital];
        }
        __syncthreads();

        if (active) {
            if (MODE == 1) {
                for (int grid = 0; grid < count; grid++) {
                    const float t = __fmul_rn(weighted0f[(static_cast<std::size_t>(spin) * grid_tile + grid) * max_no + i],
                                              tile1[static_cast<std::size_t>(grid) * max_no + j]);
                    neumaier_add(sumf, compf, t);
                }
            }
            else if (MODE == 2) {
                float ts = 0.0f, tc = 0.0f, qs = 0.0f;
                for (int grid = 0; grid < count; grid++) {
                    const float2 w = weighted0d[(static_cast<std::size_t>(spin) * grid_tile + grid) * max_no + i];
                    const float t1 = tile1[static_cast<std::size_t>(grid) * max_no + j];
                    const float p = __fmul_rn(w.x, t1);
                    const float e = __fmaf_rn(w.x, t1, -p);        /* p + e = w.x * t1 exactly */
                    const float q = __fmaf_rn(w.y, t1, e);         /* the small part */
                    neumaier_add(ts, tc, p);
                    qs = __fadd_rn(qs, q);
                }
                sum += static_cast<double>(ts) + static_cast<double>(tc) + static_cast<double>(qs);
            }
            else {
                for (int grid = 0; grid < count; grid++) {
                    sum += weighted0[(static_cast<std::size_t>(spin) * grid_tile + grid) * max_no + i] *
                           static_cast<double>(tile1[static_cast<std::size_t>(grid) * max_no + j]);
                }
            }
        }
        __syncthreads();
    }

    if (active) hbuf[h_off + e] = (MODE == 1) ? (sum + static_cast<double>(sumf) + static_cast<double>(compf)) : sum;
}


/* The double-float matrix elements with 2x2 register tiling: a thread owns
   the four elements (spin, i0..i0+1, j0..j0+1) and loads two weighted phi0
   pairs and two phi1 values per grid point for its four products, half the
   shared-memory traffic of one element per thread; the tiles of a pair are
   also staged by about a third of the blocks (196 tiles of 2x2 for 676
   elements), and the arithmetic per product is the one of
   matrix_elements_kernel<2>.  An odd NO0 or NO1 gives edge tiles whose
   second row or column repeats the first and is not stored. */
__global__ void matrix_elements_kernel_df2(
    int pair_count,
    int spin_count,
    std::size_t vpot_len,
    double grid_vol,
    int max_no,
    int grid_tile,
    const int *__restrict__ pair_NO0,
    const int *__restrict__ pair_NO1,
    const int *__restrict__ pair_NOLG,
    const int *__restrict__ nolg_MN,
    const int *__restrict__ nolg_Nc,
    const std::size_t *__restrict__ pair_h_offset,
    const std::size_t *__restrict__ pair_nolg_offset,
    const std::size_t *__restrict__ pair_orbs0_offset,
    const std::size_t *__restrict__ pair_orbs1_offset,
    const float *__restrict__ orbs0buf,
    const float *__restrict__ orbs1buf,
    const double *__restrict__ vpotgrid,
    double *__restrict__ hbuf)
{
    const int pair = static_cast<int>(blockIdx.x);
    const int NO0 = pair_NO0[pair];
    const int NO1 = pair_NO1[pair];
    const int NOLG = pair_NOLG[pair];
    const int ti = (NO0 + 1) / 2;
    const int tj = (NO1 + 1) / 2;
    const int tile_count = spin_count * ti * tj;
    const int q = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);

    if (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) >= tile_count) return;

    extern __shared__ __align__(8) unsigned char shared_bytes[];
    const std::size_t weighted_count =
        static_cast<std::size_t>(spin_count) * static_cast<std::size_t>(grid_tile) * static_cast<std::size_t>(max_no);
    float2 *weighted0d = reinterpret_cast<float2 *>(shared_bytes);
    float2 *vtile = weighted0d + weighted_count;
    float *tile1 = reinterpret_cast<float *>(vtile + static_cast<std::size_t>(grid_tile) * spin_count);

    const bool active = q < tile_count;
    int spin = 0, i0 = 0, i1 = 0, j0 = 0, j1 = 0;
    bool has_i1 = false, has_j1 = false;
    double s00 = 0.0, s01 = 0.0, s10 = 0.0, s11 = 0.0;
    const std::size_t mat_size = static_cast<std::size_t>(NO0) * static_cast<std::size_t>(NO1);
    const std::size_t h_off = pair_h_offset[pair];
    const std::size_t nolg_off = pair_nolg_offset[pair];
    const std::size_t orbs0_off = pair_orbs0_offset[pair];
    const std::size_t orbs1_off = pair_orbs1_offset[pair];
    /* the pair's grid points are split over gridDim.z blocks (whole tiles
       each) so that enough blocks are in flight to hide the gathers of the
       staging; every block adds its partial sums onto the H blocks */
    const int chunk_tiles = ((NOLG + grid_tile - 1) / grid_tile + static_cast<int>(gridDim.z) - 1) / static_cast<int>(gridDim.z);
    const int point_begin = static_cast<int>(blockIdx.z) * chunk_tiles * grid_tile;
    const int point_end = (point_begin + chunk_tiles * grid_tile < NOLG) ? point_begin + chunk_tiles * grid_tile : NOLG;

    if (point_begin >= NOLG) return;
    if (active) {
        const int per_spin = ti * tj;
        spin = q / per_spin;
        const int r = q - spin * per_spin;
        const int ii = r / tj;
        const int jj = r - ii * tj;
        i0 = 2 * ii;
        j0 = 2 * jj;
        has_i1 = (i0 + 1 < NO0);
        has_j1 = (j0 + 1 < NO1);
        i1 = has_i1 ? i0 + 1 : i0;
        j1 = has_j1 ? j0 + 1 : j0;
    }

    for (int base = point_begin; base < point_end; base += grid_tile) {
        const int count = (base + grid_tile <= point_end) ? grid_tile : (point_end - base);
        const int weighted0_count = spin_count * count * NO0;
        const int tile1_count = count * NO1;

        for (int index = static_cast<int>(threadIdx.x); index < spin_count * count; index += blockDim.x) {
            const int s = index / count;
            const int grid = index - s * count;
            const std::size_t pt = nolg_off + static_cast<std::size_t>(base + grid);
            const double v = grid_vol * vpotgrid[static_cast<std::size_t>(s) * vpot_len +
                                                 static_cast<std::size_t>(nolg_MN[pt])];
            const float hi = static_cast<float>(v);
            vtile[static_cast<std::size_t>(s) * grid_tile + grid] =
                make_float2(hi, static_cast<float>(v - static_cast<double>(hi)));
        }
        __syncthreads();
        for (int index = static_cast<int>(threadIdx.x); index < weighted0_count; index += blockDim.x) {
            const int spin_grid_size = count * NO0;
            const int s = index / spin_grid_size;
            const int spin_index = index - s * spin_grid_size;
            const int grid = spin_index / NO0;
            const int orbital = spin_index - grid * NO0;
            const std::size_t pt = nolg_off + static_cast<std::size_t>(base + grid);
            const float2 v = vtile[static_cast<std::size_t>(s) * grid_tile + grid];
            const float p0 = orbs0buf[orbs0_off + static_cast<std::size_t>(nolg_Nc[pt]) * NO0 + orbital];
            const float hi = __fmul_rn(v.x, p0);
            const float lo = __fadd_rn(__fmaf_rn(v.x, p0, -hi), __fmul_rn(v.y, p0));
            weighted0d[(static_cast<std::size_t>(s) * grid_tile + grid) * max_no + orbital] = make_float2(hi, lo);
        }
        for (int index = static_cast<int>(threadIdx.x); index < tile1_count; index += blockDim.x) {
            const int grid = index / NO1;
            const int orbital = index - grid * NO1;
            tile1[static_cast<std::size_t>(grid) * max_no + orbital] =
                orbs1buf[orbs1_off + static_cast<std::size_t>(base + grid) * NO1 + orbital];
        }
        __syncthreads();

        if (active) {
            float ts00 = 0.0f, tc00 = 0.0f, qs00 = 0.0f;
            float ts01 = 0.0f, tc01 = 0.0f, qs01 = 0.0f;
            float ts10 = 0.0f, tc10 = 0.0f, qs10 = 0.0f;
            float ts11 = 0.0f, tc11 = 0.0f, qs11 = 0.0f;
            const float2 *wrow = weighted0d + static_cast<std::size_t>(spin) * grid_tile * max_no;
            for (int grid = 0; grid < count; grid++) {
                const float2 wa = wrow[static_cast<std::size_t>(grid) * max_no + i0];
                const float2 wb = wrow[static_cast<std::size_t>(grid) * max_no + i1];
                const float ta = tile1[static_cast<std::size_t>(grid) * max_no + j0];
                const float tb = tile1[static_cast<std::size_t>(grid) * max_no + j1];
#define SETH_DF2_TERM(w, t, ts, tc, qs) \
                do { \
                    const float p_ = __fmul_rn((w).x, (t)); \
                    const float e_ = __fmaf_rn((w).x, (t), -p_); \
                    const float q_ = __fmaf_rn((w).y, (t), e_); \
                    neumaier_add((ts), (tc), p_); \
                    (qs) = __fadd_rn((qs), q_); \
                } while (0)
                SETH_DF2_TERM(wa, ta, ts00, tc00, qs00);
                SETH_DF2_TERM(wa, tb, ts01, tc01, qs01);
                SETH_DF2_TERM(wb, ta, ts10, tc10, qs10);
                SETH_DF2_TERM(wb, tb, ts11, tc11, qs11);
#undef SETH_DF2_TERM
            }
            s00 += static_cast<double>(ts00) + static_cast<double>(tc00) + static_cast<double>(qs00);
            s01 += static_cast<double>(ts01) + static_cast<double>(tc01) + static_cast<double>(qs01);
            s10 += static_cast<double>(ts10) + static_cast<double>(tc10) + static_cast<double>(qs10);
            s11 += static_cast<double>(ts11) + static_cast<double>(tc11) + static_cast<double>(qs11);
        }
        __syncthreads();
    }

    if (active) {
        const std::size_t base = h_off + static_cast<std::size_t>(spin) * mat_size;
        atomicAdd(hbuf + base + static_cast<std::size_t>(i0) * NO1 + j0, s00);
        if (has_j1) atomicAdd(hbuf + base + static_cast<std::size_t>(i0) * NO1 + j1, s01);
        if (has_i1) atomicAdd(hbuf + base + static_cast<std::size_t>(i1) * NO1 + j0, s10);
        if (has_i1 && has_j1) atomicAdd(hbuf + base + static_cast<std::size_t>(i1) * NO1 + j1, s11);
    }
}

/* Native FP64 on A100: reuse a 2x2 register tile and stage only this
   block's spin channel. Unlike the DF kernel, no split-float potential or
   compensated FP32 operations are needed. Point chunks provide parallelism
   for small pair batches; each chunk adds to the caller's existing matrix. */
__global__ void matrix_elements_kernel_fp64_tiled(
    int spin_count, std::size_t vpot_len, double grid_vol, int max_no, int grid_tile,
    const int *__restrict__ pair_NO0, const int *__restrict__ pair_NO1,
    const int *__restrict__ pair_NOLG, const int *__restrict__ nolg_MN,
    const int *__restrict__ nolg_Nc, const std::size_t *__restrict__ pair_h_offset,
    const std::size_t *__restrict__ pair_nolg_offset,
    const std::size_t *__restrict__ pair_orbs0_offset,
    const std::size_t *__restrict__ pair_orbs1_offset,
    const float *__restrict__ orbs0buf, const float *__restrict__ orbs1buf,
    const double *__restrict__ vpotgrid, double *__restrict__ hbuf)
{
    const int pair = blockIdx.x, spin = blockIdx.z % spin_count;
    const int no0 = pair_NO0[pair], no1 = pair_NO1[pair], points = pair_NOLG[pair];
    const int rows = (no0 + 1) / 2, cols = (no1 + 1) / 2;
    const int q = blockIdx.y * blockDim.x + threadIdx.x;
    if (points <= 0 || static_cast<int>(blockIdx.y * blockDim.x) >= rows * cols) return;
    const std::size_t chunks = gridDim.z / spin_count;
    const std::size_t tiles = 1 + (static_cast<std::size_t>(points) - 1) / grid_tile;
    const std::size_t chunk_points = ((tiles + chunks - 1) / chunks) * grid_tile;
    const std::size_t first = (blockIdx.z / spin_count) * chunk_points;
    if (first >= static_cast<std::size_t>(points)) return;
    const std::size_t last = min(first + chunk_points, static_cast<std::size_t>(points));
    const bool active = q < rows * cols;
    const int i0 = active ? 2 * (q / cols) : 0, j0 = active ? 2 * (q % cols) : 0;
    const int i1 = i0 + 1 < no0 ? i0 + 1 : i0, j1 = j0 + 1 < no1 ? j0 + 1 : j0;
    const auto noff = pair_nolg_offset[pair], aoff = pair_orbs0_offset[pair], boff = pair_orbs1_offset[pair];
    extern __shared__ unsigned char shared[];
    double *weighted = reinterpret_cast<double *>(shared);
    float *right = reinterpret_cast<float *>(weighted + static_cast<std::size_t>(grid_tile) * max_no);
    double s00 = 0, s01 = 0, s10 = 0, s11 = 0;
    for (std::size_t base = first; base < last; base += grid_tile) {
        const int count = min(static_cast<std::size_t>(grid_tile), last - base);
        for (int k = threadIdx.x; k < count * no0; k += blockDim.x) {
            const int g = k / no0, i = k % no0;
            const std::size_t point = noff + base + g;
            const double v = grid_vol * vpotgrid[static_cast<std::size_t>(spin) * vpot_len + nolg_MN[point]];
            weighted[static_cast<std::size_t>(g) * max_no + i] =
                v * static_cast<double>(orbs0buf[aoff + static_cast<std::size_t>(nolg_Nc[point]) * no0 + i]);
        }
        for (int k = threadIdx.x; k < count * no1; k += blockDim.x)
            right[static_cast<std::size_t>(k / no1) * max_no + k % no1] = orbs1buf[boff + base * no1 + k];
        __syncthreads();
        if (active) {
            for (int g = 0; g < count; ++g) {
                const auto offset = static_cast<std::size_t>(g) * max_no;
                const double a = weighted[offset + i0], b = weighted[offset + i1];
                const double c = right[offset + j0], d = right[offset + j1];
                s00 += a * c; s01 += a * d; s10 += b * c; s11 += b * d;
            }
        }
        __syncthreads();
    }
    if (active) {
        const auto offset = pair_h_offset[pair] + static_cast<std::size_t>(spin) * no0 * no1;
        atomicAdd(hbuf + offset + static_cast<std::size_t>(i0) * no1 + j0, s00);
        if (j1 != j0) atomicAdd(hbuf + offset + static_cast<std::size_t>(i0) * no1 + j1, s01);
        if (i1 != i0) atomicAdd(hbuf + offset + static_cast<std::size_t>(i1) * no1 + j0, s10);
        if (i1 != i0 && j1 != j0) atomicAdd(hbuf + offset + static_cast<std::size_t>(i1) * no1 + j1, s11);
    }
}

/* The on-the-fly density of a batch of atom pairs, double-float (the
   density matrix as hi + lo floats): one thread per overlap point, the
   pair's density matrix staged once per block in shared memory (float2),
   the point's orbital rows phi1 (NO1) and phi0 (NO0) in registers.  Per
   point and spin: rho += sum_i phi0[i] * (sum_j DM[i][j] phi1[j]); the
   products are formed exactly (TwoProd through FMA), the hi parts of a row
   summed with Neumaier's compensation, the lo parts plainly, the rows
   accumulated as a float pair (TwoSum), and the pair goes into the FP64
   density by one atomic add.  Register arrays need compile-time bounds,
   so the kernel comes in tiers NMAX = 16, 32, 48 chosen by the batch's
   largest orbital count; the loops are unrolled with a break at the
   pair's counts so that every index is static.  The OpenACC kernel of
   Set_Hamiltonian.c (same arithmetic, DM read from global memory per
   product) stays as the fallback and the FP64 / plain-FP32 modes. */
template <int NMAX>
__global__ void density_kernel(
    int spin_count,
    const int *__restrict__ pair_NO0,
    const int *__restrict__ pair_NO1,
    const int *__restrict__ pair_NOLG,
    const std::size_t *__restrict__ pair_h_offset,
    const std::size_t *__restrict__ pair_nolg_offset,
    const std::size_t *__restrict__ pair_orbs0_offset,
    const std::size_t *__restrict__ pair_orbs1_offset,
    const std::size_t *__restrict__ pair_out_base,
    const int *__restrict__ nolg_Nc,
    const float *__restrict__ orbs0buf,
    const float *__restrict__ orbs1buf,
    const float *__restrict__ dmf,
    const float *__restrict__ dml,
    double *__restrict__ tmpden,
    std::size_t output_count,
    int compact_orbs0, std::size_t output_first, std::size_t output_last)
{
    const int pair = static_cast<int>(blockIdx.x);
    const int NO0 = pair_NO0[pair];
    const int NO1 = pair_NO1[pair];
    const int NOLG = pair_NOLG[pair];
    const int k = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);

    if (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) >= NOLG) return;

    extern __shared__ float2 dm_s[];
    const std::size_t mat = static_cast<std::size_t>(NO0) * static_cast<std::size_t>(NO1);
    const std::size_t hoff = pair_h_offset[pair];
    const std::size_t dm_count = static_cast<std::size_t>(spin_count) * mat;
    for (std::size_t idx = threadIdx.x; idx < dm_count; idx += blockDim.x)
        dm_s[idx] = make_float2(dmf[hoff + idx], dml[hoff + idx]);
    __syncthreads();
    if (k >= NOLG) return;

    const int Nc = nolg_Nc[pair_nolg_offset[pair] + static_cast<std::size_t>(k)];
    const std::size_t out = pair_out_base[pair] + static_cast<std::size_t>(Nc);
    if (out < output_first || out >= output_last) return;
    const float *phi1 = orbs1buf + pair_orbs1_offset[pair] + static_cast<std::size_t>(k) * NO1;
    /* Point chunks evaluate only their overlap rows.  Nc remains the atom's
       original sphere index for the output, including repeated grid points. */
    const std::size_t left_row = static_cast<std::size_t>(compact_orbs0 ? k : Nc);
    const float *phi0 = orbs0buf + pair_orbs0_offset[pair] + left_row * NO0;
    float f1[NMAX], f0[NMAX];
#pragma unroll
    for (int j = 0; j < NMAX; j++) f1[j] = (j < NO1) ? phi1[j] : 0.0f;
#pragma unroll
    for (int i = 0; i < NMAX; i++) f0[i] = (i < NO0) ? phi0[i] : 0.0f;

    for (int s = 0; s < spin_count; s++) {
        const float2 *dms = dm_s + static_cast<std::size_t>(s) * mat;
        float eh = 0.0f, el = 0.0f;
#pragma unroll
        for (int i = 0; i < NMAX; i++) {
            if (i >= NO0) break;
            const float2 *row = dms + static_cast<std::size_t>(i) * NO1;
            float ts = 0.0f, tc = 0.0f, qs = 0.0f;
#pragma unroll
            for (int j = 0; j < NMAX; j++) {
                if (j >= NO1) break;
                const float2 d = row[j];
                const float p = __fmul_rn(f1[j], d.x);
                const float e = __fmaf_rn(f1[j], d.x, -p);
                const float q = __fmaf_rn(f1[j], d.y, e);
                neumaier_add(ts, tc, p);
                qs = __fadd_rn(qs, q);
            }
            {
                const float ph = __fmul_rn(f0[i], ts);
                const float pl = __fadd_rn(__fmaf_rn(f0[i], ts, -ph), __fmul_rn(f0[i], __fadd_rn(tc, qs)));
                const float su = __fadd_rn(eh, ph);
                const float v = __fadd_rn(su, -eh);
                el = __fadd_rn(el, __fadd_rn(__fadd_rn(__fadd_rn(eh, -__fadd_rn(su, -v)), __fadd_rn(ph, -v)), pl));
                eh = su;
            }
        }
        atomicAdd(tmpden + static_cast<std::size_t>(s) * (output_last-output_first) + out-output_first,
                  static_cast<double>(eh) + static_cast<double>(el));
    }
}

template <int NMAX>
static int density_launch(int pair_count, int spin_count, int max_nolg, std::size_t shared_bytes,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const std::size_t *pair_h_offset, const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset, const std::size_t *pair_orbs1_offset,
    const std::size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf, const float *orbs1buf,
    const float *dmf, const float *dml, double *tmpden, std::size_t output_count, int compact_orbs0, std::size_t output_first, std::size_t output_last)
{
    constexpr int kDensityThreads = 128;
    if (shared_bytes > 48 * 1024) {
        if (cudaFuncSetAttribute(density_kernel<NMAX>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(shared_bytes)) != cudaSuccess) {
            openmx_gpu_consume_oom();
            return 1;
        }
    }
    const dim3 block(kDensityThreads, 1u, 1u);
    const dim3 grid(static_cast<unsigned>(pair_count),
                    static_cast<unsigned>((max_nolg + kDensityThreads - 1) / kDensityThreads), 1u);
    density_kernel<NMAX><<<grid, block, shared_bytes>>>(spin_count, pair_NO0, pair_NO1, pair_NOLG,
        pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
        orbs0buf, orbs1buf, dmf, dml, tmpden, output_count, compact_orbs0, output_first, output_last);
    {
        const cudaError_t launch = cudaGetLastError();
        if (launch != cudaSuccess) return 1;   /* nothing ran: the caller takes the OpenACC kernel */
    }
    return (cudaDeviceSynchronize() == cudaSuccess) ? 0 : -1;
}

/* Native FP64 quadrature for A100-class devices.  The former FP64 path
   assigned a whole pair to one OpenACC gang, serializing large overlaps
   and rereading DM from global memory for every point.  Tile the points
   across blocks and share DM just as the DF kernel does.  Only phi1 needs
   an array of registers: each phi0 element is consumed by its own row. */
template <int NMAX, bool SPLIT_SPIN>
__global__ void density_fp64_kernel(
    int spin_count,
    const int *__restrict__ pair_NO0, const int *__restrict__ pair_NO1,
    const int *__restrict__ pair_NOLG,
    const std::size_t *__restrict__ pair_h_offset,
    const std::size_t *__restrict__ pair_nolg_offset,
    const std::size_t *__restrict__ pair_orbs0_offset,
    const std::size_t *__restrict__ pair_orbs1_offset,
    const std::size_t *__restrict__ pair_out_base,
    const int *__restrict__ nolg_Nc,
    const float *__restrict__ orbs0buf, const float *__restrict__ orbs1buf,
    const double *__restrict__ dm, double *__restrict__ tmpden,
    std::size_t output_count, int compact_orbs0, std::size_t output_first, std::size_t output_last)
{
    const int pair = static_cast<int>(blockIdx.x);
    const int NO0 = pair_NO0[pair], NO1 = pair_NO1[pair];
    const int NOLG = pair_NOLG[pair];
    const int first = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x);
    if (first >= NOLG) return;
    const int k = first + static_cast<int>(threadIdx.x);
    const std::size_t mat = static_cast<std::size_t>(NO0) * NO1;
    const std::size_t hoff = pair_h_offset[pair];
    const int first_spin = SPLIT_SPIN ? static_cast<int>(blockIdx.z) : 0;
    const int last_spin = SPLIT_SPIN ? first_spin + 1 : spin_count;
    extern __shared__ double dm64_s[];
    for (std::size_t idx = threadIdx.x; idx < static_cast<std::size_t>(last_spin - first_spin) * mat; idx += blockDim.x)
        dm64_s[idx] = dm[hoff + static_cast<std::size_t>(first_spin) * mat + idx];
    __syncthreads();
    if (k >= NOLG) return;

    const int Nc = nolg_Nc[pair_nolg_offset[pair] + static_cast<std::size_t>(k)];
    const std::size_t out = pair_out_base[pair] + static_cast<std::size_t>(Nc);
    if (out < output_first || out >= output_last) return;
    const std::size_t left_row = static_cast<std::size_t>(compact_orbs0 ? k : Nc);
    const float *phi0 = orbs0buf + pair_orbs0_offset[pair] + left_row * NO0;
    const float *phi1 = orbs1buf + pair_orbs1_offset[pair] + static_cast<std::size_t>(k) * NO1;
    float f1[NMAX];
#pragma unroll
    for (int j = 0; j < NMAX; ++j) f1[j] = j < NO1 ? phi1[j] : 0.0f;

    for (int s = first_spin; s < last_spin; ++s) {
        double rho = 0.0;
        const double *dms = dm64_s + static_cast<std::size_t>(s - first_spin) * mat;
        for (int i = 0; i < NO0; ++i) {
            double row_sum = 0.0;
            const double *row = dms + static_cast<std::size_t>(i) * NO1;
#pragma unroll
            for (int j = 0; j < NMAX; ++j) {
                if (j >= NO1) break;
                row_sum = __fma_rn(static_cast<double>(f1[j]), row[j], row_sum);
            }
            rho = __fma_rn(static_cast<double>(phi0[i]), row_sum, rho);
        }
        atomicAdd(tmpden + static_cast<std::size_t>(s) * (output_last-output_first) + out-output_first, rho);
    }
}

template <int NMAX>
static int density_fp64_launch(int pair_count, int spin_count, int max_nolg, std::size_t shared_bytes,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const std::size_t *pair_h_offset, const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset, const std::size_t *pair_orbs1_offset,
    const std::size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf, const float *orbs1buf,
    const double *dm, double *tmpden, std::size_t output_count, int compact_orbs0, bool split_spin, std::size_t output_first, std::size_t output_last)
{
    constexpr int threads = 128;
    if (shared_bytes > 48 * 1024 &&
        cudaFuncSetAttribute(split_spin ? density_fp64_kernel<NMAX, true> : density_fp64_kernel<NMAX, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes)) != cudaSuccess) {
        openmx_gpu_consume_oom();
        return 1;
    }
    const dim3 grid(static_cast<unsigned>(pair_count),
                    static_cast<unsigned>(1 + (max_nolg - 1) / threads),
                    static_cast<unsigned>(split_spin ? spin_count : 1));
    if (split_spin)
        density_fp64_kernel<NMAX, true><<<grid, threads, shared_bytes>>>(spin_count, pair_NO0, pair_NO1, pair_NOLG,
            pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
            orbs0buf, orbs1buf, dm, tmpden, output_count, compact_orbs0, output_first, output_last);
    else
        density_fp64_kernel<NMAX, false><<<grid, threads, shared_bytes>>>(spin_count, pair_NO0, pair_NO1, pair_NOLG,
            pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
            orbs0buf, orbs1buf, dm, tmpden, output_count, compact_orbs0, output_first, output_last);
    if (cudaGetLastError() != cudaSuccess) return 1;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -1;
}

} // namespace

/* 0 = done, 1 = not taken (nothing was written; use the OpenACC kernel),
   -1 = the kernel failed after running (the density is suspect) */
extern "C" int Set_Hamiltonian_Cuda_Density_Range(
    int pair_count, int spin_count, int max_no, int max_nolg,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const std::size_t *pair_h_offset, const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset, const std::size_t *pair_orbs1_offset,
    const std::size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf, const float *orbs1buf,
    const float *dmf, const float *dml, double *tmpden, std::size_t output_count, int compact_orbs0, std::size_t output_first, std::size_t output_last)
{
    if (output_first > output_last || output_last > output_count) return 1;
    if (pair_count <= 0 || spin_count <= 0 || max_no <= 0 || max_nolg <= 0 || output_first == output_last) return 0;
    if (max_no > 48 || spin_count > 4 || max_nolg > 65535 * 128) return 1;
    openmx_gpu_consume_oom();
    const std::size_t shared_bytes = static_cast<std::size_t>(spin_count) * static_cast<std::size_t>(max_no) *
                                     static_cast<std::size_t>(max_no) * sizeof(float2);
    int device = 0, max_shared = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 1;
    if (cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) return 1;
    if (shared_bytes > static_cast<std::size_t>(max_shared)) return 1;
    if (max_no <= 16)
        return density_launch<16>(pair_count, spin_count, max_nolg, shared_bytes, pair_NO0, pair_NO1, pair_NOLG,
            pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
            orbs0buf, orbs1buf, dmf, dml, tmpden, output_count, compact_orbs0, output_first, output_last);
    if (max_no <= 32)
        return density_launch<32>(pair_count, spin_count, max_nolg, shared_bytes, pair_NO0, pair_NO1, pair_NOLG,
            pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
            orbs0buf, orbs1buf, dmf, dml, tmpden, output_count, compact_orbs0, output_first, output_last);
    return density_launch<48>(pair_count, spin_count, max_nolg, shared_bytes, pair_NO0, pair_NO1, pair_NOLG,
        pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
        orbs0buf, orbs1buf, dmf, dml, tmpden, output_count, compact_orbs0, output_first, output_last);
}

/* Same fallback contract as the DF entry point; separate symbols preserve
   callers that explicitly request the double-float arithmetic. */
extern "C" int Set_Hamiltonian_Cuda_Density_FP64_Range(
    int pair_count, int spin_count, int max_no, int max_nolg,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const std::size_t *pair_h_offset, const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset, const std::size_t *pair_orbs1_offset,
    const std::size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf, const float *orbs1buf,
    const double *dm, double *tmpden, std::size_t output_count, int compact_orbs0, std::size_t output_first, std::size_t output_last)
{
    if (output_first > output_last || output_last > output_count) return 1;
    if (pair_count <= 0 || spin_count <= 0 || max_no <= 0 || max_nolg <= 0 || output_first == output_last) return 0;
    if (!openmx_env_flag_at(OPENMX_ENV_SETDEN_FP64_CUDA, 1)) return 1;
    if (max_no > 48 || spin_count > 4 || max_nolg > 65535 * 128) return 1;
    openmx_gpu_consume_oom();
    /* A100 measurements favor splitting the 48-orbital kernel tier:
       48 orbitals with 2/4 spins took 0.556/1.598 ms unsplit and
       0.474/0.914 ms split.  A four-spin DM then uses 18 rather than
       72 KiB of shared memory.  Keep the smaller tiers unsplit: extra
       orbital reads outweighed this benefit for 26 orbitals / 2 spins.
       Explicit 0/1 overrides retain both paths for other workloads. */
    const int split_control = openmx_env_flag_at(OPENMX_ENV_SETDEN_FP64_SPLIT_SPIN, -1);
    const bool split_spin = spin_count > 1 && (0 <= split_control ? split_control != 0 : max_no > 32);
    const std::size_t shared_bytes = static_cast<std::size_t>(split_spin ? 1 : spin_count) * max_no * max_no * sizeof(double);
    int device = 0, max_shared = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 1;
    if (cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) return 1;
    if (shared_bytes > static_cast<std::size_t>(max_shared)) return 1;
    /* CUDA's y dimension is bounded even when compact workspaces can hold
       a much longer overlap.  The OpenACC fallback handles those cases. */
    if (1 + (max_nolg - 1) / 128 > 65535) return 1;
    if (max_no <= 16)
        return density_fp64_launch<16>(pair_count, spin_count, max_nolg, shared_bytes, pair_NO0, pair_NO1, pair_NOLG,
            pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
            orbs0buf, orbs1buf, dm, tmpden, output_count, compact_orbs0, split_spin, output_first, output_last);
    if (max_no <= 32)
        return density_fp64_launch<32>(pair_count, spin_count, max_nolg, shared_bytes, pair_NO0, pair_NO1, pair_NOLG,
            pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
            orbs0buf, orbs1buf, dm, tmpden, output_count, compact_orbs0, split_spin, output_first, output_last);
    return density_fp64_launch<48>(pair_count, spin_count, max_nolg, shared_bytes, pair_NO0, pair_NO1, pair_NOLG,
        pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, pair_out_base, nolg_Nc,
        orbs0buf, orbs1buf, dm, tmpden, output_count, compact_orbs0, split_spin, output_first, output_last);
}


extern "C" int Set_Hamiltonian_Cuda_Density(
    int pair_count, int spin_count, int max_no, int max_nolg,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const std::size_t *pair_h_offset, const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset, const std::size_t *pair_orbs1_offset,
    const std::size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf, const float *orbs1buf,
    const float *dmf, const float *dml, double *tmpden, std::size_t output_count, int compact_orbs0)
{
    return Set_Hamiltonian_Cuda_Density_Range(pair_count,spin_count,max_no,max_nolg,pair_NO0,pair_NO1,pair_NOLG,
        pair_h_offset,pair_nolg_offset,pair_orbs0_offset,pair_orbs1_offset,pair_out_base,nolg_Nc,
        orbs0buf,orbs1buf,dmf, dml,tmpden,output_count,compact_orbs0,0,output_count);
}

extern "C" int Set_Hamiltonian_Cuda_Density_FP64(
    int pair_count, int spin_count, int max_no, int max_nolg,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const std::size_t *pair_h_offset, const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset, const std::size_t *pair_orbs1_offset,
    const std::size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf, const float *orbs1buf,
    const double *dm, double *tmpden, std::size_t output_count, int compact_orbs0)
{
    return Set_Hamiltonian_Cuda_Density_FP64_Range(pair_count,spin_count,max_no,max_nolg,pair_NO0,pair_NO1,pair_NOLG,
        pair_h_offset,pair_nolg_offset,pair_orbs0_offset,pair_orbs1_offset,pair_out_base,nolg_Nc,
        orbs0buf,orbs1buf,dm,tmpden,output_count,compact_orbs0,0,output_count);
}
static int Set_Hamiltonian_Cuda_MatrixElements_Single(
    int pair_count,
    int spin_count,
    std::size_t vpot_len,
    double grid_vol,
    int max_no,
    int max_output_count,
    const int *pair_NO0,
    const int *pair_NO1,
    const int *pair_NOLG,
    const int *nolg_MN,
    const int *nolg_Nc,
    const std::size_t *pair_h_offset,
    const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset,
    const std::size_t *pair_orbs1_offset,
    const float *orbs0buf,
    const float *orbs1buf,
    const double *vpotgrid,
    double *hbuf,
    int mode, cudaStream_t stream = nullptr)
{
    int device = 0;
    int max_shared = 0;
    int grid_tile = kPreferredGridTile;

    if (pair_count <= 0 || spin_count <= 0 || max_no <= 0 || max_output_count <= 0) return 0;

    openmx_gpu_consume_oom();
    if (cudaPeekAtLastError()!=cudaSuccess) return -static_cast<int>(cudaPeekAtLastError());

    if (cudaGetDevice(&device) != cudaSuccess) return -1;
    if (cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlock, device) != cudaSuccess) return -1;

    bool fp64_tiled = false;
    int sms = 0;
    if (mode == 0) {
        int major = 0, minor = 0;
        const int control = openmx_env_flag_at(OPENMX_ENV_SETHAM_FP64_TILED, -1);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return -1;
        if (0 <= control) fp64_tiled = control != 0;
        else if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                 cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess)
            fp64_tiled = major == 8 && minor == 0;
    }

    auto shared_size = [=](int tile) {
        return static_cast<std::size_t>(tile) * static_cast<std::size_t>(max_no) *
               (static_cast<std::size_t>(fp64_tiled ? 1 : spin_count) * (mode == 1 ? sizeof(float) : sizeof(double)) + sizeof(float)) +
               (mode == 2 ? static_cast<std::size_t>(tile) * static_cast<std::size_t>(spin_count) * sizeof(float2) : 0);
    };

    while (1 < grid_tile && static_cast<std::size_t>(max_shared) < shared_size(grid_tile)) grid_tile /= 2;
    if (static_cast<std::size_t>(max_shared) < shared_size(grid_tile)) return 1;

    if (max_output_count > 65535 * kThreads) return 1;
    const dim3 block(kThreads, 1u, 1u);
    const dim3 grid(static_cast<unsigned>(pair_count),
                    static_cast<unsigned>((max_output_count + kThreads - 1) / kThreads), 1u);
    if (fp64_tiled) {
        constexpr int threads = 128;
        const std::size_t half = (static_cast<std::size_t>(max_no) + 1) / 2;
        const std::size_t blocks_y = (half * half + threads - 1) / threads;
        const std::size_t blocks = static_cast<std::size_t>(pair_count) * spin_count * blocks_y;
        int split = static_cast<int>(std::max(std::size_t(1), std::min(std::size_t(32),
            (static_cast<std::size_t>(sms) * 4 + blocks - 1) / blocks)));
        const long requested_split = openmx_env_long_at(OPENMX_ENV_SETHAM_FP64_SPLIT, 0);
        if (requested_split > 0) split = static_cast<int>(std::min(64L, requested_split));
        if (blocks_y > 65535 || static_cast<std::size_t>(split) * spin_count > 65535) return 1;
        const dim3 tiled_grid(pair_count, static_cast<unsigned>(blocks_y), split * spin_count);
        matrix_elements_kernel_fp64_tiled<<<tiled_grid, threads, shared_size(grid_tile), stream>>>(
            spin_count, vpot_len, grid_vol, max_no, grid_tile,
            pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset, pair_nolg_offset,
            pair_orbs0_offset, pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid, hbuf);
    }
    else if (mode == 1)
        matrix_elements_kernel<1><<<grid, block, shared_size(grid_tile), stream>>>(
            pair_count, spin_count, vpot_len, grid_vol, max_no, grid_tile,
            pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset, pair_nolg_offset,
            pair_orbs0_offset, pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid, hbuf);
    else if (mode == 2) {
        /* 2x2 register tiles: (spin, ceil(NO0/2) x ceil(NO1/2)) threads per pair */
        const int half = (max_no + 1) / 2;
        const int max_tiles = spin_count * half * half;
        /* OPENMX_SETHAM_MATEL_SPLIT (default 4): blocks per pair along the grid points */
        const long requested_split = openmx_env_long_at(OPENMX_ENV_SETHAM_MATEL_SPLIT, 4);
        const int split = static_cast<int>(requested_split > 0 ? std::min(64L, requested_split) : 4);
        const dim3 grid2(static_cast<unsigned>(pair_count),
                         static_cast<unsigned>((max_tiles + kThreads - 1) / kThreads), static_cast<unsigned>(split));
        matrix_elements_kernel_df2<<<grid2, block, shared_size(grid_tile), stream>>>(
            pair_count, spin_count, vpot_len, grid_vol, max_no, grid_tile,
            pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset, pair_nolg_offset,
            pair_orbs0_offset, pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid, hbuf);
    }
    else
        matrix_elements_kernel<0><<<grid, block, shared_size(grid_tile), stream>>>(
            pair_count, spin_count, vpot_len, grid_vol, max_no, grid_tile,
            pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset, pair_nolg_offset,
            pair_orbs0_offset, pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid, hbuf);

    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess && !stream) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return 0;

    /* The kernel may have run partially, so the device H blocks are suspect
       either way.  Distinguish a transient failure (context still usable ->
       the caller restores the H blocks and redoes this batch with the
       OpenACC kernel) from a sticky, context-poisoning one. */
    openmx_gpu_consume_oom();
    if (cudaDeviceSynchronize() == cudaSuccess) {
        static thread_local int recover_reports = 0;
        if (recover_reports < 3 && OPENMX_STDOUT_LEVEL(2)) {
            recover_reports++;
            fprintf(stderr,
                    "Set_Hamiltonian_Cuda_MatrixElements: CUDA kernel failed with \"%s\" but the context is healthy; deferring to the OpenACC kernel for this batch.\n",
                    cudaGetErrorString(status));
            fflush(stderr);
        }
        return 2;
    }
    openmx_gpu_consume_oom();
    return -static_cast<int>(status);
}

extern "C" int openmx_seth_launch_matrix(cudaStream_t stream, int pair_count, int spin_count, size_t vpot_len,
    double grid_vol, int max_no, int max_output_count,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG, const int *nolg_MN, const int *nolg_Nc,
    const size_t *pair_h_offset, const size_t *pair_nolg_offset,
    const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset, const float *orbs0buf,
    const float *orbs1buf, const double *vpotgrid, double *hbuf, int mode)
{
    if (!stream) return 1;
    return Set_Hamiltonian_Cuda_MatrixElements_Single(pair_count, spin_count, vpot_len, grid_vol, max_no, max_output_count,
        pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset, pair_nolg_offset, pair_orbs0_offset,
        pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid, hbuf, mode, stream);
}

namespace {
struct MatrixGpuDevice {
    OpenMXGpuReadView inputs[5]{};
    int *integer=nullptr;
    std::size_t *offset=nullptr;
    double *output=nullptr;
    std::size_t first=0,last=0,hfirst=0,hlast=0;
    std::vector<int> integers;
    std::vector<std::size_t> offsets;
    std::vector<double> result;
    int status=0;
};
struct MatrixGpuWork {
    OpenMXGpuWorkers workers{};
    int pairs,spins,max_no,max_output,mode;
    bool split_points=false;
    std::size_t vpot_len;
    double volume;
    const int *MN,*Nc;
    const float *orb0,*orb1;
    const double *potential;
    double *H;
    std::vector<int> no0,no1,nolg,nc;
    std::vector<std::size_t> ho,no,oo0,oo1;
    MatrixGpuDevice device[OPENMX_GPU_WORKERS_MAX];
};

template<class T> bool matrix_upload(T **device,const std::vector<T>& data) {
    if(OpenMXGpuMalloc(reinterpret_cast<void**>(device),data.size()*sizeof(T))!=cudaSuccess)return false;
    return cudaMemcpy(*device,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess;
}
template<class T> bool matrix_download(std::vector<T>& host,const T *device,std::size_t n) {
    host.resize(n);
    return !n || cudaMemcpy(host.data(),device,n*sizeof(T),cudaMemcpyDeviceToHost)==cudaSuccess;
}

int matrix_worker(void *opaque,int worker,int phase) {
    try {
    auto &w=*static_cast<MatrixGpuWork*>(opaque);
    auto &d=w.device[worker];
    if(phase==OPENMX_GPU_WORKER_PREPARE) {
        d.first=w.split_points?0:openmx_gpu_worker_cut(w.pairs,worker,w.workers.count);
        d.last=w.split_points?w.pairs:openmx_gpu_worker_cut(w.pairs,worker+1,w.workers.count);
        const std::size_t n=d.last-d.first;
        d.integers.resize(3*n);d.offsets.resize(4*n);
        std::size_t nfirst=SIZE_MAX,nlast=0,o0first=SIZE_MAX,o0last=0,o1first=SIZE_MAX,o1last=0;
        d.hfirst=SIZE_MAX;d.hlast=0;
        for(std::size_t p=d.first;p<d.last;p++) {
            const std::size_t q=p-d.first;
            const std::size_t begin=w.split_points?openmx_gpu_worker_cut(w.nolg[p],worker,w.workers.count):0;
            const std::size_t end=w.split_points?openmx_gpu_worker_cut(w.nolg[p],worker+1,w.workers.count):w.nolg[p];
            d.integers[q]=w.no0[p];d.integers[n+q]=w.no1[p];d.integers[2*n+q]=static_cast<int>(end-begin);
            d.offsets[q]=w.ho[p];d.offsets[n+q]=w.no[p]+begin;
            d.offsets[2*n+q]=w.oo0[p];d.offsets[3*n+q]=w.oo1[p]+begin*w.no1[p];
            nfirst=std::min(nfirst,w.no[p]+begin);nlast=std::max(nlast,w.no[p]+end);
            o0first=std::min(o0first,w.oo0[p]);
            o1first=std::min(o1first,w.oo1[p]+begin*w.no1[p]);o1last=std::max(o1last,w.oo1[p]+end*w.no1[p]);
            for(std::size_t k=begin;k<end;k++)
                o0last=std::max(o0last,w.oo0[p]+(static_cast<std::size_t>(w.nc[w.no[p]+k])+1)*w.no0[p]);
            d.hfirst=std::min(d.hfirst,w.ho[p]);
            d.hlast=std::max(d.hlast,w.ho[p]+static_cast<std::size_t>(w.spins)*w.no0[p]*w.no1[p]);
        }
        o0last=std::max(o0last,o0first);o1last=std::max(o1last,o1first);nlast=std::max(nlast,nfirst);
        for(std::size_t q=0;q<n;q++) {
            d.offsets[q]-=d.hfirst;d.offsets[n+q]-=nfirst;
            d.offsets[2*n+q]-=o0first;d.offsets[3*n+q]-=o1first;
        }
        if(!matrix_upload(&d.integer,d.integers) || !matrix_upload(&d.offset,d.offsets) ||
           !openmx_gpu_read_view(&d.inputs[0],w.MN+nfirst,(nlast-nfirst)*sizeof(int)) ||
           !openmx_gpu_read_view(&d.inputs[1],w.Nc+nfirst,(nlast-nfirst)*sizeof(int)) ||
           !openmx_gpu_read_view(&d.inputs[2],w.orb0+o0first,(o0last-o0first)*sizeof(float)) ||
           !openmx_gpu_read_view(&d.inputs[3],w.orb1+o1first,(o1last-o1first)*sizeof(float)) ||
           !openmx_gpu_read_view(&d.inputs[4],w.potential,static_cast<std::size_t>(w.spins)*w.vpot_len*sizeof(double)))return 0;
        const std::size_t bytes=(d.hlast-d.hfirst)*sizeof(double);
        if(OpenMXGpuMalloc(reinterpret_cast<void**>(&d.output),bytes?bytes:sizeof(double))!=cudaSuccess)return 0;
        if(w.split_points) {
            d.result.resize(d.hlast-d.hfirst);
            return cudaMemset(d.output,0,bytes)==cudaSuccess;
        }
        return openmx_gpu_copy_device(d.output,w.H+d.hfirst,bytes);
    }
    if(phase==OPENMX_GPU_WORKER_EXECUTE) {
        const std::size_t n=d.last-d.first;
        d.status=Set_Hamiltonian_Cuda_MatrixElements_Single(static_cast<int>(n),w.spins,w.vpot_len,
            w.volume,w.max_no,w.max_output,d.integer,d.integer+n,d.integer+2*n,
            static_cast<const int*>(d.inputs[0].pointer),static_cast<const int*>(d.inputs[1].pointer),
            d.offset,d.offset+n,d.offset+2*n,d.offset+3*n,
            static_cast<const float*>(d.inputs[2].pointer),static_cast<const float*>(d.inputs[3].pointer),
            static_cast<const double*>(d.inputs[4].pointer),d.output,w.mode);
        if(d.status)return 0;
        return !w.split_points || cudaMemcpy(d.result.data(),d.output,d.result.size()*sizeof(double),cudaMemcpyDeviceToHost)==cudaSuccess;
    }
    if(phase==OPENMX_GPU_WORKER_COMMIT && !w.split_points) {
        /* Pair output blocks are disjoint. Preserve any padding between them. */
        for(std::size_t p=d.first;p<d.last;p++)
            if(!openmx_gpu_copy_device(w.H+w.ho[p],d.output+(w.ho[p]-d.hfirst),
                static_cast<std::size_t>(w.spins)*w.no0[p]*w.no1[p]*sizeof(double)))return 0;
    }
    if(phase==OPENMX_GPU_WORKER_RELEASE) {
        for(auto &input:d.inputs)openmx_gpu_read_view_release(&input);
        if(d.integer)cudaFree(d.integer);
        if(d.offset)cudaFree(d.offset);
        if(d.output)cudaFree(d.output);
    }
    return 1;
    } catch(const std::bad_alloc&) {return 0;}
}
} // namespace

extern "C" int Set_Hamiltonian_Cuda_MatrixElements(int pair_count,int spin_count,std::size_t vpot_len,
    double grid_vol,int max_no,int max_output_count,const int *pair_NO0,const int *pair_NO1,
    const int *pair_NOLG,const int *nolg_MN,const int *nolg_Nc,const std::size_t *pair_h_offset,
    const std::size_t *pair_nolg_offset,const std::size_t *pair_orbs0_offset,const std::size_t *pair_orbs1_offset,
    const float *orbs0buf,const float *orbs1buf,const double *vpotgrid,double *hbuf,int mode)
{
    if(pair_count<=0 || spin_count<=0 || max_no<=0 || max_output_count<=0)return 0;
    /* Admission can decline distribution without downloading pair metadata.
       In the default owner-only path this avoids a synchronization, a host
       allocation and a D2H copy on every quadrature batch. The exact item
       count is still checked below when multiple workers are eligible. */
    OpenMXGpuWorkers candidates{};
    openmx_gpu_workers_local(&candidates, OPENMX_GPU_WORKERS_MAX);
    if(candidates.count>1 && openmx_gpu_worker_device()<0) {
        try {
            MatrixGpuWork w{};
            w.pairs=pair_count;w.spins=spin_count;w.vpot_len=vpot_len;w.volume=grid_vol;
            w.max_no=max_no;w.max_output=max_output_count;w.mode=mode;
            w.MN=nolg_MN;w.Nc=nolg_Nc;w.orb0=orbs0buf;w.orb1=orbs1buf;w.potential=vpotgrid;w.H=hbuf;
            if(cudaDeviceSynchronize()!=cudaSuccess)return -1;
            if(!matrix_download(w.nolg,pair_NOLG,pair_count))return 1;
            int max_nolg=*std::max_element(w.nolg.begin(),w.nolg.end());
            openmx_gpu_workers_local(&w.workers,static_cast<std::size_t>(std::max(pair_count,max_nolg)));
            if(w.workers.count>1) {
                w.split_points=pair_count<w.workers.count;
                if(!matrix_download(w.no0,pair_NO0,pair_count) || !matrix_download(w.no1,pair_NO1,pair_count) ||
                   !matrix_download(w.ho,pair_h_offset,pair_count) || !matrix_download(w.no,pair_nolg_offset,pair_count) ||
                   !matrix_download(w.oo0,pair_orbs0_offset,pair_count) || !matrix_download(w.oo1,pair_orbs1_offset,pair_count))return 1;
                std::size_t nc_count=0;
                for(int p=0;p<pair_count;p++)nc_count=std::max(nc_count,w.no[p]+w.nolg[p]);
                if(!matrix_download(w.nc,nolg_Nc,nc_count))return 1;
                if(!openmx_gpu_workers_run(&w.workers,matrix_worker,&w,"Hamiltonian-matrix-elements")) {
                    for(int worker=0;worker<w.workers.count;worker++)if(w.device[worker].status<0)return w.device[worker].status;
                    return 1; // Private results were never published.
                }
                if(w.split_points) {
                    // Only fewer than G pairs use this bounded host reduction;
                    // ordinary batches publish disjoint pair blocks directly.
                    std::vector<double> result;
                    const auto &first=w.device[0];
                    if(!matrix_download(result,hbuf+first.hfirst,first.hlast-first.hfirst))return -1;
                    for(int worker=0;worker<w.workers.count;worker++)
                        for(std::size_t j=0;j<result.size();j++)result[j]+=w.device[worker].result[j];
                    if(cudaMemcpy(hbuf+first.hfirst,result.data(),result.size()*sizeof(double),cudaMemcpyHostToDevice)!=cudaSuccess)return -1;
                }
                return 0;
            }
        } catch(const std::bad_alloc&) {return 1;}
    }
    return Set_Hamiltonian_Cuda_MatrixElements_Single(pair_count,spin_count,vpot_len,grid_vol,max_no,max_output_count,
        pair_NO0,pair_NO1,pair_NOLG,nolg_MN,nolg_Nc,pair_h_offset,pair_nolg_offset,pair_orbs0_offset,pair_orbs1_offset,
        orbs0buf,orbs1buf,vpotgrid,hbuf,mode);
}

namespace {

/* A phase-local arena keeps streamed batches bounded without entering them
   into OpenACC's persistent present table.  The potential is uploaded once
   and all pair arrays reuse the same allocation for every batch. */
struct StreamWorkspace {
    unsigned char *arena;
    double *potential;
    std::size_t bytes;
};

int stream_status(cudaError_t status)
{
    if (status == cudaSuccess) return 0;
    openmx_gpu_consume_oom();
    if (cudaDeviceSynchronize() == cudaSuccess) return 2;
    openmx_gpu_consume_oom();
    return -static_cast<int>(status);
}

template<typename T>
T *stream_upload(StreamWorkspace *work, std::size_t &offset, const T *source,
                 std::size_t count, cudaError_t &status)
{
    if (status != cudaSuccess) return nullptr;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T) ||
        offset > std::numeric_limits<std::size_t>::max() - 255) {
        status = cudaErrorInvalidValue;
        return nullptr;
    }
    offset = (offset + 255) & ~std::size_t(255);
    const std::size_t bytes = count * sizeof(T);
    if (offset > work->bytes || bytes > work->bytes - offset) {
        status = cudaErrorInvalidValue;
        return nullptr;
    }
    T *target = reinterpret_cast<T *>(work->arena + offset);
    if (bytes) status = cudaMemcpy(target, source, bytes, cudaMemcpyHostToDevice);
    offset += bytes;
    return target;
}

} // namespace

extern "C" void Set_Hamiltonian_Cuda_StreamDestroy(void *opaque)
{
    auto *work = static_cast<StreamWorkspace *>(opaque);
    if (!work) return;
    if (work->potential) cudaFree(work->potential);
    if (work->arena) cudaFree(work->arena);
    std::free(work);
}

extern "C" void *Set_Hamiltonian_Cuda_StreamCreate(std::size_t workspace_bytes,
                                                   std::size_t vpot_count, const double *vpotgrid)
{
    if (!workspace_bytes || vpot_count > std::numeric_limits<std::size_t>::max() / sizeof(double)) return nullptr;
    auto *work = static_cast<StreamWorkspace *>(std::calloc(1, sizeof(StreamWorkspace)));
    if (!work) return nullptr;
    work->bytes = workspace_bytes;
    cudaError_t status = OpenMXGpuMalloc(reinterpret_cast<void **>(&work->arena), workspace_bytes);
    if (status == cudaSuccess && vpot_count)
        status = OpenMXGpuMalloc(reinterpret_cast<void **>(&work->potential), vpot_count * sizeof(double));
    if (status == cudaSuccess && vpot_count)
        status = cudaMemcpy(work->potential, vpotgrid, vpot_count * sizeof(double), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
        Set_Hamiltonian_Cuda_StreamDestroy(work);
        openmx_gpu_consume_oom();
        return nullptr;
    }
    return work;
}

extern "C" int Set_Hamiltonian_Cuda_StreamRun(
    void *opaque, int pair_count, int spin_count, std::size_t vpot_len,
    double grid_vol, int max_no, int max_output_count,
    std::size_t total_h, std::size_t total_nolg, std::size_t total_orbs0, std::size_t total_orbs1,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const int *nolg_MN, const int *nolg_Nc,
    const std::size_t *pair_h_offset, const std::size_t *pair_nolg_offset,
    const std::size_t *pair_orbs0_offset, const std::size_t *pair_orbs1_offset,
    const float *orbs0buf, const float *orbs1buf, double *hbuf, int mode)
{
    auto *work = static_cast<StreamWorkspace *>(opaque);
    if (!work || pair_count < 0) return 1;
    std::size_t offset = 0;
    cudaError_t status = cudaSuccess;
    const auto *d_NO0 = stream_upload(work, offset, pair_NO0, pair_count, status);
    const auto *d_NO1 = stream_upload(work, offset, pair_NO1, pair_count, status);
    const auto *d_NOLG = stream_upload(work, offset, pair_NOLG, pair_count, status);
    const auto *d_h_off = stream_upload(work, offset, pair_h_offset, pair_count, status);
    const auto *d_nolg_off = stream_upload(work, offset, pair_nolg_offset, pair_count, status);
    const auto *d_orbs0_off = stream_upload(work, offset, pair_orbs0_offset, pair_count, status);
    const auto *d_orbs1_off = stream_upload(work, offset, pair_orbs1_offset, pair_count, status);
    const auto *d_MN = stream_upload(work, offset, nolg_MN, total_nolg, status);
    const auto *d_Nc = stream_upload(work, offset, nolg_Nc, total_nolg, status);
    const auto *d_orbs0 = stream_upload(work, offset, orbs0buf, total_orbs0, status);
    const auto *d_orbs1 = stream_upload(work, offset, orbs1buf, total_orbs1, status);
    auto *d_h = stream_upload(work, offset, hbuf, total_h, status);
    if (status != cudaSuccess) return stream_status(status);
    const int result = Set_Hamiltonian_Cuda_MatrixElements(pair_count, spin_count, vpot_len,
        grid_vol, max_no, max_output_count, d_NO0, d_NO1, d_NOLG, d_MN, d_Nc,
        d_h_off, d_nolg_off, d_orbs0_off, d_orbs1_off, d_orbs0, d_orbs1, work->potential, d_h, mode);
    if (result) return result;
    status = cudaMemcpy(hbuf, d_h, total_h * sizeof(double), cudaMemcpyDeviceToHost);
    return stream_status(status);
}
