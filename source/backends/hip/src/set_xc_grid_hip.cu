/**********************************************************************
  set_xc_grid_hip.cu

  Device evaluation of the GGA-PBE branch of Set_XC_Grid (XC_switch 4,
  XC_P_switch 0 to 3, without the LDA+U cFLL rotation): the 27-point
  gradient stencil, the shared per-point PBE functional, the divergence stencil and the
  non-collinear rotation, as four kernels on the rank's D grid, in FP64
  as on the host and in the host's order of every sum (HIP port of the
  NVIDIA version's OpenACC kernels).  The results agree with the host
  loops to the last bits except for the transcendental functions of the
  device library.  All device memory is one transient arena; the
  outputs are written only when every kernel has completed, so a
  failure leaves them to the host loops.
***********************************************************************/
#include "openmx_gpu_runtime.h"
#include <hip/hip_runtime.h>

#define OPENMX_XC_KERNELS_HIP_DEVICE 1
#include "openmx_xc_hybrid_kernels.h"

#include <cmath>
#include <cstddef>
#include <cstring>

namespace {

constexpr double kDenMin = 1.0e-14;
constexpr int kXcThreads = 128;

/* 1. dDen_Grid: the 27-point interpolation (dDen_Grid_calc_method 2) */
__global__ __launch_bounds__(kXcThreads) void sxg_gradient(int n, int Ng1, int Ng2, int Ng3, int pcc,
                                                           const double *__restrict__ den0,
                                                           const double *__restrict__ den1,
                                                           const double *__restrict__ pcc0,
                                                           const double *__restrict__ pcc1,
                                                           const double *__restrict__ inv, double *__restrict__ dden)
{
    const int MN = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (MN >= n) return;
    const std::size_t sn = static_cast<std::size_t>(n);

    if (kDenMin < (den0[MN] + den1[MN])) {
        const int ii = MN / (Ng2 * Ng3);
        const int jj = (MN - ii * Ng2 * Ng3) / Ng3;
        const int kk = MN - ii * Ng2 * Ng3 - jj * Ng3;
        if (ii == 0 || ii == (Ng1 - 1) || jj == 0 || jj == (Ng2 - 1) || kk == 0 || kk == (Ng3 - 1)) {
            for (int dd = 0; dd < 6; dd++) dden[dd * sn + MN] = 0.0;
        }
        else {
            double f0[27], f1[27];
            /* the 27 neighbours in the host's order (a, b, c = -1..1, c fastest) */
            for (int pp = 0; pp < 27; pp++) {
                const int a = pp / 9 - 1, b = (pp / 3) % 3 - 1, c = pp % 3 - 1;
                const int MN2 = (ii + a) * Ng2 * Ng3 + (jj + b) * Ng3 + (kk + c);
                if (pcc) {
                    f0[pp] = den0[MN2] + pcc0[MN2];
                    f1[pp] = den1[MN2] + pcc1[MN2];
                }
                else {
                    f0[pp] = den0[MN2];
                    f1[pp] = den1[MN2];
                }
            }
            /* x: row 9, y: row 3, z: row 1 */
            for (int axis = 0; axis < 3; axis++) {
                const int row = (axis == 0) ? 9 : (axis == 1) ? 3 : 1;
                double s0 = 0.0, s1 = 0.0;
                for (int qq = 0; qq < 27; qq++) {
                    s0 += inv[row * 27 + qq] * f0[qq];
                    s1 += inv[row * 27 + qq] * f1[qq];
                }
                dden[axis * sn + MN] = s0;
                dden[(axis + 3) * sn + MN] = s1;
            }
        }
    }
    else {
        for (int dd = 0; dd < 6; dd++) dden[dd * sn + MN] = 0.0;
    }
}

/* 2. The functional at every point. Keep the PBE kernel specialized. */
template<bool hybrid>
__global__ __launch_bounds__(kXcThreads) void sxg_pbe(int n, int XC_P_switch, int pcc, const double *__restrict__ den0,
                                                      const double *__restrict__ den1,
                                                      const double *__restrict__ pcc0,
                                                      const double *__restrict__ pcc1,
                                                      const double *__restrict__ dden, double *__restrict__ dexc,
                                                      double *__restrict__ vxc0, double *__restrict__ vxc1,
                                                      double alpha, double omega)
{
    const int MN = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (MN >= n) return;
    const std::size_t sn = static_cast<std::size_t>(n);
    double ED[2], GDENS[3][2], Exc[2], DEXDD[2], DECDD[2], DEXDGD[3][2], DECDGD[3][2];

    ED[0] = den0[MN];
    ED[1] = den1[MN];
    if ((ED[0] + ED[1]) < kDenMin) {
        if (XC_P_switch != 3) {
            vxc0[MN] = 0.0;
            vxc1[MN] = 0.0;
        }
        if (XC_P_switch != 0)
            for (int dd = 0; dd < 6; dd++) dexc[dd * sn + MN] = 0.0;
        return;
    }
    GDENS[0][0] = dden[0 * sn + MN];
    GDENS[1][0] = dden[1 * sn + MN];
    GDENS[2][0] = dden[2 * sn + MN];
    GDENS[0][1] = dden[3 * sn + MN];
    GDENS[1][1] = dden[4 * sn + MN];
    GDENS[2][1] = dden[5 * sn + MN];
    if (pcc) {
        ED[0] += pcc0[MN];
        ED[1] += pcc1[MN];
    }
    if constexpr (hybrid) {
        if (omega == 0.0)
            openmx_xc_kernel_pbe_global_hybrid(ED, GDENS, 0, alpha, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
        else
            openmx_xc_kernel_pbe_screened_hybrid(ED, GDENS, 0, alpha, omega, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
    } else {
        openmx_xc_kernel_pbe(ED, GDENS, 0, Exc, DEXDD, DECDD, DEXDGD, DECDGD);
    }
    if (XC_P_switch == 0) {
        vxc0[MN] = Exc[0] + Exc[1];
        vxc1[MN] = Exc[0] + Exc[1];
    }
    else if (XC_P_switch == 1) {
        vxc0[MN] = DEXDD[0] + DECDD[0];
        vxc1[MN] = DEXDD[1] + DECDD[1];
    }
    else if (XC_P_switch == 2) {
        vxc0[MN] = Exc[0] + Exc[1] - DEXDD[0] - DECDD[0];
        vxc1[MN] = Exc[0] + Exc[1] - DEXDD[1] - DECDD[1];
    }
    if (XC_P_switch != 0) {
        dexc[0 * sn + MN] = DEXDGD[0][0] + DECDGD[0][0];
        dexc[1 * sn + MN] = DEXDGD[1][0] + DECDGD[1][0];
        dexc[2 * sn + MN] = DEXDGD[2][0] + DECDGD[2][0];
        dexc[3 * sn + MN] = DEXDGD[0][1] + DECDGD[0][1];
        dexc[4 * sn + MN] = DEXDGD[1][1] + DECDGD[1][1];
        dexc[5 * sn + MN] = DEXDGD[2][1] + DECDGD[2][1];
    }
}

/* 3. the divergence of dEXC_dGD (the second part of the GGA potential):
   d/dx of the x components (row 9), then d/dy (row 3), then d/dz (row 1),
   one running sum as on the host */
__global__ __launch_bounds__(kXcThreads) void sxg_divergence(int n, int Ng1, int Ng2, int Ng3, int XC_P_switch,
                                                             const double *__restrict__ den0,
                                                             const double *__restrict__ den1,
                                                             const double *__restrict__ inv,
                                                             const double *__restrict__ dexc,
                                                             double *__restrict__ dden, double *__restrict__ vxc0,
                                                             double *__restrict__ vxc1)
{
    const int MN = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (MN >= n) return;
    const std::size_t sn = static_cast<std::size_t>(n);

    if (kDenMin < (den0[MN] + den1[MN])) {
        const int ii = MN / (Ng2 * Ng3);
        const int jj = (MN - ii * Ng2 * Ng3) / Ng3;
        const int kk = MN - ii * Ng2 * Ng3 - jj * Ng3;
        if (ii <= 1 || (Ng1 - 2) <= ii || jj <= 1 || (Ng2 - 2) <= jj || kk <= 1 || (Ng3 - 2) <= kk) {
            vxc0[MN] = 0.0;
            vxc1[MN] = 0.0;
        }
        else {
            double s0 = 0.0, s1 = 0.0;
            for (int dd = 0; dd < 3; dd++) {
                const int row = (dd == 0) ? 9 : (dd == 1) ? 3 : 1;
                for (int pp = 0; pp < 27; pp++) {
                    const int a = pp / 9 - 1, b = (pp / 3) % 3 - 1, c = pp % 3 - 1;
                    const int MN2 = (ii + a) * Ng2 * Ng3 + (jj + b) * Ng3 + (kk + c);
                    s0 += inv[row * 27 + pp] * dexc[dd * sn + MN2];
                    s1 += inv[row * 27 + pp] * dexc[(dd + 3) * sn + MN2];
                }
            }
            if (XC_P_switch == 1) {
                vxc0[MN] -= s0;
                vxc1[MN] -= s1;
            }
            else {
                vxc0[MN] += s0;
                vxc1[MN] += s1;
            }
        }
    }
    else {
        for (int dd = 0; dd < 6; dd++) dden[dd * sn + MN] = 0.0;
    }
}

/* 4. non-collinear: rotate (Vxc0, Vxc1) by (theta, phi) into the 2x2 form */
__global__ __launch_bounds__(kXcThreads) void sxg_rotate(int n, const double *__restrict__ den2,
                                                         const double *__restrict__ den3, double *__restrict__ vxc0,
                                                         double *__restrict__ vxc1, double *__restrict__ vxc2,
                                                         double *__restrict__ vxc3)
{
    const int MN = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (MN >= n) return;
    const double tmp0 = 0.5 * (vxc0[MN] + vxc1[MN]);
    const double tmp1 = 0.5 * (vxc0[MN] - vxc1[MN]);
    const double theta = den2[MN];
    const double phi = den3[MN];
    const double sit = sin(theta), cot = cos(theta), sip = sin(phi), cop = cos(phi);

    vxc3[MN] = -tmp1 * sit * sip;
    vxc2[MN] = tmp1 * sit * cop;
    vxc1[MN] = tmp0 - cot * tmp1;
    vxc0[MN] = tmp0 + cot * tmp1;
}

std::size_t arena_off(std::size_t *pos, std::size_t bytes)
{
    const std::size_t off = *pos;
    *pos = (off + bytes + 511u) & ~static_cast<std::size_t>(511u);
    return off;
}

} // namespace

/* Returns 1 when the whole evaluation ran on the device (the outputs are in
   vxc0..3 and, where the caller passed them, dden_out[6] / dexc_out[6]),
   0 when nothing was written (the caller runs the host loops). */
extern "C" int Set_XC_Grid_HIP(int n, int Ng1, int Ng2, int Ng3, int XC_P_switch, int pcc, int rotate,
                               double exx_alpha, double exx_omega, const double *inv27, const double *Den0, const double *Den1, const double *Den2,
                               const double *Den3, const double *Pcc0, const double *Pcc1, double *Vxc0,
                               double *Vxc1, double *Vxc2, double *Vxc3, double *const *dden_out,
                               double *const *dexc_out)
{
    const bool second = XC_P_switch == 1 || XC_P_switch == 2;
    const bool potential = XC_P_switch != 3;
    const std::size_t nb = sizeof(double) * static_cast<std::size_t>(n);
    std::size_t pos = 0, free_bytes = 0, total_bytes = 0;
    unsigned char *arena = nullptr;
    hipError_t status = hipSuccess;
    int ok = 0;

    if (n <= 0) return 1;
    openmx_gpu_consume_oom();
    const std::size_t o_den0 = arena_off(&pos, nb);
    const std::size_t o_den1 = arena_off(&pos, nb);
    const std::size_t o_den2 = rotate ? arena_off(&pos, nb) : 0;
    const std::size_t o_den3 = rotate ? arena_off(&pos, nb) : 0;
    const std::size_t o_pcc0 = pcc ? arena_off(&pos, nb) : 0;
    const std::size_t o_pcc1 = pcc ? arena_off(&pos, nb) : 0;
    const std::size_t o_dden = arena_off(&pos, 6 * nb);
    const std::size_t o_dexc = arena_off(&pos, 6 * nb);
    const std::size_t o_vxc0 = potential ? arena_off(&pos, nb) : 0;
    const std::size_t o_vxc1 = potential ? arena_off(&pos, nb) : 0;
    const std::size_t o_vxc2 = rotate ? arena_off(&pos, nb) : 0;
    const std::size_t o_vxc3 = rotate ? arena_off(&pos, nb) : 0;
    const std::size_t o_inv = arena_off(&pos, sizeof(double) * 27 * 27);

    /* leave room for the other ranks sharing the device */
    if (OpenMXGpuMemGetInfo(&free_bytes, &total_bytes) != hipSuccess ||
        free_bytes < pos + (static_cast<std::size_t>(256) << 20)) {
        openmx_gpu_consume_oom();
        return 0;
    }
    if (OpenMXGpuMalloc(reinterpret_cast<void **>(&arena), pos) != hipSuccess) {
        openmx_gpu_consume_oom();
        return 0;
    }
    double *d_den0 = reinterpret_cast<double *>(arena + o_den0);
    double *d_den1 = reinterpret_cast<double *>(arena + o_den1);
    double *d_den2 = rotate ? reinterpret_cast<double *>(arena + o_den2) : nullptr;
    double *d_den3 = rotate ? reinterpret_cast<double *>(arena + o_den3) : nullptr;
    double *d_pcc0 = pcc ? reinterpret_cast<double *>(arena + o_pcc0) : nullptr;
    double *d_pcc1 = pcc ? reinterpret_cast<double *>(arena + o_pcc1) : nullptr;
    double *d_dden = reinterpret_cast<double *>(arena + o_dden);
    double *d_dexc = reinterpret_cast<double *>(arena + o_dexc);
    double *d_vxc0 = potential ? reinterpret_cast<double *>(arena + o_vxc0) : nullptr;
    double *d_vxc1 = potential ? reinterpret_cast<double *>(arena + o_vxc1) : nullptr;
    double *d_vxc2 = rotate ? reinterpret_cast<double *>(arena + o_vxc2) : nullptr;
    double *d_vxc3 = rotate ? reinterpret_cast<double *>(arena + o_vxc3) : nullptr;
    double *d_inv = reinterpret_cast<double *>(arena + o_inv);
    const dim3 grid(static_cast<unsigned>((n + kXcThreads - 1) / kXcThreads)), block(kXcThreads);

#define SXG_CHECK(call) do { status = (call); if (status != hipSuccess) goto done; } while (0)
    SXG_CHECK(hipMemcpy(d_den0, Den0, nb, hipMemcpyHostToDevice));
    SXG_CHECK(hipMemcpy(d_den1, Den1, nb, hipMemcpyHostToDevice));
    if (rotate) {
        SXG_CHECK(hipMemcpy(d_den2, Den2, nb, hipMemcpyHostToDevice));
        SXG_CHECK(hipMemcpy(d_den3, Den3, nb, hipMemcpyHostToDevice));
    }
    if (pcc) {
        SXG_CHECK(hipMemcpy(d_pcc0, Pcc0, nb, hipMemcpyHostToDevice));
        SXG_CHECK(hipMemcpy(d_pcc1, Pcc1, nb, hipMemcpyHostToDevice));
    }
    SXG_CHECK(hipMemcpy(d_inv, inv27, sizeof(double) * 27 * 27, hipMemcpyHostToDevice));

    hipLaunchKernelGGL(sxg_gradient, grid, block, 0, 0, n, Ng1, Ng2, Ng3, pcc, d_den0, d_den1, d_pcc0, d_pcc1, d_inv,
                       d_dden);
    SXG_CHECK(hipGetLastError());
    if (exx_alpha == 0.0)
        hipLaunchKernelGGL(sxg_pbe<false>, grid, block, 0, 0, n, XC_P_switch, pcc, d_den0, d_den1, d_pcc0, d_pcc1,
                           d_dden, d_dexc, d_vxc0, d_vxc1, exx_alpha, exx_omega);
    else
        hipLaunchKernelGGL(sxg_pbe<true>, grid, block, 0, 0, n, XC_P_switch, pcc, d_den0, d_den1, d_pcc0, d_pcc1,
                           d_dden, d_dexc, d_vxc0, d_vxc1, exx_alpha, exx_omega);
    SXG_CHECK(hipGetLastError());
    if (second) {
        hipLaunchKernelGGL(sxg_divergence, grid, block, 0, 0, n, Ng1, Ng2, Ng3, XC_P_switch, d_den0, d_den1, d_inv,
                           d_dexc, d_dden, d_vxc0, d_vxc1);
        SXG_CHECK(hipGetLastError());
    }
    if (rotate) {
        hipLaunchKernelGGL(sxg_rotate, grid, block, 0, 0, n, d_den2, d_den3, d_vxc0, d_vxc1, d_vxc2, d_vxc3);
        SXG_CHECK(hipGetLastError());
    }
    SXG_CHECK(hipDeviceSynchronize());

    /* the host rotation's store order: the callers may alias the outputs,
       and then the diagonal Vxc0 has to be written last */
    if (rotate) {
        SXG_CHECK(hipMemcpy(Vxc3, d_vxc3, nb, hipMemcpyDeviceToHost));
        SXG_CHECK(hipMemcpy(Vxc2, d_vxc2, nb, hipMemcpyDeviceToHost));
        SXG_CHECK(hipMemcpy(Vxc1, d_vxc1, nb, hipMemcpyDeviceToHost));
        SXG_CHECK(hipMemcpy(Vxc0, d_vxc0, nb, hipMemcpyDeviceToHost));
    }
    else if (potential) {
        SXG_CHECK(hipMemcpy(Vxc0, d_vxc0, nb, hipMemcpyDeviceToHost));
        SXG_CHECK(hipMemcpy(Vxc1, d_vxc1, nb, hipMemcpyDeviceToHost));
    }
    if (dden_out != nullptr) {
        for (int i = 0; i < 6; i++)
            SXG_CHECK(hipMemcpy(dden_out[i], d_dden + static_cast<std::size_t>(i) * n, nb, hipMemcpyDeviceToHost));
    }
    if (dexc_out != nullptr && XC_P_switch != 0) {
        for (int i = 0; i < 6; i++)
            SXG_CHECK(hipMemcpy(dexc_out[i], d_dexc + static_cast<std::size_t>(i) * n, nb, hipMemcpyDeviceToHost));
    }
    ok = 1;
#undef SXG_CHECK

done:
    hipFree(arena);
    openmx_gpu_consume_oom();
    return ok;
}
