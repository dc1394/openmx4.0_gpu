/*
 * Minimal explicit-instantiation translation unit of GEMMul8 for OpenMX.
 *
 * Upstream GEMMul8 builds one object per (routine, type, backend)
 * combination from the cu_recipe sources via its own make system.
 * OpenMX only needs the INT8-backend gemm for double and cuDoubleComplex
 * plus the matching workSize queries, so this single TU includes the
 * template definitions and instantiates just those four entry points.
 *
 * Compile with -I<GEMMul8>/include -I<GEMMul8>/src.
 */
#include <cublas_v2.h>
#include <cublasLt.h>

/*
 * GEMMul8's handle header also compiles its cuBLASLt (Lt-handle) setup,
 * which names attributes added in cuBLAS 12.8 (matrix scale modes) and
 * 12.9 (batch modes).  The cublasHandle_t entry points instantiated below
 * never execute that setup, so declaring the names with their upstream
 * values lets this TU build against older CUDA 12 toolkits.
 */
#if CUBLAS_VERSION < 120900
typedef enum {
    CUBLASLT_BATCH_MODE_STRIDED       = 0,
    CUBLASLT_BATCH_MODE_POINTER_ARRAY = 1
} cublasLtBatchMode_t;
inline constexpr auto CUBLASLT_MATRIX_LAYOUT_BATCH_MODE = static_cast<cublasLtMatrixLayoutAttribute_t>(8);
#endif
#if CUBLAS_VERSION < 120800
inline constexpr int  CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0;
inline constexpr auto CUBLASLT_MATMUL_DESC_A_SCALE_MODE = static_cast<cublasLtMatmulDescAttributes_t>(31);
inline constexpr auto CUBLASLT_MATMUL_DESC_B_SCALE_MODE = static_cast<cublasLtMatmulDescAttributes_t>(32);
#endif

/*
 * GEMMul8's shared scaling headers use __maxnreg__ on FP8 kernels
 * without checking whether the toolkit defines that attribute.  Older
 * nvcc versions reject those declarations even though this TU instantiates
 * only INT8.  Omit the unused FP8 hint only when it is unavailable; keep
 * supported register hints, upstream sources and INT8 launch bounds unchanged.
 */
#if defined(__CUDACC__) && !defined(__maxnreg__)
#define OPENMX_GEMMUL8_LEGACY_MAXNREG
#define __maxnreg__(...)
#endif

/*
 * Include these launchers before their declarations with default template
 * arguments. nvcc can repeat those defaults when lowering the generic
 * launch lambdas in the 3.5.7 definitions.
 */
#include "oz2/scaling/general/scaling_rowwise.hpp"
#include "oz2/scaling/accu/extract.hpp"

#include "gemm/gemm_impl.hpp"
#include "worksize/worksize_impl.hpp"
/* GEMMul8 3.5 uses handle-local workspace configuration in GEMM. */
#include "worksize/cu_recipe/memory_saving.cu"

/*
 * The include chain above only declares the device-kernel launchers
 * (see *_declaration.hpp); upstream compiles their definitions as
 * separate per-instantiation objects.  Include the definition headers
 * here so the explicit instantiations below reach them implicitly.
 */
#include "oz2/mod/mod_hi2mid.hpp"
#include "oz2/mod/mod_reduce_matprod.hpp"
#include "oz2/scaling/fast/scaling.hpp"
#include "oz2/scaling/accu/scaling.hpp"
#include "oz2/scaling/general/scaling_colwise.hpp"
#include "oz2/undo_scaling/undo_scaling.hpp"

#ifdef OPENMX_GEMMUL8_LEGACY_MAXNREG
#undef __maxnreg__
#undef OPENMX_GEMMUL8_LEGACY_MAXNREG
#endif

namespace gemmul8 {

template std::vector<double> gemm<double, Backend::INT8, double, double>(
    cublasHandle_t,
    cublasOperation_t, cublasOperation_t,
    size_t, size_t, size_t,
    const double *,
    const double *const, size_t,
    const double *const, size_t,
    const double *,
    double *const, size_t,
    int, bool,
    void *const,
    void *const,
    void *const,
    bool, bool, bool, bool);

template std::vector<double> gemm<cuDoubleComplex, Backend::INT8, cuDoubleComplex, cuDoubleComplex>(
    cublasHandle_t,
    cublasOperation_t, cublasOperation_t,
    size_t, size_t, size_t,
    const cuDoubleComplex *,
    const cuDoubleComplex *const, size_t,
    const cuDoubleComplex *const, size_t,
    const cuDoubleComplex *,
    cuDoubleComplex *const, size_t,
    int, bool,
    void *const,
    void *const,
    void *const,
    bool, bool, bool, bool);

template size_t workSize<false, Backend::INT8, Func::gemm>(
    size_t, size_t, size_t, int, bool, bool, size_t *, size_t *, bool);

template size_t workSize<true, Backend::INT8, Func::gemm>(
    size_t, size_t, size_t, int, bool, bool, size_t *, size_t *, bool);

} // namespace gemmul8
