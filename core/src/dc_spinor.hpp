#pragma once

#include "openmx_core_dc_spinor.h"
#include <openmx/core/overwrite_tensor.hpp>
#include <memory>

namespace openmx::core::dc {
struct Workspace {
    OverwriteTensor<dcomplex,1> complex_work;
    OverwriteTensor<double,1> real_work;
    OverwriteTensor<int,1> int_work;
    Workspace(std::size_t complex_count, std::size_t real_count, std::size_t int_count)
        : complex_work({complex_count}), real_work({real_count}), int_work({int_count}) {}
};

void diagonalize(std::unique_ptr<Workspace>&, const OpenMXDCSpinor&, double* values,
                 std::size_t count, OpenMXDCZheevd* solve);
} // namespace openmx::core::dc
