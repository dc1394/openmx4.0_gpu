#include <openmx_core_coordinate_history.h>
#include "calculation_context.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>

namespace {
struct Service {
  openmx::core::ChargePrediction& workspace;
  OpenMXChargeDiagonalize diagonalize;
};

int solve(int n, double* matrix, double* values, void* user)
{
  auto& service=*static_cast<Service*>(user);
  auto& work=service.workspace;
  const auto size=static_cast<std::size_t>(n);
  // Convert between column-major SCF data and the legacy one-based rows.
  // Eigen_lapack reads row and column zero in its retry copy.
  for (std::size_t j=0; j<size; ++j)
    for (std::size_t i=0; i<size; ++i) work.rows[i+1][j+1]=matrix[i+j*size];
  service.diagonalize(work.rows.data(),work.eigenvalues.data(),n,n);
  std::copy_n(work.eigenvalues.data()+1,size,values);
  for (std::size_t j=0; j<size; ++j)
    for (std::size_t i=0; i<size; ++i) matrix[i+j*size]=work.rows[i+1][j+1];
  return 0;
}
}

extern "C" const double* openmx_core_predict_charge(OpenMXCoreContext* core,
    int iteration, int contracted, int atoms, double* const* xyz,
    OpenMXChargeDiagonalize diagonalize, double (*noise)(double),
    char* error, size_t capacity)
{
  auto fail=[&](const char* reason) -> const double* {
    if (error && capacity) std::snprintf(error,capacity,"%s",reason);
    return nullptr;
  };
  if (error && capacity) *error='\0';
  const auto h=openmx_core_coordinate_history(core).charge;
  if (!h.data || h.count<1 || atoms<1 || h.stride/3!=static_cast<std::size_t>(atoms))
    return fail("invalid charge prediction dimensions");
  auto& work=core->charge_prediction;
  try {
    if (contracted) return work.extrapolator.latest(h.count).data();
    if (!xyz) return fail("missing current coordinates");
    for (int atom=1; atom<=atoms; ++atom)
      if (!xyz[atom]) return fail("missing atom coordinates");

    const bool fit=h.count>1 && iteration>h.count;
    std::span<const double> weights;
    if (fit) {
      // The legacy solver indexes its flattened matrices with signed int.
      if (!diagonalize || h.count>INT_MAX/h.count) return fail("invalid charge solver or order");
      const auto side=static_cast<std::size_t>(h.count)+1;
      if (side>work.eigenvectors.max_size()/side) return fail("charge solver extent overflow");
      work.eigenvectors.resize(side*side);
      work.eigenvalues.resize(side);
      work.rows.resize(side);
      for (std::size_t i=0; i<side; ++i) work.rows[i]=work.eigenvectors.data()+i*side;
      work.current.resize(h.stride);
      for (int atom=1; atom<=atoms; ++atom)
        std::copy_n(xyz[atom]+1,3,work.current.data()+3*static_cast<std::size_t>(atom-1));
      Service service{work,diagonalize};
      weights=work.extrapolator.fit({h.data,h.stride*h.count},work.current,solve,&service,noise);
    } else {
      weights=work.extrapolator.latest(h.count);
    }

    // A failed allocation or solve must not rotate the coordinate history.
    if (h.count>1)
      std::memmove(h.data+h.stride,h.data,(h.count-1)*h.stride*sizeof(double));
    if (fit) std::copy_n(work.current.data(),h.stride,h.data);
    else for (int atom=1; atom<=atoms; ++atom)
      std::copy_n(xyz[atom]+1,3,h.data+3*static_cast<std::size_t>(atom-1));
    return weights.data();
  } catch (const std::exception& e) {
    return fail(e.what());
  } catch (...) {
    return fail("charge prediction failed");
  }
}
