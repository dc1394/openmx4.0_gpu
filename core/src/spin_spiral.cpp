#include "spin_spiral.hpp"
#include "calculation_context.hpp"
#include <climits>
#include <cstdio>
#include <exception>
#include <memory>
#include <utility>

namespace openmx::core {
SpinSpiralOverlap::SpinSpiralOverlap(int n, bool report_memory)
    : matrices_({2,size_t(n)+1,size_t(n)+1}),
      eigenvalues_({2,size_t(n)+1}), rows_(2*(size_t(n)+1))
{
  const size_t pitch=matrices_.extent(2);
  for(size_t row=0;row<rows_.size();++row)
    rows_[row]=matrices_.data()+row*pitch;
  view_={n,report_memory,eigenvalues_.data(),eigenvalues_.data()+pitch,
         rows_[0],rows_[pitch],rows_.data(),rows_.data()+pitch};
}
}

extern "C" OpenMXSpinSpiralOverlap* openmx_core_prepare_spin_spiral(
    OpenMXCoreContext* context,int n,char* error,size_t capacity)
{
  // The band solver also uses one-based spinor arrays of length 2*n+2.
  if(!context || n<=0 || n>(INT_MAX-2)/2) {
    if(error && capacity)std::snprintf(error,capacity,"invalid spin-spiral context or orbital count");
    return nullptr;
  }
  try {
    auto next=std::make_unique<openmx::core::SpinSpiralOverlap>(n,!context->spin_spiral_used);
    context->spin_spiral=std::move(next);
    context->spin_spiral_used=true;
    if(error && capacity)*error='\0';
    return context->spin_spiral->view();
  } catch(const std::exception& e) {
    if(error && capacity)std::snprintf(error,capacity,"spin-spiral overlap: %s",e.what());
  } catch(...) {
    if(error && capacity)std::snprintf(error,capacity,"cannot allocate spin-spiral overlap");
  }
  return nullptr;
}

extern "C" void openmx_core_release_spin_spiral(OpenMXCoreContext* context)
{
  if(context)context->spin_spiral.reset();
}
