#include "spin_spiral.hpp"
#include "calculation_context.hpp"
#include <climits>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <utility>

namespace {
// Equal contiguous intervals [floor(i*N/P), floor((i+1)*N/P)).
// Use their exact inverse for both kinds of rank-to-point assignment.
int boundary(int i,int n,int p) noexcept {
  return int(std::int64_t(i)*n/p);
}
int owner(int index,int n,int p) noexcept {
  return int(((std::int64_t(index)+1)*p-1)/n);
}
}

extern "C" OpenMXSpinSpiralPlan openmx_spin_spiral_plan(int points,int ranks,int rank,
    int iteration,int force_refresh,int* roots,size_t capacity)
{
  if(points<=0 || rank<0 || rank>=ranks || !roots || capacity<size_t(points))return {};
  if(points<=ranks) {
    for(int k=0;k<points;++k)roots[k]=boundary(k,ranks,points);
    return {owner(rank,ranks,points),1,1,iteration==1 || force_refresh!=0};
  }
  for(int k=0;k<points;++k)roots[k]=owner(k,points,ranks);
  const int first=boundary(rank,points,ranks);
  return {first,boundary(rank+1,points,ranks)-first,0,1};
}

extern "C" int openmx_spin_spiral_group(int points,int ranks,int target,
    int* members,size_t capacity)
{
  if(points<=0 || points>ranks || target<0 || target>=ranks ||
     !members || capacity<size_t(points))return 0;
  members[0]=target;
  int k=owner(target,ranks,points);
  for(int i=1;i<points;++i) {
    if(++k==points)k=0;
    const int start=boundary(k,ranks,points);
    const int width=boundary(k+1,ranks,points)-start;
    members[i]=start+target%width;
  }
  return 1;
}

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
