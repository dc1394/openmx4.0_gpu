#include <openmx_core_mixing.h>
#include "calculation_context.hpp"
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

extern "C" int openmx_core_mixing_history(OpenMXCoreContext* context,
    OpenMXMixingHistory** out,char* error,size_t capacity)
{
  if(!context || !out) {
    if(error && capacity)std::snprintf(error,capacity,"missing mixing history calculation/output");
    return 0;
  }
  if(error && capacity)*error='\0';
  *out=&context->mixing_history;
  return 1;
}

extern "C" int openmx_core_prepare_potential_history(OpenMXCoreContext* context,
    int slots,int spin_mode,int pitch,int points,char* error,size_t capacity)
{
  const auto fail=[&](const char* message) {
    if(error && capacity)std::snprintf(error,capacity,"%s",message);
    return 0;
  };
  const size_t spins=spin_mode==0 ? 1 : spin_mode==1 ? 2 : spin_mode==3 ? 3 : 0;
  if(!context || !spins || slots<3 || points<0 || pitch<points)
    return fail("invalid reciprocal mixing dimensions");
  // Even an empty MPI partition needs an addressable base for FFT/BLAS.
  const size_t stride=pitch ? size_t(pitch) : 1;
  const size_t width=points,depth=slots;
  constexpr size_t limit=std::numeric_limits<std::ptrdiff_t>::max()/sizeof(double);
  if(stride+width>limit/2/spins/depth)return fail("reciprocal mixing extent overflow");
  const size_t values=stride*spins*depth,plane=values+width*spins*depth;
  try {
    auto data=std::make_unique<double[]>(2*plane);
    const auto component=[&](double* base) {
      return OpenMXReciprocalPlane{base,base+values,depth,spins,stride,width,0};
    };
    context->potential_history={component(data.get()),component(data.get()+plane)};
    context->potential_storage=std::move(data);
    if(error && capacity)*error='\0';
    return 1;
  } catch(...) {
    return fail("cannot allocate reciprocal mixing history");
  }
}

extern "C" OpenMXReciprocalHistory* openmx_core_potential_history(OpenMXCoreContext* context)
{
  return context ? &context->potential_history : nullptr;
}

extern "C" void openmx_core_release_potential_history(OpenMXCoreContext* context)
{
  if(!context)return;
  context->potential_history={};
  context->potential_storage.reset();
}

extern "C" void openmx_core_shift_reciprocal_history(OpenMXReciprocalHistory* history,int rotate)
{
  if(!history)return;
  for(auto* plane:{&history->real,&history->imag}) {
    if(plane->slots<2 || !plane->points)continue;
    const size_t last=plane->slots-1,bytes=plane->points*sizeof(double);
    // Slot zero is read again by the inverse FFT. After a rotation it
    // resides at slot one, so restore just the active part of that row.
    if(rotate)plane->first=plane->first ? plane->first-1 : last;
    for(size_t spin=0;spin<plane->spins;++spin) {
      if(rotate) {
        std::memcpy(openmx_mix_row(plane,0,spin),openmx_mix_row(plane,1,spin),bytes);
      } else {
        for(size_t slot=last;slot>0;--slot)
          std::memcpy(openmx_mix_row(plane,slot,spin),openmx_mix_row(plane,slot-1,spin),bytes);
      }
      std::memmove(openmx_mix_residual(plane,1,spin),openmx_mix_residual(plane,0,spin),last*bytes);
    }
  }
}
