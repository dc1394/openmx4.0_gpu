#include <openmx_core_dynamics.h>
#include "calculation_context.hpp"
#include <cstdio>
#include <climits>

extern "C" int openmx_core_dynamics(OpenMXCoreContext* context,
    OpenMXDynamicsState** out,char* error,size_t capacity)
{
  if(!context || !out) {
    if(error && capacity)std::snprintf(error,capacity,"missing dynamics calculation/output");
    return 0;
  }
  if(error && capacity)*error='\0';
  *out=&context->dynamics;
  return 1;
}

extern "C" OpenMXGeometryStep openmx_core_geometry_step(OpenMXIoGeometryState* state,
    int iteration, int start, int period)
{
  if (!state) return {};
  auto& s=*state;
  s.period=period;
  if (!s.local_iteration) s.local_iteration=1;
  // Warm-up descent steps do not count towards the alternating interval.
  if (iteration<start) s.accelerated=0;
  else {
    if (iteration==start) s.accelerated=1;
    int& counter=s.accelerated ? s.accelerated_steps : s.descent_steps;
    if (counter<INT_MAX) ++counter;
  }
  const OpenMXGeometryStep step{s.accelerated,s.local_iteration,s.descent_steps!=1};
  if (!s.accelerated) s.local_iteration=1;
  else if (s.local_iteration<INT_MAX) ++s.local_iteration;

  if (s.descent_steps>=period || s.accelerated_steps>=period) {
    s.accelerated=s.descent_steps>=period;
    s.descent_steps=0;
    s.accelerated_steps=0;
  }
  return step;
}
