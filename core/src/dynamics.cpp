#include <openmx_core_dynamics.h>
#include "calculation_context.hpp"
#include <cstdio>
#include <climits>
#include <cmath>

extern "C" int openmx_core_cell_scan(OpenMXCellScan* scan, OpenMXCellScanMode mode,
    int iteration, double cell[4][4])
{
  constexpr double volume_ratios[]={0.940,0.960,0.980,1.020,1.040,1.060};
  if (!scan || !cell || iteration<1 || (!scan->initialized && iteration!=1)) return 0;
  if (mode!=OPENMX_SCAN_EVSLC && mode!=OPENMX_SCAN_DELTA) return 0;
  if (mode==OPENMX_SCAN_DELTA && iteration>6) return 0;
  const double scale=mode==OPENMX_SCAN_DELTA ? std::pow(volume_ratios[iteration-1],1.0/3.0) : 1.0;
  for (int i=1;i<=3;++i) {
    for (int j=1;j<=3;++j) {
      if (iteration==1) scan->reference[i][j]=cell[i][j];
      const double initial=scan->reference[i][j];
      if (mode==OPENMX_SCAN_DELTA) cell[i][j]=initial*scale;
      else if (scan->direction[i-1]==1) cell[i][j]+=initial*scan->step_percent/100.0;
      else if (scan->direction[i-1]==-1) cell[i][j]-=initial*scan->step_percent/100.0;
    }
  }
  scan->initialized=1;
  return 1;
}

extern "C" double openmx_core_cell_pressure(const OpenMXCellDynamics* cell, int iteration)
{
  if (!cell || cell->pressure_count<=0 || cell->pressure_count>OPENMX_MAX_PRESSURE_KNOTS) return 0.0;
  if (iteration<=cell->pressure_step[0]) return cell->pressure[0];
  for (int i=1;i<cell->pressure_count;++i) {
    const int end=cell->pressure_step[i];
    if (iteration<=end) {
      const double start=cell->pressure_step[i-1];
      const double x=(iteration-start)/(end-start);
      return cell->pressure[i-1]+(cell->pressure[i]-cell->pressure[i-1])*x;
    }
  }
  return cell->pressure[cell->pressure_count-1];
}

extern "C" void openmx_core_restrict_cell(int restriction, double driving[4][4])
{
  if (!driving || (restriction!=1 && restriction!=2)) return;
  for (int i=1;i<=3;++i)
    for (int j=1;j<=3;++j)
      if (i!=j) driving[i][j]=0.0;
  if (restriction==1) {
    const double mean=(driving[1][1]+driving[2][2]+driving[3][3])/3.0;
    for (int i=1;i<=3;++i) driving[i][i]=mean;
  }
}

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
