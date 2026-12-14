#include <openmx_core_dynamics.h>
#include "calculation_context.hpp"
#include <cstdio>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

extern "C" int openmx_core_prepare_coordinate_history(OpenMXCoreContext* core, int atoms,
    int diis_depth, int charge_depth, char* error, size_t capacity)
{
  auto fail=[&](const char* reason) {
    if (error && capacity) std::snprintf(error,capacity,"%s",reason);
    return 0;
  };
  if (!core || atoms<1 || atoms>INT_MAX-4 || diis_depth<1 || diis_depth>19 ||
      charge_depth<1 || charge_depth>INT_MAX-3) return fail("invalid coordinate history dimensions");

  // Check before forming products, including on 32-bit hosts. All offsets
  // fit in a ptrdiff_t even when expressed as bytes.
  constexpr std::size_t limit=std::numeric_limits<std::ptrdiff_t>::max()/sizeof(double);
  const auto n=static_cast<std::size_t>(atoms);
  const auto frames=static_cast<std::size_t>(diis_depth)+1;
  const auto charges=static_cast<std::size_t>(charge_depth);
  if (n+4>limit/8/frames) return fail("geometry history extent overflow");
  const auto stride=4*(n+4), geometry=stride*frames;
  if (n>(limit-2*geometry)/3/charges) return fail("charge history extent overflow");
  const auto charge_stride=3*n;
  try {
    auto data=std::make_unique<double[]>(2*geometry+charge_stride*charges);
    const OpenMXCoordinateHistory view{
      {data.get(),stride,diis_depth+1},
      {data.get()+geometry,stride,diis_depth+1},
      {data.get()+2*geometry,charge_stride,charge_depth}
    };
    core->coordinate_history=std::move(data);
    core->charge_prediction={};
    core->dynamics.history=view;
    if (error && capacity) *error='\0';
    return 1;
  } catch (...) {
    return fail("cannot allocate coordinate history");
  }
}

extern "C" OpenMXCoordinateHistory openmx_core_coordinate_history(const OpenMXCoreContext* core)
{
  return core ? core->dynamics.history : OpenMXCoordinateHistory{};
}

extern "C" void openmx_core_shift_geometry(OpenMXCoordinateHistory history, int active_frames)
{
  if (active_frames<2 || active_frames>history.positions.count ||
      active_frames>history.residuals.count) return;
  for (const auto series : {history.positions,history.residuals}) {
    std::memmove(series.data+series.stride,series.data,
                 static_cast<std::size_t>(active_frames-1)*series.stride*sizeof(double));
  }
}

extern "C" int openmx_core_next_iteration(int* local_step,int previous_steps,
    const OpenMXIoOptimization* optimization,int converged)
{
  if (!local_step || !optimization || converged || *local_step<1 || previous_steps<0 ||
      optimization->max_iterations<=previous_steps) return 0;
  if (*local_step>=optimization->max_iterations-previous_steps) return 0;
  ++*local_step;
  return 1;
}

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

namespace {
bool populated(const OpenMXIoMDSchedule& schedule) {
  return schedule.count>0 && schedule.count<=OPENMX_IO_MAX_MD_POINTS;
}
}

extern "C" double openmx_core_cell_pressure(const OpenMXCellDynamics* cell, int iteration)
{
  if (!cell || !populated(cell->pressure)) return 0.0;
  const auto& schedule=cell->pressure;
  if (iteration<=schedule.points[0].step) return schedule.points[0].value;
  for (int i=1;i<schedule.count;++i) {
    const auto& end=schedule.points[i];
    if (iteration<=end.step) {
      const auto& start=schedule.points[i-1];
      const double x=(iteration-start.step)/(end.step-start.step);
      return start.value+(end.value-start.value)*x;
    }
  }
  return schedule.points[schedule.count-1].value;
}

extern "C" OpenMXTemperatureStep openmx_core_temperature_step(const OpenMXIoMDSchedule* schedule,
    int iteration, OpenMXTemperatureRule rule)
{
  if (!schedule || !populated(*schedule) || iteration<1) return {};
  const bool ramp=rule==OPENMX_TEMP_RAMP;
  if (!ramp && rule!=OPENMX_TEMP_SCALING && rule!=OPENMX_TEMP_NPT) return {};
  const auto* points=schedule->points;
  // Scaling and NPT use the first temperature from step zero. The NVT
  // thermostats are only active inside the explicitly supplied ramp.
  for (int i=ramp ? 1 : 0;i<schedule->count;++i) {
    const auto& end=points[i];
    const double start=i ? points[i-1].step : 0.0;
    if (ramp ? (iteration<start || iteration>=end.step)
             : (iteration<=start || iteration>end.step)) continue;
    const double initial=i ? points[i-1].value : end.value;
    const double delta=end.value-initial;
    const double elapsed=iteration-start, length=end.step-start;
    // NPT formed the fraction before multiplying. Keep both operation
    // orders to avoid changing the last bit of a thermostat target.
    const double target=initial+(rule==OPENMX_TEMP_NPT ? delta*(elapsed/length) : delta*elapsed/length);
    const bool due=!ramp && end.interval>0 && elapsed>=0 && elapsed<=INT_MAX &&
                   static_cast<int>(elapsed)%end.interval==0;
    return {1,due,target,end.retention};
  }
  return {};
}

extern "C" double openmx_core_npt_velocity_scale(OpenMXDynamicsState* state, int iteration)
{
  if (!state) return 1.0;
  const auto step=openmx_core_temperature_step(&state->temperature_control,iteration,OPENMX_TEMP_NPT);
  if (!step.active) return 1.0;
  state->target_temperature=step.target;
  const double current=state->temperature;
  if (iteration!=1 && (!step.rescale ||
      std::abs(step.target-current)<=state->cell.temperature_tolerance)) return 1.0;
  if (current<=0.0 || current<step.target*1.0e-8) return 1.0;
  return std::sqrt((step.target+(current-step.target)*step.retention)/current);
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
