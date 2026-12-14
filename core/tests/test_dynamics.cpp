#include <openmx_core_dynamics.h>
#include <openmx_core_energy.h>
#include <openmx_core_native_resources.h>
#include "allocation_faults.hpp"
#include <array>
#include <climits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
void require(bool value,const char* message) { if(!value)throw std::runtime_error(message); }
using Context=std::unique_ptr<OpenMXCoreContext,decltype(&openmx_core_destroy)>;
Context calculation() {
  char error[160];Context c(openmx_core_create_host(error,sizeof(error)),openmx_core_destroy);
  require(bool(c),error);return c;
}
OpenMXDynamicsState* values(OpenMXCoreContext* c) {
  char error[160];OpenMXDynamicsState* out=nullptr;
  require(openmx_core_dynamics(c,&out,error,sizeof(error)) && !*error,error);return out;
}
std::array<double*,6> fields(OpenMXDynamicsState* e) {
  return {&e->temperature,&e->target_temperature,&e->nose_coordinate,&e->nose_next_friction,&e->nose_friction,&e->nose_energy};
}
std::array<double,6> snapshot(const OpenMXDynamicsState* e) {
  return {e->temperature,e->target_temperature,e->nose_coordinate,e->nose_next_friction,e->nose_friction,e->nose_energy};
}
void seed(OpenMXDynamicsState* e,int n) {
  int i=0;for(auto* value:fields(e))*value=100*n+(i++)+.125;
}
bool matches(const OpenMXDynamicsState* e,int n) {
  int i=0;for(double value:snapshot(e))if(value!=100*n+(i++)+.125)return false;
  return true;
}
void zero(const OpenMXDynamicsState* e) {
  for(double value:snapshot(e))require(value==0,"fresh calculation inherited dynamics values");
}
void diagonalize(int n,double** a,double* values) {
  require(n==2 && std::abs(a[1][1]-2.92)<1.e-13 && std::abs(a[2][2]-2.08)<1.e-13 &&
          std::abs(a[1][2]+1.44)<1.e-13 && a[1][2]==a[2][1],"legacy Gram matrix layout");
  a[1][1]=a[2][2]=0.6;
  a[2][1]=0.8;
  a[1][2]=-0.8;
  values[1]=1;
  values[2]=4;
}

void prediction() {
  const auto initial=openmx::test::live_allocations();
  {
    auto core=calculation();
    char error[128];
    require(openmx_core_prepare_coordinate_history(core.get(),1,3,2,error,sizeof(error)),
            "could not create coordinates for prediction");
    auto h=openmx_core_coordinate_history(core.get()).charge;
    double xyz[]={0,0.8,1.2,0};
    double* rows[]={nullptr,xyz};
    auto solve=[](double** a,double* values,int n,int count) {
      require(n==count,"partial charge eigensolve requested");
      diagonalize(n,a,values);
    };
    auto predict=[&](int step, int contracted=0) {
      return openmx_core_predict_charge(core.get(),step,contracted,1,rows,solve,
                                        nullptr,error,sizeof(error));
    };
    auto first=predict(1);
    require(first && first[0]==1 && first[1]==0 && h.data[0]==0.8,"invalid first prediction");
    xyz[1]=0.6; xyz[2]=-1.6;
    auto second=predict(2);
    require(second && second[0]==1 && second[1]==0 && h.data[0]==0.6 && h.data[3]==0.8,
            "premature fit or incorrect rotation");
    xyz[1]=0.75; xyz[2]=0.5;
    auto contracted=predict(3,1);
    require(contracted && contracted[0]==1 && contracted[1]==0 && h.data[0]==0.6 &&
            h.data[3]==0.8,"contracted prediction changed coordinates");
    openmx::test::fail_allocation_after(0);
    const auto* failed=predict(3);
    openmx::test::fail_allocation_after(-1);
    require(!failed && *error && h.data[0]==0.6 && h.data[3]==0.8,"allocation failure rotated history");
    require(!openmx_core_predict_charge(core.get(),3,0,1,rows,nullptr,nullptr,error,sizeof(error))
            && *error && h.data[3]==0.8,"accepted missing eigensolver");
    auto result=predict(3);
    require(result && !*error && std::abs(result[0]-0.25)<1.e-13 &&
            std::abs(result[1]-0.75)<1.e-13 && h.data[0]==0.75 && h.data[3]==0.6,
            "incorrect prediction or frame rotation");
    h.data[0]=0.6; h.data[1]=-1.6; h.data[3]=0.8; h.data[4]=1.2;
    openmx::test::fail_allocation_after(0);
    result=predict(4);
    openmx::test::fail_allocation_after(-1);
    require(result && !*error && std::abs(result[1]-0.75)<1.e-13,"workspace was not reused");
    openmx_core_finish(core.get());
    require(!predict(5) && *error,"finished calculation retained a prediction");
  }
  require(openmx::test::live_allocations()==initial,"charge prediction leaked");
}

void history() {
  const auto initial=openmx::test::live_allocations();
  {
    auto a=calculation(),b=calculation();
    char error[96];
    require(!openmx_core_coordinate_history(nullptr).positions.data &&
            !openmx_core_coordinate_history(a.get()).charge.data,"unexpected initial view");
    require(openmx_core_prepare_coordinate_history(a.get(),3,4,2,error,sizeof(error)) && !*error,
            "could not allocate history");
    const auto h=openmx_core_coordinate_history(a.get());
    require(h.positions.count==5 && h.residuals.count==5 && h.charge.count==2 &&
            h.positions.stride==28 && h.residuals.stride==28 && h.charge.stride==9 &&
            values(a.get())->history.positions.data==h.positions.data,"wrong frame layout");
    require(h.residuals.data==h.positions.data+5*28 && h.charge.data==h.residuals.data+5*28,
            "history is not contiguous");
    for (int i=0;i<2*5*28+2*9;++i) require(h.positions.data[i]==0,"uninitialized coordinate");
    openmx_history_frame(h.charge,1)[8]=73;
    for (int i=0;i<5;++i) {
      openmx_history_site(h.positions,i,3)[2]=i+1;
      openmx_history_site(h.residuals,i,6)[3]=-(i+1);
    }
    openmx_core_shift_geometry(h,1);
    openmx_core_shift_geometry(h,6);
    openmx_core_shift_geometry(h,4);
    const int expected[]={1,1,2,3,5};
    for (int i=0;i<5;++i) {
      require(openmx_history_site(h.positions,i,3)[2]==expected[i] &&
              openmx_history_site(h.residuals,i,6)[3]==-expected[i],"wrong active history window");
    }
    require(openmx_core_prepare_coordinate_history(b.get(),1,1,1,nullptr,0) &&
            !openmx_core_coordinate_history(b.get()).charge.data[0],"independent history corrupted");
    for (const auto dims:std::array<std::array<int,3>,7>{{
          {0,2,1},{1,0,1},{1,20,1},{1,2,0},{1,2,INT_MAX},{INT_MAX,2,1},{INT_MAX-4,19,INT_MAX-3}}})
      require(!openmx_core_prepare_coordinate_history(a.get(),dims[0],dims[1],dims[2],error,sizeof(error)) &&
              *error,"invalid extent accepted");
    openmx::test::fail_allocation_after(0);
    const bool allocated=openmx_core_prepare_coordinate_history(a.get(),1,2,1,error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    require(!allocated && *error && openmx_core_coordinate_history(a.get()).charge.data==h.charge.data &&
            openmx_history_frame(h.charge,1)[8]==73,"failed replacement or shift damaged charge");
    require(openmx_core_prepare_coordinate_history(a.get(),1,19,1,error,sizeof(error)) &&
            openmx_core_coordinate_history(a.get()).positions.count==20,"replacement failed");
    openmx_core_native_resources_clear(a.get());
    require(!openmx_core_coordinate_history(a.get()).positions.data &&
            openmx_core_coordinate_history(b.get()).charge.count==1,"clear leaked across contexts");
    openmx_core_finish(b.get());
    require(!openmx_core_coordinate_history(b.get()).charge.data,"finish kept history");
  }
  require(initial==openmx::test::live_allocations(),"coordinate history leaked");
}

void cell() {
  auto a=calculation(), b=calculation();
  auto* state=values(a.get());
  auto& scan=state->scan;
  double lattice[4][4]={{17},{23,4,1,2},{0,-1,8,4},{0,2,3,16}};
  scan.direction[0]=1;
  scan.direction[1]=-1;
  scan.step_percent=25;
  require(!openmx_core_cell_scan(&scan,OPENMX_SCAN_EVSLC,2,lattice),"uninitialized scan accepted");
  for (int i=1;i<=2;++i)
    require(openmx_core_cell_scan(&scan,OPENMX_SCAN_EVSLC,i,lattice),"no EvsLC step");
  require(lattice[1][1]==6 && lattice[1][2]==1.5 && lattice[2][1]==-0.5 &&
          lattice[2][2]==4 && lattice[3][3]==16,"EvsLC reference or signs changed");
  auto& other=values(b.get())->scan;
  constexpr double ratios[]={0.940,0.960,0.980,1.020,1.040,1.060};
  for (int i=1;i<=6;++i) {
    require(openmx_core_cell_scan(&other,OPENMX_SCAN_DELTA,i,lattice),"missing delta point");
    const double f=lattice[1][1]/6;
    require(std::abs(f*f*f-ratios[i-1])<1e-14 && other.reference[1][1]==6,"wrong delta volume");
  }
  const double last=lattice[1][1];
  require(!openmx_core_cell_scan(&other,OPENMX_SCAN_DELTA,7,lattice) && lattice[1][1]==last,
          "seventh step changed the final cell");
  require(lattice[0][0]==17 && lattice[1][0]==23 && scan.reference[1][1]==4,"cell padding or owner changed");
  openmx_core_native_resources_clear(a.get());
  require(!values(a.get())->scan.initialized && !values(a.get())->scan.step_percent &&
          values(b.get())->scan.initialized,"scan lifetime");
}
void temperature() {
  auto a=calculation(), b=calculation();
  auto* state=values(a.get());
  auto& schedule=state->temperature_control;
  auto step=[&](int iteration,OpenMXTemperatureRule rule=OPENMX_TEMP_SCALING) {
    return openmx_core_temperature_step(&schedule,iteration,rule);
  };
  require(!step(1).active && !openmx_core_temperature_step(nullptr,1,OPENMX_TEMP_NPT).active,
          "missing schedule applied");
  schedule={3,{{2,300,2,0.5},{6,500,3,0.25},{9,200,1,0.75}}};
  require(!step(0).active && step(1).target==300 && !step(1).rescale,"initial plateau");
  require(step(2).rescale && step(2).retention==0.5 && step(2).target==300,"first end point");
  require(step(3).target==350 && !step(3).rescale && step(5).rescale && step(5).target==450,
          "scaling period did not reset");
  require(step(6).target==500 && step(6).retention==0.25 && step(7).target==400 &&
          step(9).rescale && !step(10).active,"falling segment or end");
  require(!step(1,OPENMX_TEMP_RAMP).active && step(2,OPENMX_TEMP_RAMP).active &&
          !step(2,OPENMX_TEMP_RAMP).rescale && step(6,OPENMX_TEMP_RAMP).retention==0.75 &&
          !step(9,OPENMX_TEMP_RAMP).active,"NH or Langevin interval boundaries");
  require(step(5,OPENMX_TEMP_NPT).target==450,"NPT target");
  state->temperature=150;
  state->cell.temperature_tolerance=500;
  require(openmx_core_npt_velocity_scale(state,1)==std::sqrt(1.5) &&
          state->target_temperature==300,"initial NPT scaling");
  require(openmx_core_npt_velocity_scale(state,2)==1.0,"NPT tolerance");
  state->cell.temperature_tolerance=0;
  require(openmx_core_npt_velocity_scale(state,3)==1.0 && state->target_temperature==350,
          "NPT target during non-scaling step");
  state->temperature=0;
  require(openmx_core_npt_velocity_scale(state,5)==1.0,"stationary atoms");
  schedule.points[0].interval=0;
  require(!step(2).rescale,"zero scaling interval");
  schedule.count=1;
  require(!step(2,OPENMX_TEMP_RAMP).active && step(2).active,"single control point");
  state->previous_steps=12;
  state->time_step_fs=0.25;
  state->initial_velocity_given=1;
  require(values(b.get())->temperature_control.count==0,"schedule shared between calculations");
  openmx_core_native_resources_clear(a.get());
  state=values(a.get());
  require(!state->previous_steps && !state->time_step_fs && !state->initial_velocity_given &&
          !state->temperature_control.count && !state->temperature_control.points[0].value,
          "stale MD controls");
}
void npt() {
  auto a=calculation(), b=calculation();
  auto* state=values(a.get());
  auto& cell=state->cell;
  require(openmx_core_cell_pressure(&cell,1)==0,"missing pressure is not zero");
  cell.pressure={3,{{5,4,0,0},{9,12,0,0},{15,0,0,0}}};
  require(openmx_core_cell_pressure(&cell,1)==4 && openmx_core_cell_pressure(&cell,5)==4 &&
          openmx_core_cell_pressure(&cell,7)==8 && openmx_core_cell_pressure(&cell,9)==12 &&
          openmx_core_cell_pressure(&cell,10)==10 && openmx_core_cell_pressure(&cell,15)==0 &&
          openmx_core_cell_pressure(&cell,42)==0,"pressure interpolation or bounds");
  cell.pressure.count=1;
  require(openmx_core_cell_pressure(&cell,500)==4,"lost last imposed pressure");
  double force[4][4]={{13},{0,1,2,3},{0,4,5,6},{0,7,8,9}};
  openmx_core_restrict_cell(0,force);
  require(force[2][3]==6 && force[1][1]==1,"unrestricted cell changed");
  openmx_core_restrict_cell(2,force);
  require(force[1][1]==1 && force[3][3]==9 && force[2][3]==0 && force[3][2]==0,"orthorhombic constraints");
  force[1][2]=2;
  openmx_core_restrict_cell(1,force);
  require(force[1][2]==0 && force[1][1]==5 && force[2][2]==5 && force[3][3]==5 &&
          force[0][0]==13,"cubic constraints or padding");
  cell.velocity[1][3]=9;
  cell.initial_metric[2][2]=11;
  cell.barostat_mass=4;
  cell.log_started=1;
  state->heat_bath_mass=5;
  state->langevin_friction=3;
  require(values(b.get())->cell.initial_metric[2][2]==0 && !values(b.get())->cell.log_started,"shared NPT state");
  openmx_core_native_resources_clear(a.get());
  state=values(a.get());
  require(state->cell.velocity[1][3]==0 && state->cell.initial_metric[2][2]==0 &&
          !state->cell.log_started && !state->cell.pressure.count && !state->cell.barostat_mass &&
          !state->heat_bath_mass && !state->langevin_friction,"stale NPT or thermostat values");
}
void iterations() {
  auto a=calculation(),b=calculation();
  auto* first=values(a.get());
  auto* second=values(b.get());
  first->optimization.max_iterations=7;
  first->previous_steps=4;
  first->optimization.force_tolerance=1e-6;
  first->optimization.diis_history=5;
  second->optimization.max_iterations=10;
  second->converged=1;
  int local=1;
  auto next=[&](OpenMXDynamicsState* run) {
    return openmx_core_next_iteration(&local,run->previous_steps,&run->optimization,run->converged);
  };
  require(next(first) && local==2,"lost restarted step");
  require(!next(second) && local==2,"advanced a converged calculation");
  require(next(first) && local==3 && !next(first) && local==3,"restart exceeded absolute limit");
  first->optimization.max_iterations=INT_MAX;
  first->previous_steps=0;
  local=INT_MAX-1;
  require(next(first) && local==INT_MAX && !next(first) && local==INT_MAX,"iteration overflow");
  local=1;
  first->previous_steps=INT_MAX;
  require(!next(first) && local==1,"exhausted offset");
  require(!openmx_core_next_iteration(nullptr,0,&first->optimization,0) &&
          !openmx_core_next_iteration(&local,0,nullptr,0),"invalid iteration arguments");
  openmx_core_native_resources_clear(a.get());
  first=values(a.get());
  require(!first->optimization.max_iterations && !first->optimization.force_tolerance &&
          !first->optimization.diis_history && !first->previous_steps && second->converged,
          "iteration state leaked across owners");
}
void geometry() {
  auto a=calculation(), b=calculation();
  auto* state=values(a.get());
  auto& history=state->optimizer;
  // Two warm-up steps, two accelerated, two SD, then a new local cycle.
  const int expected[]={0,0,1,2,0,0,1,2,0};
  for (int i=1;i<=9;++i) {
    const auto step=openmx_core_geometry_step(&history,i,3,2);
    require((step.accelerated ? step.local_iteration : 0)==expected[i-1],"optimizer sequence changed");
    if (!step.accelerated) require(step.reuse_scaling==(i!=5 && i!=9),"wrong SD reset");
    if (i==4) {
      require(history.local_iteration==3 && !history.accelerated && !history.accelerated_steps,
              "wrong restart boundary");
      auto restored=history;
      auto next=openmx_core_geometry_step(&restored,5,3,4);
      require(!next.accelerated && !next.reuse_scaling && restored.period==4,"restart input ignored");
    }
  }
  history.previous_energy=-4.0;
  state->optimization.diis_period=9;
  state->geometry_restart_loaded=1;
  require(values(b.get())->optimizer.local_iteration==0,"optimizer states shared");
  openmx_core_native_resources_clear(a.get());
  state=values(a.get());
  require(!state->geometry_restart_loaded && !state->optimization.diis_period &&
          !state->optimizer.local_iteration && !state->optimizer.previous_energy,"optimizer state survived reset");
  auto first=openmx_core_geometry_step(&state->optimizer,1,1,1);
  require(first.accelerated && first.local_iteration==1 && !state->optimizer.accelerated,
          "immediate acceleration failed");
}
void ownership() {
  auto a=calculation(),b=calculation();auto* x=values(a.get());auto* y=values(b.get());
  require(x!=y,"two calculations share dynamics values");zero(x);zero(y);
  OpenMXBandEnergies* band=nullptr;char error[160];
  require(openmx_core_band_energies(a.get(),&band,error,sizeof(error)),error);band->band=-7.5;
  OpenMXThermodynamicEnergies* physical=nullptr;
  require(openmx_core_thermodynamic_energies(a.get(),&physical,error,sizeof(error)),error);
  physical->total=-12.5;physical->ionic_kinetic=.25;physical->pressure_volume=1.5;

  for(int i=1;i<=100;++i){seed(x,i);zero(y);seed(y,-i);require(matches(x,i) && matches(y,-i),"energy values crossed calculations");*y={};}
  require(band->band==-7.5,"dynamics writes changed band energy");
  require(physical->total==-12.5 && physical->ionic_kinetic==.25 && physical->pressure_volume==1.5,
          "dynamics writes changed physical energies");
}
void reuse() {
  auto c=calculation();auto* e=values(c.get());seed(e,7);
  for(int i=0;i<100;++i)require(values(c.get())==e && matches(e,7),"binding replaced or reset live energies");
}
void invalid() {
  auto c=calculation();auto* e=values(c.get());auto* saved=e;seed(e,3);char error[160];
  require(!openmx_core_dynamics(nullptr,&e,error,sizeof(error)) && *error && e==saved,"null calculation changed output");
  require(!openmx_core_dynamics(c.get(),nullptr,error,sizeof(error)) && *error,"null output accepted");
  require(!openmx_core_dynamics(nullptr,&e,nullptr,0) && e==saved,"missing diagnostic changed failure");
  char tiny='x';require(!openmx_core_dynamics(c.get(),nullptr,&tiny,1) && tiny=='\0',"tiny diagnostic not terminated");
  require(matches(e,3),"invalid binding changed live energies");
}
void allocation() {
  auto a=calculation(),b=calculation();auto* live=values(b.get());seed(live,5);
  openmx::test::fail_allocation_after(0);auto* first=values(a.get());
  for(int i=0;i<100;++i)require(values(a.get())==first,"allocation-free lookup replaced energies");
  require(openmx::test::remaining_allocations()==0,"initial/repeated energy lookup allocated");
  openmx::test::fail_allocation_after(-1);zero(first);require(matches(live,5),"lookup failure damaged another calculation");
}
struct Borrower { OpenMXDynamicsState* energy;int expected;int* observed; };
void drain(OpenMXNativeResources*,void* opaque) {
  auto* state=static_cast<Borrower*>(opaque);
  *state->observed=matches(state->energy,state->expected)?1:-1;
}
void borrow(OpenMXCoreContext* c,int expected,int* observed) {
  char error[160];OpenMXNativeResources* owner=nullptr;void* opaque=nullptr;
  require(openmx_core_native_resources_state(c,"dynamics-energy-borrower",sizeof(Borrower),drain,&owner,&opaque,error,sizeof(error)),error);
  auto* state=static_cast<Borrower*>(opaque);state->energy=values(c);state->expected=expected;state->observed=observed;
}
void lifetime() {
  const auto initial=openmx::test::live_allocations();
  for(int action=0;action<2;++action)for(int i=1;i<=100;++i) {
    int cleared=0,destroyed=0;
    {
      auto a=calculation(),b=calculation();seed(values(a.get()),i);seed(values(b.get()),-i);
      borrow(a.get(),i,&cleared);borrow(b.get(),-i,&destroyed);
      openmx::test::fail_allocation_after(0);
      if(action==0)openmx_core_native_resources_clear(a.get());else openmx_core_finish(a.get());
      openmx_core_finish(a.get());openmx::test::fail_allocation_after(-1);
      require(cleared==1,"clear/finish reset energies before draining native borrowers");
      zero(values(a.get()));require(matches(values(b.get()),-i),"clear/finish changed another calculation");
      // Rebinding starts fresh dynamics values, independent of old borrowers.
      seed(values(a.get()),i+1);require(matches(values(a.get()),i+1),"finished calculation cannot be reused");
    }
    require(destroyed==1,"destruction invalidated energies before native borrowers");
  }
  require(openmx::test::live_allocations()==initial,"dynamics values survived calculation destruction");
}
void concurrent() {
  std::array<int,4> ok{};std::array<std::thread,4> threads;
  for(int t=0;t<4;++t)threads[t]=std::thread([&,t] {
    try {auto c=calculation();auto* e=values(c.get());
      for(int i=1;i<=100;++i){seed(e,100*t+i);require(values(c.get())==e && matches(e,100*t+i),"worker energy state crossed calculations");}
      ok[t]=1;
    }catch(...){}
  });
  for(auto& thread:threads)thread.join();for(int value:ok)require(value==1,"independent energy owners interfere");
}
}
int main(int argc,char** argv) {
  try {
    require(argc==2,"expected dynamics energy test name");const std::string_view name=argv[1];
    if(name=="prediction")prediction();else if(name=="history")history();else if(name=="iterations")iterations();else if(name=="temperature")temperature();
    else if(name=="cell")cell();else if(name=="npt")npt();
    else if(name=="geometry")geometry();else if(name=="ownership")ownership();else if(name=="reuse")reuse();else if(name=="invalid")invalid();
    else if(name=="allocation")allocation();else if(name=="lifetime")lifetime();else if(name=="concurrent")concurrent();
    else throw std::runtime_error("unknown dynamics energy test");
  }catch(const std::exception& error){openmx::test::fail_allocation_after(-1);std::cerr<<error.what()<<'\n';return 1;}
}
