#include <openmx_core_chemical.h>
#include <openmx_core_poles.h>
#include <openmx_core_cluster2.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <openmx_core_energy.h>
#include <openmx_core_dynamics.h>
#include <openmx_core_native_resources.h>
#include "allocation_faults.hpp"
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
void require(bool ok,const char* message) { if(!ok)throw std::runtime_error(message); }
using Context=std::unique_ptr<OpenMXCoreContext,decltype(&openmx_core_destroy)>;
Context calculation() {
  char error[160];Context c(openmx_core_create_host(error,sizeof(error)),openmx_core_destroy);
  require(bool(c),error);return c;
}
OpenMXChemicalPotentials* values(OpenMXCoreContext* c) {
  char error[160];OpenMXChemicalPotentials* out=nullptr;
  require(openmx_core_chemical_potentials(c,&out,error,sizeof(error)) && !*error,error);return out;
}
void seed(OpenMXChemicalPotentials* v,int n) { *v={100*n+.125,{100*n+.25,100*n+.5}}; }
bool matches(const OpenMXChemicalPotentials* v,int n) {
  return v->chemical_potential==100*n+.125 && v->xanes[0]==100*n+.25 && v->xanes[1]==100*n+.5;
}
void zero(const OpenMXChemicalPotentials* v) {
  require(v->chemical_potential==0 && v->xanes[0]==0 && v->xanes[1]==0,
          "fresh calculation inherited chemical potentials");
}
void pole_lifetime()
{
  auto a=calculation(), b=calculation();
  auto* settings=openmx_core_pole_settings(a.get());
  *settings={1,1,1,2,0,2};
  *openmx_core_pole_settings(b.get())=*settings;
  char error[128];
  auto solve=[](int n,double* x,double*,double* w,double*,void*) {
    if(n!=2) return 1;
    x[0]=1/std::sqrt(2.0);
    w[0]=-0.5/std::sqrt(3.0);
    return 0;
  };
  auto prepare=[&](OpenMXCoreContext* context,int egac,int rank) {
    return openmx_core_poles_prepare(context,egac,100,3,4,rank,solve,nullptr,error,sizeof(error));
  };
  require(!openmx_core_poles_view(a.get()).history,"unprepared history exposed");
  require(prepare(a.get(),0,0) && prepare(b.get(),1,1),error);
  auto first=openmx_core_poles_view(a.get());
  const auto second=openmx_core_poles_view(b.get());
  require(first.tables.energy.count==3 && second.tables.energy.count==0 &&
          second.egac.jobs.total==42 && second.egac.jobs.first==11 && second.egac.jobs.count==11,
          "Cluster2/EGAC layout");
  openmx_scf_mu_seed(first.history,-1,0.2,0.01);
  require(second.history->first_step==0 && first.history!=second.history,"shared history");
  require(!prepare(a.get(),1,4) && *error,"invalid rank replaced the owner");
  const auto live=openmx::test::live_allocations();
  openmx::test::fail_allocation_after(0);
  const int accepted=prepare(a.get(),0,0);
  const auto saved=openmx_core_poles_view(a.get());
  openmx::test::fail_allocation_after(-1);
  require(!accepted && *error && saved.tables.density.data==first.tables.density.data &&
          saved.history->first_step==0.01 && openmx::test::live_allocations()==live,
          "failed prepare corrupted a live contour");
  require(prepare(a.get(),1,0),error);
  require(openmx_core_poles_view(a.get()).history->first_step==0,"prepare retained search history");
  openmx_core_native_resources_clear(a.get());
  require(!openmx_core_poles_view(a.get()).tables.density.count && !settings->egac_count &&
          openmx_core_poles_view(b.get()).tables.density.count==7,"clear crossed calculations");
  openmx_core_finish(b.get());
  require(!openmx_core_poles_view(b.get()).history,"finish retained poles");
}
void cluster2() {
  char error[192]{};
  OpenMXCluster2Shape shape{60,4,9,2,4,3};
  auto check=[](OpenMXCluster2View* v,void*) {
    require(v->depth==1 && v->divisions==2,"wrong partition");
    require(v->dm[17]==0 && v->wrg[7]==0 && v->first_b[3]==0,"dirty scratch");
    v->dm[17]=17;
    // Unsorted inputs, duplicate images, a diagonal and an empty column.
    const int row[]={2,1,0,1,2,0,2,1,0};
    const int col[]={0,0,2,1,0,1,1,2,2};
    const int slots[]={0,1,5,2,0,3,4,6,5};
    const int offsets[]={0,2,5,7,7};
    const int transpose[]={5,3,2,1,6,0,4};
    std::copy_n(row,9,v->row);
    std::copy_n(col,9,v->column);
    char message[128]{};
    auto partition=[](OpenMXCluster2View* w,OpenMXCluster2Partition* part,void*) {
      require(part->width==6 && part->stride==61 && part->order[121]==60,"wrong bisection layout");
      part->neighbors[61*6-1]=60;
      std::swap(w->permutation[4],w->permutation[6]);
      return 1;
    };
    require(!openmx_core_cluster2_partition(v,0,partition,nullptr,message,sizeof(message)),"accepted empty rows");
    const auto live=openmx::test::live_allocations();
    require(openmx_core_cluster2_partition(v,6,partition,nullptr,message,sizeof(message)),message);
    require(openmx::test::live_allocations()==live,"bisection scratch escaped callback");
    require(openmx_core_cluster2_index(v,message,sizeof(message)),message);
    require(v->inverse[0]==2 && v->inverse[2]==0,"wrong inverse ordering");
    require(std::equal(slots,slots+9,v->slots) && std::equal(offsets,offsets+5,v->column_offsets)
            && std::equal(transpose,transpose+7,v->transpose),"incorrect sparse offsets or transpose");
    for (int i=0;i<9;++i) require(v->rows[v->slots[i]]==row[i],"missing sparse row");
    v->row[0]=4;
    require(!openmx_core_cluster2_index(v,message,sizeof(message)),"accepted out-of-range index");
    v->row[0]=3;
    require(!openmx_core_cluster2_index(v,message,sizeof(message)),"accepted asymmetric pattern");
    v->permutation[4]=1;
    require(!openmx_core_cluster2_index(v,message,sizeof(message)),"accepted repeated orbital");
    return 1;
  };
  for (int i=0;i<2;++i) require(openmx_core_cluster2_run(shape,check,nullptr,error,sizeof(error)),error);
  const auto live=openmx::test::live_allocations();
  auto reject=[](OpenMXCluster2View*,void*) { return 0; };
  require(!openmx_core_cluster2_run(shape,reject,nullptr,error,sizeof(error)),"ignored callback failure");
  openmx::test::fail_allocation_after(3);
  const int ok=openmx_core_cluster2_run(shape,check,nullptr,error,sizeof(error));
  openmx::test::fail_allocation_after(-1);
  require(!ok && openmx::test::live_allocations()==live,"partial workspace leaked");
  shape.poles=INT_MAX;
  require(!openmx_core_cluster2_run(shape,check,nullptr,error,sizeof(error)),"accepted spin/pole overflow");
}
void ownership() {
  auto a=calculation(),b=calculation();auto* x=values(a.get());auto* y=values(b.get());
  require(x!=y,"two calculations share chemical potentials");zero(x);zero(y);
  char error[160];OpenMXBandEnergies* band=nullptr;OpenMXThermodynamicEnergies* physical=nullptr;
  OpenMXDynamicsState* dynamics=nullptr;
  require(openmx_core_band_energies(a.get(),&band,error,sizeof(error)),error);
  require(openmx_core_thermodynamic_energies(a.get(),&physical,error,sizeof(error)),error);
  require(openmx_core_dynamics(a.get(),&dynamics,error,sizeof(error)),error);
  band->band=-7.5;physical->total=-12.5;dynamics->temperature=300;
  for(int i=1;i<=100;++i) {
    seed(x,i);zero(y);seed(y,-i);
    require(matches(x,i) && matches(y,-i),"chemical potentials crossed calculations");*y={};
  }
  require(band->band==-7.5 && physical->total==-12.5 && dynamics->temperature==300,
          "chemical potentials changed energies or temperature");
}
void reuse() {
  auto c=calculation();auto* v=values(c.get());seed(v,7);
  for(int i=0;i<100;++i)require(values(c.get())==v && matches(v,7),"binding replaced or reset live chemical potentials");
}
void invalid() {
  auto c=calculation();auto* v=values(c.get());auto* saved=v;seed(v,3);char error[160];
  require(!openmx_core_chemical_potentials(nullptr,&v,error,sizeof(error)) && *error && v==saved,
          "null calculation changed output");
  require(!openmx_core_chemical_potentials(c.get(),nullptr,error,sizeof(error)) && *error,"null output accepted");
  require(!openmx_core_chemical_potentials(nullptr,&v,nullptr,0) && v==saved,"missing diagnostic changed failure");
  char tiny='x';require(!openmx_core_chemical_potentials(c.get(),nullptr,&tiny,1) && tiny=='\0',"tiny diagnostic not terminated");
  require(matches(v,3),"invalid binding changed live chemical potentials");
}
void allocation() {
  auto a=calculation(),b=calculation();auto* live=values(b.get());seed(live,5);
  openmx::test::fail_allocation_after(0);auto* first=values(a.get());
  for(int i=0;i<100;++i)require(values(a.get())==first,"allocation-free lookup replaced chemical potentials");
  require(openmx::test::remaining_allocations()==0,"initial/repeated chemical-potential lookup allocated");
  openmx::test::fail_allocation_after(-1);zero(first);require(matches(live,5),"lookup damaged another calculation");
}
struct Borrower { OpenMXChemicalPotentials* values;int expected;int* observed; };
void drain(OpenMXNativeResources*,void* opaque) {
  auto* state=static_cast<Borrower*>(opaque);*state->observed=matches(state->values,state->expected)?1:-1;
}
void borrow(OpenMXCoreContext* c,int expected,int* observed) {
  char error[160];OpenMXNativeResources* owner=nullptr;void* opaque=nullptr;
  require(openmx_core_native_resources_state(c,"chemical-borrower",sizeof(Borrower),drain,
          &owner,&opaque,error,sizeof(error)),error);
  auto* state=static_cast<Borrower*>(opaque);state->values=values(c);state->expected=expected;state->observed=observed;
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
      require(cleared==1,"clear/finish reset chemical potentials before native borrowers drained");
      zero(values(a.get()));require(matches(values(b.get()),-i),"clear/finish changed another calculation");
      seed(values(a.get()),i+1);require(matches(values(a.get()),i+1),"finished calculation cannot be reused");
    }
    require(destroyed==1,"destruction invalidated chemical potentials before native borrowers drained");
  }
  require(openmx::test::live_allocations()==initial,"chemical-potential state survived destruction");
}
void concurrent() {
  std::array<int,4> ok{};std::array<std::thread,4> workers;
  for(int t=0;t<4;++t)workers[t]=std::thread([&,t] {
    try {
      auto c=calculation();auto* v=values(c.get());
      for(int i=1;i<=100;++i) {seed(v,100*t+i);require(values(c.get())==v && matches(v,100*t+i),"worker chemical potentials crossed calculations");}
      ok[t]=1;
    }catch(...){}
  });
  for(auto& worker:workers)worker.join();for(int value:ok)require(value==1,"independent chemical-potential owners interfere");
}
}
int main(int argc,char** argv) {
  try {
    require(argc==2,"expected chemical-potential test name");const std::string_view name=argv[1];
    if(name=="ownership")ownership();else if(name=="reuse")reuse();else if(name=="invalid")invalid();
    else if(name=="allocation")allocation();else if(name=="lifetime")lifetime();else if(name=="concurrent")concurrent();
    else if(name=="poles")pole_lifetime();else if(name=="cluster2")cluster2();
    else throw std::runtime_error("unknown chemical-potential test");
  }catch(const std::exception& error){openmx::test::fail_allocation_after(-1);std::cerr<<error.what()<<'\n';return 1;}
}
