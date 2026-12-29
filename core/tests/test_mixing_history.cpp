#include <openmx_core_mixing.h>
#include <openmx_core_native_resources.h>
#include "allocation_faults.hpp"
#include <array>
#include <climits>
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
  char error[256];Context c(openmx_core_create_host(error,sizeof(error)),openmx_core_destroy);
  require(bool(c),error);return c;
}
OpenMXMixingHistory* history(OpenMXCoreContext* c) {
  char error[256];OpenMXMixingHistory* result=nullptr;
  require(openmx_core_mixing_history(c,&result,error,sizeof(error)),error);return result;
}
void zero(const OpenMXMixingHistory* h) {
  require(h && h->adaptive_max_weight==0 && h->consecutive==0 && h->weight==0,"fresh adaptive controller is not zero");
  for(double energy:h->energy)require(energy==0,"fresh calculation inherited energy history");
  for(double norm:h->norm)require(norm==0,"fresh calculation inherited residual history");
}
void seed(OpenMXMixingHistory* h,int value) {
  h->adaptive_max_weight=.125*value;h->consecutive=value;
  h->weight=-.25*value;
  for(int i=0;i<5;++i){h->energy[i]=100*value+i*.25;h->norm[i]=200*value-i*.5;}
}
void check(const OpenMXMixingHistory* h,int value) {
  require(h->adaptive_max_weight==.125*value && h->consecutive==value,"adaptive controller crossed calculations");
  require(h->weight==-.25*value,"mixing weight crossed calculations");
  for(int i=0;i<5;++i)require(h->energy[i]==100*value+i*.25,"energy history crossed calculations");
  for(int i=0;i<5;++i)require(h->norm[i]==200*value-i*.5,"residual history crossed calculations");
}
void ownership() {
  auto a=calculation(),b=calculation();auto* x=history(a.get());auto* y=history(b.get());
  require(x!=y,"calculations share mixing history");zero(x);zero(y);
  for(int n=1;n<=100;++n) {seed(x,n);check(x,n);zero(y);seed(y,-n);check(x,n);check(y,-n);*y={};}
}
void settings() {
  auto a=calculation(),b=calculation();
  auto* x=history(a.get());auto* y=history(b.get());
  auto* ca=openmx_core_scf_control(a.get());auto* cb=openmx_core_scf_control(b.get());
  require(!openmx_core_scf_control(nullptr) && ca && cb && ca!=cb && !ca->max_iterations &&
          !ca->criterion && !cb->max_iterations && !cb->criterion,"SCF policy ownership");
  *ca={40,1.e-7};*cb={12,1.e-9};
  auto *na=openmx_core_nc_input(a.get()), *nb=openmx_core_nc_input(b.get());
  require(!openmx_core_nc_input(nullptr) && na && nb && na!=nb && !na->stage && !nb->up,
          "NC views must start empty and belong to one calculation");
  double occupations[2]={0.,7.};
  na->up=occupations;
  na->electrons=14.;
  nb->down=occupations;
  nb->grid_volume=0.25;
  char error[128];
  x->settings={.01,.45,1.1,7,6,0,1,1,0};
  y->settings={.02,.25,1.7,4,8,0,2,0,0};
  require(openmx_core_mixing_prepare(x,1,error,sizeof(error)),error);
  require(openmx_core_mixing_prepare(y,4,error,sizeof(error)),error);
  require(x->settings.method==1 && y->settings.method==4 &&
          x->density_slots==9 && x->hamiltonian_slots==10 && x->reciprocal_slots==1 &&
          y->density_slots==3 && !y->hamiltonian_slots && y->reciprocal_slots==6,"mixing layout crossed contexts");
  x->norm[0]=.009;
  openmx_core_mixing_restart(x,2,12);
  require(x->settings.pulay_start==3 && x->settings.configured_start==6 &&
          y->settings.pulay_start==8,"restart damaged input settings");
  x->settings.pulay_start=9;
  openmx_core_mixing_restart(x,3,12);
  require(x->settings.pulay_start==9,"restart changed a live override");
  x->settings.pulay_interval=0;
  require(!openmx_core_mixing_prepare(x,7,error,sizeof(error)) && *error &&
          x->settings.method==1 && x->settings.configured_start==6 && x->density_slots==9 && x->reciprocal_slots==1,
          "invalid mixing layout was published");
  openmx_core_native_resources_clear(a.get());
  require(openmx_core_nc_input(a.get())==na && !na->up && !na->electrons &&
          nb->down==occupations && nb->grid_volume==0.25 && !nb->up,
          "NC input leaked across calculations or survived teardown");
  x=history(a.get());
  require(openmx_core_scf_control(a.get())==ca && !ca->max_iterations && !ca->criterion &&
          cb->max_iterations==12 && cb->criterion==1.e-9,"SCF control not reset independently");
  require(!x->settings.method && !x->settings.minimum_weight && !x->settings.maximum_weight && !x->settings.kerker_factor &&
          !x->settings.history_length && !x->settings.pulay_start && !x->settings.configured_start &&
          !x->settings.pulay_interval && !x->settings.control_temperature && !x->density_slots &&
          !x->reciprocal_slots && !x->hamiltonian_slots,"clear retained settings");
  require(y->settings.method==4 && y->settings.kerker_factor==1.7 && y->settings.history_length==4,"clear affected another calculation");
}
void reciprocal() {
  auto c=calculation();
  auto* h=openmx_core_potential_history(c.get());
  char error[128];
  require(h && !h->real.values && !h->imag.values,"unprepared history is not empty");
  for(int mode:{0,1,3}) {
    const size_t spins=mode==3 ? 3 : mode+1;
    require(openmx_core_prepare_potential_history(c.get(),5,mode,11,7,error,sizeof(error)),error);
    require(openmx_core_potential_history(c.get())==h,"preparation moved descriptor");
    for(auto* p:{&h->real,&h->imag}) {
      require(p->slots==5 && p->spins==spins && p->pitch==11 && p->points==7 && !p->first,
              "unexpected reciprocal layout");
      for(size_t slot=0;slot<5;++slot)for(size_t spin=0;spin<spins;++spin) {
        auto* row=openmx_mix_row(p,slot,spin);
        auto* residual=openmx_mix_residual(p,slot,spin);
        require(row==p->values+(slot*spins+spin)*11,"padded FFT row mismatch");
        require(residual==p->residuals+(spin*5+slot)*7,"BLAS column stride mismatch");
        for(int k=0;k<11;++k) {
          require(row[k]==0 && (k>=7 || residual[k]==0),"previous grid leaked into a new history");
          if(k>=7)row[k]=-1;
        }
      }
    }
    // Alternate rotations and physical shifts across multiple wraps.
    openmx::test::fail_allocation_after(0);
    for(int step=1;step<=24;++step) {
      for(auto* p:{&h->real,&h->imag})for(size_t spin=0;spin<spins;++spin) {
        for(int k=0;k<7;++k) {
          const double tag=step*1000+(p==&h->imag ? 500 : 0)+spin*10+k;
          openmx_mix_row(p,0,spin)[k]=tag;
          openmx_mix_residual(p,0,spin)[k]=-tag;
        }
      }
      auto* old=openmx_mix_row(&h->real,0,0);
      const bool rotate=step%3!=0;
      openmx_core_shift_reciprocal_history(h,rotate);
      require(old==openmx_mix_row(&h->real,rotate ? 1 : 0,0),"unexpected rotation");
      for(auto* p:{&h->real,&h->imag})for(size_t spin=0;spin<spins;++spin) {
        for(int slot=0;slot<5;++slot) {
          const int age=slot ? slot-1 : 0;
          for(int k=0;k<7;++k) {
            const double tag=step<=age ? 0 : (step-age)*1000+(p==&h->imag ? 500 : 0)+spin*10+k;
            require(openmx_mix_row(p,slot,spin)[k]==tag,"wrong FFT history after shift");
            require(openmx_mix_residual(p,slot,spin)[k]==-tag,"wrong residual after shift");
          }
          require(openmx_mix_row(p,slot,spin)[7]==-1,"history shift clobbered FFT padding");
        }
      }
    }
    openmx::test::fail_allocation_after(-1);
  }
}
struct GramProbe {
  int products=0, rows=0, count=0;
  bool fail=false;
  static void product(void* p,int row,int points,int columns,const double* x,double* out) {
    auto& self=*static_cast<GramProbe*>(p);
    ++self.products;
    self.rows+=row;
    for(int j=0;j<(row ? 1 : columns);++j)for(int i=0;i<columns;++i)
      for(int k=0;k<points;++k)
        out[j*columns+i]+=x[i*points+k]*x[(row ? 1 : j)*points+k];
  }
  static int sum(void* p,const double* local,double* out,int count) {
    auto& self=*static_cast<GramProbe*>(p);
    self.count=count;
    for(int i=0;i<count;++i)out[i]=2*local[i];
    return !self.fail;
  }
};

void gram() {
  auto c=calculation(),other=calculation();
  const auto before=openmx::test::live_allocations();
  char error[256];
  auto* grid=openmx_core_prepare_dft_grid(c.get(),5,0,8,2,error,sizeof(error));
  require(grid,error);
  auto* density=&grid->density;
  require(openmx_core_prepare_potential_history(c.get(),6,1,8,2,error,sizeof(error)),error);
  auto* potential=openmx_core_potential_history(c.get());
  require(openmx_core_prepare_potential_history(other.get(),6,1,8,2,error,sizeof(error)),error);
  auto* second=openmx_core_potential_history(other.get());
  require(density->gram && density->gram!=potential->gram && potential->gram!=second->gram,
          "distinct calculations or grids share a Gram cache");

  std::array<double,36> matrix;
  auto run=[&](OpenMXReciprocalHistory* h,int iteration,bool row,bool fail,bool allocation_fault) {
    matrix.fill(-1);
    const auto& r=h->real;
    for(auto* plane:{&h->real,&h->imag})
      for(size_t s=0;s<r.spins;++s)for(int j=0;j<3;++j)
        for(size_t k=0;k<r.points;++k)
          openmx_mix_residual(plane,j,s)[k]=iteration-j+(plane==&h->real ? 2 : 5)+s+k;
    GramProbe probe{};
    probe.fail=fail;
    const OpenMXGramOperations ops{&probe,GramProbe::product,GramProbe::sum};
    // Once initialized, reusing a row must succeed with no new allocation.
    if(allocation_fault || (row && !fail))openmx::test::fail_allocation_after(0);
    const auto ok=openmx_core_reciprocal_gram(h,iteration,2,1,matrix.data(),r.slots,&ops,error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    if(fail || allocation_fault) {
      require(!ok && *error,"Gram failure not reported");
      for(double x:matrix)require(x==-1,"failed Gram call changed output");
      return;
    }
    require(ok && !*error,error);
    require(probe.count==(row ? 3 : 9) && probe.rows==(row ? probe.products : 0) &&
            probe.products==(r.points ? 2*int(r.spins) : 0),"unexpected product or reduction");
    for(int i=0;i<2;++i)for(int j=0;j<2;++j) {
      double expected=0;
      for(auto* plane:{&h->real,&h->imag})
        for(size_t s=0;s<r.spins;++s)for(size_t k=0;k<r.points;++k)
          expected+=2*openmx_mix_residual(plane,i+1,s)[k]*openmx_mix_residual(plane,j+1,s)[k];
      require(matrix[i*r.slots+j]==expected,"incorrect reduced matrix");
    }
  };
  run(density,3,false,false,true);
  run(density,3,false,false,false);
  run(potential,3,false,false,false);
  run(second,3,false,false,false);
  run(density,4,true,false,false);
  run(potential,4,true,false,false);
  run(second,4,true,false,false);
  require(openmx_core_prepare_potential_history(c.get(),6,1,8,2,error,sizeof(error)),error);
  run(potential,5,false,false,false); // same shape, different grid
  run(potential,6,true,true,false);
  run(potential,7,false,false,false);
  run(second,5,true,false,false);
  require(openmx_core_prepare_dft_grid(c.get(),5,0,0,0,error,sizeof(error))==grid,error);
  run(density,5,false,false,false);
  require(!openmx_core_reciprocal_gram(nullptr,1,2,1,nullptr,5,nullptr,error,sizeof(error)) && *error,
          "missing Gram arguments accepted");
  openmx::test::fail_allocation_after(0);
  openmx_core_native_resources_clear(c.get());
  openmx_core_finish(other.get());
  openmx::test::fail_allocation_after(-1);
  require(!density->gram && !potential->gram && !second->gram &&
          openmx::test::live_allocations()==before,"Gram allocation survived finish");
}

void reciprocal_lifetime() {
  auto c=calculation(),other=calculation();
  char error[128];
  auto prepare=[&](int n,int spin,int pitch,int points) {
    return openmx_core_prepare_potential_history(c.get(),n,spin,pitch,points,error,sizeof(error));
  };
  const auto before=openmx::test::live_allocations();
  require(prepare(3,3,7,5),error);
  auto* h=openmx_core_potential_history(c.get());
  auto* saved=h->real.values;
  saved[0]=47;
  require(!openmx_core_potential_history(other.get())->real.values,"shared potential backing store");
  require(!prepare(2,0,7,5) && !prepare(3,2,7,5) && !prepare(3,1,2,5) &&
          !prepare(3,3,0,-1) && !prepare(INT_MAX,3,INT_MAX,0) && *error,"invalid grid accepted");
  openmx::test::fail_allocation_after(0);
  require(!prepare(7,1,10,6) && *error,"allocation failure unreported");
  openmx::test::fail_allocation_after(-1);
  require(h->real.values==saved && saved[0]==47 && h->real.slots==3,"failed resize lost grid");
  openmx_core_release_potential_history(c.get());
  openmx_core_release_potential_history(c.get());
  require(!h->real.values && !h->imag.residuals && openmx::test::live_allocations()==before,
          "release left a dangling view or allocation");
  require(prepare(3,0,0,0),error);
  openmx_core_shift_reciprocal_history(h,1);
  openmx_core_native_resources_clear(c.get());
  require(!openmx_core_potential_history(c.get())->real.values && openmx::test::live_allocations()==before,
          "empty partition survived clear");
  require(prepare(5,1,13,9),error);
  openmx_core_finish(c.get());
  require(openmx::test::live_allocations()==before,"finish leaked reciprocal history");
}
void dft_grid() {
  auto c=calculation(),other=calculation();
  char error[128];
  auto prepare=[&](int slots,int mode,int pitch,int width) {
    return openmx_core_prepare_dft_grid(c.get(),slots,mode,pitch,width,error,sizeof(error));
  };
  const auto before=openmx::test::live_allocations();
  openmx::test::fail_allocation_after(0);
  require(!prepare(5,0,11,7) && *error,"failed first grid reported success");
  openmx::test::fail_allocation_after(-1);
  auto* grid=prepare(0,0,11,7);
  require(grid && grid->first_use && !*error,"first grid memory report suppressed");
  require(grid->potential_imag==grid->potential_real+11 && !grid->atomic_real &&
          !grid->atomic_imag && !grid->density.real.values && !grid->density.imag.residuals,
          "Poisson-only grid allocated density buffers");
  grid->potential_imag[10]=3;
  openmx_core_release_dft_grid(c.get());
  require(openmx::test::live_allocations()==before,"Poisson-only storage leaked");

  require(openmx_core_prepare_potential_history(c.get(),4,1,13,9,error,sizeof(error)),error);
  auto* v=openmx_core_potential_history(c.get());
  v->real.values[0]=91;
  openmx::test::fail_allocation_after(1);
  grid=prepare(5,3,11,7);
  require(grid && !grid->first_use && openmx::test::remaining_allocations()==0,
          "expected one allocation per DFT call and one report per calculation");
  openmx::test::fail_allocation_after(-1);
  require(grid->potential_real[0]==0 && grid->potential_imag[10]==0 &&
          grid->atomic_real==grid->potential_real+22 && grid->atomic_imag==grid->potential_real+33 &&
          grid->density.real.values==grid->potential_real+44 && grid->density.imag.spins==3,
          "incorrect DFT FFT layout");
  grid->potential_imag[10]=49;
  grid->atomic_real[10]=17;
  grid->atomic_imag[10]=25;
  openmx_mix_row(&grid->density.real,0,2)[6]=11;
  openmx_mix_residual(&grid->density.imag,3,2)[6]=-13;
  openmx_core_shift_reciprocal_history(&grid->density,1);
  require(!prepare(-1,0,0,0) && !prepare(2,1,12,7) && !prepare(INT_MAX,3,INT_MAX,1) &&
          !prepare(0,1,5,7) && *error,"bad DFT dimensions accepted");
  openmx::test::fail_allocation_after(0);
  require(!prepare(3,0,7,7) && *error,"failed grid replacement not reported");
  openmx::test::fail_allocation_after(-1);
  auto* other_grid=openmx_core_prepare_dft_grid(other.get(),5,3,11,7,error,sizeof(error));
  require(other_grid && other_grid->first_use && other_grid->potential_imag[10]==0 &&
          openmx_mix_row(&other_grid->density.real,1,2)[6]==0,"other calculation inherited grid");
  require(grid->potential_imag[10]==49 && grid->atomic_real[10]==17 && grid->atomic_imag[10]==25 &&
          openmx_mix_row(&grid->density.real,1,2)[6]==11 &&
          openmx_mix_residual(&grid->density.imag,4,2)[6]==-13,"DFT buffers crossed or lost");
  openmx_core_release_dft_grid(other.get());
  openmx_core_release_dft_grid(c.get());
  require(v->real.values[0]==91,"DFT release invalidated potential mixing");
  openmx_core_native_resources_clear(c.get());
  grid=prepare(3,0,0,0);
  require(grid && grid->first_use && grid->density.real.points==0,"clear retained DFT state");
  openmx_core_finish(c.get());
  require(openmx::test::live_allocations()==before,"finish leaked DFT buffers");
}
void reuse() {
  auto c=calculation();auto* h=history(c.get());seed(h,7);
  openmx::test::fail_allocation_after(0);
  for(int n=0;n<100;++n)require(history(c.get())==h,"binding replaced history storage");
  require(openmx::test::remaining_allocations()==0,"history lookup allocated");
  openmx::test::fail_allocation_after(-1);check(h,7);
}
void invalid() {
  auto c=calculation();auto* h=history(c.get());seed(h,3);auto* saved=h;char error[256];
  require(!openmx_core_mixing_history(nullptr,&h,error,sizeof(error)) && *error && h==saved,
      "null context changed the borrowed output");
  require(!openmx_core_mixing_history(c.get(),nullptr,error,sizeof(error)) && *error,"null output accepted");
  require(!openmx_core_mixing_history(nullptr,&h,nullptr,0) && h==saved,"missing diagnostic storage changed failure");
  char tiny='x';require(!openmx_core_mixing_history(c.get(),nullptr,&tiny,1) && tiny=='\0',"tiny diagnostic not terminated");
  check(h,3);require(history(c.get())==h,"invalid request damaged the owner");
}
void failures() {
  auto c=calculation(),other=calculation();auto* live=history(other.get());seed(live,5);
  openmx::test::fail_allocation_after(0);auto* fresh=history(c.get());
  require(openmx::test::remaining_allocations()==0,"fresh history binding allocated");
  openmx::test::fail_allocation_after(-1);zero(fresh);check(live,5);
  // The domain value participates in the context's existing RAII lifetime;
  // allocation failure while constructing that context must remain atomic.
  char error[256];openmx::test::fail_allocation_after(10000);
  auto* probe=openmx_core_create_host(error,sizeof(error));require(probe,error);
  const long count=10000-openmx::test::remaining_allocations();openmx::test::fail_allocation_after(-1);
  openmx_core_destroy(probe);require(count>=1,"faults did not reach shared core construction");
  for(long position=0;position<count;++position) {
    const auto before=openmx::test::live_allocations();
    openmx::test::fail_allocation_after(position);
    auto* failed=openmx_core_create_host(error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    require(!failed && *error && openmx::test::live_allocations()==before,"failed context leaked a partial history");
    check(live,5);require(history(c.get())==fresh,"context failure affected a live history");
  }
}
void lifetime() {
  const auto initial=openmx::test::live_allocations();
  for(int n=1;n<=100;++n) {
    auto a=calculation(),b=calculation();seed(history(a.get()),n);seed(history(b.get()),-n);
    openmx::test::fail_allocation_after(0);openmx_core_native_resources_clear(a.get());
    openmx_core_finish(a.get());openmx_core_finish(a.get());openmx::test::fail_allocation_after(-1);
    zero(history(a.get()));check(history(b.get()),-n);
    try {seed(history(a.get()),n+1);throw n;}catch(int){}
  }
  require(openmx::test::live_allocations()==initial,"history survived calculation destruction");
}
void concurrent() {
  std::array<int,4> ok{};std::array<std::thread,4> threads;
  for(int t=0;t<4;++t)threads[t]=std::thread([&,t] {
    try {
      auto c=calculation();auto* h=history(c.get());
      for(int n=1;n<=100;++n) {seed(h,100*t+n);require(history(c.get())==h,"independent worker lost history");check(h,100*t+n);}
      ok[t]=1;
    }catch(...){}
  });
  for(auto& thread:threads)thread.join();for(int value:ok)require(value==1,"independent worker histories interfere");
}
}
int main(int argc,char** argv) {
  try {
    require(argc==2,"expected a history test name");const std::string_view name=argv[1];
    if(name=="ownership")ownership();else if(name=="reuse")reuse();else if(name=="invalid")invalid();
    else if(name=="failures")failures();else if(name=="lifetime")lifetime();else if(name=="concurrent")concurrent();
    else if(name=="reciprocal")reciprocal();else if(name=="reciprocal-lifetime")reciprocal_lifetime();
    else if(name=="dft-grid")dft_grid();
    else if(name=="settings")settings();
    else if(name=="gram")gram();
    else throw std::runtime_error("unknown mixing history test");
  }catch(const std::exception& e) {openmx::test::fail_allocation_after(-1);std::cerr<<e.what()<<'\n';return 1;}
}
