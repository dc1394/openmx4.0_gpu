#include "openmx_mixing_rhok_internal.h"
#include "openmx_env.h"
#include "allocation_faults.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>

constexpr int GPUSOLVER=3;
int scf_eigen_lib_flag=GPUSOLVER,log_kind=0,prints[4]={};
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static void record_bytes(OpenMXMemoryLog* log,const char*,size_t){if (!log) throw std::runtime_error("missing memory log");prints[log_kind]++;}
#define openmx_memory_record record_bytes
#include "mixing_rhok_state.inc"
#undef openmx_memory_record

namespace {
using Context=std::unique_ptr<OpenMXCoreContext,decltype(&openmx_core_destroy)>;
Context calculation(){
  char error[256];Context owner(openmx_core_create_host(error,sizeof(error)),openmx_core_destroy);
  check(bool(owner),error);return owner;
}
void flags(MixingRhokState* state){
  check(state->diis_first_normal && state->diis_first_negf &&
        state->kerker_first_normal && state->kerker_first_negf,"new calculation inherited memory-log flags");
}
void logs(MixingRhokState* state){
  log_kind=0;log_diis_normal(state);log_kind=1;log_diis_negf(state);
  log_kind=2;log_kerker_normal(state);log_kind=3;log_kerker_negf(state);
}
void mode(const char* value){check(!openmx_env_set("OPENMX_MIX_FAST",value),"set density-mixing policy");}
}
int main(){try{
  const auto initial=openmx::test::live_allocations();
  for(int repeat=0;repeat<100;repeat++){
    auto first=calculation(),second=calculation();auto* a=Mixing_Rhok_Bind_Resources(first.get());auto* b=Mixing_Rhok_Bind_Resources(second.get());
    check(a!=b && a->history!=b->history,"density-mixing contexts share state");
    OpenMXMixingHistory* owned=nullptr;char error[256];check(openmx_core_mixing_history(first.get(),&owned,error,sizeof(error)) && a->history==owned && b->history!=owned,"density mixing borrowed the wrong shared history");flags(a);flags(b);
    std::fill(std::begin(prints),std::end(prints),0);
    for(int n=0;n<3;n++)logs(a);
    check(prints[0]==3 && prints[1]==3 && prints[2]==1 && prints[3]==1,"memory logging did not run exactly once per path");flags(b);logs(b);
    check(prints[0]==6 && prints[1]==6 && prints[2]==2 && prints[3]==2,"memory-log state leaked between calculations");
    mode("1");check(Mix_Fast_Enabled(),"GPU fast policy ignored");
    mode("0");check(!Mix_Fast_Enabled(),"disabled fast policy ignored");
    mode("1");scf_eigen_lib_flag=0;
    check(!Mix_Fast_Enabled(),"CPU eigen route enabled GPU-only mixing optimization");
    scf_eigen_lib_flag=GPUSOLVER;
    openmx::test::fail_allocation_after(0);
    check(Mixing_Rhok_Bind_Resources(first.get())==a,"repeated binding allocated or lost state");
    openmx_core_native_resources_clear(first.get());openmx_core_finish(second.get());openmx::test::fail_allocation_after(-1);
    auto* fresh=Mixing_Rhok_Bind_Resources(first.get());flags(fresh);
  }
  check(openmx::test::live_allocations()==initial,"density-mixing lifecycle leaked C++ allocations");
  std::cout<<"PASS: 100 dual-context density-mixing lifecycles, four logging paths, allocation-free rebinding and policy\n";return 0;
}catch(const std::exception& error){openmx::test::fail_allocation_after(-1);std::cerr<<error.what()<<'\n';return 1;}}
