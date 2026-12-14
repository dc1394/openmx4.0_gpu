#include <openmx_core_spin_spiral.h>
#include <openmx_core_native_resources.h>
#include "allocation_faults.hpp"
#include <climits>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
void require(bool value,const char* why) { if(!value)throw std::runtime_error(why); }
using Calculation=std::unique_ptr<OpenMXCoreContext,decltype(&openmx_core_destroy)>;
Calculation calculation() {
  char error[128];
  Calculation c(openmx_core_create_host(error,sizeof(error)),openmx_core_destroy);
  require(bool(c),error);
  return c;
}
OpenMXSpinSpiralOverlap* prepare(const Calculation& c,int n) {
  char error[128]="not cleared";
  auto* view=openmx_core_prepare_spin_spiral(c.get(),n,error,sizeof(error));
  require(view && !*error,error);
  require(view->orbitals==n,"wrong orbital count");
  return view;
}

void check_views() {
  auto a=calculation(), b=calculation();
  auto* x=prepare(a,4);
  auto* y=prepare(b,4);
  require(x!=y && x->report_memory && y->report_memory,"shared first use");
  require(x->upper!=y->upper && x->ko_lower!=y->ko_lower,"shared calculation storage");
  require(x->lower==x->upper+25 && x->ko_lower==x->ko_upper+5,"overlap pitch");
  for(int i=0;i<=4;++i) {
    require(x->upper_rows[i]==x->upper+5*i && x->lower_rows[i]==x->lower+5*i,
            "legacy solver row is not an alias");
    x->upper_rows[i][4]={double(i),-double(i)};
    x->lower[5*i+1]={5.0,double(i)};
    require(x->upper[5*i+4].i==-i && x->lower_rows[i][1].i==i,"alias write lost");
  }
  x->report_memory=0;
  y->lower_rows[4][4].r=11;
  openmx_core_release_spin_spiral(a.get());
  openmx_core_release_spin_spiral(a.get());
  require(!prepare(a,2)->report_memory,"second geometry reported as a new calculation");
  openmx_core_native_resources_clear(a.get());
  require(prepare(a,1)->report_memory,"clear did not reset reporting");
  require(y->report_memory && y->lower[24].r==11,"independent calculation changed");
  openmx_core_finish(a.get());
}

void check_failures() {
  auto c=calculation();
  const auto initial=openmx::test::live_allocations();
  char error[128];
  require(!openmx_core_prepare_spin_spiral(nullptr,1,nullptr,0),"missing context accepted");
  openmx_core_release_spin_spiral(nullptr);
  openmx::test::fail_allocation_after(0);
  auto* absent=openmx_core_prepare_spin_spiral(c.get(),1,error,sizeof(error));
  openmx::test::fail_allocation_after(-1);
  require(!absent && *error,"first allocation failure was not reported");
  auto* view=prepare(c,3);
  require(view->report_memory,"failure consumed first use");
  view->ko_upper[3]=13;
  view->lower_rows[3][3].i=-31;
  const auto allocated=openmx::test::live_allocations();
  for(int bad:{-1,0,INT_MAX,(INT_MAX-2)/2}) {
    *error=0;
    require(!openmx_core_prepare_spin_spiral(c.get(),bad,error,sizeof(error)) && *error,
            "invalid extent or byte overflow accepted");
  }
  bool replaced=false;
  for(int fail=0;fail<20;++fail) {
    *error=0;
    openmx::test::fail_allocation_after(fail);
    auto* next=openmx_core_prepare_spin_spiral(c.get(),6,error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    if(next) {
      require(!next->report_memory && next->orbitals==6 && next->lower==next->upper+49,
              "replacement has incorrect dimensions");
      replaced=true;
      break;
    }
    require(*error && view->ko_upper[3]==13 && view->lower_rows[3][3].i==-31,
            "failed preparation changed the previous eigensystem");
    require(openmx::test::live_allocations()==allocated,"partial allocation leaked");
  }
  require(replaced,"replacement never succeeded");
  openmx_core_finish(c.get());
  require(openmx::test::live_allocations()==initial,"finish retained an eigensystem");
}
}

int main() try {
  const auto initial=openmx::test::live_allocations();
  check_views();
  check_failures();
  require(openmx::test::live_allocations()==initial,"context destruction leaked");
  return 0;
} catch(const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
