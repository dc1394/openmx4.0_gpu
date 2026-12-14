#include <openmx_core_spin_spiral.h>
#include <openmx_core_native_resources.h>
#include "allocation_faults.hpp"
#include <climits>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
constexpr OpenMXSpinSpiralMeshInput gamma_mesh{3,{2,1,1},0.0,0,{},{}};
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
  auto* view=openmx_core_prepare_spin_spiral(c.get(),n,&gamma_mesh,error,sizeof(error));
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

void check_distribution() {
  int roots[64], group[64];
  for(int points=1;points<=36;++points) {
    for(int ranks=1;ranks<=36;++ranks) {
      int owners[64]={};
      for(int rank=0;rank<ranks;++rank) {
        auto plan=openmx_spin_spiral_plan(points,ranks,rank,2,0,roots,points);
        require(plan.count>0 && plan.first>=0 && plan.first+plan.count<=points,"invalid k range");
        require(plan.distributed==(points<=ranks),"incorrect k-point distribution");
        require(plan.refresh_overlap==(points>ranks),"reused overlap across k points");
        require(openmx_spin_spiral_plan(points,ranks,rank,1,0,roots,points).refresh_overlap,
                "first iteration did not diagonalize the overlap");
        require(openmx_spin_spiral_plan(points,ranks,rank,2,1,roots,points).refresh_overlap,
                "ignored a rediagonalization request");
        for(int k=plan.first;k<plan.first+plan.count;++k) {
          if(!owners[k])require(roots[k]==rank,"broadcast root does not own the first row");
          ++owners[k];
        }
        if(points<=ranks) {
          require(plan.count==1 && openmx_spin_spiral_group(points,ranks,rank,group,points),
                  "missing reduction group");
          require(group[0]==rank,"reduction target is not first");
          for(int i=1;i<points;++i) {
            const int k=(plan.first+i)%points;
            const int start=k*ranks/points, end=(k+1)*ranks/points;
            require(group[i]==start+rank%(end-start),"changed cyclic density reduction");
          }
        }
        else {
          require(plan.first==rank*points/ranks &&
                  plan.first+plan.count==(rank+1)*points/ranks,"incorrect serial k loop");
        }
      }
      for(int k=0;k<points;++k)
        require(owners[k]==(points>ranks ? 1 : (k+1)*ranks/points-k*ranks/points),
                "incomplete k-point coverage");
    }
  }
  // A product of 2^32 in the former MPI_PROD test and near-limit
  // rank numbers must need neither a collective nor a rank-sized buffer.
  auto split=openmx_spin_spiral_plan(64,32,31,2,0,roots,64);
  require(!split.distributed && split.count==2 && split.first==62 && roots[63]==31,
          "overflow in distribution across 32 ranks");
  auto last=openmx_spin_spiral_plan(3,INT_MAX,INT_MAX-1,2,0,roots,3);
  require(last.first==2 && roots[2]==int(2LL*INT_MAX/3),"rank product overflow");
  require(openmx_spin_spiral_group(3,INT_MAX,INT_MAX-1,group,3) && group[0]==INT_MAX-1,
          "large reduction group overflow");
  roots[0]=group[0]=-1;
  require(!openmx_spin_spiral_plan(3,3,3,1,0,roots,3).count &&
          !openmx_spin_spiral_plan(3,2,0,1,0,roots,2).count &&
          !openmx_spin_spiral_plan(0,2,0,1,0,roots,3).count &&
          !openmx_spin_spiral_plan(3,2,0,1,0,nullptr,3).count && roots[0]==-1,
          "invalid point layout changed roots");
  require(!openmx_spin_spiral_group(3,2,0,group,3) &&
          !openmx_spin_spiral_group(3,4,-1,group,3) &&
          !openmx_spin_spiral_group(3,4,0,group,2) && group[0]==-1,
          "invalid reduction layout changed group");
}

void check_failures() {
  auto c=calculation();
  const auto initial=openmx::test::live_allocations();
  char error[128];
  require(!openmx_core_prepare_spin_spiral(nullptr,1,&gamma_mesh,nullptr,0),"missing context accepted");
  openmx_core_release_spin_spiral(nullptr);
  openmx::test::fail_allocation_after(0);
  auto* absent=openmx_core_prepare_spin_spiral(c.get(),1,&gamma_mesh,error,sizeof(error));
  openmx::test::fail_allocation_after(-1);
  require(!absent && *error,"first allocation failure was not reported");
  auto* view=prepare(c,3);
  require(view->report_memory,"failure consumed first use");
  view->ko_upper[3]=13;
  view->lower_rows[3][3].i=-31;
  const auto allocated=openmx::test::live_allocations();
  for(int bad:{-1,0,INT_MAX,(INT_MAX-2)/2}) {
    *error=0;
    require(!openmx_core_prepare_spin_spiral(c.get(),bad,&gamma_mesh,error,sizeof(error)) && *error,
            "invalid extent or byte overflow accepted");
  }
  bool replaced=false;
  for(int fail=0;fail<20;++fail) {
    *error=0;
    openmx::test::fail_allocation_after(fail);
    auto* next=openmx_core_prepare_spin_spiral(c.get(),6,&gamma_mesh,error,sizeof(error));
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
  check_distribution();
  check_views();
  check_failures();
  require(openmx::test::live_allocations()==initial,"context destruction leaked");
  return 0;
} catch(const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
