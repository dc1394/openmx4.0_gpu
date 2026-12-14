#include "openmx_core_wannier.h"
#include "reciprocal_fixture.hpp"
#include "allocation_faults.hpp"
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
using openmx::test::reciprocal::require;
using openmx::test::reciprocal::context;
constexpr OpenMXWannierShape shape{3,8,32};
OpenMXWannierProjectors allocate(OpenMXCoreContext *owner,const OpenMXWannierShape& s=shape) {
  char error[256];OpenMXWannierProjectors v{};
  require(openmx_core_wannier_projectors_allocate(owner,&s,&v,error,sizeof(error)),error);
  return v;
}
OpenMXWannierProjectors get(OpenMXCoreContext *owner) {
  char error[256];OpenMXWannierProjectors v{};
  require(openmx_core_wannier_projectors_get(owner,&v,error,sizeof(error)),error);return v;
}
constexpr int P=OPENMX_WANNIER_MAX_PROJECTORS,L=OPENMX_WANNIER_ANGULAR,H=OPENMX_WANNIER_HARMONICS;

void layout_test() {
  auto owner=context();auto v=allocate(owner.get());
  require(v.kinds==3 && v.functions==8 && v.text_capacity==32,"projector dimensions");
  for (int p=0;p<3;++p) {
    for (int c=0;c<32;++c) require(!v.name[p][c] && !v.species_name[p][c],"names not initialized");
    std::memset(v.name[p],'a'+p,31);std::memset(v.species_name[p],'A'+p,31);
    require(v.count[p]==0 && v.species[p]==0,"counts not initialized");
    v.count[p]=10+p;v.species[p]=20+p;
    for (int k=0;k<4;++k) {
      require(!v.position[p][k] && !v.z_direction[p][k] && !v.x_direction[p][k] && !v.count_l[p][k],
        "vectors not initialized");
      v.position[p][k]=p+0.1*k;v.z_direction[p][k]=-p-0.1*k;v.x_direction[p][k]=2*p+0.1*k;
      v.count_l[p][k]=4*p+k;
    }
    for (int i=0;i<P;++i) {
      require(v.select[p][i]==-1,"select not initialized to -1");v.select[p][i]=100*p+i;
      for (int j=0;j<P;++j) {
        require(!v.hybridize[p][i][j],"hybridization not initialized");v.hybridize[p][i][j]=1000*p+P*i+j;
      }
    }
    for (int l=0;l<L;++l) for (int i=0;i<H;++i) for (int j=0;j<H;++j) {
      require(!v.rotation[p][l][i][j],"rotation not initialized");v.rotation[p][l][i][j]=10000*p+100*l+H*i+j;
    }
  }
  for (int d=0;d<3;++d) for (int f=0;f<8;++f) {
    require(!v.guide[d][f],"guide not initialized");v.guide[d][f]=d*8+f+0.5;
  }
  // Rows of a field are contiguous and no field overlaps another.
  for (int p=0;p<3;++p) {
    require(v.name[p][30]=='a'+p && !v.name[p][31] && v.species_name[p][30]=='A'+p,"names overlap");
    require(v.count[p]==10+p && v.species[p]==20+p,"counts overlap");
    for (int k=0;k<4;++k)
      require(v.position[p][k]==p+0.1*k && v.z_direction[p][k]==-p-0.1*k &&
        v.x_direction[p][k]==2*p+0.1*k && v.count_l[p][k]==4*p+k,"vectors overlap");
    for (int i=0;i<P;++i) {
      require(v.select[p][i]==100*p+i && &v.select[p][i]==v.select[0]+p*P+i,"select layout");
      for (int j=0;j<P;++j)
        require(v.hybridize[p][i][j]==1000*p+P*i+j && &v.hybridize[p][i][j]==v.hybridize[0][0]+(p*P+i)*P+j,
          "hybridization layout");
    }
    for (int l=0;l<L;++l) for (int i=0;i<H;++i) for (int j=0;j<H;++j)
      require(v.rotation[p][l][i][j]==10000*p+100*l+H*i+j &&
        &v.rotation[p][l][i][j]==v.rotation[0][0][0]+((p*L+l)*H+i)*H+j,"rotation layout");
  }
  for (int d=0;d<3;++d) for (int f=0;f<8;++f)
    require(v.guide[d][f]==d*8+f+0.5 && &v.guide[d][f]==v.guide[0]+d*8+f,"guide layout");
}

void settings_test() {
  auto a=context(),b=context();
  auto *sa=openmx_core_wannier_settings(a.get());auto *sb=openmx_core_wannier_settings(b.get());
  require(!openmx_core_wannier_settings(nullptr) && sa && sb && sa!=sb,"settings ownership");
  require(!sa->enabled && !sa->function_count && !sa->kgrid[0] && !sa->outer_window[1],"settings not zero");
  sa->enabled=1;sa->function_count=8;sa->kgrid[2]=5;sb->function_count=3;
  require(openmx_core_wannier_settings(a.get())==sa && sa->function_count==8 && sa->kgrid[2]==5 &&
    sb->function_count==3,"settings shared or moved");
}

void empty_test() {
  // A calculation without an initial guess has no projector lines.
  auto owner=context();auto v=allocate(owner.get(),OpenMXWannierShape{0,4,16});
  require(!v.kinds && v.functions==4 && v.guide && v.guide[2],"empty projector tables");
  v.guide[2][3]=7;require(get(owner.get()).guide[2][3]==7,"guide of an empty table");
}

void lifecycle_test() {
  auto a=context(),b=context();auto first=allocate(a.get());auto second=allocate(b.get());
  first.position[1][2]=41;second.position[1][2]=17;first.rotation[2][3][6][6]=2;
  require(get(a.get()).position[1][2]==41 && get(b.get()).position[1][2]==17,"shared projector owner");
  const auto live=openmx::test::live_allocations();
  openmx::test::fail_allocation_after(0);auto same=get(a.get());
  const auto remaining=openmx::test::remaining_allocations();openmx::test::fail_allocation_after(-1);
  require(!remaining && openmx::test::live_allocations()==live && same.rotation==first.rotation,
    "projector getter allocates or changes addresses");
  for (int i=0;i<8;++i) {
    openmx_core_wannier_projectors_release(a.get());openmx_core_wannier_projectors_release(a.get());
    require(!get(a.get()).kinds && !get(a.get()).name && !get(a.get()).guide,"released projectors still visible");
    first=allocate(a.get());
    require(!first.position[1][2] && !first.rotation[2][3][6][6] && first.select[2][14]==-1,"stale projectors on reuse");
  }
  openmx_core_finish(a.get());openmx_core_finish(a.get());
  require(get(b.get()).position[1][2]==17,"finish affected independent calculation");
}

void invalid_test() {
  auto owner=context();char error[4];OpenMXWannierProjectors out{},saved{};
  out.kinds=47;saved=out;
  for (OpenMXWannierShape s : {OpenMXWannierShape{-1,8,32},{3,0,32},{3,-2,32},{3,8,1}}) {
    require(!openmx_core_wannier_projectors_allocate(owner.get(),&s,&out,error,sizeof(error)) && error[0],
      "invalid shape accepted");
    require(!std::memcmp(&out,&saved,sizeof(out)) && !get(owner.get()).functions,"failure publishes state");
  }
  require(!openmx_core_wannier_projectors_allocate(nullptr,&shape,&out,nullptr,0),"null context allocation");
  require(!openmx_core_wannier_projectors_allocate(owner.get(),nullptr,&out,nullptr,0),"null shape");
  require(!openmx_core_wannier_projectors_allocate(owner.get(),&shape,nullptr,nullptr,0),"null allocation output");
  auto v=allocate(owner.get());v.guide[0][0]=13;
  require(!openmx_core_wannier_projectors_allocate(owner.get(),&shape,&out,nullptr,0) &&
    get(owner.get()).guide[0][0]==13,"live owner replaced");
  require(!openmx_core_wannier_projectors_get(nullptr,&out,error,1) && !error[0],"getter error capacity");
  require(!openmx_core_wannier_projectors_get(owner.get(),nullptr,nullptr,0),"null getter output");
  openmx_core_finish(owner.get());
  require(!openmx_core_wannier_projectors_get(owner.get(),&out,nullptr,0) && !std::memcmp(&out,&saved,sizeof(out)),
    "finished getter");
  require(!openmx_core_wannier_projectors_allocate(owner.get(),&shape,&out,nullptr,0),"finished allocation");
  openmx_core_wannier_projectors_release(nullptr);
}

void allocation_test() {
  long count=0;
  {
    auto owner=context();OpenMXWannierProjectors v{};char error[256];
    openmx::test::fail_allocation_after(10000);
    const int ok=openmx_core_wannier_projectors_allocate(owner.get(),&shape,&v,error,sizeof(error));
    count=10000-openmx::test::remaining_allocations();openmx::test::fail_allocation_after(-1);
    require(ok && count>0,"allocation count probe");
  }
  for (long fail=0;fail<count;++fail) {
    auto owner=context();OpenMXWannierProjectors v{},saved{};v.kinds=53;saved=v;char error[256];
    const auto live=openmx::test::live_allocations();
    openmx::test::fail_allocation_after(fail);
    const int ok=openmx_core_wannier_projectors_allocate(owner.get(),&shape,&v,error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    require(!ok && error[0] && !std::memcmp(&v,&saved,sizeof(v)) &&
      !get(owner.get()).functions && openmx::test::live_allocations()==live,"allocation rollback leak/publication");
    require(allocate(owner.get()).select[0][0]==-1,"failed owner cannot be reused");
  }
}

void concurrent_test() {
  std::vector<std::thread> threads;
  for (int worker=0;worker<4;++worker) threads.emplace_back([worker] {
    for (int round=0;round<8;++round) {
      auto owner=context();auto v=allocate(owner.get());v.hybridize[2][14][14]=worker*8+round;
      v.name[1][0]='a'+worker;openmx_core_wannier_settings(owner.get())->function_count=worker;
      const auto w=get(owner.get());
      require(w.hybridize[2][14][14]==worker*8+round && w.name[1][0]=='a'+worker &&
        openmx_core_wannier_settings(owner.get())->function_count==worker,"concurrent projectors");
    }
  });
  for (auto& thread : threads) thread.join();
}
}

int main(int argc,char **argv) {
  try {
    const std::string name=argc>1 ? argv[1] : "";
    if (name=="layout") layout_test();else if (name=="settings") settings_test();
    else if (name=="empty") empty_test();else if (name=="lifecycle") lifecycle_test();
    else if (name=="invalid") invalid_test();else if (name=="allocation") allocation_test();
    else if (name=="concurrent") concurrent_test();else throw std::runtime_error("unknown Wannier test");
    std::cout << "PASS wannier " << name << '\n';return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n';return 1; }
}
