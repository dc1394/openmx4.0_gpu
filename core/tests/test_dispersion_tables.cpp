#include "openmx_core_dispersion.h"
#include "reciprocal_fixture.hpp"
#include "allocation_faults.hpp"
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using openmx::test::reciprocal::require;
using openmx::test::reciprocal::context;
constexpr int R=OPENMX_DFTD3_REFERENCES;

OpenMXDispersionTables *allocate(OpenMXCoreContext *owner,int version,int species) {
  char error[256];
  require(openmx_core_dispersion_tables_allocate(owner,version,species,error,sizeof(error)),error);
  return openmx_core_dispersion_tables(owner);
}

bool scalars_zero(const OpenMXDispersionTables& t) {
  return !t.k1 && !t.k2 && !t.k3 && !t.sr8 && !t.alp6 && !t.alp8 && !t.images[0] && !t.images[1] &&
         !t.images[2] && !t.cn_images[0] && !t.cn_images[1] && !t.cn_images[2];
}

void d2_test() {
  auto owner=context();auto *t=allocate(owner.get(),2,3);
  require(t->version==2 && t->species==3 && t->c6ij && t->rsum,"D2 tables");
  require(!t->maxcn && !t->r0ab && !t->r2r4ab && !t->rcovab && !t->c6ab && scalars_zero(*t),
    "D3 members of a D2 calculation");
  for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
    require(!t->c6ij[i][j] && !t->rsum[i][j],"D2 tables not initialized");
    t->c6ij[i][j]=10*i+j;t->rsum[i][j]=-10*i-j;
  }
  // Rows of a table are contiguous and the tables do not overlap.
  for (int i=0;i<3;++i) for (int j=0;j<3;++j)
    require(t->c6ij[i][j]==10*i+j && t->rsum[i][j]==-10*i-j && &t->c6ij[i][j]==t->c6ij[0]+3*i+j &&
      &t->rsum[i][j]==t->rsum[0]+3*i+j,"D2 layout");
}

void d3_test() {
  auto owner=context();auto *t=allocate(owner.get(),3,2);
  require(t->version==3 && t->species==2 && !t->c6ij && !t->rsum && scalars_zero(*t),"D3 tables");
  for (int i=0;i<2;++i) {
    require(!t->maxcn[i],"maxcn not initialized");t->maxcn[i]=4+i;
    for (int j=0;j<2;++j) {
      require(!t->r0ab[i][j] && !t->r2r4ab[i][j] && !t->rcovab[i][j],"pair tables not initialized");
      t->r0ab[i][j]=i+0.5*j;t->r2r4ab[i][j]=-i-0.5*j;t->rcovab[i][j]=2*i+j;
      for (int a=0;a<R;++a) for (int b=0;b<R;++b) for (int v=0;v<3;++v) {
        require(!t->c6ab[i][j][a][b][v],"C6 references not initialized");
        t->c6ab[i][j][a][b][v]=1000*i+100*j+10*(R*a+b)+v;
      }
    }
  }
  t->k1=16;t->k2=4.0/3.0;t->k3=4;t->sr8=1;t->alp6=14;t->alp8=16;
  t->images[2]=7;t->cn_images[0]=5;
  const auto *again=openmx_core_dispersion_tables(owner.get());
  require(again==t && again->k2==4.0/3.0 && again->alp8==16 && again->images[2]==7 && again->cn_images[0]==5,
    "scalars not kept");
  for (int i=0;i<2;++i) {
    require(t->maxcn[i]==4+i && &t->maxcn[i]==t->maxcn+i,"maxcn layout");
    for (int j=0;j<2;++j) {
      require(t->r0ab[i][j]==i+0.5*j && t->r2r4ab[i][j]==-i-0.5*j && t->rcovab[i][j]==2*i+j &&
        &t->r0ab[i][j]==t->r0ab[0]+2*i+j && &t->rcovab[i][j]==t->rcovab[0]+2*i+j,"pair layout");
      for (int a=0;a<R;++a) for (int b=0;b<R;++b) for (int v=0;v<3;++v)
        require(t->c6ab[i][j][a][b][v]==1000*i+100*j+10*(R*a+b)+v &&
          &t->c6ab[i][j][a][b][v]==t->c6ab[0][0][0][0]+(((i*2+j)*R+a)*R+b)*3+v,"C6 reference layout");
    }
  }
}

void settings_test() {
  auto a=context(),b=context();
  auto *sa=openmx_core_dispersion_settings(a.get());auto *sb=openmx_core_dispersion_settings(b.get());
  require(!openmx_core_dispersion_settings(nullptr) && !openmx_core_dispersion_tables(nullptr) && sa && sb &&
    sa!=sb,"settings ownership");
  require(!sa->enabled && !sa->version && !sa->cutoff && !sa->directions[2] && !sa->cn_cutoff,"settings not zero");
  sa->enabled=1;sa->version=3;sa->cutoff=95;sb->version=2;
  require(openmx_core_dispersion_settings(a.get())==sa && sa->version==3 && sa->cutoff==95 && sb->version==2,
    "settings shared or moved");
  // Tables and settings are separate: releasing the tables keeps the settings.
  allocate(a.get(),3,1);openmx_core_dispersion_tables_release(a.get());
  require(sa->enabled && sa->cutoff==95,"release changed the settings");
}

void lifecycle_test() {
  auto a=context(),b=context();auto *first=allocate(a.get(),3,2);auto *second=allocate(b.get(),2,2);
  first->c6ab[1][1][4][4][2]=41;first->images[1]=3;second->c6ij[1][0]=17;
  require(openmx_core_dispersion_tables(a.get())->c6ab[1][1][4][4][2]==41 &&
    openmx_core_dispersion_tables(b.get())->c6ij[1][0]==17,"shared table owner");
  const auto live=openmx::test::live_allocations();
  openmx::test::fail_allocation_after(0);auto *same=openmx_core_dispersion_tables(a.get());
  const auto remaining=openmx::test::remaining_allocations();openmx::test::fail_allocation_after(-1);
  require(!remaining && openmx::test::live_allocations()==live && same==first,"table getter allocates");
  for (int i=0;i<8;++i) {
    openmx_core_dispersion_tables_release(a.get());openmx_core_dispersion_tables_release(a.get());
    const auto *t=openmx_core_dispersion_tables(a.get());
    require(!t->version && !t->species && !t->c6ab && !t->maxcn && !t->c6ij && scalars_zero(*t),
      "released tables still visible");
    first=allocate(a.get(),3,2);
    require(!first->c6ab[1][1][4][4][2] && !first->images[1],"stale tables on reuse");
    // Allocation replaces live tables, also with the other version.
    first->images[1]=3;first=allocate(a.get(),2,4);
    require(first->version==2 && first->species==4 && !first->c6ab && !first->images[1] && !first->c6ij[3][3],
      "replaced tables");
  }
  openmx_core_finish(a.get());openmx_core_finish(a.get());
  require(openmx_core_dispersion_tables(b.get())->c6ij[1][0]==17,"finish affected independent calculation");
}

void invalid_test() {
  auto owner=context();char error[4];
  auto *t=allocate(owner.get(),3,2);t->c6ab[0][1][2][3][1]=13;t->images[0]=2;
  for (auto [version,species] : {std::pair{1,2},{4,2},{0,2},{2,0},{3,-1}}) {
    require(!openmx_core_dispersion_tables_allocate(owner.get(),version,species,error,sizeof(error)) && error[0],
      "invalid shape accepted");
    require(t->version==3 && t->c6ab[0][1][2][3][1]==13 && t->images[0]==2,"failure changed the tables");
  }
  require(!openmx_core_dispersion_tables_allocate(nullptr,3,2,error,1) && !error[0],"null context");
  // Finishing releases the tables and refuses new ones.
  openmx_core_finish(owner.get());
  require(!t->version && !t->c6ab && !t->images[0] &&
    !openmx_core_dispersion_tables_allocate(owner.get(),3,2,nullptr,0) && !t->c6ab,"finished allocation");
  openmx_core_dispersion_tables_release(nullptr);
}

void allocation_test() {
  long count=0;
  {
    auto owner=context();char error[256];
    openmx::test::fail_allocation_after(10000);
    const int ok=openmx_core_dispersion_tables_allocate(owner.get(),3,3,error,sizeof(error));
    count=10000-openmx::test::remaining_allocations();openmx::test::fail_allocation_after(-1);
    require(ok && count>0,"allocation count probe");
  }
  for (long fail=0;fail<count;++fail) {
    auto owner=context();char error[256];
    auto *t=allocate(owner.get(),2,2);t->rsum[1][1]=53;t->images[2]=1;
    const auto live=openmx::test::live_allocations();
    openmx::test::fail_allocation_after(fail);
    const int ok=openmx_core_dispersion_tables_allocate(owner.get(),3,3,error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    require(!ok && error[0] && t->version==2 && t->rsum[1][1]==53 && t->images[2]==1 &&
      openmx::test::live_allocations()==live,"allocation rollback leak/publication");
    require(allocate(owner.get(),3,3)->maxcn[2]==0,"failed owner cannot be reused");
  }
}

void concurrent_test() {
  std::vector<std::thread> threads;
  for (int worker=0;worker<4;++worker) threads.emplace_back([worker] {
    for (int round=0;round<8;++round) {
      auto owner=context();auto *t=allocate(owner.get(),3,2);t->c6ab[1][0][3][2][1]=worker*8+round;
      t->cn_images[2]=worker;openmx_core_dispersion_settings(owner.get())->version=worker;
      const auto *u=openmx_core_dispersion_tables(owner.get());
      require(u->c6ab[1][0][3][2][1]==worker*8+round && u->cn_images[2]==worker &&
        openmx_core_dispersion_settings(owner.get())->version==worker,"concurrent tables");
    }
  });
  for (auto& thread : threads) thread.join();
}
}

int main(int argc,char **argv) {
  try {
    const std::string name=argc>1 ? argv[1] : "";
    if (name=="d2") d2_test();else if (name=="d3") d3_test();
    else if (name=="settings") settings_test();else if (name=="lifecycle") lifecycle_test();
    else if (name=="invalid") invalid_test();else if (name=="allocation") allocation_test();
    else if (name=="concurrent") concurrent_test();else throw std::runtime_error("unknown dispersion test");
    std::cout << "PASS dispersion tables " << name << '\n';return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n';return 1; }
}
