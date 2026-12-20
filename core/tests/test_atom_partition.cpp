#include "openmx_core_atom_partition.h"
#include "allocation_faults.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>

namespace {
void require(bool ok, const char *message)
{
  if (!ok) {
    std::fprintf(stderr,"atom partition: %s\n",message);
    std::exit(1);
  }
}

struct Team {
  double xyz[6][3]{{4},{1},{6},{2},{5},{3}};
  int splits = 0, reductions = 0, broadcasts = 0, reports = 0;
  std::array<int,6> owners{}, counts{};
  std::array<double,6> total{};
  bool fail_solve = false, fail_reduce = false, fail_broadcast = false;
  bool timed = false;

  static const double *position(void *data, int i) {
    return static_cast<Team*>(data)->xyz[i-1];
  }
  static int solve(void *data, double m[9], double axis[3]) {
    Team& t = *static_cast<Team*>(data);
    ++t.splits;
    if (t.timed) {
      // Timings [1,1,1,1,6,2] normalized by 6, centered by atom count.
      double center = 0, sum = 0;
      const double seconds[] = {1,1,1,1,6,2};
      for (int i=0; i<6; ++i) center += t.xyz[i][0]*(seconds[i]/6);
      center /= 6;
      for (int i=0; i<6; ++i) {
        const double x = t.xyz[i][0]-center;
        sum += seconds[i]/6*x*x;
      }
      require(std::abs(m[0]-(sum-1.e-7*std::cos(1.)+1.e-7*std::sin(2.)))<1.e-12,
              "changed inertia normalization");
    }
    axis[0] = 1;
    axis[1] = axis[2] = 0;
    return !t.fail_solve;
  }
  static int reduce(void *data, double *times, int n) {
    Team& t = *static_cast<Team*>(data);
    ++t.reductions;
    if (t.timed) {
      require(n==6 && times[0]==0 && times[1]==1 && times[2]==0 &&
              times[3]==1 && times[4]==0 && times[5]==2,"included halo time");
      times[0] = times[2] = 1;
      times[4] = 6;
    }
    return !t.fail_reduce;
  }
  static int broadcast(void *data, int *owners, int n) {
    Team& t = *static_cast<Team*>(data);
    ++t.broadcasts;
    std::copy_n(owners,n,t.owners.begin());
    return !t.fail_broadcast;
  }
  static int receive(void *data, int *owners, int n) {
    std::copy_n(static_cast<Team*>(data)->owners.begin(),n,owners);
    return 1;
  }
  static void report(void *data, int n, const int *counts, const double *total) {
    Team& t = *static_cast<Team*>(data);
    ++t.reports;
    std::copy_n(counts,n,t.counts.begin());
    std::copy_n(total,n,t.total.begin());
  }
  OpenMXAtomPartitionInput input() {
    return {6,2,0,0,0,this,position,solve,reduce,broadcast,report};
  }
};
using Context = std::unique_ptr<OpenMXCoreContext,decltype(&openmx_core_destroy)>;
Context create()
{
  char error[160];
  Context result(openmx_core_create_host(error,sizeof(error)),openmx_core_destroy);
  require(result!=nullptr,error);
  return result;
}

void check()
{
  Team t;
  Context owner = create(), peer = create();
  auto *core = owner.get();
  auto input = t.input();
  char error[160];
  auto distribute = [&] { return openmx_core_atom_distribute(core,&input,error,sizeof(error)); };
  require(!openmx_core_atom_partition(core) && !openmx_core_atom_partition(nullptr),"unexpected initial state");
  require(distribute(),error);
  const auto *p = openmx_core_atom_partition(core);
  const auto original = t.owners;
  require(p && p->local==3 && p->max_local==3 && p->rank==0 && p->atoms==6 &&
          p->owners[0]==0 && p->local_to_global[0]==0 && p->local_to_global[4]==0 &&
          original==std::array<int,6>{1,0,1,0,1,0},"initial partition or padding");
  require(t.splits==1 && t.broadcasts==1 && !t.reductions && t.reports==1,"initial operations");
  input.use_times = 1;
  p->elapsed[2] = -1;
  p->elapsed[4] = std::numeric_limits<double>::quiet_NaN();
  p->elapsed[6] = std::numeric_limits<double>::infinity();
  require(distribute() && original==t.owners,"invalid timing fallback");
  require(distribute() && original==t.owners,"zero timing fallback");
  p = openmx_core_atom_partition(core);
  std::fill_n(p->elapsed+1,6,99.);
  p->elapsed[2] = p->elapsed[4] = 1;
  p->elapsed[6] = 2;
  t.timed = true;
  auto unchanged = [&] {
    require(error[0] && openmx_core_atom_partition(core)==p && p->elapsed[6]==2 &&
            p->elapsed[1]==99 && p->local_to_global[3]==6,"failed update lost previous state");
  };
  for (auto *flag : {&t.fail_reduce,&t.fail_solve,&t.fail_broadcast}) {
    *flag = true;
    require(!distribute(),"ignored callback failure");
    unchanged();
    *flag = false;
  }
  int failures = 0;
  for (int budget=0; budget<40; ++budget) {
    const long before = openmx::test::live_allocations();
    openmx::test::fail_allocation_after(budget);
    const int ok = distribute();
    openmx::test::fail_allocation_after(-1);
    if (ok) break;
    ++failures;
    unchanged();
    require(openmx::test::live_allocations()==before,"leaked storage on failed replacement");
  }
  require(failures>=5 && failures<40,"allocation fault coverage");
  p = openmx_core_atom_partition(core);
  require(p->local==4 && p->max_local==4 && p->local_to_global[1]==1 &&
          p->local_to_global[4]==6 && t.owners==std::array<int,6>{0,0,1,0,1,0} &&
          t.counts[0]==4 && t.counts[1]==2 && std::abs(t.total[0]-5./6)<1.e-14 &&
          std::abs(t.total[1]-7./6)<1.e-14,"weighted ownership, order or report");
  for (int i=0; i<=6; ++i) require(p->elapsed[i]==0,"stale timing");

  auto other = t.input();
  other.rank = 1;
  other.position = nullptr;
  other.principal_axis = nullptr;
  other.broadcast = Team::receive;
  require(openmx_core_atom_distribute(peer.get(),&other,error,sizeof(error)),error);
  const auto *q = openmx_core_atom_partition(peer.get());
  require(q->local==2 && q->max_local==4 && q->local_to_global[1]==3 && q->local_to_global[2]==5,
          "received owners");
  t.owners[0] = other.ranks;
  require(!openmx_core_atom_distribute(peer.get(),&other,error,sizeof(error)) &&
          openmx_core_atom_partition(peer.get())==q,"out-of-range owner");
  openmx_core_atom_partition_release(peer.get());
  require(!openmx_core_atom_partition(peer.get()) && openmx_core_atom_partition(core)==p,
          "release affected other calculation");

  t = Team{};
  input = t.input();
  for (auto& xyz : t.xyz) xyz[0] = 0;
  input.ranks = 3;
  require(distribute() && t.owners==std::array<int,6>{0,0,1,1,2,2} && t.splits==2,
          "equal projections or odd rank count");
  input.atoms = 2;
  input.ranks = 5;
  input.group_roots = 1;
  require(distribute() && t.owners[0]==0 && t.owners[1]==2 && t.counts[4]==0,"group roots");
  input.rank = 3;
  input.broadcast = Team::receive;
  require(distribute(),error);
  q = openmx_core_atom_partition(core);
  require(!q->local && q->max_local==1 && q->local_to_global[0]==0 && q->local_to_global[1]==0,
          "idle rank");
  input = t.input();
  input.ranks = 1;
  input.broadcast = nullptr;
  input.position = nullptr;
  input.principal_axis = nullptr;
  require(distribute() && openmx_core_atom_partition(core)->local==6,"serial fast path");
  input = t.input();
  input.atoms = INT_MAX;
  require(!distribute(),"atom padding overflow");
  input = t.input();
  input.use_times = 1;
  require(!distribute(),"mismatched previous ranks");
  input = t.input();
  t.xyz[3][1] = std::numeric_limits<double>::quiet_NaN();
  require(!distribute(),"non-finite coordinates");
  openmx_core_finish(core);
  require(!openmx_core_atom_partition(core) && !distribute(),"finished calculation");
}
}  // namespace

int main()
{
  check();
}
