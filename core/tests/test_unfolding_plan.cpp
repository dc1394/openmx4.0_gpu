#include "openmx_core_unfolding_plan.h"
#include "allocation_faults.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
constexpr double pi = 3.14159265358979323846;
void require(bool ok, const char* message)
{
  if (!ok) throw std::runtime_error(message);
}
bool close(double a, double b) { return std::abs(a-b) < 1.e-12; }

struct Fixture {
  int map[3] = {42, -1, 42};
  OpenMXUnfoldingSite sites[3] = {{{0.2,0.2,0.2},1}, {{0.7,0.7,0.7},2}, {{1.2,0.2,0.2},3}};
  OpenMXUnfoldingCell cells[3] = {{{0,0,0}}, {{1,0,0}}, {{-1,0,0}}};
  OpenMXIoUnfoldingKPoint points[3] = {{"G",{}}, {"X",{0.5,0,0}}, {"Y",{0.5,0.25,0}}};
  OpenMXUnfoldingCrystal crystal{};
  OpenMXUnfoldingInput input{};
  OpenMXUnfoldingPlanView plan{};
  char error[256]{};

  Fixture() {
    auto& s = input.settings;
    s.enabled = s.origin_given = 1;
    crystal.atom_count = s.atom_count = 3;
    crystal.cell_count = 3;
    crystal.volume = 2;
    crystal.sites = sites;
    crystal.cells = cells;
    for (int i = 0; i < 3; ++i) {
      s.reference_vectors[i][i] = 1.0;
      crystal.lattice[i][i] = i == 0 ? 2.0 : 1.0;
      crystal.reciprocal[i][i] = i == 0 ? pi : 2*pi;
    }
    s.kpoint_count = 3;
    s.desired_kpoints = 7;
    input.atom_map = map;
    input.kpoints = points;
  }

  int prepare(OpenMXSolverInvocation* owner) {
    return openmx_core_unfolding_prepare(owner, &input, &crystal, &plan, error, sizeof(error));
  }

  void check(OpenMXSolverInvocation* owner) {
    require(prepare(owner) == 1, error);
    require(error[0] == 0, "stale error");
  }
};

void geometry(OpenMXSolverInvocation* owner)
{
  Fixture f;
  f.check(owner);
  const auto& p = f.plan;
  require(p.atom_count == 3 && p.reference_count == 2 && p.orbital_count == 6 &&
          p.orbitals[1] == 2 && p.orbitals[2] == 3, "site dimensions");
  require(p.groups[0] == 0 && p.groups[1] == 1 && p.groups[2] == 0 &&
          p.offsets[0] == 0 && p.offsets[1] == 2 && p.offsets[2] == 3 &&
          p.images[0] == 0 && p.images[1] == 2 && p.images[2] == 1, "stable map order");
  require(f.map[0] == 42 && f.map[1] == -1 && f.map[2] == 42, "input was renumbered");
  require(p.volume_ratio == 2 && !p.near_boundary && p.cell_count == 3 &&
          p.translation_count == 6, "reference cell");
  for (int a = 0; a < 3; ++a) {
    for (int c = 0; c < 3; ++c) {
      const auto id = p.translation_ids[3*a+c];
      require(id < p.translation_count &&
              p.translations[id].v[0] == (a == 2 ? 1 : 0) + 2*f.cells[c].index[0], "translation order");
    }
  }
  f.cells[2].index[0] = -10000000;
  f.check(owner);
  require(p.translation_count == 6 && p.translations[p.translation_ids[2]].v[0] == -20000000,
          "sparse displacement");
  f.sites[0].position[0] = -1.0;
  f.check(owner);
  require(p.translations[p.translation_ids[0]].v[0] == -2, "negative integer convention");
  f.input.settings.origin_given = 0;
  f.sites[0] = {{0.4,-0.1,-0.1},1};
  f.check(owner);
  require(close(p.origin[0], 0.3) && close(p.origin[2], -0.2) && !p.near_boundary, "automatic retry");
  f.input.settings.origin_given = 1;
  f.sites[0] = {{0,0,0},1};
  f.check(owner);
  require(p.near_boundary && p.origin[0] == 0, "specified origin was shifted");
}

void path(OpenMXSolverInvocation* owner)
{
  Fixture f;
  f.check(owner);
  const auto& p = f.plan;
  require(p.point_count == 8 && p.segment_count == 2 && p.segments[0].count == 5 &&
          p.segments[1].count == 3 && close(p.segments[1].end,1.5*pi), "segment samples");
  require(p.points[2].reference[0] == 0.25 && p.points[2].supercell[0] == 0.5 &&
          close(p.points[2].cartesian[0], 0.5*pi) && close(p.points[7].distance, 1.5*pi), "basis change");
  f.points[1].label[0] = 'B';
  require(!std::strcmp(p.segments[0].last, "X") && !std::strcmp(p.segments[1].first, "X"), "borrowed labels");
  f.input.settings.desired_kpoints = 0;
  f.check(owner);
  require(p.point_count == 4 && p.points[1].distance == p.points[2].distance, "shared endpoints");
  f.input.settings.kpoint_count = 1;
  f.points[0].k[0] = 0.75;
  f.check(owner);
  require(p.point_count == 1 && p.points[0].supercell[0] == 1.5 && p.points[0].distance == 0, "single point");
  OpenMXIoUnfoldingSegment segments[2] = {{{{0,0,0},{0.5,0,0}},{"G","X"}},
                                          {{{0,0.5,0},{0,0.5,0}},{"Y","Y"}}};
  f.input.path = segments;
  f.input.settings.path_count = 2;
  f.input.settings.path_given = 1;
  f.input.settings.reference_vectors[1][0] = 0.5;
  f.check(owner);
  require(p.point_count == 4 && close(p.points[1].cartesian[1], -pi*0.5) &&
          close(p.points[2].cartesian[1], pi) && p.points[3].distance > p.segments[1].end, "explicit oblique path");
  f.input.settings.path_count = 1;
  f.input.path = segments+1;
  f.input.settings.desired_kpoints = 30;
  f.check(owner);
  require(p.point_count == 2 && p.points[1].distance == 0, "zero length segment");
}

void invalid(OpenMXSolverInvocation* owner)
{
  Fixture f;
  f.check(owner);
  const auto* points = f.plan.points;
  auto reject = [&] {
    require(f.prepare(owner) == 0 && f.error[0] != 0, "invalid plan accepted");
    require(f.plan.points == points && points[2].reference[0] == 0.25, "failed replacement invalidated plan");
  };
  f.cells[1].index[0] = 0;
  reject();
  f.cells[1].index[0] = 1;
  f.input.settings.reference_vectors[0][0] = 0;
  reject();
  f.input.settings.reference_vectors[0][0] = 1;
  f.crystal.reciprocal[2][2] = 0;
  reject();
  f.crystal.reciprocal[2][2] = 2*pi;
  f.sites[0].position[0] = 1.e30;
  reject();
  f.sites[0].position[0] = 0.2;
  f.points[2].k[0] = std::numeric_limits<double>::quiet_NaN();
  reject();
  f.points[2].k[0] = 0.5;
  f.crystal.cell_count = std::numeric_limits<std::size_t>::max();
  reject();
  f.crystal.cell_count = 3;
  f.input.settings.kpoint_count = 0;
  reject();
  f.input.settings.kpoint_count = 2;
  f.input.settings.atom_count = 2;
  reject();
  f.input.settings.atom_count = 3;
  f.input.atom_map = nullptr;
  reject();
  f.input.atom_map = f.map;
  f.check(owner);
  require(f.plan.point_count == 7, "recovery");
}

void allocation(OpenMXSolverInvocation* owner)
{
  using namespace openmx::test;
  Fixture f;
  fail_allocation_after(10000);
  const int ok = f.prepare(owner);
  const long count = 10000 - remaining_allocations();
  fail_allocation_after(-1);
  require(ok && count > 0, "allocation probe");
  const auto* ids = f.plan.translation_ids;
  for (long n = 0; n < count; ++n) {
    const long live = live_allocations();
    fail_allocation_after(n);
    const int status = f.prepare(owner);
    fail_allocation_after(-1);
    require(!status && f.error[0], "missing failure report");
    require(f.plan.translation_ids == ids && ids[0] == ids[3] && f.plan.orbitals[2] == 3, "lost previous plan");
    require(live_allocations() == live, "leak on failed replacement");
  }
  f.check(owner);
}

using Case = void(*)(OpenMXSolverInvocation*);
int run(OpenMXSolverInvocation* owner, void* operation, double* result)
{
  (*static_cast<Case*>(operation))(owner);
  *result = 1;
  return 1;
}
bool invoke(Case operation)
{
  double result = 0;
  char error[256];
  const int ok = openmx_core_solver_run(1, run, &operation, &result, error, sizeof(error));
  if (!ok) std::fprintf(stderr, "%s\n", error);
  return ok && result == 1;
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 2) return 2;
  if (!std::strcmp(argv[1], "geometry")) return !invoke(geometry);
  if (!std::strcmp(argv[1], "path")) return !invoke(path);
  if (!std::strcmp(argv[1], "invalid")) return !invoke(invalid);
  if (!std::strcmp(argv[1], "allocation")) return !invoke(allocation);
  if (!std::strcmp(argv[1], "concurrent")) {
    bool ok = false;
    std::thread worker([&] { ok = invoke(geometry); });
    const bool other = invoke(path);
    worker.join();
    return !(ok && other);
  }
  return 2;
}
