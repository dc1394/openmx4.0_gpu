#include "openmx_core_unfolding_plan.h"
#include "allocation_faults.hpp"
#include <array>
#include <cmath>
#include <complex>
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

struct ProjectorFixture : Fixture {
  // Packed order differs from site order. Atoms 1 and 3 represent the same
  // reference atom, but have one and three orbitals, respectively.
  int neighbors[7] = {2,1,3, 1,3, 1,2};
  int indices[7] = {2,0,1, 1,2, 1,0};
  OpenMXUnfoldingRow rows[3] = {{3,3,neighbors,indices}, {1,2,neighbors+3,indices+3},
                                 {2,2,neighbors+5,indices+5}};
  double overlap[29] = {};
  dcomplex vectors[13*13] = {};

  ProjectorFixture() {
    for (int i = 0; i < 28; ++i) overlap[i] = (i%5-2)*0.25;
    for (int i = 0; i < 13*13; ++i) vectors[i] = {(i%9-4)*0.125, (i%7-2)*0.25};
  }
  int bind(OpenMXSolverInvocation* owner, std::size_t elements = 28) {
    return openmx_core_unfolding_projector_prepare(owner, rows, 3, overlap, elements, error, sizeof(error));
  }

  // Evaluate the reference directly in site coordinates without the plan's
  // image arrays, phase table or spinor indexing helpers.
  std::array<double,6> reference(int point, int spinor) const {
    const int start[] = {1,2,4}, width[] = {1,2,3};
    const int stride = spinor ? 13 : 7;
    const auto state = [&](int i, int a, int m, int spin) {
      const auto z = vectors[i*stride + start[a] + m + 6*spin];
      return std::complex<double>(z.r, z.i);
    };
    std::array<double,6> out{};
    int k = 0;
    for (const auto& row : rows) {
      const int a = row.atom - 1;
      for (int h = 0; h < row.count; ++h) {
        const int b = row.neighbors[h] - 1;
        const int cell = cells[row.cells[h]].index[0];
        for (int m = 0; m < width[a]; ++m)
          for (int l = 0; l < width[b]; ++l, ++k)
            for (int image = 0; image < 3; ++image) {
              if (map[image] != map[b] || l >= width[image]) continue;
              const int displacement = (b == 2) - (image == 2) + 2*cell;
              const auto phase = std::polar(1., displacement*plan.points[point].cartesian[0]);
              for (int i = 2; i <= 4; ++i)
                for (int spin = 0; spin <= spinor; ++spin)
                  out[start[image]-1+l] += std::real(phase * overlap[k] *
                      std::conj(state(i,a,m,spin)) * state(i,image,l,spin));
            }
      }
    }
    require(k == 28, "reference overlap size");
    return out;
  }
};

void projection(OpenMXSolverInvocation* owner)
{
  ProjectorFixture f;
  f.check(owner);
  require(f.bind(owner), f.error);
  for (const int point : {2, 0, 1, 7, 2}) {
    require(openmx_core_unfolding_select_point(owner, point), "select point");
    for (const int spinor : {0,1}) {
      const auto expected = f.reference(point, spinor);
      const OpenMXUnfoldingGroup group{f.vectors, spinor ? 169u : 49u, 2, 4, spinor};
      double local[2][6]{};
      bool peer = false;
      std::thread worker([&] { peer = openmx_core_unfolding_project_atom(owner, 1, &group, local[1], 6); });
      const bool ok = openmx_core_unfolding_project_atom(owner, 0, &group, local[0], 6) &&
                      openmx_core_unfolding_project_atom(owner, 2, &group, local[0], 6);
      worker.join();
      require(ok && peer, "concurrent atom projection");
      for (int l = 0; l < 6; ++l)
        require(close(local[0][l]+local[1][l], expected[l]), "signed orbital contribution");
    }
  }
}

void projection_errors(OpenMXSolverInvocation* owner)
{
  ProjectorFixture f;
  f.check(owner);
  double weights[6]{};
  OpenMXUnfoldingGroup group{f.vectors, 49, 2, 4, 0};
  auto project = [&] { return openmx_core_unfolding_project_atom(owner, 0, &group, weights, 6); };
  require(!project() && !openmx_core_unfolding_select_point(owner, 0), "unbound projector");
  require(f.bind(owner) && !project(), "unselected point");
  require(!openmx_core_unfolding_select_point(owner, -1) &&
          !openmx_core_unfolding_select_point(owner, f.plan.point_count), "invalid point");
  require(openmx_core_unfolding_select_point(owner, 1), "valid point");
  require(!f.bind(owner, 27) && !f.bind(owner, 29), "overlap extent");
  f.indices[0] = 3;
  require(!f.bind(owner), "invalid translation");
  f.indices[0] = 2;
  f.neighbors[1] = 0;
  require(!f.bind(owner), "invalid neighbor");
  f.neighbors[1] = 1;
  f.rows[0].atom = 1;
  require(!f.bind(owner), "duplicate atom");
  group.spinor = 1;
  require(!project(), "short spinor buffer");
  group.spinor = 0;
  group.last = 7;
  require(!project(), "invalid eigenspace");
  group.last = 4;
  require(!openmx_core_unfolding_project_atom(owner, 0, &group, weights, 5) &&
          !openmx_core_unfolding_project_atom(owner, 3, &group, weights, 6), "invalid atom projection");
  for (double weight : weights) require(weight == 0, "wrote on invalid input");
  require(project(), "failed replacement destroyed prior projector");
  f.check(owner);
  require(!project(), "stale geometry");
}

void projection_allocation(OpenMXSolverInvocation* owner)
{
  using namespace openmx::test;
  ProjectorFixture f;
  f.check(owner);
  fail_allocation_after(10000);
  const int ok = f.bind(owner);
  const long count = 10000 - remaining_allocations();
  fail_allocation_after(-1);
  require(ok && count > 0 && openmx_core_unfolding_select_point(owner, 1), "projection allocation probe");
  for (long n = 0; n < count; ++n) {
    const long live = live_allocations();
    fail_allocation_after(n);
    const int status = f.bind(owner);
    fail_allocation_after(-1);
    require(!status && f.error[0] && live_allocations() == live, "failed projector replacement");
    double weights[6]{};
    const OpenMXUnfoldingGroup group{f.vectors, 49, 2, 4, 0};
    require(openmx_core_unfolding_project_atom(owner, 0, &group, weights, 6), "lost prior projector");
  }
}

void bloch(OpenMXSolverInvocation* owner)
{
  ProjectorFixture f;
  // The same neighbor occurs twice in row zero, in opposite supercells.
  f.neighbors[2] = 2;
  constexpr std::size_t width = 25;
  f.cells[1].index[1] = 3;
  f.check(owner);
  require(f.bind(owner, width), f.error);
  f.cells[1].index[1] = 0; // the selected point must use the saved geometry
  double v[7*width];
  for (std::size_t i = 0; i < 7*width; ++i) v[i] = (int(i%13)-5)*0.125;
  const int start[] = {1,2,4}, orbitals[] = {1,2,3};
  for (int count : {4,7}) {
    for (int point : {0,1,6,2}) {
      require(openmx_core_unfolding_select_point(owner, point), "Bloch point");
      std::array<dcomplex,49> scalar, overlap;
      std::array<dcomplex,169> h;
      constexpr dcomplex sentinel{123.,-456.};
      scalar.fill(sentinel);
      overlap.fill(sentinel);
      h.fill(sentinel);
      const OpenMXUnfoldingSpinor matrices{v,count*width,overlap.data(),49,h.data(),169};
      auto assemble = [&](int row) {
        return openmx_core_unfolding_scalar_row(owner,row,v,width,scalar.data(),scalar.size()) &&
               openmx_core_unfolding_spinor_row(owner,row,&matrices);
      };
      bool peer = false;
      std::thread worker([&] { peer = assemble(1); });
      const bool ok = assemble(2) && assemble(0);
      worker.join();
      require(ok && peer, "parallel Bloch assembly");

      using Complex = std::complex<double>;
      std::array<Complex,49> a{}, s{};
      std::array<Complex,169> b{};
      const auto& q = f.plan.points[point].supercell;
      const double shifts[] = {0., q[0]+3*q[1], -q[0]};
      std::size_t k = 0;
      for (const auto& row : f.rows) {
        const int x = row.atom-1;
        for (int block = 0; block < row.count; ++block) {
          const int y = row.neighbors[block]-1;
          const Complex phase = std::polar(1., 2*pi*shifts[row.cells[block]]);
          for (int i = start[x]; i < start[x]+orbitals[x]; ++i)
            for (int j = start[y]; j < start[y]+orbitals[y]; ++j, ++k) {
              a[7*i+j] += phase * v[k];
              s[7*i+j] += phase * f.overlap[k];
              auto correction = [&](int c) { return count == 7 ? v[(4+c)*width+k] : 0.; };
              b[13*i+j] += phase * Complex(v[k], correction(0));
              b[13*(i+6)+j+6] += phase * Complex(v[width+k], correction(1));
              b[13*i+j+6] += phase * Complex(v[2*width+k], v[3*width+k]+correction(2));
            }
        }
      }
      require(k == width, "Bloch reference size");
      for (int i = 1; i <= 6; ++i)
        for (int j = 1; j <= 6; ++j) b[13*(j+6)+i] = std::conj(b[13*i+j+6]);
      auto check = [sentinel](const auto& matrix, const auto& reference, int stride) {
        for (std::size_t i = 0; i < matrix.size(); ++i) {
          const bool padding = i < std::size_t(stride) || i%stride == 0;
          const auto z = padding ? Complex(sentinel.r,sentinel.i) : reference[i];
          require(close(matrix[i].r,z.real()) && close(matrix[i].i,z.imag()), "Bloch element or padding");
        }
      };
      check(scalar,a,7);
      check(overlap,s,7);
      check(h,b,13);
    }
  }
}

void bloch_errors(OpenMXSolverInvocation* owner)
{
  ProjectorFixture f;
  f.check(owner);
  require(f.bind(owner), f.error);
  double v[7*28]{};
  dcomplex h[169]{};
  OpenMXUnfoldingSpinor matrices{v,7*28,f.vectors,49,h,169};
  auto spinor = [&] { return openmx_core_unfolding_spinor_row(owner,1,&matrices); };
  require(!spinor(), "unselected matrix point");
  require(openmx_core_unfolding_select_point(owner,1), "select matrix point");
  require(!openmx_core_unfolding_scalar_row(owner,1,v,28,f.vectors,48) &&
          !openmx_core_unfolding_scalar_row(owner,1,v,27,f.vectors,49) &&
          !openmx_core_unfolding_scalar_row(owner,-1,v,28,f.vectors,49), "invalid scalar assembly");
  matrices.hamiltonian_size = 168;
  require(!spinor(), "short spinor Hamiltonian");
  matrices.hamiltonian_size = 169;
  matrices.overlap_size = 48;
  require(!spinor(), "short spinor overlap");
  matrices.overlap_size = 49;
  for (auto count : {3*28,4*28+1,5*28,7*28-1}) {
    matrices.count = count;
    require(!spinor(), "invalid channel count");
  }
  for (auto z : h) require(z.r == 0 && z.i == 0, "partial spinor assembly");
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
  if (!std::strcmp(argv[1], "projection")) return !invoke(projection);
  if (!std::strcmp(argv[1], "projection-errors")) return !invoke(projection_errors);
  if (!std::strcmp(argv[1], "projection-allocation")) return !invoke(projection_allocation);
  if (!std::strcmp(argv[1], "bloch")) return !invoke(bloch);
  if (!std::strcmp(argv[1], "bloch-errors")) return !invoke(bloch_errors);
  if (!std::strcmp(argv[1], "concurrent")) {
    bool ok = false;
    std::thread worker([&] { ok = invoke(geometry); });
    const bool other = invoke(path);
    worker.join();
    return !(ok && other);
  }
  return 2;
}
