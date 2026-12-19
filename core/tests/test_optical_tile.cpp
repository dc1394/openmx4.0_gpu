#include <openmx_core_optical.h>
#include <openmx_core_solver_workspace.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char *why)
{
  if (!value) throw std::runtime_error(why);
}

dcomplex value(int i, int j)
{
  return {double(1000*j+i+1),double(i-j)};
}

bool same(dcomplex a, dcomplex b)
{
  return a.r == b.r && a.i == b.i;
}

struct Local {
  OpenMXOpticalTile tile;
  std::vector<int> rows, columns;
  std::vector<dcomplex> matrix;
  Local(int n, int block, int pr, int pc, int rank) {
    for (int i=0; i<n; ++i) {
      if (i/block%pr == rank/pc) rows.push_back(i);
      if (i/block%pc == rank%pc) columns.push_back(i);
    }
    for (int j : columns) for (int i : rows) matrix.push_back(value(i,j));
    tile = {n,{block,pr,pc,rank/pc,rank%pc,int(rows.size()),int(columns.size())},matrix.size()};
    matrix.push_back({-1.,-2.});
  }
};

void regularize(int block)
{
  constexpr int n = 7;
  std::array<double,n> overlap{-1.,0.,1.,0.25,0.0625,4.,1.e-5};
  // Two columns cross the threshold due to regularization, plus a high
  // original diagonal. A diagonal of exactly 1000 must remain coupled.
  const std::array<double,n> initial{2.,3.,1000.,4.,5.,1001.,7.};
  std::array<double,n> diagonal{};
  std::vector<Local> parts;
  for (int r=0; r<6; ++r) {
    auto &p = parts.emplace_back(n,block,3,2,r);
    auto spectrum = overlap;
    auto x = p.matrix;
    require(openmx_optical_scale_overlap(&p.tile,spectrum.data(),x.data()),"scale failed");
    require(spectrum[0] == 1.e-14 && spectrum[1] == 1.e-14,"nonpositive overlap");
    size_t t = 0;
    for (int j : p.columns) for (int i : p.rows) {
      const auto z = value(i,j);
      const double scale = 1./std::sqrt(spectrum[j]);
      require(same(x[t],{scale*z.r,scale*z.i}),"local column scale");
      if (i == j) p.matrix[t].r = initial[i];
      ++t;
    }
    require(same(x.back(),{-1.,-2.}),"scale wrote padding");
    std::array<double,n> contribution;
    contribution.fill(-1.);
    require(openmx_optical_shift_diagonal(&p.tile,spectrum.data(),0.25,p.matrix.data(),
                                           contribution.data()),"diagonal penalty failed");
    for (int i=0; i<n; ++i) diagonal[i] += contribution[i];
  }
  require(diagonal[0] > 1.e3 && diagonal[1] > 1.e3 && diagonal[2] == 1000. &&
          diagonal[3] == 4. && diagonal[4] == 20. && diagonal[5] == 1001. &&
          diagonal[6] > 1.e3,"incorrect penalty or duplicate owner");
  for (auto &p : parts) {
    require(openmx_optical_decouple(&p.tile,diagonal.data(),p.matrix.data()),"decouple failed");
    size_t t = 0;
    for (int j : p.columns) for (int i : p.rows) {
      auto expected = value(i,j);
      if (i == j) expected.r = diagonal[i];
      if (diagonal[i] > 1.e3 || diagonal[j] > 1.e3) expected = {i == j ? 1.e4 : 0.,0.};
      require(same(p.matrix[t++],expected),"incorrect row or column cleared");
    }
    require(same(p.matrix.back(),{-1.,-2.}),"decoupling wrote padding");
  }
}

struct Gather {
  int first, calls;
  const Local &p;
};

// Reconstruct an independent rank-ordered window and check this rank's
// outgoing slice, including the cases with no rows or no selected columns.
int gather(void *ctx, const dcomplex *send, int count, dcomplex *receive,
           const int *counts, const int *offsets)
{
  auto &state = *static_cast<Gather *>(ctx);
  const auto &g = state.p.tile.grid;
  const int n = state.p.tile.orbitals;
  int length = 0;
  for (int r=0; r<g.process_rows*g.process_columns; ++r) {
    if (offsets[r] != length || counts[r] < 0) return 0;
    length += counts[r];
  }
  if (!length || length%(2*n) || length > 2*262144) return 0;
  const int end = state.first+length/(2*n);
  if (end > n) return 0;
  int off = 0;
  for (int r=0; r<g.process_rows*g.process_columns; ++r) {
    if (offsets[r] != 2*off) return 0;
    const bool mine = r == g.row*g.process_columns+g.column;
    if (mine && count != counts[r]) return 0;
    for (int j=state.first; j<end; ++j) {
      if (j/g.block%g.process_columns != r%g.process_columns) continue;
      for (int i=0; i<n; ++i) {
        if (i/g.block%g.process_rows != r/g.process_columns) continue;
        if (2*off >= length) return 0;
        const auto z = value(i,j);
        if (mine && !same(*send++,z)) return 0;
        receive[off++] = z;
      }
    }
  }
  state.first = end;
  ++state.calls;
  return off*2 == length;
}

void coefficients(OpenMXSolverInvocation *owner, int n, int block, int pr, int pc, int states)
{
  for (int rank=0; rank<pr*pc; ++rank) {
    Local p(n,block,pr,pc,rank);
    Gather g{0,0,p};
    OpenMXOpticalCoefficients out{};
    char error[256]{};
    require(openmx_optical_gather_coefficients(owner,&p.tile,states,p.matrix.data(),gather,&g,
                                                &out,error,sizeof(error)),error);
    if (pr*pc == 1) require(!g.calls && out.values == p.matrix.data(),"singleton grid copied");
    else require(g.first == states && g.calls == (n*states > 262144 ? 2 : 1),"collective windows");
    require(out.size == size_t(n)*states && out.orbital_stride == 1 &&
            out.state_stride == size_t(n),"unexpected coefficient layout");
    for (int j=0; j<states; ++j) for (int i=0; i<n; ++i)
      require(same(out.values[j*n+i],value(i,j)),"coefficient mapped to wrong state");
  }
}

int check(OpenMXSolverInvocation *owner, void *, double *result)
{
  require(openmx_optical_collinear_states(8,8) == 8 &&
          openmx_optical_collinear_states(240,32) == 116 &&
          openmx_optical_collinear_states(240,250) == 175 &&
          openmx_optical_collinear_states(240,1.e100) == 240 &&
          !openmx_optical_collinear_states(240,-1.),"collinear state cap");
  for (int block : {1,2,5,9,INT_MAX}) {
    regularize(block);
    coefficients(owner,7,block,3,2,5);
    coefficients(owner,7,block,1,1,7);
  }
  coefficients(owner,8,1,11,1,4);
  coefficients(owner,523,17,2,3,519);

  Local p(3,2,2,2,0);
  double bad[] = {0.,std::numeric_limits<double>::infinity(),1.};
  require(!openmx_optical_scale_overlap(&p.tile,bad,p.matrix.data()) && !bad[0],
          "partial write on invalid overlap");
  char error[128]{};
  OpenMXOpticalCoefficients out{};
  const auto reject = [](void *, const dcomplex *, int, dcomplex *, const int *, const int *) {
    return 0;
  };
  require(!openmx_optical_gather_coefficients(owner,&p.tile,3,p.matrix.data(),reject,nullptr,
                                               &out,error,sizeof(error)) && !out.values && *error,
          "ignored gather failure");
  --p.tile.elements;
  require(!openmx_optical_decouple(&p.tile,bad,p.matrix.data()),"short tile accepted");
  *result = 1.;
  return 1;
}
} // namespace

int main()
{
  double result = 0.;
  char error[256]{};
  if (openmx_core_solver_run(1,check,nullptr,&result,error,sizeof(error)) && result == 1.) return 0;
  std::fprintf(stderr,"%s\n",error);
  return 1;
}
