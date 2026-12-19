#include <openmx_core_optical.h>
#include <openmx_core_solver_workspace.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Z = std::complex<double>;

void require(bool ok, const char *why)
{
  if (!ok) throw std::runtime_error(why);
}

void layouts()
{
  // The first rank of each point group broadcasts the eigenvalues.
  // A rank may have multiple points, or both spins for a one-rank run.
  for (int ranks=1; ranks<=21; ++ranks)
    for (int points=1; points<=11; ++points)
      for (int mode : {0,1,3}) {
        const int channels = mode == 1 ? 2 : 1;
        std::vector<int> roots(channels*points,-1), groups(ranks,-1);
        for (int rank=0; rank<ranks; ++rank) {
          const auto p = openmx_optical_band_plan(points,mode,ranks,rank);
          require(p.first >= 0 && p.count > 0 && p.first+p.count <= points &&
                  p.group >= 0 && p.group < ranks,"invalid point group");
          require(p.single_pass == (ranks >= channels*points),"one-pass selection");
          require(p.spin == (channels == 2 && ranks > 1 && rank >= ranks/2),"spin split");
          for (int spin=p.spin; spin<(ranks == 1 ? channels : p.spin+1); ++spin) {
            for (int k=p.first; k<p.first+p.count; ++k) {
              const int index = spin*points+k;
              if (roots[index] == -1) roots[index] = rank;
              if (groups[p.group] == -1) groups[p.group] = rank;
              require(roots[index] == groups[p.group],"inconsistent group color");
            }
          }
        }
        for (int s=0; s<channels; ++s)
          for (int k=0; k<points; ++k)
            require(roots[s*points+k] >= 0 &&
                    openmx_optical_band_root(points,mode,ranks,s,k) == roots[s*points+k],
                    "wrong broadcast root");
      }
  require(!openmx_optical_band_plan(0,0,1,0).count &&
          !openmx_optical_band_plan(1,2,2,0).count &&
          !openmx_optical_band_plan(1,1,2,2).count &&
          openmx_optical_band_root(1,0,2,1,0) == -1 &&
          openmx_optical_band_root(1,1,2,1,1) == -1,"bad point layout accepted");
  const auto large = openmx_optical_band_plan(INT_MAX,1,INT_MAX,INT_MAX-1);
  require(large.first+large.count == INT_MAX && !large.single_pass &&
          openmx_optical_band_root(INT_MAX,1,INT_MAX,1,INT_MAX-1) == INT_MAX-1,
          "large optical mesh partition overflow");
}

void meshes(OpenMXSolverInvocation *owner)
{
  char error[256]{};
  for (int x : {1,2,3}) for (int y : {1,3}) for (int z : {1,2,5}) {
    OpenMXSpinSpiralMeshInput input{1,{x,y,z},0.0003,0,{},nullptr};
    for (int spin : {0,1,3}) {
      OpenMXSpinSpiralMesh mesh{};
      require(openmx_optical_mesh(owner,spin,&input,&mesh,error,sizeof(error)),error);
      int p = 0;
      std::vector<bool> used(x*y*z);
      for (int i=0; i<x; ++i) for (int j=0; j<y; ++j) for (int k=0; k<z; ++k) {
        if (used[(i*y+j)*z+k]) continue;
        const int inverse = ((x-1-i)*y+(y-1-j))*z+z-1-k;
        if (spin != 3) used[inverse] = true;
        const bool center = i==x-1-i && j==y-1-j && k==z-1-k;
        require(p < mesh.count && mesh.weights[p] == (spin == 3 || center ? 1 : 2),"mesh weight");
        const int index[] = {i,j,k};
        const double shift[] = {input.shift,-input.shift,2*input.shift};
        for (int d=0; d<3; ++d) {
          const int size = input.dimensions[d];
          const double expected = size == 1 ? 0. : -0.5+(index[d]+0.5)/size+shift[d];
          require(std::abs(mesh.coordinates[d][p]-expected) < 1.e-15,"optical mesh coordinate");
        }
        ++p;
      }
      require(p == mesh.count && mesh.total_weight == x*y*z,"optical mesh size");
      auto bad = input;
      bad.dimensions[1] = 0;
      require(!openmx_optical_mesh(owner,spin,&bad,&mesh,error,sizeof(error)) &&
              mesh.count == p && mesh.weights[0] > 0,"failed replacement invalidated mesh");
    }
  }
}

void parallel(int tasks, void (*work)(void *,int), void *ctx)
{
  std::thread worker([=] { work(ctx,0); });
  for (int i=1; i<tasks; ++i) work(ctx,i);
  worker.join();
}

void matrices(OpenMXSolverInvocation *owner, int mode, int approach, OpenMXOpticalPacking packing)
{
  constexpr int n = 5;
  constexpr dcomplex pad = {-42.,29.};
  const int fields = openmx_optical_fields(mode,approach,packing);
  require(fields == (mode == 3 ? (packing == OPENMX_OPTICAL_BAND_COMPLEX ? 11 : 10) : 5+mode),
          "packed field count");
  // Two translated images of the same neighbor, with the second atom's
  // data before the first atom's data in the gather.
  int starts[] = {0,3,5};
  OpenMXOpticalNeighbor neighbors[] = {
    {0,0,2,2,{0,0,0},{},15}, {0,2,2,3,{1,0,2},{},19}, {0,2,2,3,{-1,1,0},{},25},
    {2,0,3,2,{0,-2,1},{},0}, {2,2,3,3,{1,0,-1},{},6}
  };
  std::vector<double> data(31*fields);
  for (size_t i=0; i<data.size(); ++i) data[i] = std::sin(0.36*i);
  OpenMXOpticalOperators ops{n,mode,approach,neighbors,5,data.data(),data.size(),packing};
  OpenMXOpticalBandPoint p{2,starts,{0.23,0.19,-0.05},mode == 1 ? 1 : 0,nullptr,nullptr,0,0};
  const bool nc = mode == 3, imag = packing == OPENMX_OPTICAL_BAND_COMPLEX;
  const int dim = nc ? 2*n : n;
  std::array<Z,n*n> s{};
  std::vector<Z> h(dim*dim);
  for (const auto &a : neighbors) {
    const double dot = p.k[0]*a.cell[0]+p.k[1]*a.cell[1]+p.k[2]*a.cell[2];
    const auto factor = std::polar(1.,2*std::acos(-1.)*dot);
    for (int i=0; i<a.rows; ++i) for (int j=0; j<a.columns; ++j) {
      const int r = a.left+i, c = a.right+j;
      const auto v = [&](int k) {
        return data[fields*a.pair_offset+(k*a.rows+i)*a.columns+j];
      };
      s[r*n+c] += factor*v(3);
      h[r*dim+c] += factor*Z(v(4+p.spin),imag ? v(6) : 0.);
      if (nc) {
        h[(r+n)*dim+c+n] += factor*Z(v(5),imag ? v(7) : 0.);
        const auto cross = factor*Z(v(8),v(9)+(imag ? v(10) : 0.));
        h[r*dim+c+n] += cross;
        h[(c+n)*dim+r] += std::conj(cross);
      }
    }
  }
  char error[256]{};
  const auto compare = [](dcomplex v, Z z) {
    require(std::abs(Z(v.r,v.i)-z) < 1.e-14,"incorrect optical Bloch matrix element");
  };
  const auto run = [&](const OpenMXOpticalDistribution *grid) {
    return openmx_optical_bloch(owner,&ops,&p,grid,parallel,error,sizeof(error));
  };
  if (nc) {
    std::array<dcomplex,(n+1)*(n+1)> overlap;
    std::array<dcomplex,(2*n+2)*(2*n+2)> matrix;
    overlap.fill(pad);
    matrix.fill(pad);
    p.overlap = overlap.data(); p.overlap_size = overlap.size();
    p.hamiltonian = matrix.data(); p.hamiltonian_size = matrix.size();
    --p.overlap_size;
    require(!run(nullptr) && *error,"short matrix accepted");
    ++p.overlap_size;
    neighbors[3].left = 0;
    require(!run(nullptr),"overlapping row groups accepted");
    neighbors[3].left = 2;
    for (const auto z : matrix) compare(z,Z(pad.r,pad.i));
    require(run(nullptr),error);
    for (int i=0; i<=n; ++i) for (int j=0; j<=n; ++j)
      compare(overlap[i*(n+1)+j],i && j ? s[(i-1)*n+j-1] : Z(pad.r,pad.i));
    for (int i=0; i<dim+2; ++i) for (int j=0; j<dim+2; ++j)
      compare(matrix[i*(dim+2)+j],i && i<=dim && j && j<=dim ?
              h[(i-1)*dim+j-1] : Z(pad.r,pad.i));
    return;
  }
  for (int block : {1,2,4,8}) {
    int visited = 0;
    for (int row=0; row<3; ++row) for (int col=0; col<2; ++col) {
      std::vector<int> rows,cols;
      for (int i=0; i<n; ++i) {
        if ((i/block)%3 == row) rows.push_back(i);
        if ((i/block)%2 == col) cols.push_back(i);
      }
      OpenMXOpticalDistribution grid{block,3,2,row,col,int(rows.size()),int(cols.size())};
      const size_t count = rows.size()*cols.size();
      std::vector<dcomplex> overlap(count+1,pad), matrix(count+1,pad);
      p.overlap = overlap.data(); p.overlap_size = count;
      p.hamiltonian = matrix.data(); p.hamiltonian_size = count;
      ++grid.local_rows;
      require(!run(&grid),"invalid tile accepted");
      --grid.local_rows;
      for (const auto v : overlap) compare(v,Z(pad.r,pad.i));
      require(run(&grid),error);
      size_t index = 0;
      for (int j : cols) for (int i : rows) {
        compare(overlap[index],s[i*n+j]);
        compare(matrix[index++],h[i*n+j]);
        ++visited;
      }
      compare(overlap.back(),Z(pad.r,pad.i));
      compare(matrix.back(),Z(pad.r,pad.i));
    }
    require(visited == n*n,"incomplete local tiles");
  }
}

int check(OpenMXSolverInvocation *owner, void *, double *result)
{
  layouts();
  meshes(owner);
  for (const int mode : {0,1})
    for (const int approach : {0,1}) matrices(owner,mode,approach,OPENMX_OPTICAL_BAND);
  matrices(owner,3,1,OPENMX_OPTICAL_BAND);
  matrices(owner,3,1,OPENMX_OPTICAL_BAND_COMPLEX);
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
