#include <openmx_core_optical.h>
#include <openmx_core_solver_workspace.h>

#include <algorithm>
#include <array>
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

void threaded(int tasks, void (*work)(void *,int), void *ctx)
{
  std::thread odd([=] {
    for (int i=1; i<tasks; i+=2) work(ctx,i);
  });
  for (int i=(tasks-1)&~1; i>=0; i-=2) work(ctx,i);
  odd.join();
}

// Unbatched reference. Form each matrix element directly using the
// position operator R(H-E_m S) + (E_m-E_n)x before contracting orbitals.
void reference(const OpenMXOpticalOperators &ops, const OpenMXOpticalTransitions &in,
               const OpenMXOpticalResponse &out)
{
  const bool nc = ops.spin_mode == 3;
  const int fields = !ops.approach ? 3 : (nc ? 8 : 4+out.channels);
  for (int spin=in.spin; spin<(nc ? 2 : in.spin+1); ++spin) {
    const auto coeff = [&](int state, int orbital) {
      if (nc) orbital += spin*ops.orbitals;
      const auto &c = in.coeff;
      const auto z = c.values[orbital*c.orbital_stride+state*c.state_stride];
      return Z(z.r,z.i);
    };
    for (auto p=in.pairs.first; p<in.pairs.end; ++p) {
      const int m = int(p/in.pairs.states), n = int(p%in.pairs.states);
      const double gap = in.energy[m]-in.energy[n];
      const double difference = in.occupation[n]-in.occupation[m];
      if (!nc && difference == 0.) continue;
      std::array<Z,3> sum{};
      for (size_t block=0; block<ops.blocks; ++block) {
        const auto &a = ops.neighbors[block];
        const double dot = in.k[0]*a.cell[0]+in.k[1]*a.cell[1]+in.k[2]*a.cell[2];
        const Z phase = std::polar(1.,2*std::acos(-1.)*dot);
        const double *data = ops.data+fields*a.pair_offset;
        const int area = a.rows*a.columns;
        for (int i=0; i<a.rows; ++i)
          for (int j=0; j<a.columns; ++j) {
            const auto wave = std::conj(coeff(m,a.left+i))*coeff(n,a.right+j)*phase;
            const int index = i*a.columns+j;
            for (int d=0; d<3; ++d) {
              const double x = data[(3*i+d)*a.columns+j];
              Z op = x;
              if (ops.approach) {
                const Z h(data[(4+spin)*area+index],nc ? data[(6+spin)*area+index] : 0.);
                op = a.translation[d]*(h-in.energy[m]*data[3*area+index])+gap*x;
                op *= Z(0.,nc ? -1. : 1.);
              }
              sum[d] += wave*op;
            }
          }
      }
      const double moment[6] = {sum[0].real(),sum[1].real(),sum[2].real(),
                                sum[0].imag(),sum[1].imag(),sum[2].imag()};
      require(openmx_optical_add(&out,spin,moment,gap,difference,
                                 in.energy[m]-in.mu,in.beta,m == n),"reference spectrum");
    }
  }
}

void run_case(OpenMXSolverInvocation *owner, int mode, int position, bool transposed)
{
  // The two non-square blocks are gathered in reverse order. Include a
  // partially filled final tile and a degenerate pair with equal f.
  constexpr int states = 35, orbitals = 36;
  const int rows = mode == 3 ? 2*orbitals : orbitals;
  const size_t pitch = size_t(transposed ? rows : states)+3;
  const size_t row_stride = transposed ? 1 : pitch, col_stride = transposed ? pitch : 1;
  std::vector<dcomplex> c((rows-1)*row_stride+(states-1)*col_stride+1,{39.,-81.});
  std::array<double,states> energy{}, occupation{};
  for (int j=0; j<states; ++j) {
    energy[j] = (j-14)*0.018;
    occupation[j] = j<13 ? 1. : j<17 ? 0.4 : 0.;
    for (int i=0; i<rows; ++i)
      c[i*row_stride+j*col_stride] = {0.05*std::cos(i+4*j),0.07*std::sin(3*i-2*j)};
  }
  energy[15] = energy[14]+1.e-8;
  energy[17] = energy[16];
  OpenMXOpticalNeighbor neighbors[] = {
    {0,34,3,2,{1,-1,2},{0.2,-0.4,2.5},6},
    {34,0,2,3,{-1,1,-2},{-0.2,0.4,-2.5},0}
  };
  const int fields = !position ? 3 : mode == 3 ? 8 : mode+5;
  std::vector<double> data(12*fields);
  for (size_t i=0; i<data.size(); ++i) data[i] = std::cos(double(i)*0.33);
  OpenMXOpticalOperators ops{orbitals,mode,position,neighbors,2,data.data(),data.size(),OPENMX_OPTICAL_CLUSTER};
  OpenMXOpticalTransitions input{{0,states*states,states},mode == 1 ? 1 : 0,{0.13,0.05,-0.1},
      16.,-0.015,energy.data(),occupation.data(),states,{c.data(),c.size(),row_stride,col_stride}};
  char error[256]{};
  OpenMXOpticalResponse out{};
  require(openmx_optical_response_init(owner,mode,5,0.38,0.03,&out,error,sizeof(error)),error);
  const auto run = [&](OpenMXOpticalDispatch dispatch) {
    return openmx_optical_accumulate(owner,&ops,&input,&out,dispatch,error,sizeof(error));
  };
  std::vector<dcomplex> expected(out.size);
  auto ref = out;
  ref.values = expected.data();
  reference(ops,input,ref);
  require(run(nullptr),error);
  for (size_t i=0; i<out.size; ++i) {
    const auto v = out.values[i], x = expected[i];
    require(std::hypot(v.r-x.r,v.i-x.i) < 2.e-11*std::max(1.,std::hypot(x.r,x.i)),
            "optical transition differs from direct contraction");
  }
  const std::vector<dcomplex> serial(out.values,out.values+out.size);
  const auto same = [&] {
    for (size_t i=0; i<out.size; ++i)
      require(serial[i].r == out.values[i].r && serial[i].i == out.values[i].i,
              "tile or dispatch order changed spectrum");
  };
  for (int ranks : {1,7,41}) {
    std::fill_n(out.values,out.size,dcomplex{});
    for (int r=0; r<ranks; ++r) {
      require(openmx_optical_pairs(states,r,ranks,&input.pairs),"partition");
      require(run(threaded),error);
    }
    same();
  }

  // The previous spectrum must survive an empty rank or bad extent.
  input.pairs = {0,states*states,states};
  --input.coeff.size;
  require(!run(nullptr) && *error,"short coefficients");
  ++input.coeff.size;
  --ops.elements;
  require(!run(nullptr),"short operators");
  ++ops.elements;
  neighbors[0].pair_offset = SIZE_MAX;
  require(!run(nullptr),"invalid pair offset");
  neighbors[0].pair_offset = 6;
  input.pairs.end++;
  require(!run(nullptr),"invalid interval");
  input.pairs = {0,0,0};
  input.coeff = {};
  require(run(threaded),error);
  same();
}

int check(OpenMXSolverInvocation *owner, void *, double *result)
{
  for (const int mode : {0,1,3})
    for (const int approach : {0,1})
      if (mode != 3 || approach)
        for (const bool transposed : {false,true}) run_case(owner,mode,approach,transposed);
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
