#include <openmx/scf/poles.hpp>
#include <openmx/scf/charge.hpp>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

// LP64 LAPACK (Fortran symbols with a trailing underscore).
extern "C" void dsygv_(int*,char*,char*,int*,double*,int*,double*,int*,double*,double*,int*,int*);

int solve(int n, double* a, double* b, double* w, double* work, void*)
{
  int type = 1, lda = n, ldb = n, size = 3*n, info = 0;
  char vectors = 'V', upper = 'U';
  dsygv_(&type,&vectors,&upper,&n,a,&lda,b,&ldb,w,work,&size,&info);
  return info;
}

void close(double result, double reference)
{
  if (!(std::abs(result-reference) <= 1e-10 * (1 + std::abs(reference)))) {
    std::cerr.precision(17);
    std::cerr << result << " vs " << reference << '\n';
    throw std::runtime_error("continued fraction");
  }
}

int main()
{
  // Duplicate frames give a rank-one Gram matrix. The Moore-Penrose
  // solution splits the density equally between the two copies.
  openmx::scf::ChargeExtrapolator charge;
  auto symmetric=[](int n,double* a,double* values,void*) {
    if (n!=2) return -1;
    double identity[]={1,0,0,1}, work[6];
    return solve(n,a,identity,values,work,nullptr);
  };
  const std::array<double,6> frames{1,2,3,1,2,3};
  const auto weights=charge.fit(frames,std::span(frames).first(3),symmetric);
  close(weights[0],0.5);
  close(weights[1],0.5);

  // Captured from 147c253a source/zero_cfrac.c using DSYGV, before
  // temperature scaling. Test both ends of the native default orders.
  struct Reference { int n; double last_z, last_r; };
  for (auto ref : {Reference{1,std::sqrt(12.0),-1.5},
                          {4,46.319508681819642,-14.434995848844938},
                          {80,16399.848839707749,-5219.9007279081852},
                          {100,25592.638386922201,-8146.0565067042526},
                          {150,57487.289016365059,-18298.439102912489}}) {
    openmx::scf::PoleExpansion fraction(OPENMX_SCF_FERMI,ref.n,0,solve);
    const auto poles = fraction.density();
    close(poles.back().z.i,ref.last_z);
    close(poles.back().residue.r,ref.last_r);
    if (ref.n==4) {
      close(poles[0].z.i,3.1415926536430852); close(poles[0].residue.r,-1.0000000002833349);
      close(poles[1].z.i,9.4267596541336509); close(poles[1].residue.r,-1.0029574779152644);
      close(poles[2].z.i,16.606315470224281); close(poles[2].residue.r,-1.5620466729563947);
    }
    if (ref.n>=80) {
      for (double x : {-100.,-6.,-0.5,0.,0.5,6.,100.}) {
        double f = 0.5;
        for (const auto& pole : poles) f += 2*x*pole.residue.r/(x*x+pole.z.i*pole.z.i);
        close(f,1/(1+std::exp(x)));
      }
    }
  }
}
