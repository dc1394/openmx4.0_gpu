// Independent finite-temperature model, using the production response and
// correction planner. Only the test constructs the full real-space error
// and diagonalizes the same Hamiltonian again in FP64 at every step.
// Uniform 4 x 4 x 4 sites, 27 spinless electrons, a neutralizing background,
// Hartree interactions only, spacing 5 bohr and kBT = 0.004 Ha. The model
// deliberately excludes subspace truncation, GPU arithmetic and warm starts.
#include <openmx/scf/adaptive.h>
#include <openmx/scf/mixing.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string_view>

// LP64 BLAS and LAPACK, as in test_lapack.cpp.
using Z=std::complex<double>;
using C=std::complex<float>;
extern "C" {
void zgemm_(const char*,const char*,const int*,const int*,const int*,const Z*,const Z*,
            const int*,const Z*,const int*,const Z*,Z*,const int*);
void zheev_(const char*,const char*,const int*,Z*,const int*,double*,Z*,const int*,double*,int*);
void cheev_(const char*,const char*,const int*,C*,const int*,float*,C*,const int*,float*,int*);
void dgesv_(const int*,const int*,double*,const int*,int*,double*,const int*,int*);
}

namespace {
constexpr int n=64, side=4, count=27, rows=5;
constexpr double a=5, volume=n*a*a*a, beta=250, pi=std::numbers::pi;
constexpr int K=OPENMX_SCF_MIX_DIIS_K, V=OPENMX_SCF_MIX_DIIS_V;
using Matrix=std::array<Z,n*n>;
using Real=std::array<double,n>;

Matrix product(const Matrix& x,const Matrix& y,char op='N')
{
  Matrix z;
  const Z one=1, zero=0;
  zgemm_(&op,"N",&n,&n,&n,&one,x.data(),&n,y.data(),&n,&zero,z.data(),&n);
  return z;
}

struct Spectrum {
  Matrix x;
  Real d, f, density;
  double mu, derivative;
  void occupy()
  {
    double lo=-5,hi=5;
    for (int it=0; it<60; ++it) {
      mu=0.5*(lo+hi);
      double sum=0;
      for (double e:d) sum+=openmx_scf_fermi(e,mu,beta);
      if (sum<count) lo=mu; else hi=mu;
    }
    derivative=0;
    density={};
    for (int j=0; j<n; ++j) {
      f[j]=openmx_scf_fermi(d[j],mu,beta);
      derivative+=beta*f[j]*(1-f[j]);
      for (int i=0; i<n; ++i) density[i]+=f[j]*std::norm(x[i+j*n]);
    }
  }
};

Spectrum diagonalize(const Matrix& h,bool fp32)
{
  Spectrum s{};
  constexpr int length=66*n;
  int info=0;
  if (fp32) {
    std::array<C,n*n> x;
    std::array<C,length> work;
    std::array<float,3*n> real;
    std::array<float,n> d;
    std::transform(h.begin(),h.end(),x.begin(),[](Z z){return C(z);});
    cheev_("V","U",&n,x.data(),&n,d.data(),work.data(),&length,real.data(),&info);
    std::copy(x.begin(),x.end(),s.x.begin());
    std::copy(d.begin(),d.end(),s.d.begin());
  } else {
    std::array<Z,length> work;
    std::array<double,3*n> real;
    s.x=h;
    zheev_("V","U",&n,s.x.data(),&n,s.d.data(),work.data(),&length,real.data(),&info);
  }
  if (info) throw std::runtime_error("metal eigensolver");
  s.occupy();
  return s;
}

// A small all-column OA correction. The twist breaks the degeneracies of
// the unperturbed lattice. The separate two-level oracle covers equal roots.
struct Projection {
  Matrix b, g;
  Projection(const Matrix& h,const Spectrum& s) :
      b(product(s.x,product(h,s.x),'C')), g(product(s.x,s.x,'C')) {}
  double level(int i) const { return b[i+n*i].real()/g[i+n*i].real(); }

  void correct(Spectrum& s) const
  {
    Matrix rotation;
    Real rayleigh;
    for (int i=0; i<n; ++i) rayleigh[i]=level(i);
    for (int j=0; j<n; ++j) {
      for (int i=0; i<n; ++i) {
        const int k=i+j*n;
        const double gap=rayleigh[j]-rayleigh[i];
        rotation[k]=(i==j ? 1.5 : 0.0)-0.5*g[k];
        if (std::abs(gap)>1.e-11)
          rotation[k]+=(b[k]-0.5*(rayleigh[i]+rayleigh[j])*g[k])/gap;
      }
    }
    s.x=product(s.x,rotation);
  }

  Real projected_change(const Spectrum& s) const
  {
    double mu=0;
    for (int i=0; i<n; ++i) {
      const int k=i+i*n;
      mu+=beta*s.f[i]*(1-s.f[i])*(b[k]-s.d[i]*g[k]).real();
    }
    mu/=s.derivative;
    Matrix error;
    for (int j=0; j<n; ++j) {
      for (int i=0; i<n; ++i) {
        int k=i+j*n;
        double l=openmx_scf_divided_difference(s.d[i]-s.d[j],s.f[i],s.f[j],beta);
        auto component=[&](double y,double x,int diagonal) {
          return openmx_scf_density_component(y,x,0.5*(s.d[i]+s.d[j]),l,
                                              0.5*(s.f[i]+s.f[j]),diagonal);
        };
        error[k]={component(b[k].real(),g[k].real(),i==j),component(b[k].imag(),g[k].imag(),0)};
        if (i==j) error[k]-=l*mu;
      }
    }
    Matrix tmp=product(s.x,error);
    Real change{};
    for (int j=0; j<n; ++j)
      for (int i=0; i<n; ++i)
        change[i]+=(tmp[i+j*n]*std::conj(s.x[i+j*n])).real();
    return change;
  }
};

struct Field {
  Real re{},im{};
  OpenMXScfComplexRow view() const {return {re.data(),im.data()};}
  double dot(const Field& other) const {
    double s=0;
    for (int k=1; k<n; ++k) s+=re[k]*other.re[k]+im[k]*other.im[k];
    return s;
  }
  void add(double scale,const Field& other) {
    for (int k=1; k<n; ++k) {
      re[k]+=scale*other.re[k];
      im[k]+=scale*other.im[k];
    }
  }
};

struct Lattice {
  Matrix fourier{}, base{};
  Real g2{}, weight{}, hartree{};
  Lattice(double hopping,int seed)
  {
    // Uniform bond phases give a fixed boundary twist. The original
    // planning document did not specify angles or a random generator.
    const double twist[]{0.37,1.11,2.23};
    std::mt19937 gen(seed);
    std::normal_distribution<double> disorder(0,0.004);
    for (int i=0;i<n;++i) {
      base[i+i*n]=disorder(gen);
      weight[i]=1;
      for (int axis=0,h=1;axis<3;++axis,h*=side) {
        const int j=i+((i/h)%side==side-1 ? 1-side : 1)*h;
        base[i+j*n]=-hopping*std::polar(1.0,twist[axis]/side);
        base[j+i*n]=std::conj(base[i+j*n]);
        const int k=(i/h)%side;
        const double freq=2*pi*(k>1 ? k-side : k)/side;
        g2[i]+=freq*freq/(a*a);
        for (int r=0;r<n;++r) fourier[r+i*n]+=freq*((r/h)%side);
      }
      if (i) hartree[i]=8*pi/g2[i]; // one channel stores half the density
    }
    for (auto& z:fourier) z=std::polar(1.0,z.real());
  }
  Field transform(const Real& density,int method) const {
    // Dropping G=0 is the uniform neutralizing background.
    Field y;
    for (int k=1;k<n;++k) {
      Z value=0;
      for (int i=0;i<n;++i) value+=std::conj(fourier[i+k*n])*density[i];
      value*=(method==K ? 1 : hartree[k])/(2*a*a*a);
      y.re[k]=value.real();
      y.im[k]=value.imag();
    }
    return y;
  }
  Matrix hamiltonian(const Field& x,int method) const {
    Matrix h=base;
    for (int k=1;k<n;++k) {
      const Z v=Z(x.re[k],x.im[k])*(method==K ? hartree[k] : 1.0)/double(n);
      for (int i=0;i<n;++i) h[i+n*i]+=(fourier[i+k*n]*v).real();
    }
    return h;
  }
  double rms(const Field& x,int method) const {
    double sum=0;
    for (int k=1;k<n;++k) {
      double v=method==K ? hartree[k] : 1;
      sum+=v*v*(x.re[k]*x.re[k]+x.im[k]*x.im[k]);
    }
    return std::sqrt(sum)/n;
  }
};

struct History {
  Field x[rows], r[rows];
  int size=0;
  void push(const Field& input,const Field& residual) {
    size=std::min(size+1,rows);
    for (int i=size-1;i>0;--i) {x[i]=x[i-1]; r[i]=r[i-1];}
    x[0]=input; r[0]=residual;
  }
  Field mix(const Lattice& cell,OpenMXAdaptiveScf& ctl,int step) const
  {
    if (size==1) {
      Field first=x[0];
      first.add(0.1,r[0]);
      return first;
    }
    constexpr int ld=rows+1;
    const int dim=size+1;
    double matrix[ld*ld]{},inverse[ld*ld]{},coeff[rows]{};
    double scale=0;
    for (int j=0; j<size; ++j) {
      for (int i=0; i<size; ++i) matrix[i+ld*j]=r[i].dot(r[j]);
      scale=std::max(scale,matrix[j+ld*j]);
      matrix[j+ld*size]=matrix[size+ld*j]=-1;
    }
    for (int i=0; i<size; ++i) matrix[i+ld*i]+=1.e-13*scale+1.e-34;
    for (int i=0; i<dim; ++i) inverse[i+ld*i]=1;
    int piv[ld], info;
    dgesv_(&dim,&dim,matrix,&ld,piv,inverse,&ld,&info);
    if (info) throw std::runtime_error("metal Pulay system");
    // The constrained Pulay inverse is symmetric. The native predictor
    // borrows it without modifying it or the five input/residual rows.
    Field xb,rb;
    OpenMXScfResponseGrid grid{};
    grid.channels=1; grid.points=grid.grid_size=n;
    grid.volume=volume; grid.minimum_g2=cell.g2[1];
    grid.g2=cell.g2.data(); grid.weight=cell.weight.data();
    grid.potential=ctl.method==V;
    grid.rows=openmx_scf_adaptive_depth(&ctl,step,size);
    auto& ch=grid.channel[0];
    for (int j=0; j<size; ++j) {
      coeff[j]=-inverse[j+ld*size];
      xb.add(coeff[j],x[j]); rb.add(coeff[j],r[j]);
      ch.x[j]=x[j].view(); ch.r[j]=r[j].view();
    }
    ch.xbar=xb.view(); ch.rbar=rb.view();
    openmx_scf_perturb_history(&ctl,&grid,size,coeff,inverse,ld,0);
    double sums[OPENMX_RESPONSE_SUMS];
    openmx_scf_response_sums(&ctl,&grid,0,n,sums);
    // Apply the native width table to the corresponding one-channel
    // internal squared residual. This is separate from the Hartree RMS.
    const double r2=r[0].dot(r[0])/(n*(ctl.method==V ? 1.e5 : 1.));
    const double nominal=r2>=1.e-2 ? 0.5 : r2>=1.e-4 ? 0.6 : r2>=1.e-6 ? 0.7 :
                         r2>=1.e-8 ? 0.8 : r2>=1.e-10 ? 0.9 : 1.;
    auto p=openmx_scf_predict(&ctl,step,size,coeff,nominal,0,sums);
    xb.add(p.alpha,rb);
    return xb;
  }
};

struct Result {
  Real density{};
  int iterations=0, once=0, twice=0, fallback=0, fp64=0;
  double max_error=0, max_actual=0;
};

double distance(const Real& x,const Real& y)
{
  double sum=0;
  for (int i=0;i<n;++i) sum+=(x[i]-y[i])*(x[i]-y[i]);
  return std::sqrt(sum/n);
}

enum class Policy { reference, baseline, oa, mixing, sequential };

Result run(const Lattice& cell,int method,Policy policy)
{
  const bool mixed=policy!=Policy::reference;
  const bool fixed_width=policy==Policy::baseline || policy==Policy::oa;
  const bool fixed_count=policy==Policy::baseline || policy==Policy::mixing;
  const double criterion=mixed ? 1.e-9 : 1.e-12;
  OpenMXAdaptiveScf ctl{};
  // Use the same budget, first FP64 solve and final FP64 confirmation
  // in all comparisons. The fixed-count controls always apply two steps.
  ctl.requested=!mixed ? OPENMX_ADAPTIVE_MIXING :
                fixed_width ? OPENMX_ADAPTIVE_OA : OPENMX_ADAPTIVE_SEQUENTIAL;
  ctl.kernel=cell.hartree[1]/(2*volume);
  openmx_scf_adaptive_begin(&ctl,method,1,criterion);
  History history;
  Field x;
  Result result;
  for (int step=1; step<=120; ++step) {
    openmx_scf_adaptive_step(&ctl,step,method,criterion,beta);
    if (method==V && step>1) x=history.mix(cell,ctl,step-1);
    Matrix h=cell.hamiltonian(x,method);
    Spectrum ref=diagonalize(h,false);
    Spectrum current=ref;
    OpenMXScfTrial trial{};
    bool accepted=false;
    if (mixed && !ctl.force_fp64 && openmx_scf_trial_start(&ctl,&trial,1,n,beta,ctl.mu,0,0)) {
      Spectrum candidate=diagonalize(h,true);
      Projection p(h,candidate);
      for (int j=1;j<=2;++j) {
        p.correct(candidate);
        p=Projection(h,candidate);
        for (int i=0;i<n;++i) candidate.d[i]=p.level(i);
        candidate.occupy();
        // Use the predicted grid error to choose the correction count.
        // The independent exact difference is only used as a test oracle.
        Real change=p.projected_change(candidate);
        Real actual{}, remainder{};
        for (int i=0;i<n;++i) {
          actual[i]=ref.density[i]-candidate.density[i];
          remainder[i]=actual[i]-change[i];
        }
        auto rms=[&](const Real& y){return cell.rms(cell.transform(y,V),V);};
        const double estimate=rms(change), measured=rms(actual), error=rms(remainder);
        if (!std::isfinite(estimate+measured+error)) throw std::runtime_error("non-finite metal response");
        result.max_error=std::max(result.max_error,error);
        result.max_actual=std::max(result.max_actual,measured);
        openmx_scf_observe_error(&ctl,j,estimate);
        if (j>=(fixed_count ? 2 : trial.requested) && 2*estimate<=trial.tolerance) {
          if (measured>trial.tolerance+1.e-12) throw std::runtime_error("accepted metal error exceeds budget");
          current=candidate;
          ctl.errors[step%OPENMX_RESPONSE_ERRORS]=estimate;
          accepted=true;
          if (j==1) ++result.once; else ++result.twice;
          break;
        }
      }
      if (!accepted) ++result.fallback;
    }
    if (!accepted) ++result.fp64;
    auto residual=[&](const Spectrum& s) {
      Field r=cell.transform(s.density,method);
      r.add(-1,x);
      return r;
    };
    Field r=residual(current);
    if (cell.rms(r,method)<=criterion) {
      // Count only the FP64 solves needed by the method, excluding the oracle.
      if (accepted) ++result.fp64;
      current=ref;
      ctl.errors[step%OPENMX_RESPONSE_ERRORS]=0;
      r=residual(current);
      if (cell.rms(r,method)<=criterion) {
        result.iterations=step;
        result.density=ref.density;
        return result;
      }
    }
    double charge=-count;
    for (double y:current.density) charge+=y;
    openmx_scf_adaptive_spectrum(&ctl,current.derivative,charge,0,current.mu);
    history.push(x,r);
    if (method==K) x=history.mix(cell,ctl,step);
  }
  return result;
}

bool validate(double t,int method,Policy policy)
{
  int converged=0,iterations=0,once=0,twice=0,fallback=0,fp64=0;
  double density=0,projection=0,actual=0;
  for (int seed=0;seed<10;++seed) {
    Lattice cell(t,seed);
    // Obtain the reference from the opposite mixing variable,
    // without OA, with a 1000 times tighter stopping threshold.
    auto reference=run(cell,method==K ? V : K,Policy::reference);
    auto result=run(cell,method,policy);
    if (!reference.iterations || !result.iterations) {
      std::cerr<<"failed seed "<<seed<<" reference "<<reference.iterations
               <<" mixed "<<result.iterations<<'\n';
      continue;
    }
    ++converged;
    iterations+=result.iterations;
    once+=result.once;
    twice+=result.twice;
    fallback+=result.fallback;
    fp64+=result.fp64;
    projection=std::max(projection,result.max_error);
    actual=std::max(actual,result.max_actual);
    density=std::max(density,distance(reference.density,result.density));
  }
  const char *name=policy==Policy::baseline ? "baseline" : policy==Policy::oa ? "oa" :
                   policy==Policy::mixing ? "mixing" : "sequential";
  std::cout<<(method==K?'K':'V')<<" t="<<t<<" mode="<<name
           <<" converged="<<converged<<"/10 scf="<<iterations<<" corrections="<<once+2*(twice+fallback)
           <<" fp64="<<fp64<<" once="<<once<<" twice="<<twice<<" fallback="<<fallback<<" density="<<density
           <<" actual="<<actual<<" projection_error="<<projection<<'\n';
  // The first-order estimate must resolve a real, nonzero field change.
  const bool variable=policy==Policy::sequential || policy==Policy::oa;
  return converged==10 && bool(once)==variable && twice && density<1.e-8 &&
         actual>1.e-14 && projection<1.e-13+1.e-3*actual;
}
}

int main(int argc,char **argv)
{
  const bool compare=argc==2 && std::string_view(argv[1])=="--compare";
  if (argc!=1 && !compare) return 2;
  int failures=0;
  for (int method:{K,V}) {
    if (compare) {
      for (auto policy:{Policy::baseline,Policy::oa,Policy::mixing,Policy::sequential})
        if (!validate(0.060,method,policy)) ++failures;
    } else {
      for (double t:{0.2,0.060,0.028})
        if (!validate(t,method,Policy::sequential)) ++failures;
    }
  }
  return failures ? 1 : 0;
}
