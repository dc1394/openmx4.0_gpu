#include <openmx/scf/adaptive.h>
#include <openmx/scf/orbital_response.h>
#include <openmx/scf/mixing.h>

#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {
constexpr double four_pi=4*std::numbers::pi;
constexpr double nan_value=std::numeric_limits<double>::quiet_NaN();
using Sums=std::array<double,OPENMX_RESPONSE_SUMS>;
constexpr Sums quadratic{4,1,1,2,0};
constexpr double coefficients[]{1.5,-0.5};

void require(bool ok, const char* why)
{
  if (!ok) throw std::runtime_error(why);
}

void near(double x, double y, double atol=1.e-12)
{
  if (!(std::abs(x-y)<=atol*(1+std::abs(y)))) {
    std::cerr.precision(16);
    std::cerr<<x<<" expected "<<y<<'\n';
    throw std::runtime_error("numerical mismatch");
  }
}

OpenMXAdaptiveScf cycle(int mode, int method=OPENMX_SCF_MIX_DIIS_K)
{
  OpenMXAdaptiveScf a{};
  a.requested=mode;
  a.kernel=1;
  openmx_scf_adaptive_begin(&a,method,1,1.e-10);
  openmx_scf_adaptive_step(&a,1,method,a.criterion,20);
  openmx_scf_adaptive_spectrum(&a,1,0,0,0);
  return a;
}

void next(OpenMXAdaptiveScf& a)
{
  openmx_scf_adaptive_step(&a,a.step+1,a.method,a.criterion,a.beta);
}

OpenMXScfPrediction predict(OpenMXAdaptiveScf& a, const Sums& sums=quadratic)
{
  return openmx_scf_predict(&a,a.step+2,2,coefficients,0.8,0,sums.data());
}

void response()
{
  auto a=cycle(OPENMX_ADAPTIVE_DIAGNOSTIC);
  // rho is per spin, stored R is w*R. A large G=0 charge offset is invisible.
  double g2[]{0,four_pi,2*four_pi}, weight[]{1,2,1};
  double real[]{10,2,0}, imag[]{90,4,0}, dx[]{2,0.5,0};
  OpenMXScfResponseGrid h{};
  h.points=3; h.channels=h.rows=1; h.g2=g2; h.weight=weight;
  h.grid_size=2; h.minimum_g2=four_pi; h.volume=1;
  auto& c=h.channel[0];
  double zeros[3]{};
  c.x[0]={zeros,zeros}; c.r[0]={real,imag}; c.xbar={dx,zeros}; c.rbar={real,imag};
  Sums t,left,right;
  auto compute=[&] {openmx_scf_response_sums(&a,&h,0,h.points,t.data());};
  compute();
  // D0=2, u=2i and v=2+4i.
  near(t[OPENMX_R2],5); near(t[OPENMX_U2],4);
  near(t[OPENMX_UV],8); near(t[OPENMX_V2],20);
  h.precondition=1; compute();
  near(t[OPENMX_V2],5); near(t[OPENMX_UV],4);
  h.precondition=0; h.potential=1; compute();
  near(t[OPENMX_R2],1.25); near(t[OPENMX_V2],5);
  h.potential=0; h.rows=2;
  double old[]{0,50,0};
  c.x[1]={dx,zeros}; c.r[1]={old,imag}; compute();
  // Opposite sign response clips to 0.25 D0.
  near(t[OPENMX_V2],1.25);
  old[1]=-50; compute();
  near(t[OPENMX_V2],320);
  a.experiment.trace=1;
  a.autopath.minimum_g2=four_pi;
  h.plane_size=2;
  h.plane_g2=h.normal_g2=four_pi;
  compute();
  near(t[OPENMX_V2],320);
  for (int bin : {OPENMX_SECANT_LONG,OPENMX_SECANT_PLANE}) {
    const int off=OPENMX_SECANT_BEGIN+bin*OPENMX_SECANT_STRIDE;
    near(t[off+OPENMX_SECANT_XX],.25);
    near(t[off+OPENMX_SECANT_MINUS_XR],13);
    near(t[off+OPENMX_SECANT_PRIOR_XX],.5);
    near(t[off+OPENMX_SECANT_RESIDUAL],5);
  }
  near(t[OPENMX_SECANT_BEGIN+int(OPENMX_SECANT_AXIS)*OPENMX_SECANT_STRIDE],0);
  openmx_scf_response_sums(&a,&h,0,1,left.data());
  openmx_scf_response_sums(&a,&h,1,3,right.data());
  for (int i=0; i<OPENMX_RESPONSE_SUMS; ++i) near(left[i]+right[i],t[i]);
  a.errors[1]=10; compute(); // noisy pair excluded
  near(t[OPENMX_V2],20);
  near(t[OPENMX_SECANT_BEGIN+int(OPENMX_SECANT_XX)],0);
  weight[2]=0; compute(); near(t[OPENMX_BAD_RESPONSE],1);
  weight[2]=1; real[1]=nan_value; compute(); near(t[OPENMX_BAD_RESPONSE],1);
  const double x[]={5,0,0},y[]={0,5,0},z[]={0,0,10};
  near(openmx_scf_cell_kernel(x,y,z),10/(25*std::numbers::pi));
  near(openmx_scf_cell_kernel(z,y,x),openmx_scf_cell_kernel(x,y,z));
  near(openmx_scf_cell_kernel(x,x,z),0);
}

void screening()
{
  auto a=cycle(OPENMX_ADAPTIVE_MIXING);
  a.experiment.charge_screening=1;
  a.experiment.autopath.width=OPENMX_WIDTH_NONE;
  a.autopath.enabled=1;
  auto& e=a.experiment.screening;
  auto& s=a.screening;
  OpenMXScfResponseGrid h{};
  h.channels=1;
  h.volume=1;
  auto k2=[&] { return openmx_scf_screening_squared(&a,&h); };
  require(openmx_scf_screen_only(&a),"manual charge-only mode");
  near(k2(),four_pi);
  e.scale=.25;
  near(k2(),four_pi*.25);
  e.fixed=8;
  near(k2(),2);
  e.cap=1.75;
  near(k2(),1.75);
  require(openmx_scf_screening_valid(&e),"valid fixed scale and cap");
  e.free_electron=1;
  require(!openmx_scf_screening_valid(&e),"incompatible strengths");
  e.fixed=e.cap=0;
  e.scale=nan_value;
  require(!openmx_scf_screening_valid(&e),"nonfinite scale");
  near(k2(),0);
  e.scale=1;
  e.floor=.15;
  require(openmx_scf_screening_valid(&e),"bounded free-electron filter");
  near(1/openmx_scf_bounded_divisor(0,100,.15),1); // G=0
  near(1/openmx_scf_bounded_divisor(1,100,.15),.15);
  near(1/openmx_scf_bounded_divisor(4,1,.15),.8);
  near(openmx_scf_bounded_divisor(1,100,0),openmx_scf_charge_divisor(1,100));
  e.free_electron=0;
  require(!openmx_scf_screening_valid(&e),"floor outside free-electron mode");
  e.free_electron=1;
  for (double invalid : {-0.1,1.1,nan_value}) {
    e.floor=invalid;
    require(!openmx_scf_screening_valid(&e),"invalid filter floor");
  }
  e.floor=0;
  s.electrons=2;
  const double fe=openmx_scf_free_k2(2,1);
  near(fe,4/std::numbers::pi*std::cbrt(6*std::numbers::pi*std::numbers::pi));
  near(openmx_scf_free_k2(2,0),0);
  near(openmx_scf_free_k2(-1,1),0);
  near(k2(),fe);
  e.electrons=16;
  near(k2(),2*fe);
  e.electrons=0;
  e.rule=1;
  e.scope=OPENMX_SCOPE_BULK_METAL;
  require(!openmx_scf_scope_permits(&e,0),"model electron count is mandatory in scoped mode");
  e.electrons=1;
  require(openmx_scf_scope_permits(&e,0),"registered bulk metal");
  for (int spin : {1,3}) require(!openmx_scf_scope_permits(&e,spin),"spin exclusion");
  for (int domain : {OPENMX_SCOPE_VACUUM,OPENMX_SCOPE_NONMETAL,OPENMX_SCOPE_UNKNOWN}) {
    e.scope=domain;
    require(!openmx_scf_scope_permits(&e,0),"scope exclusion");
  }
  e.scope=OPENMX_SCOPE_LEGACY;
  e.electrons=0;
  near(k2(),0);
  a.autopath.pulay_start=5;
  a.autopath.iteration=4;
  require(!openmx_scf_needs_spectrum(&a),"do not estimate before Pulay");
  a.autopath.iteration=5;
  require(openmx_scf_needs_spectrum(&a),"first Pulay estimates thermal strength");
  openmx_scf_select_screening(&a,1,.249*fe);
  require(s.selected && !openmx_scf_needs_spectrum(&a),"large metallic cell");
  next(a);
  openmx_scf_select_screening(&a,1,fe);
  near(k2(),fe);
  h.precondition=1;
  near(k2(),0);
  h.precondition=0;
  e.free_electron=0;
  require(openmx_scf_needs_spectrum(&a),"selected thermal updates still require the spectrum");
  near(k2(),0); // stale
  openmx_scf_adaptive_spectrum(&a,2,0,0,0);
  near(k2(),2*four_pi);
  for (int bad=0;bad<7;++bad) {
    s={};
    s.electrons=2;
    openmx_scf_adaptive_spectrum(&a,bad==0 ? .099*fe/four_pi : 1,
                                bad==1 ? 1.e-7 : 0,bad==2 ? 1.e-6 : 0,0);
    if (bad==3) ++a.step;
    a.experiment.non_fermi=bad==4;
    openmx_scf_select_screening(&a,1,bad==5 ? 0 : bad==6 ? .251*fe : .2*fe);
    require(s.decided && !s.selected && !openmx_scf_needs_spectrum(&a),"unsafe or small cell");
    near(k2(),0);
  }
  openmx_scf_adaptive_begin(&a,a.method,1,a.criterion);
  require(!a.screening.decided && a.experiment.screening.rule,"selection belongs to one cycle");
}

void spin()
{
  auto a=cycle(OPENMX_ADAPTIVE_MIXING);
  double zero=0, one=1, up=4, dn=2, tr=3;
  OpenMXScfResponseGrid h{};
  h.points=h.rows=1; h.g2=&zero; h.weight=&one;
  h.volume=h.grid_size=1; h.minimum_g2=four_pi;
  double* r[]={&up,&dn,&tr};
  for (int s=0; s<3; ++s) {
    auto& c=h.channel[s];
    c.xbar=c.x[0]={&zero,&zero};
    c.rbar=c.r[0]={r[s],&zero};
  }
  Sums t;
  for (int n=1; n<=3; ++n) {
    h.channels=n;
    openmx_scf_response_sums(&a,&h,0,1,t.data());
    near(t[OPENMX_R2],n==1 ? 0 : n==2 ? 4 : 40);
  }
  a.experiment.spin_mix=OPENMX_SPIN_SPLIT;
  h.minimum_g2=four_pi/2;
  h.channels=2;
  auto sums=[&] {openmx_scf_response_sums(&a,&h,0,1,t.data());};
  sums();
  near(t[OPENMX_R2],0);
  near(t[OPENMX_MAGNETIC+OPENMX_R2],16);  // uniform magnetization retained
  double wave=four_pi;
  // At G²=4π and νT/V=1, the inverse of the prior halves the
  // charge direction. The magnetic direction and uniform mode survive.
  h.g2=&wave;
  sums();
  near(t[OPENMX_V2],144);
  near(t[OPENMX_MAGNETIC+OPENMX_V2],4);
  a.experiment.charge_screening=1;
  near(openmx_scf_screening_squared(&a,&h),four_pi);
  near(openmx_scf_charge_divisor(0,four_pi),1);
  sums();
  near(t[OPENMX_V2],36);
  near(t[OPENMX_MAGNETIC+OPENMX_V2],4);
  a.experiment.spin_mix=OPENMX_SPIN_SHARED;
  sums();
  near(t[OPENMX_V2],40);
  h.channels=1;
  sums();
  near(t[OPENMX_V2],64);
  h.potential=1;
  near(openmx_scf_screening_squared(&a,&h),0);
  h.potential=0;
  h.channels=3;
  near(openmx_scf_screening_squared(&a,&h),0);
  h.channels=2;
  a.experiment.spin_mix=OPENMX_SPIN_SPLIT;
  h.precondition=1;
  near(openmx_scf_screening_squared(&a,&h),0);
  h.precondition=0;
  a.mode=OPENMX_ADAPTIVE_DIAGNOSTIC;
  near(openmx_scf_screening_squared(&a,&h),0);
  a.mode=OPENMX_ADAPTIVE_MIXING;
  a.electron_error=1.e-5;
  near(openmx_scf_screening_squared(&a,&h),0);
  a.electron_error=0;
  h.g2=&zero;
  sums();
  near(t[OPENMX_MAGNETIC+OPENMX_R2],16);
  a.experiment.charge_screening=0;
  a.experiment.constant_metric=1;
  a.experiment.magnetic_prior=0.25;
  sums();
  near(t[OPENMX_MAGNETIC+OPENMX_R2],4);
  near(t[OPENMX_MAGNETIC+OPENMX_V2],0.25);
  // Measured magnetic response near 2, clipped to 1 for relative bounds.
  h.rows=2;
  h.channel[0].x[1]={&one,&zero}; h.channel[0].r[1]={&dn,&zero};
  h.channel[1].x[1]={&zero,&zero}; h.channel[1].r[1]={&dn,&zero};
  sums();
  near(t[OPENMX_MAGNETIC+OPENMX_V2],4);
  a.experiment.fixed_range=1; sums();
  near(t[OPENMX_MAGNETIC+OPENMX_V2],4*std::pow(2.0025/1.01,2));
  h.rows=1; h.channels=3; sums();
  near(t[OPENMX_SPLIT],0);
  near(t[OPENMX_R2],160);
}

void split()
{
  Sums t{4,1,2,4};
  t[OPENMX_SPLIT]=1;
  double* m=t.data()+OPENMX_MAGNETIC;
  m[OPENMX_R2]=4; m[OPENMX_U2]=4; m[OPENMX_UV]=2; m[OPENMX_V2]=1;
  for (double width : {.2,.4,.8,1.2}) {
    auto a=cycle(OPENMX_ADAPTIVE_MIXING);
    a.experiment.spin_mix=OPENMX_SPIN_SPLIT;
    a.experiment.fixed_width[0]=.2;
    a.experiment.fixed_width[1]=width;
    const auto fixed=predict(a,t);
    require(!fixed.released && !fixed.fallback,"fixed width accepted");
    near(fixed.alpha,.2); near(fixed.alpha_m,std::min(width,1.0));
    next(a);
    a.release_ratio=1;
    const auto released=predict(a,t);
    require(released.released,"release takes precedence over fixed width");
    near(released.alpha,.8); near(released.alpha_m,.8);
    next(a);
    a.release_ratio=0;
    a.electron_error=.1;
    const auto unsafe=predict(a,t);
    require(unsafe.fallback,"electron gate takes precedence over fixed width");
    near(unsafe.alpha,.8); near(unsafe.alpha_m,.8);
  }
  for (const auto choice : {OPENMX_SPIN_SPLIT,OPENMX_SPIN_EXTENDED}) {
    auto a=cycle(OPENMX_ADAPTIVE_SEQUENTIAL);
    a.experiment.spin_mix=choice;
    const double width=choice==OPENMX_SPIN_SPLIT ? 1 : 1.6;
    const auto p=predict(a,t);
    near(p.residual,std::sqrt(8));
    near(p.alpha,0.5); near(p.alpha_m,width);
    near(p.prediction,2-width); near(a.plan.predicted,p.prediction);
    near(p.nominal_prediction,std::hypot(1-2*0.8,2-0.8));
    next(a);
    a.release_ratio=1;
    const auto released=predict(a,t);
    near(released.alpha,0.8); near(released.alpha_m,0.8);
    near(released.prediction,released.nominal_prediction);
    next(a);
    a.release_ratio=0;
    m[OPENMX_SHIFT_RR]=1;
    const auto noisy=predict(a,t);
    require(noisy.fallback,"ignored magnetic perturbation");
    near(noisy.sensitivity,width);
    near(noisy.alpha,0.8); near(noisy.alpha_m,0.8);
    m[OPENMX_SHIFT_RR]=0;
  }
}

void interval()
{
  auto a=cycle(OPENMX_ADAPTIVE_MIXING,OPENMX_SCF_MIX_DIIS_H);
  next(a);
  a.experiment.orbital_interval=1;
  std::array<double,OPENMX_ORBITAL_SUMS> s{};
  // Charge (R,dx,Rbar)=(4,3,2), magnetic (0,-1,1). The total
  // optimum is 0.6, but the magnetic constraint requires >=0.78.
  s[0]=16; s[1]=12; s[2]=10; s[3]=8; s[4]=5; s[5]=5;
  s[9]=1; s[13]=-1; s[14]=1;
  double* m=s.data()+OPENMX_ORBITAL_MAGNETIC*OPENMX_ORBITAL_TRIANGLE;
  m[2]=1; m[4]=-1; m[5]=1;
  auto step=[&]{
    return openmx_scf_orbital_predict(&a,a.step+1,2,coefficients,0.8,0,s.data());
  };
  const auto p=step();
  require(p.pairs && !p.veto && !p.prediction.fallback,"no common interval");
  near(p.lower,0.78); near(p.prediction.alpha,0.78);
  near(a.plan.predicted,std::hypot(1-2*0.78,1-0.78));
  next(a);
  a.previous=1;
  const auto damp=step();
  require(damp.prediction.fallback,"poor prediction expected");
  near(damp.prediction.alpha,0.78);
  next(a);
  m[2]=nan_value;
  const auto bad=step();
  require(bad.veto==OPENMX_ORBITAL_MAGNETIC,"invalid group accepted");
  near(bad.prediction.alpha,0.8);
}

void sensitivity()
{
  auto a=cycle(OPENMX_ADAPTIVE_SEQUENTIAL,OPENMX_SCF_MIX_DIIS_V);
  next(a);
  double zero=0,one=1,two=2,weight=1;
  OpenMXScfResponseGrid h{};
  h.channels=1; h.grid_size=h.minimum_g2=h.volume=1;
  h.points=1; h.potential=1; h.rows=2; h.g2=&one; h.weight=&weight;
  auto& ch=h.channel[0];
  ch.x[0]=ch.xbar={&zero,&zero}; ch.r[0]=ch.rbar={&one,&zero};
  ch.x[1]={&two,&zero}; ch.r[1]={&zero,&zero};
  // Identity Gram plus a Lagrange multiplier. d=(1,0) gives diag(2,1).
  const double ia[]{.5,-.5,-.5,7, -.5,.5,-.5,7, -.5,-.5,-.5,7};
  const double c[]{.5,.5};
  openmx_scf_perturb_history(&a,&h,2,c,ia,4,0);
  require(!h.perturbed,"zero uncertainties");
  a.errors[1]=1;
  openmx_scf_perturb_history(&a,&h,2,c,ia,4,0);
  require(h.perturbed==2,"missing perturbation");
  near(c[0]+h.delta[0],1.0/3); near(c[1]+h.delta[1],2.0/3);
  Sums t;
  openmx_scf_response_sums(&a,&h,0,1,t.data());
  near(t[OPENMX_SHIFT_XX],1.0/9);
  near(t[OPENMX_SHIFT_XR],-1.0/18);
  near(t[OPENMX_SHIFT_RR],1.0/36);
  auto p=openmx_scf_predict(&a,2,2,c,0.7,0,t.data());
  require(p.sensitivity>0 && p.fallback,"large perturbation accepted");
  near(p.alpha,0.7);
  // V uses the previous 64 solves, even at wraparound.
  for (int step=3; step<=65; ++step) next(a);
  near(a.errors[1],1);
  next(a); near(a.errors[1],0);
}

void orbital()
{
  auto a=cycle(OPENMX_ADAPTIVE_SEQUENTIAL,OPENMX_SCF_MIX_DIIS_H);
  require(a.mode==OPENMX_ADAPTIVE_MIXING && !openmx_scf_controls_oa(&a),"orbital precision");
  next(a);
  OpenMXScfOrbitalRow up{},dn{};
  double x0[]{0,0}, x1[]{1,0}, r0[]{1,0}, r1[]{-1,0};
  const double c[]{1,0};
  up.x[0]=x0; up.x[1]=x1; up.r[0]=r0; up.r[1]=r1;
  dn.x[0]=x0; dn.x[1]=x0; dn.r[0]=x0; dn.r[1]=x0;
  std::array<double,OPENMX_ORBITAL_SUMS> s{};
  openmx_scf_orbital_row(&up,&dn,2,2,2,c,0.5,1,0,0,s.data());
  openmx_scf_orbital_row(&up,nullptr,2,2,2,c,0.5,0,1,1,s.data());
  auto nc=a;
  const auto first=openmx_scf_orbital_predict(&nc,4,2,c,0.8,1,s.data());
  require(first.prediction.released && first.pairs==1,"wait for transverse spin response");
  near(first.prediction.alpha,0.8);
  near(first.prediction.prediction,first.prediction.nominal_prediction);
  const auto h=openmx_scf_orbital_predict(&a,4,2,c,0.8,0,s.data());
  require(!h.veto && !h.prediction.fallback && h.pairs==1,"AO secant");
  near(h.residual[OPENMX_ORBITAL_ALL],1);
  near(h.residual[OPENMX_ORBITAL_SITE],std::sqrt(0.5));
  near(h.residual[OPENMX_ORBITAL_MAGNETIC],std::sqrt(0.75));
  near(h.residual[OPENMX_ORBITAL_IMAGINARY],std::sqrt(0.5));
  // X=-1, Y=2. A single regularized pair gives D=1+1/(1+lambda).
  near(h.prediction.alpha,1/(1+1/1.001));
  require(a.plan.solve==2,"H plans the current solve");
  next(a);
  // A direction can improve the total while amplifying magnetization.
  // [R0, xbar-x0, Rbar] = [1,0,2] in the charge sector and [0,0,1]
  // in the magnetic sector. The nominal step is small and safe.
  s={}; s[0]=1; s[3]=2; s[5]=5;
  s[OPENMX_ORBITAL_MAGNETIC*OPENMX_ORBITAL_TRIANGLE+5]=1;
  const auto bad=openmx_scf_orbital_predict(&a,5,2,c,0.1,0,s.data());
  require(bad.veto==OPENMX_ORBITAL_MAGNETIC && bad.prediction.fallback,"magnetic veto");
  near(bad.prediction.alpha,0.1);
  next(a);
  s={}; s[0]=s[3]=s[5]=1;
  const auto empty=openmx_scf_orbital_predict(&a,6,2,c,0.5,0,s.data());
  require(!empty.pairs && empty.prediction.fallback,"no measured AO pair");
  near(empty.prediction.alpha,0.5);
  next(a);
  const auto small=predict(a,{4,1,0.01,1,0});
  near(small.candidate,0.05); near(small.alpha,0.4);
  next(a);
  const auto large=predict(a,{4,1,1,1,0});
  near(large.candidate,1); near(large.alpha,0.8);
}

void scheduling()
{
  for (int mode=OPENMX_ADAPTIVE_OFF; mode<=OPENMX_ADAPTIVE_SEQUENTIAL; ++mode) {
    for (int method : {OPENMX_SCF_MIX_DIIS_K,OPENMX_SCF_MIX_DIIS_V}) {
      auto a=cycle(mode,method);
      const bool control=mode==OPENMX_ADAPTIVE_OA || mode==OPENMX_ADAPTIVE_SEQUENTIAL;
      require(a.force_fp64==control,"initial FP64 gate");
      next(a);
      a.errors[1]=1.e-6; a.errors[2]=2.e-6;
      auto p=predict(a);
      const bool mixing=mode==OPENMX_ADAPTIVE_MIXING || mode==OPENMX_ADAPTIVE_SEQUENTIAL;
      near(p.alpha,mixing ? 0.5 : 0.8);
      if (!mode) {require(!a.plan.solve,"off made a plan"); continue;}
      near(p.candidate,0.5);
      near(p.uncertainty,method==OPENMX_SCF_MIX_DIIS_K ? 3.5e-6 : 1.5e-6);
      near(p.amplification,2);
      near(a.plan.tolerance,4.e-5);
      require(a.plan.solve==(method==OPENMX_SCF_MIX_DIIS_K ? 3 : 2),"wrong solve");
      require(a.plan.corrections==2,"calibration");
      require(!predict(a).depth && a.predictions==1,"duplicate commit");
      next(a);
      require((a.plan.solve!=0)==(method==OPENMX_SCF_MIX_DIIS_K),"expired plan");
      openmx_scf_observe_error(&a,1,1.e-7);
      openmx_scf_observe_error(&a,1,1.e-9);
      near(a.bound[0],0.85e-7);
      p=predict(a);
      require(a.plan.corrections==1,"affordable first correction");
      a.verbose=1;
      openmx_scf_adaptive_step(&a,a.step+1,a.method,a.criterion,21);
      require(!a.plan.solve && !a.samples[0] && !a.last_mix && a.verbose,"temperature reset");
      openmx_scf_adaptive_step(&a,11,OPENMX_SCF_MIX_KERKER,1.e-10,21);
      require(!a.mode && !a.plan.solve,"unrelated method");
    }
  }
}

void safeguards()
{
  for (int method : {OPENMX_SCF_MIX_DIIS_K,OPENMX_SCF_MIX_DIIS_V,OPENMX_SCF_MIX_DIIS_H}) {
    auto b=cycle(OPENMX_ADAPTIVE_MIXING,method);
    b.release_ratio=0.005;
    openmx_scf_adaptive_step(&b,2,b.method,b.criterion,21);
    near(b.release_ratio,0.005);
    near(predict(b).alpha,0.5);
    next(b);
    const Sums small{4.e-6,1.e-6,1.e-6,2.e-6,0};
    const auto low=predict(b,small);
    const bool release=method!=OPENMX_SCF_MIX_DIIS_H;
    require(low.released==release,"late release");
    near(low.candidate,0.5); near(low.alpha,release ? 0.8 : 0.5);
    near(low.prediction,release ? low.nominal_prediction : std::sqrt(0.5e-6));
    next(b); b.release_ratio=0.0;
    near(predict(b,small).alpha,0.5);
  }
  auto a=cycle(OPENMX_ADAPTIVE_SEQUENTIAL);
  auto p=predict(a);
  next(a);
  p=predict(a,{25,1,1,2,0});
  require(p.fallback && a.poor_predictions==1,"unexpected increase");
  near(p.alpha,0.4);
  next(a); a.errors[a.step]=1;
  require(predict(a).fallback,"unstable history");
  next(a); require(predict(a,{1,1,0,0,0}).fallback,"singular denominator");
  next(a); require(predict(a,{1,nan_value,1,1,0}).fallback,"invalid model");
  next(a); p=predict(a,{4,1,-1,2,0}); near(p.alpha,0.05);
  next(a); p=predict(a,{4,1,0.25,0.1,0}); near(p.alpha,1);
  next(a); p=predict(a,{4,1,1,1,0});
  near(a.plan.tolerance,1.e-10/11,1.e-20);
  openmx_scf_adaptive_begin(&a,a.method,0,1.e-10);
  require(!a.mode && !a.plan.solve && !a.errors[3],"ineligible cycle");
}

void occupations()
{
  near(openmx_scf_fermi(0,0,40),0.5);
  near(openmx_scf_divided_difference(0,0.5,0.5,40),-10);
  near(openmx_scf_divided_difference(1.e-18,0.5,0.5,40),-10);
  double lam[]{-0.1,0.1}, g[]{1,0,0.03,0.02}, b[]{-0.1,0,0.04,0.01};
  const double fi=openmx_scf_fermi(lam[1],0,40), fj=1-fi;
  const double l=(fi-fj)/0.2;
  const double re=0.04*l-0.015, im=0.01*l-0.01;
  near(openmx_scf_error_term(g,b,lam[1],lam[0],2,2,2,1,0,fi,fj,40),re*re+im*im);
  near(openmx_scf_error_term(g,b,lam[1],lam[0],2,2,1,1,0,fi,fj,40),2*(re*re+im*im));
  near(openmx_scf_error_term(g,b,lam[0],lam[0],2,2,2,0,0,fj,fj,40),0);
  // Orthogonality term survives a common shift in A and Lambda.
  near(openmx_scf_density_component(0.2,1.01,0.2,-10,0.5,1),0.015);
}

void density_oracle()
{
  // One electron, two complex levels. The exact chemical potential is
  // half the trace and f(A) is available analytically, even at degeneracy.
  using C=std::complex<double>;
  using Matrix=std::array<C,4>;
  auto adjoint=[](const Matrix& x) {
    return Matrix{std::conj(x[0]),std::conj(x[2]),std::conj(x[1]),std::conj(x[3])};
  };
  auto mul=[](const Matrix& x,const Matrix& y) {
    Matrix z{};
    for (int j=0;j<2;++j)
      for (int i=0;i<2;++i) z[i+2*j]=x[i]*y[2*j]+x[i+2]*y[1+2*j];
    return z;
  };
  for (double d : {0.,1.e-12,0.08}) {
    constexpr double beta=12, h=1.e-6;
    const Matrix a{-d+0.3*h,C(0.7,0.4)*h,C(0.7,-0.4)*h,d-0.1*h};
    const Matrix x{1+0.2*h,C(0.3,0.6)*h,C(-0.2,0.5)*h,1-0.3*h};
    const auto g=mul(adjoint(x),x), b=mul(adjoint(x),mul(a,x));
    const double mu=0.5*(a[0]+a[3]).real();
    const double radius=std::hypot(a[0].real()-mu,std::abs(a[1]));
    const double slope=-0.5*std::tanh(0.5*beta*radius)/radius;
    const double levels[]{-d,d};
    const double f[]{openmx_scf_fermi(-d,0,beta),openmx_scf_fermi(d,0,beta)};
    const auto approximate=mul(mul(x,Matrix{f[0],0.,0.,f[1]}),adjoint(x));
    // f' is identical on both levels. The mean shift must cancel.
    const double shift=0.5*(b[0]+d*g[0]+b[3]-d*g[3]).real();
    near(shift,mu,2.e-12);
    Matrix delta{};
    for (int j=0;j<2;++j) for (int i=0;i<2;++i) {
      const int k=i+2*j;
      const double mean=(levels[i]+levels[j])/2;
      const double divided=openmx_scf_divided_difference(levels[i]-levels[j],f[i],f[j],beta);
      const double occ=(f[i]+f[j])/2;
      delta[k]=C(openmx_scf_density_component(b[k].real(),g[k].real(),mean,divided,occ,i==j),
                 openmx_scf_density_component(b[k].imag(),g[k].imag(),mean,divided,occ,0));
      near(openmx_scf_error_term(reinterpret_cast<const double*>(g.data()),
           reinterpret_cast<const double*>(b.data()),levels[i],levels[j],2,2,2,i,j,f[i],f[j],beta),
           std::norm(delta[k]),1.e-22);
      if (i==j) delta[k]-=divided*shift;
    }
    const auto predicted=mul(mul(x,delta),adjoint(x));
    for (int k=0;k<4;++k) {
      const double id=(k==0 || k==3) ? 1. : 0.;
      const auto exact=0.5*id+slope*(a[k]-mu*id);
      near(std::abs(exact-approximate[k]-predicted[k]),0,1.e-11);
    }
  }
}

void confirmation()
{
  OpenMXScfTrend t{};
  auto add=[&](int step,double delta,double norm,int h=2,int interrupted=0,double beta=100.) {
    return openmx_scf_confirm_forecast(&t,h,step,delta,norm,1,beta,interrupted);
  };
  for (int j=0;j<4;++j) require(!add(2+j,24./(1<<j),180./(1<<j)),"premature request");
  require(add(6,1.5,11.25),"two consecutive forecasts");
  require(!add(7,0,4),"rounding to zero");
  require(!add(8,1.e-4,2),"stale forecast after a rounded zero");
  for (int j=0;j<4;++j) require(!add(11+j,24./(1<<j),180./(1<<j)),"discontinuity");
  require(!add(15,1.5,11.25,2,1),"retry");
  for (int j=0;j<6;++j) require(!add(20+j,20./(1<<j),0.001*(1<<j)),"growing norm");
  for (int j=0;j<4;++j) require(!add(32+j,24./(1<<j),180./(1<<j)),"forecast after reset");
  require(!add(36,1.5,11.25,2,0,200.),"temperature changed");
  for (int j=0;j<5;++j) require(!add(41+j,24./(1<<j),180./(1<<j),1),"horizon one");
}

void projection()
{
  // With H -> H + xi S, the orthogonalized matrix changes by xi I.
  // Using stale estimates puts xi f' in every diagonal density error.
  constexpr double xi=0.125, mu=0.25, beta=16;
  OpenMXScfTrial t{};
  for (double e : {0.125,0.25,0.375}) {
    const double f=openmx_scf_fermi(e,mu,beta);
    near(openmx_scf_fermi(e+xi,mu+xi,beta),f);
    const double l=-beta*f*(1-f);
    const double p=openmx_scf_density_component(e+xi,1,e,l,f,1);
    near(p,xi*l);
    t.initial[OPENMX_OA_P2]+=p*p;
    t.initial[OPENMX_OA_PL]+=p*l;
    t.initial[OPENMX_OA_L2]+=l*l;
    t.initial[OPENMX_OA_LE]+=l*xi;
    t.initial[OPENMX_OA_L]+=l;
  }
  near(openmx_scf_projection_norm(t.initial,0),xi*std::sqrt(t.initial[OPENMX_OA_L2]));
  near(openmx_scf_projection_norm(t.initial,1),0,1.e-8);
  // d0=1.e-4, d1(99%)=d0^2, scale=2. At tau=8.e-8 this
  // just meets the per-solve limit. No model means two corrections.
  t.selection=OPENMX_OA_PROJECTED;
  t.enforce=1; t.scale=2; t.tolerance=8.e-8; t.beta=beta;
  t.initial[OPENMX_OA_P2]=1.e-8;
  require(openmx_scf_projected_count(&t,100,30,5)==2,"untrained forecast");
  const double model[]{100,30,5,0,beta,100,0,1.e-5,1.e-3,1,2};
  for (int i=0;i<OPENMX_MODEL_SIZE;++i) t.model[i]=model[i];
  require(openmx_scf_projected_count(&t,100,30,5)==1,"safe forecast");
  near(t.forecast,2.e-8,1.e-20);
  require(openmx_scf_projected_count(&t,100,30,7)==2,"different product policy");
  t.model[OPENMX_MODEL_COUNT]=99;
  require(openmx_scf_projected_count(&t,100,30,5)==2,"sparse calibration");
  t.model[OPENMX_MODEL_COUNT]=100;
  t.path=2;
  require(openmx_scf_projected_count(&t,100,30,5)==2,"different ownership");
  t.path=0; t.beta*=2;
  require(openmx_scf_projected_count(&t,100,30,5)==2,"different temperature");
  t.beta=beta; t.initial[OPENMX_OA_P2]=1.e-15;
  require(openmx_scf_projected_count(&t,100,30,5)==2,"out of range");
  t.initial[OPENMX_OA_P2]=nan_value;
  require(openmx_scf_projected_count(&t,100,30,5)==2,"invalid forecast");
  t.completed=1; t.final[OPENMX_OA_P2]=2.25e-16;
  require(!openmx_scf_local_accept(&t),"accepted a forecast without checking the result");
  t.completed=2;
  require(openmx_scf_local_accept(&t),"failed two-step local limit");
  auto a=cycle(OPENMX_ADAPTIVE_SEQUENTIAL);
  a.experiment.selection=OPENMX_OA_CHECKED_TWO;
  a.plan.solve=a.step; a.plan.corrections=1;
  require(openmx_scf_trial_start(&a,&t,1,100,beta,mu,0,0) && t.requested==2 && t.enforce,
          "fixed two-step guard did not override a legacy one-step plan");
}

void inspection()
{
  auto a=cycle(OPENMX_ADAPTIVE_SEQUENTIAL);
  next(a);
  OpenMXScfTrial t{};
  require(openmx_scf_trial_start(&a,&t,1,1,20,0,1,0),"missing trial");
  require(t.requested==2 && t.enforce && t.warm,"trial policy");
  t.completed=2; t.checked=1;
  constexpr double delta=1.e-7;
  // Two spin owners, f'=-1/2 per spin. A rigid shift must cancel at
  // constant electron count, a splitting must not.
  for (int sign : {1,-1}) {
    for (int owner=0; owner<2; ++owner) {
      const double e=owner ? sign*delta : delta;
      const double v[]{0.25*e*e,0.25*e,0.25,-0.5*e,-0.5,-0.5*e,0};
      for (int j=0; j<OPENMX_OA_MOMENTS; ++j) t.first[j]=t.final[j]=v[j];
      require(openmx_scf_local_accept(&t),"small projection");
      openmx_scf_trial_record(&a,&t,1);
    }
    auto post=openmx_scf_inspect(&a,a.local);
    require(!post.retry,"stable charge");
    near(post.delta_mu,sign==1 ? delta : 0);
    near(post.error,sign==1 ? 0 : delta);
    near(post.charge_error,0);
    require(a.last_warm==1,"warm basis not recorded");
    next(a);
  }
  a.plan.solve=a.step;
  a.plan.warm=1;
  a.plan.corrections=1;
  a.plan.tolerance=4.e-5;
  OpenMXScfTrial start{};
  require(openmx_scf_trial_start(&a,&start,1,2,20,0,1,0) && start.requested==1,"warm plan");
  require(openmx_scf_trial_start(&a,&start,1,2,20,0,0,0) && start.requested==2,"new basis needs calibration");
  openmx_scf_trial_record(&a,&t,1);
  t.warm=0;
  openmx_scf_trial_record(&a,&t,1);
  openmx_scf_inspect(&a,a.local);
  require(a.last_warm==-1,"mixed starts not detected");
  predict(a);
  require(a.plan.corrections==2,"mixed starts used one calibration");
  next(a);
  t.final[OPENMX_OA_TAIL]=0.01;
  require(!openmx_scf_local_accept(&t),"occupied excluded states");
  t.final[OPENMX_OA_TAIL]=0; t.final[OPENMX_OA_P2]=nan_value;
  require(!openmx_scf_local_accept(&t),"nonfinite projection");
  t.two_pass=1; t.rejected=1;
  openmx_scf_trial_record(&a,&t,0);
  require(openmx_scf_inspect(&a,a.local).retry,"stale first-pass occupations");
  next(a);
  OpenMXScfTrial missing{};
  missing.two_pass=1;
  openmx_scf_trial_record(&a,&missing,0);
  require(openmx_scf_inspect(&a,a.local).retry && a.local[OPENMX_OA_WEIGHT]==0,
          "all owners lost their second-pass workspace before checking");
  a.mode=OPENMX_ADAPTIVE_DIAGNOSTIC;
  require(!openmx_scf_inspect(&a,a.local).retry,"diagnostic changed solver");
  a.mode=OPENMX_ADAPTIVE_OA;
  next(a); t.final[OPENMX_OA_P2]=1.e-15;
  openmx_scf_trial_record(&a,&t,1);
  a.electron_error=0.01;
  require(openmx_scf_inspect(&a,a.local).retry,"missed electron drift");
  a.electron_error=0;
  require(openmx_scf_inspect(&a,a.local).retry,"unobserved FP64 derivatives");
  a.projection_derivative=1;
  a.projection_l2=0.5;
  require(!openmx_scf_inspect(&a,a.local).retry,"partial fallback with consistent mu");
  a.mu=0.1/a.beta;
  require(openmx_scf_inspect(&a,a.local).retry,"stale Fermi level accepted");
  a.mu=0;
  a.electron_error=0; a.derivative=0;
  require(openmx_scf_inspect(&a,a.local).retry,"insulating derivative");

  // One OA owner (f'=-1/2), one FP64 owner (f'=-1), both weights
  // and density scales equal one. The FP64 owner changes the decision.
  a=cycle(OPENMX_ADAPTIVE_OA);
  next(a);
  a.plan.solve=a.step;
  a.plan.tolerance=1.15e-7;
  a.derivative=a.projection_derivative=1.5;
  a.projection_l2=1.25;
  OpenMXScfTrial partial{};
  require(openmx_scf_trial_start(&a,&partial,1,1,20,0,0,0),"partial trial");
  partial.completed=2;
  partial.checked=1;
  const double v[]{0.25*delta*delta,0.25*delta,0.25,-0.5*delta,-0.5,-0.5*delta,0};
  for (int j=0;j<OPENMX_OA_MOMENTS;++j) partial.final[j]=v[j];
  require(openmx_scf_local_accept(&partial),"local condition");
  openmx_scf_trial_record(&a,&partial,1);
  missing.two_pass=0;
  openmx_scf_trial_record(&a,&missing,0);
  auto post=openmx_scf_inspect(&a,a.local);
  near(post.delta_mu,delta/3,1.e-20);
  near(post.charge_error,0,1.e-20);
  near(post.error,2*delta/3,1.e-20);
  require(post.retry,"missed common chemical potential on FP64 owner");
  auto* last=a.local+OPENMX_OA_LAST;
  last[OPENMX_OA_LE]=0;
  last[OPENMX_OA_TRACE]=0;
  last[OPENMX_OA_P2]=1.e-16;
  last[OPENMX_OA_PL]=0;
  post=openmx_scf_inspect(&a,a.local);
  near(post.delta_mu,0);
  near(post.error,std::sqrt(2.e-16),1.e-20);
  require(!post.retry,"spurious FP64 contribution when delta_mu=0");

  a.experiment.keep=1;
  a.trim_from=a.step;
  require(openmx_scf_history_rows(&a,7)==1,"clear older rows");
  next(a);
  require(openmx_scf_history_rows(&a,7)==2,"refill from the latest update");
  a.experiment.keep=3;
  require(openmx_scf_history_rows(&a,7)==4 && openmx_scf_history_rows(&a,2)==2,
          "retention cap exceeded native history");
}
}

int main(int argc,char** argv)
{
  if (argc!=2) return 2;
  try {
    const std::string_view name=argv[1];
    if (name=="response") response();
    else if (name=="screening") screening();
    else if (name=="orbital") orbital();
    else if (name=="spin") spin();
    else if (name=="split") split();
    else if (name=="interval") interval();
    else if (name=="sensitivity") sensitivity();
    else if (name=="scheduling") scheduling();
    else if (name=="safeguards") safeguards();
    else if (name=="occupations") occupations();
    else if (name=="density-oracle") density_oracle();
    else if (name=="inspection") inspection();
    else if (name=="confirmation") confirmation();
    else if (name=="projection") projection();
    else return 2;
    return 0;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
