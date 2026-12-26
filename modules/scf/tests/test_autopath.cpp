#include <openmx/scf/adaptive.h>
#include <openmx/scf/mixing.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {
constexpr double missing=std::numeric_limits<double>::quiet_NaN();
constexpr int k=OPENMX_SCF_MIX_DIIS_K;

void check(bool ok, const char* message)
{
  if (!ok) throw std::runtime_error(message);
}

struct Sequence {
  OpenMXAutoPathWindow w{};
  OpenMXAutoPathOptions options{OPENMX_AUTOPATH_ON,OPENMX_WIDTH_ALL,0,.1,.7,0};
  int n=0, screening=1, shift=0;
  OpenMXAutoPathDecision push(double s=.75, double dn=1, double rho=1, double b=.01, int rows=2)
  {
    ++n;
    return openmx_scf_autopath_observe(&w,&options,{dn>0,1,s,rho},screening,
                                       20+n,n+2+shift,rows,b,dn);
  }
};

void windows()
{
  for (int path: {OPENMX_PATH_A,OPENMX_PATH_K0,OPENMX_PATH_K0S}) {
    Sequence a;
    const double s=path==OPENMX_PATH_A ? .099 : path==OPENMX_PATH_K0 ? .1 : .7;
    a.push(s,1,1,2);
    a.push(s,1,1,.1,1);
    check(!a.w.opportunities,"window opened with a large residual or a single row");
    check(a.push(s).reason==OPENMX_PATH_FIRST && !a.w.locked,"first sample");
    check(a.push(s).candidate==path && !a.w.locked,"must repeat the candidate");
    check(a.push(s).reset && a.w.locked && a.w.path==path,"three-sample decision");
    a.push(.9);
    check(a.w.path==path,"no switching between locked paths");
    a.push(.5,1,1,1.01);
    check(!a.w.path,"large residual must retire");
    for (int i=0;i<5;++i) a.push();
    check(a.w.locked && !a.w.path,"no re-entry");
  }
  Sequence a;
  a.screening=0;
  a.push();
  a.push();
  a.push();
  check(a.w.path==OPENMX_PATH_K0,"no implicit screening");
  a.push(.9,1,1.401);
  check(!a.w.path && a.w.locked,"temperature veto");
  Sequence b;
  b.push();
  b.push(.01);
  b.push();
  check(b.push(.01).reason==OPENMX_PATH_TIMEOUT && b.w.path==OPENMX_PATH_A,"timeout");
  Sequence c;
  c.options.single=1;
  c.push();
  check(c.push().reset && c.w.path==OPENMX_PATH_K0S,"one valid vote");
  c.shift++;
  check(c.push().reason==OPENMX_PATH_GAP && !c.w.path,"discontinuous history");
}

void invalid()
{
  Sequence a;
  OpenMXAutoPathOptions p{};
  check(openmx_scf_autopath_valid(&p),"default");
  p.mode=OPENMX_AUTOPATH_ON;
  check(!openmx_scf_autopath_valid(&p),"uncalibrated decisions");
  p=a.options;
  p.s2=p.s1;
  check(!openmx_scf_autopath_valid(&p),"threshold order");
  p=a.options;
  p.gain=.05;
  check(!openmx_scf_autopath_valid(&p),"separate gain experiment");
  a.push();
  check(a.push(.9,.8,1.4).valid,"inclusive ratio and temperature");
  check(a.push(.9,1).valid && a.w.path==OPENMX_PATH_K0S,"inclusive upper ratio");
  check(!a.push(.9,1.251).valid && !a.w.path,"unstable derivative");
  Sequence b;
  b.push();
  b.push(.9,0);
  check(!b.push().valid,"no ratio across a missing sample");
  b.push();
  check(!b.w.path && b.w.locked,"timeout after missing sample");
  Sequence c;
  c.push();
  check(!c.push(missing).valid && !c.push(.1,1,-1).valid,"missing diagnostics");

  OpenMXAdaptiveScf s{};
  s.requested=OPENMX_ADAPTIVE_MIXING;
  openmx_scf_adaptive_begin(&s,k,1,1.e-9);
  s.autopath.mode=OPENMX_AUTOPATH_ON;
  for (int i=1;i<=5;++i) {
    s.autopath.window.locked=1;
    openmx_scf_adaptive_step(&s,i==5 ? 7:i,i>=4 ? OPENMX_SCF_MIX_DIIS_V:k,i>=3 ? 1.e-10:1.e-9,
                             i==1 ? 20:40);
    if (i!=1) check(!s.autopath.window.locked && s.autopath.mode,"reset at a discontinuity");
  }
  openmx_scf_adaptive_begin(&s,k,1,1.e-9);
  check(!s.autopath.window.locked && !s.spectrum_step,"fresh SCF");
}

void spectrum()
{
  OpenMXAdaptiveScf s{};
  s.step=1;
  openmx_scf_adaptive_spectrum(&s,0,0,0,0);
  auto sig=openmx_scf_autopath_signal(&s,1,1);
  check(!sig.valid && sig.suppression==0,"measured zero");
  openmx_scf_adaptive_spectrum(&s,1,1.1e-8,0,0);
  check(!openmx_scf_autopath_signal(&s,1,1).valid,"electron count veto");
  s.thermal={1,1,0,1,1,0,1};
  openmx_scf_adaptive_spectrum(&s,2,1.e-8,0,0);
  sig=openmx_scf_autopath_signal(&s,8*std::numbers::pi,1);
  check(sig.valid && sig.suppression==.5,"accepted retry replaces the observation");
  check(sig.rho<0,"failed solve's thermal ratio cannot survive a retry");
  s.thermal={1,1,0,2,1.6,0,2};
  check(openmx_scf_autopath_signal(&s,1,1).rho==1.25,"accepted spectrum supplies its own ratio");
  check(!openmx_scf_autopath_signal(&s,0,1).valid,"bad cell");
  ++s.step;
  check(openmx_scf_autopath_signal(&s,1,1).suppression==-1,"stale spectrum");
  const double e[]={0,1,2};
  OpenMXScfThermal t{};
  openmx_scf_thermal_add(&t,e,1,1,0,20,2);
  check(openmx_scf_thermal_ratio(&t)==2 && t.dt==10 && t.d2t==5,"fixed chemical potential");
  t={};
  openmx_scf_thermal_add(&t,e,2,3,0,20,1);
  check(openmx_scf_thermal_ratio(&t)<0,"missing upper tail");
  t={};
  openmx_scf_thermal_add(&t,e,3,3,0,20,.25);
  openmx_scf_thermal_add(&t,e,3,3,0,20,.75);
  check(t.dt>5 && t.d2t>2.5 && openmx_scf_thermal_ratio(&t)<2,"extended band sum");
  t={};
  openmx_scf_thermal_add(&t,e,2,3,0,80,1);
  check(openmx_scf_thermal_ratio(&t)>0,"small bounded omission");
  t={};
  openmx_scf_thermal_add(&t,e,3,3,8,800,1);
  check(openmx_scf_thermal_ratio(&t)<0,"vanishing denominator");
  t={2,3,0,1.12,1,3.e-6,1};
  check(openmx_scf_thermal_ratio(&t)==1.12,"certified ratio interval");
  t.dt=1.399999;
  check(openmx_scf_thermal_ratio(&t)<0,"uncomputed bands can change the decision");
  t.dt=1.400001;
  check(openmx_scf_thermal_ratio(&t)<0,"ambiguous from above");
  t.dt=1.6;
  check(openmx_scf_thermal_ratio(&t)==1.6,"reliably above the gate");
  t.omitted=1.e-4;
  check(openmx_scf_thermal_ratio(&t)<0,"insufficient diagnostic resolution");
  t={};
  const double corrupt[]={0,std::numeric_limits<double>::infinity()};
  openmx_scf_thermal_add(&t,corrupt,2,2,0,20,1);
  check(openmx_scf_thermal_ratio(&t)<0,"nonfinite spectrum");
}

void widths()
{
  for (int width: {OPENMX_WIDTH_ALL,OPENMX_WIDTH_NONE,OPENMX_WIDTH_FIRST,OPENMX_WIDTH_LATER}) {
    OpenMXAdaptiveScf a{};
    a.requested=OPENMX_ADAPTIVE_MIXING;
    a.release_ratio=.005;
    a.experiment.autopath.width=width;
    openmx_scf_adaptive_begin(&a,k,1,1.e-10);
    a.autopath.enabled=1;
    double t[OPENMX_RESPONSE_SUMS]={}, c[]={1.,0.};
    t[OPENMX_U2]=1;
    t[OPENMX_UV]=.75;
    t[OPENMX_V2]=1;
    for (int i=1;i<=5;++i) {
      openmx_scf_adaptive_step(&a,i,k,1.e-10,40);
      t[OPENMX_R2]=i==1 ? 0 : i==4 ? 1.e-6 : i==5 ? 1 : 4;
      if (i==5) a.experiment.autopath.gain=.10;
      auto p=openmx_scf_predict(&a,i,2,c,.5,0,t);
      if (i==1) {
        check(p.reasons==OPENMX_REJECT_INVALID && !a.initial,"ignore invalid first observation");
        continue;
      }
      const bool force=width==OPENMX_WIDTH_NONE || (width==OPENMX_WIDTH_FIRST && i!=2) ||
                       (width==OPENMX_WIDTH_LATER && i==2);
      check(p.forced==force && p.natural==(i==4),"separate forced and natural release");
      check(p.trial==.75 && p.trial_prediction<p.nominal_prediction,"pre-guard candidate");
      if (i==5) check(p.reasons==OPENMX_REJECT_GAIN,"additional gain gate");
      check(p.alpha==(force || i>=4 ? .5 : .75),"applied width");
    }
  }
}
}

int main(int argc, char** argv)
{
  if (argc!=2) return 2;
  try {
    std::string_view which(argv[1]);
    if (which=="windows") windows();
    else if (which=="invalid") invalid();
    else if (which=="spectrum") spectrum();
    else if (which=="widths") widths();
    else return 2;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
