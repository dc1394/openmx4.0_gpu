#include <openmx/scf/screening.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void close(double value, double expected) {
  require(std::abs(value-expected)<=3.e-15*std::max(1.0,std::abs(expected)), "numerical mismatch");
}

OpenMXScfScreening cycle(int trace=0, int spin=0) {
  OpenMXScfScreening s{};
  s.requested=OPENMX_SCREEN_EXPLICIT;
  s.trace=trace;
  openmx_scf_screening_begin(&s,1,spin,OPENMX_SCF_MIX_DIIS_K);
  require(s.active && s.trace==trace,"manual setting lost");
  openmx_scf_screening_step(&s,5);
  // One half-filled level at beta=2, with spin degeneracy two.
  openmx_scf_screening_spectrum(&s,5,2.,0.,2.,1.,0.5,0.25,0.);
  return s;
}

void domain(int request) {
  OpenMXScfScreening s{};
  s.requested=request;
  for (int band : {0,1}) {
    for (int spin : {0,1,3}) {
      for (int method=0;method<=OPENMX_SCF_MIX_DIIS_V;++method) {
        openmx_scf_screening_begin(&s,band,spin,method);
        require(s.requested==request,"cycle changed the screening policy");
        const bool allowed=request!=OPENMX_SCREEN_OFF && band && spin<=1 && method==OPENMX_SCF_MIX_DIIS_K;
        require(s.active==allowed,"unsupported solver, spin or mixing method");
        if (!allowed) {
          openmx_scf_screening_step(&s,5);
          openmx_scf_screening_spectrum(&s,5,2.,0.,2.,1.,0.5,0.25,0.);
          require(!s.step && !s.response.step && !openmx_scf_screening_update(&s,1,0.,1.).kappa2,
                  "disabled cycle collected a response");
        }
      }
    }
  }
}

void expect(OpenMXScfScreening s, OpenMXScreenResult result, double norm=0.1, double volume=1., int channels=1) {
  const auto update=openmx_scf_screening_update(&s,channels,norm,volume);
  require(update.reason==result,openmx_scf_screening_reason(update.reason));
  require(s.counts[result]==1,"wrong update counter");
  if (result==OPENMX_SCREEN_APPLIED) close(update.kappa2,4.*std::numbers::pi);
  else require(update.kappa2==0.,"rejected spectrum changed the update");
}

void gates() {
  const double nan=std::numeric_limits<double>::quiet_NaN();
  const double inf=std::numeric_limits<double>::infinity();
  for (int trace : {0,1}) {
    auto s=cycle(trace);
    expect(s,OPENMX_SCREEN_APPLIED);
    s.non_fermi=1;
    expect(s,OPENMX_SCREEN_NON_FERMI);
    s.non_fermi=0;
    s.response.tail=1.e-5;
    expect(s,OPENMX_SCREEN_PARTIAL_TAIL);
    s.response.tail=1.e-9;
    s.response.electron_error=-1.e-5;
    expect(s,OPENMX_SCREEN_ELECTRON_ERROR);
    s.response.electron_error=1.e-8;
    expect(s,OPENMX_SCREEN_APPLIED,1.);
    expect(s,OPENMX_SCREEN_LARGE_RESIDUAL,1.01);
    expect(s,OPENMX_SCREEN_INVALID_SPECTRUM,nan);
    expect(s,OPENMX_SCREEN_INVALID_SPECTRUM,0.,1.,3);
    for (double invalid : {0.,-1.,nan,inf}) expect(s,OPENMX_SCREEN_INVALID_VOLUME,0.,invalid);
    for (double invalid : {nan,inf}) {
      auto bad=s; bad.response.derivative=invalid; expect(bad,OPENMX_SCREEN_INVALID_SPECTRUM);
      bad=s; bad.response.electron_error=invalid; expect(bad,OPENMX_SCREEN_INVALID_SPECTRUM);
      bad=s; bad.response.mu=invalid; expect(bad,OPENMX_SCREEN_INVALID_SPECTRUM);
      bad=s; bad.response.tail=invalid; expect(bad,OPENMX_SCREEN_INVALID_SPECTRUM);
    }
    s.response.derivative=0.;
    expect(s,OPENMX_SCREEN_NO_RESPONSE);
    s.response.step=4;
    expect(s,OPENMX_SCREEN_STALE);
    openmx_scf_screening_step(&s,6);
    expect(s,OPENMX_SCREEN_STALE);
    openmx_scf_screening_spectrum(&s,6,2.,0.,2.,1.,0.5,0.25,0.);
    openmx_scf_screening_spectrum(&s,6,nan,0.,2.,1.,0.5,0.25,0.);
    expect(s,OPENMX_SCREEN_INVALID_SPECTRUM);
    openmx_scf_screening_spectrum(&s,5,2.,0.,2.,1.,0.5,0.25,0.);
    expect(s,OPENMX_SCREEN_STALE);
  }
}

void ownership() {
  auto a=cycle(), b=cycle(1,1);
  // Sum of the two explicit spin channels, already weighted by k.
  openmx_scf_screening_spectrum(&b,5,2.,0.,0.25,1.,4.,2.,0.);
  expect(b,OPENMX_SCREEN_APPLIED,0.,1.,2);
  require(openmx_scf_screening_update(&a,1,0.,1.).kappa2>0.,"first update");
  expect(a,OPENMX_SCREEN_DUPLICATE);
  openmx_scf_screening_begin(&a,1,1,OPENMX_SCF_MIX_DIIS_K);
  require(a.active && !a.step && !a.response.step && !a.last_update && !a.counts[OPENMX_SCREEN_APPLIED],
          "new cycle retained a spectrum or counters");
  expect(b,OPENMX_SCREEN_APPLIED,0.,1.,2);
}

void correction() {
  const double two_pi=2.*std::numbers::pi;
  const double a[]={two_pi,0.,0.}, b[]={2.,two_pi/2.,0.}, c[]={4.,1.,two_pi/3.};
  close(openmx_scf_volume_from_reciprocal(a,b,c),6.);
  close(openmx_scf_volume_from_reciprocal(a,c,b),6.);
  require(!openmx_scf_volume_from_reciprocal(a,a,b),"singular volume");
  for (double weight : {0.23,1.0}) {
    constexpr double width=0.8, g2=3., k2=9.;
    for (double up : {-2.,0.,1.}) {
      close(openmx_scf_screened_correction(g2,k2,width,up,0.,1,weight),width*0.25*up*weight);
      for (double down : {-2.,0.,1.}) {
        const auto f=[&](double x, double y, double g, double k) {
          return openmx_scf_screened_correction(g,k,width,x,y,2,weight);
        };
        close(f(up,down,g2,k2)+f(down,up,g2,k2),width*0.25*(up+down)*weight);
        close(f(up,down,g2,k2)-f(down,up,g2,k2),width*(up-down)*weight);
        require(f(up,down,0.,k2)==width*up*weight && f(up,down,g2,0.)==width*up*weight,
                "zero mode or fallback changed arithmetic");
      }
    }
  }
}
}

int main(int argc, char** argv) {
  try {
    const std::string_view name=argc>1 ? argv[1] : "";
    if (name=="domain") {
      for (int request : {OPENMX_SCREEN_OFF,OPENMX_SCREEN_DEFAULT,OPENMX_SCREEN_EXPLICIT})
        domain(request);
    } else if (name=="gates") gates();
    else if (name=="ownership") ownership();
    else if (name=="correction") correction();
    else return 2;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
