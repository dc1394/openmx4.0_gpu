#include <openmx/scf/nc_prediction.h>
#include <openmx/scf/nc_density.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {
void check(bool result, const char *what) {
  if (!result) {
    std::cerr << what << '\n';
    std::exit(1);
  }
}
void slab_signatures() {
  std::array<double,4096> slab{};
  unsigned long long zero{},value{};
  check(openmx_scf_nc_signature(slab.size(),slab.data(),&zero),"positive zero grid");
  slab[0]=std::bit_cast<double>(0x8000000000000000ULL);
  check(openmx_scf_nc_signature(slab.size(),slab.data(),&value) && value==zero,
        "a single negative zero is identical to positive zero");
  slab[0]=std::bit_cast<double>(1ULL);
  check(openmx_scf_nc_signature(slab.size(),slab.data(),&value) && value!=zero,
        "the smallest nonzero magnitude must remain distinct");
  for (double x : {std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
    slab.back()=x;
    value=42;
    check(!openmx_scf_nc_signature(slab.size(),slab.data(),&value) && value==42,
          "nonfinite grid has no signature");
  }
}

void moments() {
  const double a[]{1.,0.}, b[]{0.,1.}, re[]{.3,-.3}, im[]{-.4,.4};
  OpenMXNCIntegral s{};
  check(openmx_scf_nc_integrate(2,.5,a,b,re,im,&s),"integrate opposite magnetizations");
  check(s.z==0. && s.transverse==1. && std::abs(s.magnitude-std::sqrt(2.))<1e-14,
        "sum pointwise norms even for cancelling moments");
  double eta{};
  check(openmx_scf_nc_gate(&s,1,0,&eta)==OPENMX_NC_ZERO_SPIN,"small total moment");
  s={.05,1.,.5};
  check(openmx_scf_nc_gate(&s,1,0,&eta)==OPENMX_NC_PREDICT && eta==.05,"inclusive eta");
  check(openmx_scf_nc_gate(&s,1,1,&eta)==OPENMX_NC_REVERSED,"local reversal");
  check(openmx_scf_nc_gate(&s,0,0,&eta)==OPENMX_NC_UNSUPPORTED,"path constraint");
  s.transverse=std::nextafter(.05,1.);
  check(openmx_scf_nc_gate(&s,1,0,&eta)==OPENMX_NC_TRANSVERSE,"excessive tilt");
  s.z=.001;
  check(openmx_scf_nc_gate(&s,1,0,&eta)==OPENMX_NC_ZERO_SPIN,"strict z");
  check(openmx_scf_nc_integrate(0,1.,nullptr,nullptr,nullptr,nullptr,&s),"empty rank");
  check(openmx_scf_nc_gate(&s,1,0,&eta)==OPENMX_NC_INVALID && std::isnan(eta),"empty sum");
  const double inf=std::numeric_limits<double>::infinity();
  check(!openmx_scf_nc_integrate(1,.5,a,b,re,&inf,&s),"nonfinite grid");
  check(!openmx_scf_nc_integrate(1,.5,a,nullptr,re,im,&s),"missing density");
}
void columns() {
  constexpr double up[]{-5.,-4.,-3.,4.}, dn[]{-4.,0.,1.,2.};
  std::array<OpenMXNCColumn,8> c{};
  check(openmx_scf_nc_merge(4,2,8,up,dn,0.,c.data())==3,"include boundary doublet");
  check(c[0].spin==0 && c[0].column==0 && c[1].spin==0 && c[1].column==1 &&
        c[2].spin==1 && c[2].column==0,"stable tie and column labels");
  check(!openmx_scf_nc_merge(4,2,2,up,dn,0.,c.data()),"unsafe degeneracy");
  check(openmx_scf_nc_merge(4,4,4,up,dn,1e-10,c.data())==4 && c[3].spin==0,"unbalanced spins");
  check(openmx_scf_nc_merge(4,8,8,up,dn,1e-10,c.data())==8 && c.back().value==4.,"all");
  const double bad[]{3.,1.}, nan=std::numeric_limits<double>::quiet_NaN();
  check(!openmx_scf_nc_merge(2,1,1,bad,dn,0.,c.data()),"unordered energies");
  check(!openmx_scf_nc_merge(1,1,1,&nan,dn,0.,c.data()),"invalid energy");
  check(!openmx_scf_nc_merge(1,3,3,up,dn,0.,c.data()),"not enough states");
  std::vector<double> u(832), d(832);
  std::vector<OpenMXNCColumn> large(1075);
  for (int i=0;i<832;++i) {u[i]=i;d[i]=i+123.25;}
  check(openmx_scf_nc_merge(832,1075,1075,u.data(),d.data(),1e-12,large.data())==1075,
        "Fe64 dimensions");
  int nu=0,nd=0;
  for (auto x:large) check(x.column==(x.spin ? nd++ : nu++),"contiguous local ranks");
  check(nu==599 && nd==476,"unequal state counts");
  OpenMXNCBandTrial trial{};
  check(openmx_scf_nc_edges(&trial,1075,large.data()) && trial.counts[0]==nu &&
        trial.counts[1]==nd && trial.edge[0][0]==u[nu-2] && trial.edge[1][1]==d[nd-1],
        "each spin tail, without k weights");
  check(!openmx_scf_nc_edges(&trial,4,large.data()),"missing spin tail");
}
void recovery() {
  double data[4][2]={{1,2},{3,4},{5,6},{7,8}};
  double *view[4]={data[0],data[1],data[2],data[3]};
  auto *saved=openmx_scf_nc_backup(2,view);
  check(saved,"save the first real NC density");
  data[2][1]=std::numeric_limits<double>::quiet_NaN();
  data[0][0]=-10;
  check(!openmx_scf_nc_backup(2,view),"nonfinite backup");
  check(!openmx_scf_nc_rewind(saved,1,view) && data[0][0]==-10,"wrong grid");
  view[3]=nullptr;
  check(!openmx_scf_nc_rewind(saved,2,view) && data[0][0]==-10,"atomic restore");
  view[3]=data[3];
  check(openmx_scf_nc_rewind(saved,2,view) && data[0][0]==1 && data[2][1]==6,"owned backup");
  openmx_scf_nc_discard(saved);
  OpenMXNCProgress p{};
  auto step=[&](double r){return openmx_scf_nc_advance(&p,r,1.e-3,1,100);};
  check(!step(1.e-4) && !step(1.e-4),"at least three predictions");
  check(step(1.e-4)==OPENMX_NC_READY,"two consecutive small values");
  p={};
  check(!step(.001) && !step(.002) && !step(.005) && !step(.004) &&
        !step(.009) && step(.019)==OPENMX_NC_GROWTH,"two strict consecutive doublings");
  p={};
  for (int i=1;i<40;++i) check(!step(.1),"predictor budget");
  check(step(.1)==OPENMX_NC_ITERATION_LIMIT,"maximum forty");
  p={};
  check(openmx_scf_nc_advance(&p,.1,0.,1,2)==OPENMX_NC_ITERATION_LIMIT,"reserve two full solves");
  p={};
  check(openmx_scf_nc_advance(&p,.1,.002,1,100)==OPENMX_NC_OCCUPIED_TAIL,"tail");
  check(openmx_scf_nc_advance(&p,.1,0.,0,100)==OPENMX_NC_STATE_COUNT,"state count");
  check(step(-1.)==OPENMX_NC_INVALID && !p.steps,"discard unsafe predictor");
}
}
int main() {
  slab_signatures();
  moments();
  columns();
  recovery();
}
