#include <openmx/scf/charge.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using openmx::scf::ChargeExtrapolator;
using Pair = std::array<double,2>;
constexpr std::array<double,4> identity{1,0,0,1};

void require(bool ok)
{
  if (!ok) throw std::runtime_error("charge prediction mismatch");
}

void weights(std::span<const double> actual, double a, double b)
{
  require(actual.size()==2 && std::abs(actual[0]-a)<1.e-13 && std::abs(actual[1]-b)<1.e-13);
}

int diagonal(int n, double* a, double* w, void* user)
{
  require(n==2);
  a[0]=a[3]=1;
  a[1]=a[2]=0;
  w[0]=1;
  w[1]=user ? *static_cast<double*>(user) : 1.0;
  return 0;
}

void fit()
{
  ChargeExtrapolator fit;
  constexpr std::array<double,4> frames{0.6,-1.6,0.8,1.2};
  constexpr Pair current{0.75,0.5};
  bool called=false;
  auto solve=[](int n,double* a,double* w,void* data) {
    require(n==2 && std::abs(a[0]-2.92)<1.e-13 && std::abs(a[3]-2.08)<1.e-13);
    require(std::abs(a[1]+1.44)<1.e-13 && a[1]==a[2]);
    a[0]=a[3]=0.6;
    a[1]=0.8;
    a[2]=-0.8;
    w[0]=1;
    w[1]=4;
    *static_cast<bool*>(data)=true;
    return 0;
  };
  weights(fit.fit(frames,current,solve,&called),0.25,0.75);
  require(called);
  // A single frame never needs a solver.
  const auto first=fit.fit(current,current,nullptr);
  require(first.size()==1 && first[0]==1);
  weights(fit.latest(2),1,0);
  auto check_noise=[](int n,double* a,double* w,void*) {
    require(n==2 && a[0]==1.125 && a[1]==0.125 && a[2]==0.125 && a[3]==1.125);
    return diagonal(n,a,w,nullptr);
  };
  auto noise=[](double width) { require(width==1.e-16); return 0.125; };
  weights(fit.fit(identity,Pair{1.25,-0.25},check_noise,nullptr,noise),1.25,-0.25);
}

void safeguards()
{
  ChargeExtrapolator fit;
  for (auto value : {0.0, 1.e-16, -1.e-16})
    weights(fit.fit(identity,Pair{0.5,0.5*value},diagonal,&value),1,0);
  for (auto value : {1.e-15,-1.e-15})
    weights(fit.fit(identity,Pair{0.5,0.5*value},diagonal,&value),0.5,0.5);
  for (auto value : {std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}) {
    weights(fit.fit(identity,Pair{0.5,0.5},diagonal,&value),1,0);
    weights(fit.fit(identity,Pair{value,0.5},diagonal),1,0);
  }
  auto unreachable=[](int,double*,double*,void*) -> int {
    throw std::runtime_error("invalid Gram matrix reached solver");
  };
  auto overflow=identity;
  overflow[0]=std::numeric_limits<double>::max();
  weights(fit.fit(overflow,Pair{0,1},unreachable),1,0);
  auto invalid_vectors=[](int n,double* a,double* w,void* user) {
    diagonal(n,a,w,user);
    a[0]=std::numeric_limits<double>::quiet_NaN();
    return 0;
  };
  weights(fit.fit(identity,Pair{0.5,0.5},invalid_vectors),1,0);
  weights(fit.fit(identity,Pair{10,-9},diagonal),10,-9);
  weights(fit.fit(identity,Pair{10.01,-9.01},diagonal),1,0);
  weights(fit.fit(identity,Pair{0.49,0.508},diagonal),1,0);
  weights(fit.fit(identity,Pair{0.49,0.5095},diagonal),0.49,0.5095);
}

void errors()
{
  ChargeExtrapolator fit;
  const Pair current{0.375,0.625};
  int rejected=0;
  try { (void)fit.latest(0); } catch (const std::invalid_argument&) { ++rejected; }
  try { (void)fit.fit(identity,{},diagonal); } catch (const std::invalid_argument&) { ++rejected; }
  try { (void)fit.fit(std::span(identity).first(3),current,diagonal); }
  catch (const std::invalid_argument&) { ++rejected; }
  try { (void)fit.fit(identity,current,nullptr); } catch (const std::invalid_argument&) { ++rejected; }
  try { (void)fit.fit(identity,current,[](int,double*,double*,void*) { return 1; }); }
  catch (const std::runtime_error&) { ++rejected; }
  require(rejected==5);
  weights(fit.fit(identity,current,diagonal),0.375,0.625);
}
}

int main(int argc,char** argv)
{
  try {
    if (argc!=2) return 2;
    const std::string_view which=argv[1];
    if (which=="fit") fit();
    else if (which=="safeguards") safeguards();
    else if (which=="errors") errors();
    else return 2;
    return 0;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
