#include <openmx/scf/poles.hpp>
#include <openmx/scf/chemical.h>
#include <openmx/scf/mixing.hpp>
#include <openmx/scf/gram.hpp>
#include <vector>

#include <climits>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
void check(bool ok, const char* why)
{
  if (!ok) throw std::runtime_error(why);
}
void close(double actual, double expected)
{
  if (!(std::abs(actual-expected) <= 5e-13 * (1 + std::abs(expected)))) {
    std::cerr.precision(17);
    std::cerr << actual << " vs " << expected << '\n';
    throw std::runtime_error("numerical mismatch");
  }
}

// Verify every matrix entry. Supply only the spectral components needed
// by the expansion, with synthetic, distinct residues to expose stride errors.
int spectrum(int n, double* a, double* b, double* w, double* work, void* user)
{
  check(n == 6 && user && work, "service contract");
  ++*static_cast<int*>(user);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      check(a[n*j+i] == (std::abs(i-j)==1 ? -0.5 : 0), "tridiagonal A");
      check(b[n*j+i] == (i==j ? 2*i+1 : 0), "diagonal metric B");
    }
  }
  work[3*n-1] = 1;
  for (int i = 0; i < 3; ++i) {
    w[i] = -1.0/(2*i+2);
    a[n*i] = 0.25*(i+1);
  }
  return 0;
}

void contours()
{
  using openmx::scf::PoleExpansion;
  int calls = 0;
  PoleExpansion fractions(OPENMX_SCF_FERMI,3,0,spectrum,&calls);
  const auto poles = fractions.density();
  check(poles.size()==3 && fractions.energy().empty(), "bare contour size");
  double sum = 0;
  for (int i=0; i<3; ++i) {
    close(poles[i].z.i,2*i+2);
    close(poles[i].residue.r,-std::pow(i+1,4)/16.0);
    check(poles[i].method == OPENMX_SCF_THERMAL, "thermal method");
    sum += poles[i].residue.r;
  }
  PoleExpansion cluster(OPENMX_SCF_CLUSTER2,3,2,spectrum,&calls);
  check(cluster.density().size()==4 && cluster.energy().size()==5, "Cluster2 sizes");
  const auto moment = openmx_scf_point(cluster.density().back(),10,8,0);
  close(moment.alpha.i,1e10);
  close(moment.weight.i,5e9);
  const auto energy = cluster.energy();
  close(energy[3].z.i,1e14);
  close(energy[3].residue.r,5e27/9999999);
  close(energy[3].residue.i,1e21*sum/9999999);
  close(energy[4].z.i,1e7);
  close(energy[4].residue.r,-5e20/9999999);
  close(energy[4].residue.i,-1e7*sum/9999999);
  const auto p = openmx_scf_point(energy[1],-0.25,8,1);
  close(p.alpha.r,-0.25); close(p.alpha.i,0.5);
  close(p.weight.r,-0.0625); close(p.weight.i,0.125);
  PoleExpansion egac(OPENMX_SCF_EGAC,3,0,spectrum,&calls);
  PoleExpansion ac(OPENMX_SCF_EGAC_AC,3,0,spectrum,&calls);
  check(egac.density().size()==4 && ac.density().size()==9 && ac.energy().empty(),"EGAC sizes");
  close(ac.density()[0].residue.r,-10748.24303405573);
  close(ac.density()[5].z.i,13.35176877775662);
  close(ac.density()[6].z.i,poles[1].z.i);
  close(ac.density()[7].residue.r,poles[2].residue.r);
  close(ac.density().back().residue.i,5e17);
  check(calls==4 && ac.density().back().method == OPENMX_SCF_MOMENT,"one solve per construction");
}

void errors()
{
  char error[48];
  int calls = 0;
  for (int n : {-1,0,30000,INT_MAX}) {
    check(!openmx_scf_poles_create(OPENMX_SCF_FERMI,n,0,spectrum,&calls,error,sizeof(error))
          && *error && !calls, "invalid order reached service");
  }
  check(!openmx_scf_poles_create(OPENMX_SCF_CLUSTER2,3,0,spectrum,&calls,error,sizeof(error))
        && !calls, "invalid beta reached service");
  auto invalid = [](int,double*,double*,double*,double*,void*) { return 0; };
  check(!openmx_scf_poles_create(OPENMX_SCF_FERMI,2,0,invalid,nullptr,error,sizeof(error))
        && *error,"invalid spectrum accepted");
  auto throwing = [](int,double*,double*,double*,double*,void*) -> int { throw 3; };
  error[0] = 'x';
  check(!openmx_scf_poles_create(OPENMX_SCF_FERMI,2,0,throwing,nullptr,error,1)
        && !*error, "exception escaped C boundary");
}

void jobs()
{
  OpenMXScfJobs jobs{};
  for (int atoms : {1,3,7}) for (int spins : {1,2}) for (int poles : {2,81,86}) {
    const int total = atoms*spins*poles;
    for (int ranks : {1,2,5,17,total,total+3}) {
      int cursor = 0;
      for (int rank = 0; rank < ranks; ++rank) {
        check(openmx_scf_jobs_init(&jobs,atoms,spins,poles,ranks,rank),"layout init");
        check(jobs.first==cursor && jobs.count==total/ranks+(rank<total%ranks),"legacy partition");
        for (int j=0; j<jobs.count; ++j,++cursor) {
          int indices[4]{-1};
          openmx_scf_job_indices(jobs,cursor,indices);
          check(indices[0]==-1 && indices[1]==1+cursor/(spins*poles) &&
                indices[2]==cursor/poles%spins && indices[3]==cursor%poles, "atom/spin/pole ordering");
          check(openmx_scf_job_id(jobs,indices[1],indices[2],indices[3])==cursor,"job inverse");
          check(openmx_scf_job_owner(jobs,cursor)==rank,"owner inverse");
        }
      }
      check(cursor==total, "job coverage");
    }
  }
  check(openmx_scf_jobs_init(&jobs,INT_MAX,1,1,1,0) &&
        openmx_scf_job_owner(jobs,INT_MAX-1)==0,"largest layout");
  check(!openmx_scf_jobs_init(&jobs,INT_MAX,2,2,1,0) && jobs.total==INT_MAX &&
        !openmx_scf_jobs_init(&jobs,2,2,2,3,3),"overflow or invalid rank");
}

void chemical()
{
  // 147c253a Cluster_DFT_ON2.c and EGAC_DFT.c Find_Trial_ChemP_by_Muller,
  // GCC -O2, including bracketed and unbracketed trials and the 4th SCF fit.
  struct Trial { int scf, trial; double mu, y, next; };
  constexpr Trial trials[]{
    {1,1,-0.11,-0.04,-0.09}, {1,2,-0.09,0.01,-0.094},
    {1,3,-0.094,-0.002,-0.093309529880284944},
    {1,4,-0.09321,0.0001,-0.093246516981188118},
    {1,5,-0.09322,0.000011,-0.093221248583178165},
    {2,1,-0.12,0.003,-0.12309}, {2,2,-0.12309,0.002,-0.12927},
    {2,3,-0.12927,0.001,-0.12419982264239293},
    {2,4,-0.1389,0.0001,-0.13997},
    {3,1,-0.131,-0.009,-0.12281}, {3,2,-0.12281,-0.0008,-0.1220109756097561},
    {4,1,-0.122,0.0031,-0.1279898292884542}};
  OpenMXScfMuHistory h{}, other{};
  for (const auto& t : trials) {
    close(openmx_scf_mu_next(&h,t.scf,t.trial,t.mu,t.y),t.next);
    openmx_scf_mu_seed(&other,1,0.1,0.01);
    close(openmx_scf_mu_next(&other,1,2,1.01,-0.1),1.005);
  }
  close(other.responses[0].step,0.01);
  openmx_scf_mu_seed(&h,0.1,0.1,0);
  close(openmx_scf_mu_next(&h,1,2,0.1,0.1),0.08);
  close(openmx_scf_mu_next(&h,1,3,0.1,0.1),0.08);
}
void gram()
{
  using namespace openmx::scf;
  ResidualGram cache;
  auto step = [&](int iteration, int n, bool fast, bool expect_row,
                  int spins=3, int points=5, int slots=7) {
    std::vector<double> re(slots*spins*points), im(re.size()), matrix(slots*slots,-1);
    for (int spin=0; spin<spins; ++spin)
      for (int j=0; j<slots; ++j)
        for (int k=0; k<points; ++k) {
          const auto offset=(spin*slots+j)*points+k;
          re[offset]=100*spin+7*(iteration-j)+k;
          im[offset]=2*spin-3*(iteration-j)+5*k;
        }
    int products=0,reductions=0;
    auto product = [&](bool row,int rows,int cols,const double* x,double* dest) {
      check(row==expect_row && rows==points && cols==n+1 && rows>0,"wrong residual product");
      ++products;
      for (int j=0; j<(row ? 1 : cols); ++j)
        for (int i=0; i<cols; ++i)
          for (int k=0; k<points; ++k)
            dest[j*cols+i]+=x[i*points+k]*x[(row ? 1 : j)*points+k];
    };
    auto sum = [&](const double* local,double* global,int count) {
      check(count==(expect_row ? n+1 : (n+1)*(n+1)),"incorrect Gram reduction size");
      ++reductions;
      for (int i=0; i<count; ++i) global[i]=local[i]*2+7;
    };
    cache.compute({std::size_t(slots),std::size_t(spins),std::size_t(points),re,im},
                  iteration,n,fast,matrix,product,sum);
    check(products==(points ? 2*spins : 0) && reductions==1,"missing Gram operation");
    for (int i=0; i<slots; ++i)
      for (int j=0; j<slots; ++j) {
        double expected=-1;
        if (i<n && j<n) {
          expected=7;
          for (int spin=0; spin<spins; ++spin)
            for (int k=0; k<points; ++k) {
              const auto a=(spin*slots+i+1)*points+k;
              const auto b=(spin*slots+j+1)*points+k;
              expected+=2*(re[a]*re[b]+im[a]*im[b]);
            }
        }
        check(matrix[i*slots+j]==expected,"wrong Gram entry or overwritten padding");
      }
  };

  step(3,2,true,false);
  step(4,3,true,true);
  step(5,3,true,true);
  step(7,3,true,false);   // gap
  step(4,3,true,false);   // rewind
  step(5,5,true,false);   // missing history
  step(6,4,true,false);   // shrinking subspace
  step(7,4,false,false);  // explicit full path
  step(8,4,true,false);
  step(9,4,true,false,2);
  step(10,4,true,false,2,4);
  step(11,4,true,false,2,4,8);
  step(12,5,true,true,2,4,8);
  step(13,4,true,false,1,0);
  step(14,4,true,true,1,0);

  std::vector<double> x(5), out(25,-1);
  const auto unexpected=[](auto...){throw std::runtime_error("product before shape validation");};
  for (const auto& invalid : {ResidualColumns{5,1,2,x,x},ResidualColumns{5,0,1,x,x},
                              ResidualColumns{50000,1,0,{},{}},ResidualColumns{2,1,1,x,x}}) {
    bool rejected=false;
    try { cache.compute(invalid,3,2,true,out,unexpected,unexpected); }
    catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"invalid Gram shape accepted");
  }
}

void mixing()
{
  using namespace openmx::scf;
  constexpr MixingLayout expected[]={
    {3,1,0},{9,1,10},{9,1,10},{3,3,0},
    {3,9,0},{3,1,10},{9,1,10},{3,9,0}
  };
  for (int method=0; method<8; ++method) {
    const auto layout=mixing_layout(static_cast<MixingMethod>(method),7,5,1);
    check(layout.density==expected[method].density && layout.reciprocal==expected[method].reciprocal &&
          layout.hamiltonian==expected[method].hamiltonian,"incorrect mixing history extent");
  }
  const auto rejected=[](MixingMethod method,int depth,int start,int interval) {
    try { (void)mixing_layout(method,depth,start,interval); }
    catch (const std::invalid_argument&) { return true; }
    return false;
  };
  check(rejected(MixingMethod::diis_v,5,INT_MIN,1),"negative start can overflow the step offset");
  check(rejected(MixingMethod::diis,5,3,1),"invalid DIIS start");
  check(rejected(MixingMethod::adiis,0,5,1),"empty ADIIS subspace");
  check(rejected(MixingMethod::diis_h,INT_MAX,5,1),"overflow in extra Hamiltonian slots");
  check(rejected(MixingMethod::gr_pulay,50000,5,1),"GR-Pulay pair count overflow");
  check(rejected(static_cast<MixingMethod>(8),5,5,1),"unknown method accepted");
  for (auto method:{MixingMethod::diis_v,MixingMethod::diis_k}) {
    check(rejected(method,5,5,0),"zero Pulay interval");
    check(rejected(method,50000,5,1),"oversized reciprocal Gram matrix");
    check(mixing_layout(method,1,5,2).reciprocal==3,"minimum reciprocal history");
  }
  check(mixing_layout(MixingMethod::kerker,0,0,0).reciprocal==3,"unused parameters affected Kerker");
  check(restart_pulay_start(6,6,2,10,0.009)==3,"early Pulay start");
  check(restart_pulay_start(8,6,2,10,0.009)==8,"keyword override was lost");
  check(restart_pulay_start(6,6,2,10,0.01)==6,"norm threshold is strict");
  check(restart_pulay_start(6,6,2,6,0)==6,"start at SCF limit");
  check(restart_pulay_start(6,6,6,10,0)==6,"already started");
}
}  // namespace

int main(int argc, char** argv)
{
  try {
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name=="contours") contours();
    else if (name=="solver-errors") errors();
    else if (name=="jobs") jobs();
    else if (name=="chemical") chemical();
    else if (name=="mixing") mixing();
    else if (name=="gram") gram();
    else return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
