#include <openmx/io/nc_initialization.h>
#include <openmx/io/atoms.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace openmx::io;

namespace {
struct Temp {
  fs::path dir="nc-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  Temp() { if (!fs::create_directory(dir)) throw std::runtime_error("cannot create scratch directory"); }
  ~Temp() { std::error_code ec; fs::remove_all(dir,ec); }
};
void check(bool success,const char* why) { if (!success) throw std::runtime_error(why); }
std::string text(const fs::path& p) {
  std::ifstream in(p);
  return std::string(std::istreambuf_iterator<char>(in),{});
}
} // namespace

int main() try {
  Temp tmp;
  const auto input=(tmp.dir/"user.dat").string();
  const auto data = "System.CurrrentDirectory "+tmp.dir.string()+R"(
System.Name target
scf.SpinPolarization nc
scf.SpinOrbit.Coupling on
scf.EigenvalueSolver Band
scf.XcType GGA-PBE
scf.fp32.enable off
scf.gemmul8.enable off
scf.Kgrid 17 17 17
scf.maxIter 200
scf.Mixing.EveryPulay 2
scf.criterion 1e-10
scf.Adaptive off
scf.Adaptive.ChargeScreening off
scf.restart alloff
Atoms.Number 3
<Atoms.SpeciesAndCoordinates
1 Fe 0 0 0 8 6 0 0 0 0 0 off
2 Fe 1 0 0 6 8 180 132 0 0 0 off
3 Pt 0 0 1 8 8 90 0 0 0 0 off
Atoms.SpeciesAndCoordinates>
)";
  const std::string staged = data+"SCF.NCINITIALIZATION staged # test\n";
  OpenMXNCPlan plan{};
  auto run=[&](const std::string& contents) {
    std::ofstream(input)<<contents;
    const int status=openmx_io_nc_prepare(input.c_str(),&plan);
    check(text(input)==contents,"source changed");
    return status;
  };
  check(!run(data) && !*plan.message,"default direct");
  check(run(data+"scf.NCInitialization invalid\n")==-1,"invalid selector");
  const auto projected=data+"scf.NCInitialization projected\n";
  check(!run(projected) && *plan.message,"projection requires RMM-DIISK");
  const auto complete=projected+"scf.Mixing.Type rmm-diisk\n";
  check(run(complete)==2 && !*plan.collinear && !*plan.noncollinear,"projection creates no input files");
  check(!run(complete+"scf.Mixing.Control.Temp on\n"),"variable temperature");
  check(!run(complete+"scf.NCInitialization.Transfer memory\n"),"mixed stages");
  check(run(staged)==1 && !plan.memory && !plan.density_only,"file plan");
  const auto first=plan;
  const auto pre=text(plan.collinear),nc=text(plan.noncollinear);
  check(pre.find("scf.criterion 1e-6\n")!=pre.npos && pre.find("scf.restart off\n")!=pre.npos &&
        pre.find("scf.mixing.everypulay 1\n")!=pre.npos &&
        pre.find("scf.adaptive.chargescreening on\n")!=pre.npos,"pre overrides");
  KeywordFile col(plan.collinear);
  auto atoms=read_atom_definitions(col,3,false);
  check(atoms && atoms->at(1).fields==7 && atoms->at(1).spin[0]==8,"axis transformation");
  check(nc.find("scf.restart c2n\n")!=nc.npos &&
        nc.find("scf.restart.filename ncpre_")!=nc.npos && nc.find("target")!=nc.npos &&
        nc.find("scf.Adaptive.ChargeScreening")==nc.npos &&
        nc.find("scf.Mixing.EveryPulay 2")!=nc.npos && nc.find("NCINITIALIZATION")==nc.npos,"NC overrides");
  check(run(staged+"scf.NCInitialization.Transfer memory\nscf.NCInitialization.DensityOnly on\n"
                   "scf.NCInitialization.PreKgrid 9 9 9\n")==1 &&
        plan.memory && plan.density_only && plan.generation!=first.generation,"fresh generation");
  check(text(plan.collinear).find("scf.kgrid 9 9 9")!=nc.npos &&
        text(plan.noncollinear).find("scf.Kgrid 17 17 17")!=nc.npos &&
        text(plan.noncollinear).find("scf.restart.filename")==nc.npos &&
        text(plan.noncollinear).find("scf.restart alloff")!=nc.npos,"memory and coarse pre");
  check(run(staged+"scf.NCInitialization.PreKgrid 19 9 9\n")==-1,"invalid coarse grid");
  for (auto extra : {"scf.Hubbard.U on","MD.Type Opt","scf.Generalized.Bloch on",
                     "scf.restart.filename external","scf.Constraint.NC.Spin on",
                     "scf.NC.Zeeman.Spin on","scf.stress.tensor on","scf.restart on"})
    check(!run(staged+extra+"\n") && *plan.message && !*plan.collinear,"unsupported direct");
  for (const auto& change : {std::pair{"GGA-PBE","PBE0"},{"Band","Cluster"},{"6 8 180","6 8 0"},
                           {"8 6 0","8 6 45"},{"fp32.enable off","fp32.enable on"},
                           {"restart alloff","restart c2n"}}) {
    std::string s=staged;
    s.replace(s.find(change.first),std::string(change.first).size(),change.second);
    check(!run(s) && *plan.message && !*plan.collinear,"ineligible direct");
  }
  return 0;
} catch (const std::exception& ex) {
  std::cerr<<ex.what()<<'\n';
  return 1;
}
