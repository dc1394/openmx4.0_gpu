#include <openmx/io/nc_initialization.h>
#include <openmx/io/atoms.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
using openmx::io::KeywordFile;
using openmx::io::Lookup;
using std::string;
namespace fs = std::filesystem;

string lower(string value) {
  for (char& c : value) if (c>='A' && c<='Z') c += 'a'-'A';
  return value;
}

template<std::size_t N>
void copy(char (&dest)[N], const string& value) {
  if (value.size() >= N) throw std::runtime_error("NC input path too long");
  std::snprintf(dest,N,"%s",value.c_str());
}

using Overrides = std::map<string,string>;

void save(const string& path, const std::vector<string>& lines, const Overrides& changes,
          const string& atoms) {
  std::ofstream out;
  out.exceptions(std::ios_base::failbit | std::ios_base::badbit);
  out.open(path);
  bool in_atoms = false;
  for (const auto& line : lines) {
    std::istringstream row(line);
    string key;
    row >> key;
    key = lower(key);
    if (!atoms.empty()) {
      if (key == "<atoms.speciesandcoordinates") {
        in_atoms = true;
        out << "<Atoms.SpeciesAndCoordinates\n" << atoms;
        continue;
      }
      if (key == "atoms.speciesandcoordinates>") in_atoms = false;
      if (in_atoms) continue;
    }
    if (changes.contains(key) || (key.starts_with("scf.ncinitialization") &&
        key!="scf.ncinitialization.trace") ||
        key.starts_with("scf.adaptive.") || key.starts_with("scf.restart.")) continue;
    out << line << '\n';
  }
  for (const auto& [k,v] : changes) out << k << ' ' << v << '\n';
  out.close();
}

int prepare(const char* path, OpenMXNCPlan& plan) {
  auto opt = KeywordFile::try_open(path);
  if (!opt) return 0; // The application's normal readfile issues the diagnostic.
  auto& file = *opt;
  auto value = [&](const char* key, const char* fallback="") {
    string s;
    if (file.string(key,s,fallback)==Lookup::invalid) throw std::runtime_error(key);
    return s;
  };
  const string mode = lower(value("scf.NCInitialization","off"));
  if (mode=="off") return 0;
  auto direct = [&](const string& reason) {
    copy(plan.message,reason);
    return 0;
  };
  const bool projected=mode=="projected";
  if (!projected && mode!="staged") throw std::runtime_error("expected off, staged or projected");
  const string transport = lower(value("scf.NCInitialization.Transfer","file"));
  if (transport!="file" && transport!="memory") throw std::runtime_error("expected file or memory");
  plan.memory = transport=="memory";
  file.logical("scf.NCInitialization.DensityOnly",plan.density_only,0);
  if (file.error_count()) throw std::runtime_error("invalid DensityOnly");
  if (lower(value("scf.SpinPolarization"))!="nc") return direct("requires noncollinear spin");
  if (lower(value("scf.XcType"))!="gga-pbe") return direct("requires GGA-PBE");
  if (lower(value("scf.EigenvalueSolver"))!="band" || lower(value("MD.Type","nomd"))!="nomd")
    return direct("requires a fixed periodic Band calculation");
  const string restart = lower(value("scf.restart","off"));
  if ((restart!="alloff" && restart!="off") || file.find("scf.restart.filename"))
    return direct("external restart requested");
  if (lower(value("scf.Adaptive","off"))!="off") return direct("requires scf.Adaptive off for NC");
  if (lower(value("orbitalOpt.Method","off"))!="off") return direct("orbital optimization requested");
  if (lower(value("scf.Constraint.NC.Spin","off"))!="off" || file.find("Spin.Spiral.Vector"))
    return direct("spin constraint or spiral");
  for (const char* key : {"scf.fp32.enable","scf.gemmul8.enable","scf.Hubbard.U",
                          "scf.Generalized.Bloch","scf.NC.Zeeman.Spin","scf.NC.Zeeman.Orbital",
                          "scf.stress.tensor","MD.restart"}) {
    int flag = 0;
    if (file.logical(key,flag,KeywordFile::matches(key,"scf.fp32.enable") ||
                            KeywordFile::matches(key,"scf.gemmul8.enable"))==Lookup::invalid || flag)
      return direct(string("requires off for ")+key);
  }
  int count=0;
  file.integer("Atoms.Number",count,0);
  const auto atoms = openmx::io::read_atom_definitions(file,count,true);
  if (!atoms || count<=0) return direct("invalid atom block");
  std::ostringstream converted;
  converted << std::setprecision(std::numeric_limits<double>::max_digits10);
  bool magnetic = false;
  int index = 0;
  for (const auto& atom : *atoms) {
    if (atom.index!=++index || atom.fields<9 || atom.constraint ||
        (atom.fields>=13 && lower(atom.orbital_polarization)!="off"))
      return direct("missing spin angles, constraint or orbital polarization");
    const double magnetization = atom.spin[0]-atom.spin[1];
    const double angle = std::remainder(atom.spin_angle[0],360.);
    if (!std::isfinite(magnetization) || !std::isfinite(angle) || !std::isfinite(atom.spin_angle[1]) ||
        (magnetization>0 && std::abs(angle)>1e-10) ||
        (magnetization<0 && std::abs(std::abs(angle)-180.)>1e-10))
      return direct("initial magnetizations are not all along +z");
    magnetic |= magnetization!=0;
    converted << index << ' ' << atom.species;
    for (double x : atom.position) converted << ' ' << x;
    const int up = magnetization<0;
    converted << ' ' << atom.spin[up] << ' ' << atom.spin[1-up] << '\n';
  }
  if (!magnetic) return direct("zero initial magnetization");

  std::vector<string> lines;
  std::set<string> seen;
  std::ifstream input(path);
  string line;
  while (std::getline(input,line)) {
    std::istringstream row(line);
    string key;
    row >> key;
    key=lower(key);
    if ((key.starts_with("scf.") || key.starts_with("system.") || key.starts_with("md.") ||
         key=="<atoms.speciesandcoordinates" || key=="atoms.number") && !seen.insert(key).second)
      return direct("duplicate input keyword");
    lines.push_back(line);
  }
  if (!input.eof()) throw std::runtime_error("failed to copy input");
  if (projected) {
    int soc=0,control=0;
    file.logical("scf.SpinOrbit.Coupling",soc,0);
    file.logical("scf.Mixing.Control.Temp",control,0);
    if (file.error_count()) throw std::runtime_error("invalid projected SCF settings");
    if (!soc || restart!="alloff" || control || lower(value("scf.Mixing.Type"))!="rmm-diisk")
      return direct("projected requires SOC, restart alloff, fixed temperature and RMM-DIISK");
    if (plan.memory || plan.density_only || file.find("scf.NCInitialization.PreKgrid"))
      return direct("staging options cannot be combined with projection");
    return 2;
  }
  Overrides pre{{"scf.spinpolarization","on"},{"scf.spinorbit.coupling","off"},
    {"scf.restart",plan.memory?"alloff":"off"},{"scf.stress.tensor","off"},
    {"scf.criterion","1e-6"},{"scf.mixing.type","rmm-diisk"},{"scf.mixing.history","12"},
    {"scf.mixing.startpulay","5"},{"scf.mixing.everypulay","1"},
    {"scf.init.mixing.weight","0.10"},{"scf.min.mixing.weight","0.001"},{"scf.max.mixing.weight","0.40"},
    {"scf.adaptive","mixing"},{"scf.adaptive.chargescreening","on"},{"scf.adaptive.width","none"}};
  int max_iter=360;
  file.integer("scf.maxIter",max_iter,360);
  if (max_iter<1 || file.error_count()) throw std::runtime_error("invalid iteration limit");
  pre["scf.maxiter"]=std::to_string(std::min(max_iter,360));
  std::array<int,3> coarse{}, full{}, empty{};
  if (file.integers("scf.NCInitialization.PreKgrid",coarse,empty)!=Lookup::missing) {
    file.integers("scf.Kgrid",full,empty);
    for (int i=0;i<3;i++) if (file.error_count() || coarse[i]<=0 || coarse[i]>full[i])
      throw std::runtime_error("invalid pre-stage k grid");
    pre["scf.kgrid"]=std::to_string(coarse[0])+" "+std::to_string(coarse[1])+" "+std::to_string(coarse[2]);
  }

  string dir = value("System.CurrentDirectory","./");
  if (dir=="./") dir = value("System.CurrrentDirectory","./");
  if (dir.size()>360) throw std::runtime_error("output directory too long");
  // Reserve a new checkpoint namespace before writing either input. A
  // previous job's marker must never make an unsuccessful stage usable.
  plan.generation = std::chrono::system_clock::now().time_since_epoch().count();
  string name;
  fs::path dest;
  do {
    name = "ncpre_"+std::to_string(++plan.generation);
    dest = fs::path(dir)/(name+"_rst");
  } while (!fs::create_directory(dest));
  copy(plan.collinear,(dest/"collinear.dat").string());
  copy(plan.noncollinear,(dest/"noncollinear.dat").string());
  pre["system.name"]=name;
  Overrides nc{{"scf.adaptive","off"},{"scf.restart",plan.memory?"alloff":"c2n"},
               {"scf.restart.spin.angle.theta","0"},{"scf.restart.spin.angle.phi","0"}};
  if (!plan.memory) nc["scf.restart.filename"]=name;
  save(plan.collinear,lines,pre,converted.str());
  save(plan.noncollinear,lines,nc,{});
  return 1;
}
} // namespace

extern "C" int openmx_io_nc_prepare(const char* path, OpenMXNCPlan* plan) {
  if (!path || !plan) return -1;
  *plan = {};
  try {
    return prepare(path,*plan);
  } catch (const std::exception& e) {
    std::snprintf(plan->message,sizeof(plan->message),"%s",e.what());
  } catch (...) {
    std::snprintf(plan->message,sizeof(plan->message),"failed to prepare NC input");
  }
  return -1;
}
