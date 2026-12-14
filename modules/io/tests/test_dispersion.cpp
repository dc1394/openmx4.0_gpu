#include <openmx/io/dispersion.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr char path[]="io-test-dispersion.dat";
constexpr char log_path[]="io-test-dispersion.log";

void require(bool value,const char* message) {
  if (!value) throw std::runtime_error(message);
}

struct Result {
  int status=0;
  int errors=0;
  std::string messages;
  OpenMXIoDispersion settings{};
};

Result parse(const std::string& text,int pbe_defaults=0) {
  std::ofstream(path)<<text;
  std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>
      files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  require(files && openmx_io_open(files.get(),path)==1,"test input not readable");
  Result r;
  FILE* log=std::fopen(log_path,"w");
  require(log,"message log not writable");
  // Start from garbage: every field must be written.
  std::memset(&r.settings,0x5a,sizeof(r.settings));
  r.status=openmx_io_read_dispersion(files.get(),pbe_defaults,&r.settings,log);
  std::fclose(log);
  r.errors=openmx_io_error_count(files.get());
  std::ifstream in(log_path);
  r.messages.assign(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());
  return r;
}

bool zero_beyond_switches(const OpenMXIoDispersion& d) {
  return !d.unit && !d.cutoff && !d.d2_damping && !d.d2_scale6 && !d.directions[0] &&
         !d.directions[1] && !d.directions[2] && !d.d3_damping && !d.s6 && !d.s8 && !d.sr6 &&
         !d.a1 && !d.a2 && !d.cn_cutoff;
}

void disabled() {
  auto r=parse("version.dftD 3\nDFTD.rcut_dftD 30\nDFTD.IntDirection 1 0 1\nDFTD3.damp BJ\n");
  require(r.status==1 && r.messages.empty() && !r.errors,"disabled settings rejected");
  require(!r.settings.enabled && r.settings.version==3,"switches not read");
  require(zero_beyond_switches(r.settings),"settings read although the correction is off");
  r=parse("");
  require(r.status==1 && !r.settings.enabled && r.settings.version==2 &&
          zero_beyond_switches(r.settings),"empty input");
}

void defaults() {
  // DFT-D2 with the defaults of functionals other than GGA-PBE.
  auto r=parse("scf.dftD on\n");
  require(r.status==1 && !r.errors && r.messages.empty(),"D2 defaults rejected");
  auto d=r.settings;
  require(d.enabled==1 && d.version==2 && d.unit==1,"switches or unit");
  require(d.cutoff==100.0 && d.d2_damping==20.0 && d.d2_scale6==0.75,"D2 parameters");
  require(d.directions[0]==1 && d.directions[1]==1 && d.directions[2]==1,"directions");
  require(d.d3_damping==1 && !d.s6 && d.s8==0.5 && d.sr6==1.0 && d.a1==0.5 && d.a2==5.0 &&
          d.cn_cutoff==40.0,"D3 parameters of a D2 calculation");

  // DFT-D3 with the GGA-PBE defaults of both damping functions.
  r=parse("scf.dftD on\nversion.dftD 3\n",1);
  d=r.settings;
  require(r.status==1 && d.version==3 && d.d3_damping==1 && d.s6==1.0 && d.s8==0.722 &&
          d.sr6==1.217 && d.a1==0.4289 && d.a2==4.4407,"PBE zero damping");
  require(d.d2_scale6==0.75 && d.cn_cutoff==40.0,"PBE D3 shared values");
  r=parse("scf.dftD on\nversion.dftD 3\nDFTD3.damp bj\n",1);
  d=r.settings;
  require(r.status==1 && d.d3_damping==2 && d.s8==0.7875 && d.sr6==1.217,"PBE BJ damping");
  r=parse("scf.dftD on\nversion.dftD 3\nDFTD3.damp BJ\n");
  d=r.settings;
  require(r.status==1 && d.d3_damping==2 && d.s6==1.0 && d.s8==0.5 && d.sr6==1.0 &&
          d.a1==0.5 && d.a2==5.0,"other functionals ignore the damping in the defaults");
}

void values() {
  auto r=parse("scf.dftD on\nversion.dftD 3\nDFTD.Unit Ang\nDFTD.rcut_dftD 50\nDFTD.d 23\n"
               "DFTD.scale6 0.8\nDFTD.IntDirection 1 0 1\nDFTD3.damp ZERO\nDFTD.scale8 0.9\n"
               "DFTD.sr6 1.1\nDFTD.a1 0.3\nDFTD.a2 4.0\nDFTD.cncut_dftD 20\n",1);
  require(r.status==1 && !r.errors && r.messages.empty(),"valid settings rejected");
  const auto& d=r.settings;
  // The lengths are divided by BohrR as the original reader did.
  const double bohr=0.529177249;
  require(d.unit==0 && d.cutoff==50.0/bohr && d.cn_cutoff==20.0/bohr,"Angstrom lengths");
  require(d.d2_damping==23.0 && d.d2_scale6==0.8 && d.s6==0.8,"DFTD.scale6 feeds D2 and D3");
  require(d.directions[0]==1 && !d.directions[1] && d.directions[2]==1,"directions");
  require(d.d3_damping==1 && d.s8==0.9 && d.sr6==1.1 && d.a1==0.3 && d.a2==4.0,"D3 parameters");
  r=parse("scf.dftD on\nDFTD.Unit au\nDFTD.rcut_dftD 50\nDFTD.cncut_dftD 20\nDFTD.scale6 0.6\n");
  require(r.status==1 && r.settings.unit==1 && r.settings.cutoff==50.0 &&
          r.settings.cn_cutoff==20.0 && r.settings.d2_scale6==0.6 && !r.settings.s6,
          "Bohr lengths or D2 scale");
}

void invalid() {
  for (const char* text : {"version.dftD 1\n","scf.dftD on\nversion.dftD 4\n"}) {
    const auto r=parse(text);
    require(r.status==0 && r.messages=="version.dftD should be 2 or 3.\n",text);
    require(zero_beyond_switches(r.settings),"rejected settings not written");
  }
  // A malformed value is recorded by the keyword files, not reported here.
  auto r=parse("scf.dftD on\nDFTD.rcut_dftD far\nDFTD.Unit nm\nDFTD3.damp none\n");
  // Unknown spellings fall back to the first choice: AU and zero damping.
  require(r.status==1 && r.errors==3 && r.settings.unit==1 && r.settings.cutoff==100.0 &&
          r.settings.d3_damping==1 && r.messages.empty(),"malformed values");
  OpenMXIoDispersion d{};
  r=parse("");
  require(!openmx_io_read_dispersion(nullptr,0,&d,nullptr),"null stack");
}
}

int main() {
  int status=0;
  try {
    disabled();
    defaults();
    values();
    invalid();
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    status=1;
  }
  std::remove(path);
  std::remove(log_path);
  return status;
}
