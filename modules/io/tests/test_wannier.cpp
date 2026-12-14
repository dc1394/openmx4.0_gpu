#include <openmx/io/wannier.h>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr char path[]="io-test-wannier.dat";
constexpr char log_path[]="io-test-wannier.log";

void require(bool value,const char* message) {
  if (!value) throw std::runtime_error(message);
}

struct Result {
  int status=0;
  int errors=0;
  std::string messages;
  OpenMXIoWannier settings{};
};

Result parse(const std::string& text,int band_dispersion=0) {
  std::ofstream(path)<<text;
  std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>
      files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  require(files && openmx_io_open(files.get(),path)==1,"test input not readable");
  Result r;
  FILE* log=std::fopen(log_path,"w");
  require(log,"message log not writable");
  r.status=openmx_io_read_wannier(files.get(),band_dispersion,&r.settings,log);
  std::fclose(log);
  r.errors=openmx_io_error_count(files.get());
  std::ifstream in(log_path);
  r.messages.assign(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());
  return r;
}

const std::string enabled="Wannier.Func.Calc on\nWannier.Func.Num 8\n";

void disabled() {
  auto r=parse("Wannier90.fileout on\nWannier.Func.Num 8\nWannier.Kgrid 9 9 9\n");
  require(r.status==1 && r.messages.empty() && !r.errors,"disabled settings rejected");
  require(!r.settings.enabled && r.settings.wannier90_fileout==1,"switches not read");
  require(!r.settings.function_count && !r.settings.kgrid[0] && !r.settings.max_shells,
          "settings read although the calculation is off");
}

void defaults() {
  auto r=parse(enabled);
  require(r.status==1 && !r.errors,"defaults rejected");
  const auto& w=r.settings;
  require(w.enabled && !w.wannier90_fileout && w.function_count==8,"switches or count");
  require(w.outer_window[0]==-10.0 && w.outer_window[1]==10.0 &&
          w.inner_window[0]==0.0 && w.inner_window[1]==0.0,"default windows");
  require(w.initial_guess==1 && w.projector_unit==0,"default guess or unit");
  require(w.kgrid[0]==4 && w.kgrid[1]==4 && w.kgrid[2]==4 && w.max_shells==12 &&
          w.min_max_steps==200,"default grid, shells or steps");
  require(!w.interpolated_bands && !w.function_plot && !w.plot_supercells[0] &&
          !w.plot_supercells[1] && !w.plot_supercells[2],"default plotting");
  require(w.dis_mixing==0.5 && w.dis_criterion==1e-8 && w.dis_max_steps==200,"default disentangling");
  require(w.min_scheme==0 && w.min_step_length==2.0 && w.min_secant_steps==5 &&
          w.min_secant_step_length==2.0 && w.min_criterion==1e-8 && !w.read_overlap,
          "default minimization");
  // An empty inner window is the default and only produces a note.
  require(r.messages.find("Message:WF  The top and bottom of INNER window is the same.")!=std::string::npos,
          "missing inner-window note");
}

void values() {
  auto r=parse(enabled+
      "Wannier90.fileout on\nWannier.Outer.Window.Bottom -14\nWannier.Outer.Window.Top 11\n"
      "Wannier.Inner.Window.Bottom -2\nWannier.Inner.Window.Top 3\nWannier.Initial.Guess off\n"
      "Wannier.Initial.Projectors.Unit frac\nWannier.Kgrid 8 7 6\nWannier.MaxShells 10\n"
      "Wannier.Minimizing.Max.Steps 300\nWannier.Interpolated.Bands on\nWannier.Function.Plot on\n"
      "Wannier.Function.Plot.SuperCells 1 2 2\nWannier.Dis.Mixing.Para 0.25\n"
      "Wannier.Dis.Conv.Criterion 1e-10\nWannier.Dis.SCF.Max.Steps 2000\n"
      "Wannier.Minimizing.Scheme 2\nWannier.Minimizing.StepLength 0.1\n"
      "Wannier.Minimizing.Secant.Steps 7\nWannier.Minimizing.Secant.StepLength 0.5\n"
      "Wannier.Minimizing.Conv.Criterion 1e-9\nWannier.Output.kmesh on\n"
      "Wannier.Readin.Overlap.Matrix on\n",1);
  require(r.status==1 && !r.errors && r.messages.empty(),"valid settings rejected");
  const auto& w=r.settings;
  require(w.wannier90_fileout==1 && w.outer_window[0]==-14.0 && w.outer_window[1]==11.0 &&
          w.inner_window[0]==-2.0 && w.inner_window[1]==3.0 && !w.initial_guess &&
          w.projector_unit==2,"windows, guess or unit");
  require(w.kgrid[0]==8 && w.kgrid[1]==7 && w.kgrid[2]==6 && w.max_shells==10 &&
          w.min_max_steps==300,"grid, shells or steps");
  require(w.interpolated_bands && w.function_plot && w.plot_supercells[0]==1 &&
          w.plot_supercells[1]==2 && w.plot_supercells[2]==2,"plotting");
  require(w.dis_mixing==0.25 && w.dis_criterion==1e-10 && w.dis_max_steps==2000,"disentangling");
  require(w.min_scheme==2 && w.min_step_length==0.1 && w.min_secant_steps==7 &&
          w.min_secant_step_length==0.5 && w.min_criterion==1e-9 && w.read_overlap,
          "minimization");
  // A nearly empty inner window is collapsed to its bottom.
  r=parse(enabled+"Wannier.Inner.Window.Bottom 1.0\nWannier.Inner.Window.Top 1.0000001\n");
  require(r.status==1 && r.settings.inner_window[1]==1.0 &&
          r.messages.find("no states will be frozen")!=std::string::npos,"inner window not collapsed");
}

void invalid() {
  struct Case { std::string text; int band; const char* message; };
  const Case cases[]={
    {"Wannier.Func.Calc on\n",0,""},
    {"Wannier.Func.Calc on\nWannier.Func.Num 0\n",0,""},
    {enabled+"Wannier.Outer.Window.Bottom 5\nWannier.Outer.Window.Top 5\n",0,
     "Error:WF  The top of the OUTER window should be higher than the bottom.\n"},
    {enabled+"Wannier.Inner.Window.Bottom 2\nWannier.Inner.Window.Top 1\n",0,
     "Error:WF  The top of the INNER window should be higher than the bottom.\n"},
    {enabled+"Wannier.Inner.Window.Bottom -20\nWannier.Inner.Window.Top 1\n",0,
     "Error:WF  INNER window ( -20.00000,   1.00000) is not inside of OUTER window ( -10.00000,  10.00000).\n"},
    {enabled+"Wannier.Interpolated.Bands on\n",0,
     "Error:WF You are requiring for plotting the interpolated bands but without turn on key word Band.dispersion.\n"},
    {enabled+"Wannier.Kgrid 4 4 2\nWannier.Function.Plot.SuperCells 1 1 1\n",0,
     "Error:WF, the following condition should be satisfied\n"
     "    (2*Wannier.Function.Plot.SuperCells+1)<=Wannier.Kgrid\n"},
  };
  for (const auto& c : cases) {
    const auto r=parse(c.text,c.band);
    require(r.status==0,c.text.c_str());
    require(r.messages.find(c.message)!=std::string::npos &&
            (*c.message || r.messages.empty()),c.text.c_str());
  }
  // A malformed value is recorded by the keyword files, not reported here.
  const auto r=parse(enabled+"Wannier.MaxShells many\nWannier.Output.kmesh maybe\n");
  require(r.status==1 && r.errors==2 && r.settings.max_shells==12,"malformed values");
  OpenMXIoWannier w{};
  require(!openmx_io_read_wannier(nullptr,0,&w,nullptr),"null stack");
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
