#include <openmx/io/optimization.h>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr char path[]="io-test-optimization.dat";
void require(bool value,const char* message) {
  if (!value) throw std::runtime_error(message);
}

bool parse(const std::string& text,bool neb,OpenMXIoOptimization& out) {
  std::ofstream(path)<<text;
  std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>
      files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  require(files && openmx_io_open(files.get(),path)==1,"test input not readable");
  char message[128];
  const int result=openmx_io_read_optimization(files.get(),neb,&out,message,sizeof(message));
  require((!result)==(*message!='\0'),"diagnostic and status differ");
  return result==1;
}

void options() {
  OpenMXIoOptimization md{},neb{};
  require(parse("",false,md) && parse("",true,neb),"missing optimization defaults");
  require(md.max_iterations==1 && md.diis_history==2 && neb.diis_history==3 &&
          md.force_tolerance==0.0003 && md.diis_start==1 && md.diis_period==200000 &&
          md.initial_hessian==1 && !md.restart && !md.output_abc,"wrong default settings");
  const std::string input=
      "MD.maxIter 50\nMD.Opt.criterion 1e-6\nMD.Opt.DIIS.History 7\nMD.Opt.StartDIIS 3\n"
      "MD.Opt.EveryDIIS 4\nMD.Opt.Init.Hessian FF\nMD.Out.ABC on\nGeoOpt.Restart yes\n";
  require(parse(input,false,md) && parse(input,true,neb),"valid settings rejected");
  require(md.max_iterations==50 && md.diis_start==3 && md.diis_history==7 && md.diis_period==4 &&
          md.force_tolerance==1e-6 && md.initial_hessian==2 && md.output_abc && md.restart,
          "incomplete settings");
  require(neb.initial_hessian==1 && neb.diis_history==7 && neb.max_iterations==50,
          "image Hessian settings affected NEB");
  for (const char* bad : {"MD.maxIter 0","MD.maxIter 99999999999","MD.Opt.DIIS.History 0",
                          "MD.Opt.DIIS.History 20","MD.Opt.criterion 1e-4x","MD.Opt.StartDIIS -1",
                          "MD.Opt.EveryDIIS 1OO","MD.Out.ABC unknown","geoopt.restart 2x",
                          "MD.Opt.Init.Hessian invalid"}) {
    require(!parse(bad,false,md),bad);
    require(md.diis_history==7 && md.max_iterations==50 && md.restart && md.initial_hessian==2,
            "invalid options replaced previous values");
  }
  require(parse("md.opt.init.hessian IDEN\n",false,md) && md.initial_hessian==0 && !md.restart,
          "identity matrix option or stale restart");
  require(!openmx_io_read_optimization(nullptr,0,&md,nullptr,0),"null stack");
}
}

int main() {
  try {
    options();
    std::remove(path);
  } catch (const std::exception& e) {
    std::remove(path);
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
