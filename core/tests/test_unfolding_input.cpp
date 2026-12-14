#include "openmx_core_unfolding.h"
#include "reciprocal_fixture.hpp"
#include "allocation_faults.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {
using openmx::test::reciprocal::require;
using openmx::test::reciprocal::context;
using Files=std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>;

const char full_input[]=
  "Unfolding.Electronic.Band on\n"
  "<Unfolding.Map\n 1 0\n 2 0\n 3 1\nUnfolding.Map>\n"
  "Unfolding.Nkpoint 2\n<Unfolding.kpoint\n G 0 0 0\n X 0.5 0 0\nUnfolding.kpoint>\n"
  "UnfoldBand.Nkpath 1\n<UnfoldBand.kpath\n 0 0 0 0.5 0 0 G X\nUnfoldBand.kpath>\n";

OpenMXIoUnfoldingCell cell(int atoms) {
  OpenMXIoUnfoldingCell c{};
  c.cell[0][0]=c.cell[1][1]=c.cell[2][2]=7.0;
  c.atom_count=atoms;
  return c;
}

Files open(const std::string& path,const std::string& text) {
  std::ofstream(path)<<text;
  Files files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  require(files && openmx_io_open(files.get(),path.c_str())==1,"test input not readable");
  return files;
}

int read(OpenMXCoreContext* owner,const std::string& path,const std::string& text,int atoms=3) {
  auto files=open(path,text);
  const auto c=cell(atoms);
  char error[256];
  const int status=openmx_core_unfolding_read(owner,files.get(),&c,nullptr,error,sizeof(error));
  require(status>=0 || !error[0],error);
  return status;
}

void read_test() {
  auto owner=context();
  const auto* view=openmx_core_unfolding(owner.get());
  require(view && !view->settings.enabled && !view->atom_map && !view->kpoints && !view->path,
    "input before the first read");
  require(read(owner.get(),"core-unfolding-read.dat",full_input)==0,"input rejected");
  require(view==openmx_core_unfolding(owner.get()),"view moved");
  const auto& s=view->settings;
  require(s.enabled==1 && s.atom_count==3 && s.kpoint_count==2 && s.path_count==1 && s.path_given==1,
    "settings");
  require(s.reference_vectors[1][1]==7.0 && view->atom_map[0]==0 && view->atom_map[1]==0 &&
    view->atom_map[2]==1,"cell and map");
  require(!std::strcmp(view->kpoints[1].label,"X") && view->kpoints[1].k[0]==0.5 &&
    !std::strcmp(view->path[0].label[1],"X") && view->path[0].k[1][0]==0.5,"lists");
  std::remove("core-unfolding-read.dat");
}

void replace_test() {
  auto owner=context();
  const auto* view=openmx_core_unfolding(owner.get());
  require(read(owner.get(),"core-unfolding-replace.dat",full_input)==0,"first input");
  // A second input replaces everything, here with an input without unfolding.
  require(read(owner.get(),"core-unfolding-replace.dat","UnfoldBand.Nkpath 2\n")==1,"second input");
  require(!view->settings.enabled && !view->settings.atom_count && !view->settings.kpoint_count &&
    !view->atom_map && !view->kpoints && view->settings.path_count==2 && !view->settings.path_given &&
    view->path && !view->path[1].label[0][0],"replaced input");
  require(read(owner.get(),"core-unfolding-replace.dat","Unfolding.Electronic.Band on\n",5)==0 &&
    view->settings.atom_count==5 && view->atom_map[4]==4 && !view->path,"third input");
  std::remove("core-unfolding-replace.dat");
}

void lifecycle_test() {
  auto a=context(),b=context();
  require(read(a.get(),"core-unfolding-a.dat",full_input)==0 &&
    read(b.get(),"core-unfolding-b.dat","Unfolding.Electronic.Band on\n",2)==0,"inputs");
  const auto* view=openmx_core_unfolding(a.get());
  openmx_core_finish(a.get());openmx_core_finish(a.get());
  require(!view->settings.enabled && !view->settings.path_count && !view->atom_map && !view->kpoints &&
    !view->path,"finish kept the input");
  // A finished calculation reads nothing.
  auto files=open("core-unfolding-a.dat",full_input);
  const auto c=cell(3);char error[256];
  require(openmx_core_unfolding_read(a.get(),files.get(),&c,nullptr,error,sizeof(error))==-1 && error[0] &&
    !view->atom_map,"finished read");
  const auto* other=openmx_core_unfolding(b.get());
  require(other->settings.enabled==1 && other->atom_map[1]==1,"finish affected an independent calculation");
  std::remove("core-unfolding-a.dat");std::remove("core-unfolding-b.dat");
}

void invalid_test() {
  auto owner=context();
  require(read(owner.get(),"core-unfolding-invalid.dat",full_input)==0,"input");
  auto files=open("core-unfolding-invalid.dat","Unfolding.Electronic.Band on\nUnfolding.Nkpoint -4\n");
  const auto c=cell(3);char error[256];
  // An input the reader stops at replaces the input, without an error message.
  require(openmx_core_unfolding_read(owner.get(),files.get(),&c,nullptr,error,sizeof(error))==-1 && !error[0],
    "stopping input");
  const auto* view=openmx_core_unfolding(owner.get());
  require(view->settings.kpoint_count==-4 && !view->kpoints && view->atom_map,"input of a stopped read");
  require(openmx_core_unfolding_read(owner.get(),files.get(),nullptr,nullptr,error,sizeof(error))==-1 &&
    error[0],"missing cell");
  require(openmx_core_unfolding_read(nullptr,files.get(),&c,nullptr,error,1)==-1 && !error[0],"null context");
  require(!openmx_core_unfolding(nullptr),"view of a null context");
  std::remove("core-unfolding-invalid.dat");
}

void allocation_test() {
  const std::string path="core-unfolding-allocation.dat";
  long count=0;
  {
    auto owner=context();
    auto files=open(path,full_input);
    const auto c=cell(3);char error[256];
    openmx::test::fail_allocation_after(10000);
    const int status=openmx_core_unfolding_read(owner.get(),files.get(),&c,nullptr,error,sizeof(error));
    count=10000-openmx::test::remaining_allocations();openmx::test::fail_allocation_after(-1);
    require(status==0 && count>0,"allocation count probe");
  }
  // The keyword lookups treat their own allocation failures as absent
  // keywords; the lists of the context report theirs and keep the input.
  long reported=0;
  for (long fail=0;fail<count;++fail) {
    const auto base=openmx::test::live_allocations();
    {
      auto owner=context();
      require(read(owner.get(),path,"Unfolding.Electronic.Band on\n",2)==0,"previous input");
      auto files=open(path,full_input);
      const auto c=cell(3);char error[256];
      openmx::test::fail_allocation_after(fail);
      const int status=openmx_core_unfolding_read(owner.get(),files.get(),&c,nullptr,error,sizeof(error));
      openmx::test::fail_allocation_after(-1);
      const auto* view=openmx_core_unfolding(owner.get());
      if (error[0]) {
        ++reported;
        require(status==-1 && view->settings.atom_count==2 && view->atom_map[1]==1 && !view->kpoints,
          "allocation failure changed the input");
      }
      else {
        require(view->settings.atom_count==0 || view->atom_map,"view without storage");
      }
    }
    require(openmx::test::live_allocations()==base,"allocation failure leaked");
  }
  require(reported>0,"no allocation failure reached the context");
  std::remove(path.c_str());
}

void concurrent_test() {
  std::vector<std::thread> threads;
  for (int worker=0;worker<4;++worker) threads.emplace_back([worker] {
    const std::string path="core-unfolding-thread-"+std::to_string(worker)+".dat";
    for (int round=0;round<4;++round) {
      auto owner=context();
      const int atoms=2+worker+round;
      require(read(owner.get(),path,"Unfolding.Electronic.Band on\n",atoms)==0,"concurrent read");
      const auto* view=openmx_core_unfolding(owner.get());
      require(view->settings.atom_count==atoms && view->atom_map[atoms-1]==atoms-1,"concurrent input");
    }
    std::remove(path.c_str());
  });
  for (auto& thread : threads) thread.join();
}
}

int main(int argc,char **argv) {
  try {
    const std::string name=argc>1 ? argv[1] : "";
    if (name=="read") read_test();else if (name=="replace") replace_test();
    else if (name=="lifecycle") lifecycle_test();else if (name=="invalid") invalid_test();
    else if (name=="allocation") allocation_test();else if (name=="concurrent") concurrent_test();
    else throw std::runtime_error("unknown unfolding test");
    std::cout << "PASS unfolding input " << name << '\n';return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n';return 1; }
}
