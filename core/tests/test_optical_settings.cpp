#include "openmx_core_optical_settings.h"
#include "reciprocal_fixture.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>

namespace {
using openmx::test::reciprocal::context;
using openmx::test::reciprocal::require;
constexpr char path[] = "core-optical-settings.dat";

void test()
{
  auto a = context();
  auto b = context();
  const auto *first = openmx_core_optical_settings(a.get());
  const auto *second = openmx_core_optical_settings(b.get());
  require(!openmx_core_optical_settings(nullptr) && first && second && first != second &&
          !first->enabled && !first->points && !second->points,"initial optical settings");
  std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>
      files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  const int grid[] = {2,1,2};
  char error[128];
  auto read = [&](OpenMXCoreContext *owner, const char *text, int spin = 0) {
    std::ofstream(path) << text;
    require(files && openmx_io_open(files.get(),path),"opening optical input");
    const int ok = openmx_core_optical_read(owner,files.get(),grid,spin,error,sizeof(error));
    require(!openmx_io_close(files.get()),"closing optical input");
    return ok;
  };
  require(read(a.get(),"CDDF.start on\nCDDF.shift_ChemP 0.25\n"),"first input");
  require(read(b.get(),"CDDF.start on\nCDDF.Kgrid 4 2 1\n",3),"second input");
  require(first == openmx_core_optical_settings(a.get()) && first->enabled && !first->approach &&
          first->grid[0] == 2 && first->shift_ev == 0.25,"independent settings");
  require(!read(a.get(),"CDDF.start on\nCDDF.Kgrid 0 2 1\n") && error[0] &&
          first->enabled && first->grid[0] == 2 && first->shift_ev == 0.25,"failed replacement");
  require(read(a.get(),"") && !error[0] && !first->enabled && first->points == 10000 &&
          !first->shift_ev,"settings after reread");
  openmx_core_finish(a.get());
  require(!first->points && !first->grid[0] && !read(a.get(),"CDDF.start on\n") && error[0] &&
          !first->enabled,"finished context");
  require(!read(nullptr,"") && error[0],"null context");
  require(second->enabled && second->approach && second->grid[0] == 4,"second context changed");
}
} // namespace

int main()
{
  try {
    test();
    std::remove(path);
    return 0;
  } catch (const std::exception& issue) {
    std::cerr << issue.what() << '\n';
    return 1;
  }
}
