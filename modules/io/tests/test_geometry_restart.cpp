#include <openmx/io/geometry_restart.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {
void require(bool value,const char* message) {
  if (!value) throw std::runtime_error(message);
}

template<class T>
void append(std::string& bytes,const T& value) {
  bytes.append(reinterpret_cast<const char*>(&value),sizeof(value));
}

void test(const char* path,OpenMXIoGeometryFormat format) {
  const OpenMXIoGeometryState original{3,0,2,1,5,1,0.625,1.25,{0,-1,-2,-3,-4,-5,-6,-7,-8,-9},-5.25,2};
  std::string expected;
  if (format==OPENMX_IO_GEO_EF_SCALE) {
    const double data[]={-5.25,2};
    append(expected,data);
  } else {
    if (format==OPENMX_IO_GEO_SEQUENCE) {
      const int counters[]={3,0,2,1,5};
      append(expected,counters);
    }
    append(expected,1);
    const double data[]={0.625,1.25,0,-1,-2,-3,-4,-5,-6,-7,-8,-9};
    append(expected,data);
  }
  require(openmx_io_write_geometry_state(path,format,&original),"cannot write geometry record");
  {
    std::ifstream in(path,std::ios::binary);
    const std::string actual(std::istreambuf_iterator<char>(in),{});
    require(actual==expected,"native record order changed");
  }
  OpenMXIoGeometryState loaded{};
  loaded.local_iteration=73;
  loaded.ef_scale=13;
  require(openmx_io_read_geometry_state(path,format,&loaded),"record rejected");
  require(loaded.local_iteration==(format==OPENMX_IO_GEO_SEQUENCE ? 3 : 73),"incorrect counter overlay");
  require(loaded.ef_scale==(format==OPENMX_IO_GEO_EF_SCALE ? 2 : 13),"incorrect EF overlay");
  if (format==OPENMX_IO_GEO_EF_SCALE)
    require(loaded.previous_energy==-5.25 && loaded.user_step==0,"invalid EF data");
  else
    require(loaded.scaling==0.625 && loaded.user_step==1.25 && loaded.correct_position==1 &&
            loaded.energy[9]==-9 && loaded.energy[1]==-1,"invalid energy or scaling data");
  auto rejected=[&](const std::string& bytes) {
    std::ofstream(path,std::ios::binary).write(bytes.data(),bytes.size());
    OpenMXIoGeometryState target{};
    target.local_iteration=71;
    target.scaling=9;
    target.previous_energy=-1;
    require(!openmx_io_read_geometry_state(path,format,&target),"invalid record accepted");
    require(target.local_iteration==71 && target.scaling==9 && target.previous_energy==-1 &&
            target.correct_position==0 && target.energy[1]==0,"partial record published");
  };
  rejected(expected.substr(0,expected.size()-1));
  rejected(expected+'x');
  if (format==OPENMX_IO_GEO_SEQUENCE) {
    const int invalid=2;
    std::memcpy(expected.data()+3*sizeof(int),&invalid,sizeof(invalid));
    rejected(expected);
  }
}
} // namespace

int main() {
  const char* path="geometry-restart-test.bin";
  try {
    for (auto format:{OPENMX_IO_GEO_SD,OPENMX_IO_GEO_SEQUENCE,OPENMX_IO_GEO_EF_SCALE}) test(path,format);
    std::remove(path);
    OpenMXIoGeometryState state{};
    require(!openmx_io_read_geometry_state(path,OPENMX_IO_GEO_SD,&state),"missing file accepted");
    require(!openmx_io_write_geometry_state(nullptr,OPENMX_IO_GEO_SD,&state),"null path accepted");
  } catch (const std::exception& ex) {
    std::remove(path);
    std::cerr<<ex.what()<<'\n';
    return 1;
  }
}
