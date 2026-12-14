#include <openmx/io/npt_energy.h>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

void check(const char* path, OpenMXIoNptMethod method, const char* name, bool vs) {
  std::remove(path);
  OpenMXIoNptEnergy row{method,2,0.5,1,10,300,5,-2,0.25,0.5,2,0.75};
  require(openmx_io_append_npt_energy(path,&row,1),"opening new log");
  require(openmx_io_append_npt_energy(path,&row,0),"appending a row");
  require(openmx_io_append_npt_energy(path,&row,1),"new run on an existing path");
  const std::string first=std::string("# ")+name+" TimeStep=5.000000e-01";
  const std::string header=first+(vs ?
      " (fs) MassBarostat=1.000000e+00 (atomic mass unit)\n"
      "#  1:iter 2:time  3:Volume 4:Temp    5:Stress   6:Utot   7:Ukc    8:Ubaro  9:Wbaro    10:Hamiltonian\n" :
      " MassBarostat=1.000000e+00\n"
      "#  1:iter 2:Volume 3:Temp    4:Stress   5:Utot   6:Ukc    7:Ubaro  8:Wbaro    9:Hamiltonian\n");
  const std::string line=vs ?
      "   2 1.000000 10.000000 300.000000 5.000000 -2.000000 0.250000 0.500000 2.000000 0.750000\n" :
      "   2 10.000000 300.000000 +5.000000 -2.000000 0.250000 0.500000 2.000000 +0.750000\n";
  std::ifstream file(path);
  const std::string bytes{std::istreambuf_iterator<char>{file},{}};
  require(bytes==header+line+line+header+line,"legacy NPT output mismatch");
  require(!openmx_io_append_npt_energy(nullptr,&row,1),"null path");
  require(!openmx_io_append_npt_energy(path,nullptr,1),"null row");
  require(!openmx_io_append_npt_energy(".",&row,0),"directory accepted as an output file");
}
} // namespace

int main() {
  const char* path="io-test.npt.ene";
  try {
    check(path,OPENMX_IO_NPT_VS_PR,"NPT_VS_PR",true);
    check(path,OPENMX_IO_NPT_VS_WV,"NPT_VS_WV",true);
    check(path,OPENMX_IO_NPT_NH_PR,"NPT_NH_PR",false);
    check(path,OPENMX_IO_NPT_NH_WV,"NPT_NH_WV",false);
    std::remove(path);
  } catch (const std::exception& e) {
    std::remove(path);
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
