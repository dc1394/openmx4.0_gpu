#include <openmx/io/optical.h>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr char path[] = "io-optical-input.dat";
constexpr int band[] = {2,3,1};
constexpr int cluster[] = {1,1,1};

void require(bool ok, const char *message)
{
  if (!ok) throw std::runtime_error(message);
}

void parse(const std::string& text, OpenMXIoOptical& value, int spin = 0,
           const int *grid = band, bool valid = true)
{
  std::ofstream(path) << text;
  std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>
      files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  require(files && openmx_io_open(files.get(),path),"cannot read test input");
  char error[160] = "?";
  const int status = openmx_io_read_optical(files.get(),grid,spin,&value,error,sizeof(error));
  require(valid ? status == 1 && !error[0] : status == 0 && error[0],
          valid ? error : "invalid optical input accepted or missing diagnostic");
}

void test()
{
  OpenMXIoOptical v{};
  parse("",v);
  require(!v.enabled && v.grid[0] == 2 && v.grid[1] == 3 && v.grid[2] == 1 &&
          v.minimum_ev == 0.0 && v.maximum_ev == 10.0 && v.points == 10000 &&
          v.fwhm_ev == 0.2 && v.additional_ev == 0.0 && v.shift_ev == 0.0 &&
          v.approach == 0,"wrong defaults");
  parse("CDDF.start on\nCDDF.approach 0\n",v,3,cluster);
  require(v.enabled && v.approach == 1 && v.grid[1] == 1,"spinor position operator");
  parse("CDDF.start off\nCDDF.frequency.grid.total_number 0\nCDDF.FWHM 0\n",v);
  require(!v.enabled && !v.points,"inactive grid");
  parse("CDDF.start on\nCDDF.Kgrid 2147483647 1 1\nCDDF.printk -1\n",v);
  require(v.grid[0] == 2147483647,"representable grid");
  parse("cddf.START On\nCDDF.Kgrid 4 2 3\nCDDF.minimum_energy 1.2\n"
        "CDDF.maximum_energy 30\nCDDF.additional_maximum_energy 2.5\n"
        "CDDF.frequency.grid.total_number 1\nCDDF.FWHM 3.5e-2\nCDDF.shift_ChemP -1.25\n"
        "CDDF.approach 1\nCDDF.analysis off\nCDDF.analysis.energy 2\n"
        "CDDF.analysis.cutoff 3\nCDDF.printk -1\n",v,1);
  const auto unchanged = [&] {
    require(v.enabled && v.approach == 1 && v.points == 1 && v.grid[0] == 4 &&
            v.grid[1] == 2 && v.grid[2] == 3 && v.minimum_ev == 1.2 && v.maximum_ev == 30.0 &&
            v.additional_ev == 2.5 && v.shift_ev == -1.25 && v.fwhm_ev == 0.035,
            "optical settings changed");
  };
  unchanged();
  for (const char *bad : {"Kgrid 1 1 1","Kgrid 2 3x 4","Kgrid 3 4","Kgrid 0 1 2",
       "Kgrid 4 -1 2","Kgrid 65536 256 128","Kgrid 2147483647 2147483647 2147483647",
       "FWHM 0","FWHM -1.1","FWHM 0.2abc","frequency.grid.total_number 0",
       "frequency.grid.total_number 99999999999","minimum_energy 10","maximum_energy -2",
       "maximum_energy 1e308\nCDDF.minimum_energy -1e308",
       "maximum_energy 1e308\nCDDF.additional_maximum_energy 1e308",
       "approach 2","shift_ChemP nan","analysis.energy broken","printk xx"}) {
    parse(std::string("CDDF.start on\nCDDF.")+bad+'\n',v,0,band,false);
    unchanged();
  }
  parse("CDDF.Kgrid 2 1 1\n",v,0,cluster,false);
  parse("CDDF.Kgrid 1 1 1\n",v,0,band,false);
  parse("",v,2,band,false);
  parse("",v,0,nullptr,false);
  char error[2]{};
  require(!openmx_io_read_optical(nullptr,band,0,&v,error,sizeof(error)) && error[0] &&
          !error[1],"short diagnostic buffer");
  unchanged();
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
