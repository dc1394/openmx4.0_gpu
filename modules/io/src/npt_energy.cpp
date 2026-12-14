#include <openmx/io/npt_energy.h>

#include <cstdio>
#include <memory>

extern "C" int openmx_io_append_npt_energy(const char* path, const OpenMXIoNptEnergy* record,
                                           int write_header)
{
  if (!path || !record) return 0;
  const auto& r=*record;
  const char* method=nullptr;
  switch (r.method) {
    case OPENMX_IO_NPT_VS_PR: method="NPT_VS_PR"; break;
    case OPENMX_IO_NPT_VS_WV: method="NPT_VS_WV"; break;
    case OPENMX_IO_NPT_NH_PR: method="NPT_NH_PR"; break;
    case OPENMX_IO_NPT_NH_WV: method="NPT_NH_WV"; break;
    default: return 0;
  }
  std::unique_ptr<std::FILE,decltype(&std::fclose)> file(std::fopen(path,"a"),std::fclose);
  if (!file) return 0;
  const bool velocity_scaling=r.method==OPENMX_IO_NPT_VS_PR || r.method==OPENMX_IO_NPT_VS_WV;
  if (write_header) {
    const int result=velocity_scaling
      ? std::fprintf(file.get(),"# %s TimeStep=%e (fs) MassBarostat=%e (atomic mass unit)\n"
          "#  1:iter 2:time  3:Volume 4:Temp    5:Stress   6:Utot   7:Ukc    8:Ubaro  9:Wbaro    10:Hamiltonian\n",
          method,r.time_step,r.barostat_mass)
      : std::fprintf(file.get(),"# %s TimeStep=%e MassBarostat=%e\n"
          "#  1:iter 2:Volume 3:Temp    4:Stress   5:Utot   6:Ukc    7:Ubaro  8:Wbaro    9:Hamiltonian\n",
          method,r.time_step,r.barostat_mass);
    if (result<0) return 0;
  }
  const int result=velocity_scaling
    ? std::fprintf(file.get(),"%4d %f %f %f %f %f %f %f %f %f\n",r.iteration,r.time_step*r.iteration,
        r.volume,r.temperature,r.stress_gpa,r.total,r.kinetic,r.barostat_kinetic,r.pressure_work,r.hamiltonian)
    : std::fprintf(file.get(),"%4d %f %f %+f %+f %f %f %f %+f\n",r.iteration,
        r.volume,r.temperature,r.stress_gpa,r.total,r.kinetic,r.barostat_kinetic,r.pressure_work,r.hamiltonian);
  return result>=0 && std::fclose(file.release())==0;
}
