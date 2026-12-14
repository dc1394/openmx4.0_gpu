#include <openmx/io/dispersion.h>

#include <cstdio>

// The order of the lookups, the defaults and the message are those of the
// DFT-D part of Input_std() in OpenMX 4.0. The block <DFTD.periodicity, read
// there between DFTD.IntDirection and DFTD3.damp, stays in the application.
extern "C" int openmx_io_read_dispersion(OpenMXKeywordFiles* files, int pbe_defaults,
    OpenMXIoDispersion* out, FILE* messages)
{
  if (!files || !out) return 0;
  OpenMXIoDispersion d{};
  auto finish=[&](int status) { *out=d; return status; };

  openmx_io_logical(files,"scf.dftD",&d.enabled,0);
  openmx_io_int(files,"version.dftD",&d.version,2);
  if (d.version!=2 && d.version!=3) {
    if (messages) std::fprintf(messages,"version.dftD should be 2 or 3.\n");
    return finish(0);
  }
  if (!d.enabled) return finish(1);

  // AU comes first and is therefore the default.
  const char* const units[]={"AU","Ang"};
  const int unit_values[]={1,0};
  openmx_io_string2int(files,"DFTD.Unit",&d.unit,2,units,unit_values);
  openmx_io_double(files,"DFTD.rcut_dftD",&d.cutoff,100.0);
  openmx_io_double(files,"DFTD.d",&d.d2_damping,20.0);
  if (d.unit==0) d.cutoff=d.cutoff/OPENMX_IO_BOHR_RADIUS_ANGSTROM;
  openmx_io_double(files,"DFTD.scale6",&d.d2_scale6,0.75);
  const int directions[]={1,1,1};
  openmx_io_intv(files,"DFTD.IntDirection",3,d.directions,directions);

  const char* const dampings[]={"ZERO","BJ"};
  const int damping_values[]={1,2};
  openmx_io_string2int(files,"DFTD3.damp",&d.d3_damping,2,dampings,damping_values);
  if (d.version==3) openmx_io_double(files,"DFTD.scale6",&d.s6,1.0);
  if (pbe_defaults) {
    openmx_io_double(files,"DFTD.sr6",&d.sr6,1.217);
    openmx_io_double(files,"DFTD.a1",&d.a1,0.4289);
    openmx_io_double(files,"DFTD.a2",&d.a2,4.4407);
    if (d.d3_damping==1) openmx_io_double(files,"DFTD.scale8",&d.s8,0.722);
    if (d.d3_damping==2) openmx_io_double(files,"DFTD.scale8",&d.s8,0.7875);
  }
  else {
    openmx_io_double(files,"DFTD.scale8",&d.s8,0.5);
    openmx_io_double(files,"DFTD.sr6",&d.sr6,1.0);
    openmx_io_double(files,"DFTD.a1",&d.a1,0.5);
    openmx_io_double(files,"DFTD.a2",&d.a2,5.0);
  }
  openmx_io_double(files,"DFTD.cncut_dftD",&d.cn_cutoff,40.0);
  if (d.unit==0) d.cn_cutoff=d.cn_cutoff/OPENMX_IO_BOHR_RADIUS_ANGSTROM;
  return finish(1);
}
