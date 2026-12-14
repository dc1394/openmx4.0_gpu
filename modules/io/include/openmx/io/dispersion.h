#ifndef OPENMX_IO_DISPERSION_H
#define OPENMX_IO_DISPERSION_H
#include "keyword_file.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Bohr radius in Angstrom, the value of OpenMX's BohrR. Lengths given in
   Angstrom are divided by it. */
#define OPENMX_IO_BOHR_RADIUS_ANGSTROM 0.529177249

/* Settings of Grimme's DFT-D2 and DFT-D3 dispersion corrections (scf.dftD,
   version.dftD and the DFTD.* keywords). Lengths are in Bohr. The block
   <DFTD.periodicity holds one flag per atom and is read by the application. */
typedef struct {
  int enabled;         /* scf.dftD */
  int version;         /* version.dftD: 2 for DFT-D2, 3 for DFT-D3 */
  int unit;            /* DFTD.Unit as given: 0 Ang, 1 AU; the lengths below are in Bohr */
  double cutoff;       /* DFTD.rcut_dftD: pairs farther apart are left out */
  double d2_damping;   /* DFTD.d: steepness of the DFT-D2 damping function */
  double d2_scale6;    /* DFTD.scale6: global scaling factor of DFT-D2 */
  int directions[3];   /* DFTD.IntDirection: 0 drops the images along a cell vector */
  int d3_damping;      /* DFTD3.damp: 1 zero damping, 2 Becke-Johnson damping */
  double s6;           /* DFTD.scale6 as read for DFT-D3 (default 1) */
  double s8;           /* DFTD.scale8 */
  double sr6;          /* DFTD.sr6: radius scaling of the zero damping */
  double a1, a2;       /* DFTD.a1, DFTD.a2: Becke-Johnson damping parameters */
  double cn_cutoff;    /* DFTD.cncut_dftD: cutoff of the coordination numbers */
} OpenMXIoDispersion;

/* Read the dispersion keywords of the active input. scf.dftD and version.dftD
   are always read; the other fields only when the correction is enabled and
   stay zero otherwise. s6 is read only for DFT-D3. pbe_defaults selects the
   defaults of s8, sr6, a1 and a2 fitted to GGA-PBE. The message of the
   original reader goes to `messages` when it is not NULL. Returns 1 for usable
   settings and 0 when version.dftD is neither 2 nor 3; out is written in both
   cases. A malformed value is recorded by the keyword files as for every
   other keyword. */
int openmx_io_read_dispersion(OpenMXKeywordFiles *files, int pbe_defaults,
    OpenMXIoDispersion *out, FILE *messages);

#ifdef __cplusplus
}
#endif
#endif
