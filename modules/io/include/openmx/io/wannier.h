#ifndef OPENMX_IO_WANNIER_H
#define OPENMX_IO_WANNIER_H
#include "keyword_file.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Settings of maximally localized Wannier functions (the Wannier.* keywords).
   Energies stay in eV, as written in the input. The projector block
   <Wannier.Initial.Projectors depends on the species and the cell and is read
   by the application. */
typedef struct {
  int enabled;                   /* Wannier.Func.Calc */
  int wannier90_fileout;         /* Wannier90.fileout */
  int function_count;            /* Wannier.Func.Num */
  double outer_window[2];        /* Wannier.Outer.Window.Bottom, .Top */
  double inner_window[2];        /* Wannier.Inner.Window.Bottom, .Top; equal ends freeze no state */
  int initial_guess;             /* Wannier.Initial.Guess */
  int projector_unit;            /* Wannier.Initial.Projectors.Unit: 0 Ang, 1 AU, 2 FRAC */
  int kgrid[3];                  /* Wannier.Kgrid */
  int max_shells;                /* Wannier.MaxShells */
  int min_max_steps;             /* Wannier.Minimizing.Max.Steps */
  int interpolated_bands;        /* Wannier.Interpolated.Bands */
  int function_plot;             /* Wannier.Function.Plot */
  int plot_supercells[3];        /* Wannier.Function.Plot.SuperCells */
  double dis_mixing;             /* Wannier.Dis.Mixing.Para */
  double dis_criterion;          /* Wannier.Dis.Conv.Criterion */
  int dis_max_steps;             /* Wannier.Dis.SCF.Max.Steps */
  int min_scheme;                /* Wannier.Minimizing.Scheme: 0 SD, 1 CG, 2 SD then CG */
  double min_step_length;        /* Wannier.Minimizing.StepLength */
  int min_secant_steps;          /* Wannier.Minimizing.Secant.Steps */
  double min_secant_step_length; /* Wannier.Minimizing.Secant.StepLength */
  double min_criterion;          /* Wannier.Minimizing.Conv.Criterion */
  int read_overlap;              /* Wannier.Readin.Overlap.Matrix: read <name>.mmn, do not write it */
} OpenMXIoWannier;

/* Read the Wannier.* keywords of the active input. Wannier.Func.Calc and
   Wannier90.fileout are always read; the other fields are read only when the
   calculation is enabled and stay zero otherwise. band_dispersion is the value
   of Band.dispersion, which Wannier.Interpolated.Bands requires. The messages
   of the original reader, including a note when the inner window is empty, go
   to `messages` when it is not NULL. Returns 1 for usable settings and 0 for an
   inconsistent request; out is written in both cases. A malformed value is
   recorded by the keyword files as for every other keyword. */
int openmx_io_read_wannier(OpenMXKeywordFiles *files, int band_dispersion,
    OpenMXIoWannier *out, FILE *messages);

#ifdef __cplusplus
}
#endif
#endif
