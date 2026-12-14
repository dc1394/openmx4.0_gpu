#include <openmx/io/wannier.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>

namespace {
void say(FILE* messages, const char* format, ...)
{
  if (!messages) return;
  va_list arguments;
  va_start(arguments, format);
  std::vfprintf(messages, format, arguments);
  va_end(arguments);
}
}

// The order of the lookups and the checks, the fallbacks and the message texts
// are those of the Wannier part of Input_std() in OpenMX 4.0. The projector
// block between the windows and Wannier.Kgrid stays in the application.
extern "C" int openmx_io_read_wannier(OpenMXKeywordFiles* files, int band_dispersion,
    OpenMXIoWannier* out, FILE* messages)
{
  if (!files || !out) return 0;
  OpenMXIoWannier w{};
  auto finish=[&](int status) { *out=w; return status; };

  openmx_io_logical(files,"Wannier.Func.Calc",&w.enabled,0);
  openmx_io_logical(files,"Wannier90.fileout",&w.wannier90_fileout,0);
  if (!w.enabled) return finish(1);

  // A missing or non-positive count has always failed without a message.
  openmx_io_int(files,"Wannier.Func.Num",&w.function_count,0);
  if (w.function_count<1) return finish(0);
  openmx_io_double(files,"Wannier.Outer.Window.Bottom",&w.outer_window[0],-10.0);
  openmx_io_double(files,"Wannier.Outer.Window.Top",&w.outer_window[1],10.0);
  openmx_io_double(files,"Wannier.Inner.Window.Bottom",&w.inner_window[0],0.0);
  openmx_io_double(files,"Wannier.Inner.Window.Top",&w.inner_window[1],0.0);
  openmx_io_logical(files,"Wannier.Initial.Guess",&w.initial_guess,1);

  if (w.outer_window[1]-w.outer_window[0]<=0.0) {
    say(messages,"Error:WF  The top of the OUTER window should be higher than the bottom.\n");
    return finish(0);
  }
  if (w.inner_window[1]-w.inner_window[0]<0.0) {
    say(messages,"Error:WF  The top of the INNER window should be higher than the bottom.\n");
    return finish(0);
  }
  if (0.0<w.inner_window[1]-w.inner_window[0] &&
      (w.inner_window[0]<w.outer_window[0] || w.inner_window[1]>w.outer_window[1])) {
    say(messages,"Error:WF  INNER window (%10.5f,%10.5f) is not inside of OUTER window (%10.5f,%10.5f).\n",
        w.inner_window[0],w.inner_window[1],w.outer_window[0],w.outer_window[1]);
    return finish(0);
  }
  if (std::fabs(w.inner_window[0]-w.inner_window[1])<1e-6) {
    say(messages,"Message:WF  The top and bottom of INNER window is the same.\n");
    say(messages,"Message:WF  We assume that you DO NOT want to use an inner window and no states will be frozen.\n");
    w.inner_window[1]=w.inner_window[0];
  }

  const char* const units[]={"Ang","AU","FRAC"};
  const int unit_values[]={0,1,2};
  openmx_io_string2int(files,"Wannier.Initial.Projectors.Unit",&w.projector_unit,3,units,unit_values);

  const int kgrid[]={4,4,4};
  openmx_io_intv(files,"Wannier.Kgrid",3,w.kgrid,kgrid);
  openmx_io_int(files,"Wannier.MaxShells",&w.max_shells,12);
  openmx_io_int(files,"Wannier.Minimizing.Max.Steps",&w.min_max_steps,200);
  openmx_io_logical(files,"Wannier.Interpolated.Bands",&w.interpolated_bands,0);
  if (w.interpolated_bands && !band_dispersion) {
    say(messages,"Error:WF You are requiring for plotting the interpolated bands but without turn on key word Band.dispersion.\n");
    return finish(0);
  }
  openmx_io_logical(files,"Wannier.Function.Plot",&w.function_plot,0);
  const int supercells[]={0,0,0};
  openmx_io_intv(files,"Wannier.Function.Plot.SuperCells",3,w.plot_supercells,supercells);
  for (int axis=0; axis<3; ++axis) {
    if (w.kgrid[axis]<2*w.plot_supercells[axis]+1) {
      say(messages,"Error:WF, the following condition should be satisfied\n");
      say(messages,"    (2*Wannier.Function.Plot.SuperCells+1)<=Wannier.Kgrid\n");
      return finish(0);
    }
  }

  openmx_io_double(files,"Wannier.Dis.Mixing.Para",&w.dis_mixing,0.5);
  openmx_io_double(files,"Wannier.Dis.Conv.Criterion",&w.dis_criterion,1e-8);
  openmx_io_int(files,"Wannier.Dis.SCF.Max.Steps",&w.dis_max_steps,200);
  openmx_io_int(files,"Wannier.Minimizing.Scheme",&w.min_scheme,0);
  openmx_io_double(files,"Wannier.Minimizing.StepLength",&w.min_step_length,2.0);
  openmx_io_int(files,"Wannier.Minimizing.Secant.Steps",&w.min_secant_steps,5);
  openmx_io_double(files,"Wannier.Minimizing.Secant.StepLength",&w.min_secant_step_length,2.0);
  openmx_io_double(files,"Wannier.Minimizing.Conv.Criterion",&w.min_criterion,1e-8);
  // Accepted and checked, but nothing uses it.
  int output_kmesh=0;
  openmx_io_logical(files,"Wannier.Output.kmesh",&output_kmesh,0);
  openmx_io_logical(files,"Wannier.Readin.Overlap.Matrix",&w.read_overlap,0);
  return finish(1);
}
