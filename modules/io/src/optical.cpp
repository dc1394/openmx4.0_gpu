#include <openmx/io/optical.h>

#include <climits>
#include <cmath>
#include <cstdio>

namespace {
bool gamma_only(const int grid[3])
{
  return grid[0] == 1 && grid[1] == 1 && grid[2] == 1;
}
} // namespace

extern "C" int openmx_io_read_optical(OpenMXKeywordFiles *files, const int scf_grid[3],
    int spin_mode, OpenMXIoOptical *out, char *error, size_t capacity)
{
  if (error && capacity) *error = '\0';
  const auto fail = [&](const char *message) {
    if (error && capacity) std::snprintf(error,capacity,"%s",message);
    return 0;
  };
  if (!files || !scf_grid || !out || !openmx_io_depth(files) ||
      (spin_mode != 0 && spin_mode != 1 && spin_mode != 3))
    return fail("invalid CDDF input or spin mode");
  for (int i = 0; i < 3; ++i)
    if (scf_grid[i] <= 0) return fail("scf.Kgrid requires three positive dimensions");

  OpenMXIoOptical value{};
  // Retain diagnostics for the historical analysis and progress keywords.
  // They have no effect on the solver or on memory requirements.
  int analysis, progress;
  double energy, cutoff;
  if (openmx_io_logical(files,"CDDF.start",&value.enabled,0) < 0 ||
      openmx_io_double(files,"CDDF.FWHM",&value.fwhm_ev,0.2) < 0 ||
      openmx_io_double(files,"CDDF.maximum_energy",&value.maximum_ev,10.0) < 0 ||
      openmx_io_double(files,"CDDF.minimum_energy",&value.minimum_ev,0.0) < 0 ||
      openmx_io_double(files,"CDDF.additional_maximum_energy",&value.additional_ev,0.0) < 0 ||
      openmx_io_int(files,"CDDF.frequency.grid.total_number",&value.points,10000) < 0 ||
      openmx_io_logical(files,"CDDF.analysis",&analysis,0) < 0 ||
      openmx_io_double(files,"CDDF.analysis.energy",&energy,3.0) < 0 ||
      openmx_io_double(files,"CDDF.analysis.cutoff",&cutoff,10.0) < 0 ||
      openmx_io_int(files,"CDDF.approach",&value.approach,0) < 0 ||
      openmx_io_double(files,"CDDF.shift_ChemP",&value.shift_ev,0.0) < 0 ||
      openmx_io_intv(files,"CDDF.Kgrid",3,value.grid,scf_grid) < 0 ||
      openmx_io_int(files,"CDDF.printk",&progress,0) < 0)
    return fail("invalid CDDF keyword value");

  // Preserve the original cluster/band consistency check even with CDDF off.
  if (gamma_only(scf_grid) != gamma_only(value.grid))
    return fail("scf.Kgrid and CDDF.Kgrid must both use the same solver (Cluster or Band)");
  if (spin_mode == 3) value.approach = 1;
  if (value.enabled) {
    int points = 1;
    for (const int n : value.grid) {
      if (n <= 0 || n > INT_MAX/points)
        return fail("CDDF.Kgrid requires positive dimensions with a product fitting in int");
      points *= n;
    }
    if (value.approach != 0 && value.approach != 1)
      return fail("CDDF.approach must be 0 or 1");
    if (value.points <= 0) return fail("CDDF.frequency.grid.total_number must be positive");
    if (!(value.fwhm_ev > 0) || !std::isfinite(value.fwhm_ev))
      return fail("CDDF.FWHM must be finite and positive");
    const double range = value.maximum_ev-value.minimum_ev;
    if (!(range > 0) || !std::isfinite(range))
      return fail("CDDF.maximum_energy and CDDF.minimum_energy must give a finite positive range");
    if (!std::isfinite(range+value.additional_ev))
      return fail("CDDF.additional_maximum_energy must give a finite energy window");
    if (!std::isfinite(value.shift_ev)) return fail("CDDF.shift_ChemP must be finite");
  }
  *out = value;
  return 1;
}
