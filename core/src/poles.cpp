#include <openmx_core_poles.h>
#include "calculation_context.hpp"
#include <cstdio>

extern "C" OpenMXCorePoleSettings* openmx_core_pole_settings(OpenMXCoreContext* context)
{
  return context ? &context->pole_settings : nullptr;
}

extern "C" int openmx_core_poles_prepare(OpenMXCoreContext* context, int egac, double beta,
    int atoms, int ranks, int rank, OpenMXScfEigenSolve solve,
    void* user, char* error, size_t capacity)
{
  const auto fail = [=](const char* message) {
    if (error && capacity) std::snprintf(error, capacity, "%s", message);
    return 0;
  };
  if (!context) return fail("missing pole calculation");
  const auto& input = context->pole_settings;
  const auto contour = !egac ? OPENMX_SCF_CLUSTER2 :
      input.continuation ? OPENMX_SCF_EGAC_AC : OPENMX_SCF_EGAC;
  OpenMXEgacLayout layout{};
  if (egac && input.diis_history < 2)
    return fail("scf.DIIS.History.EGAC must be at least 2");

  decltype(context->poles) pending(openmx_scf_poles_create(contour,
      egac ? input.egac_count : input.cluster_count, beta, solve, user, error, capacity));
  if (!pending) return 0;
  if (egac) {
    const auto table = openmx_scf_poles_view(pending.get()).density;
    if (!openmx_scf_jobs_init(&layout.jobs, atoms, input.spin_channels, table.count, ranks, rank))
      return fail("invalid or overflowing EGAC job dimensions");
    layout.diis_history = input.diis_history;
    layout.green_function = input.green_function;
  }
  context->poles = std::move(pending);
  context->egac_layout = layout;
  context->mu_history = {};
  return 1;
}

extern "C" OpenMXCorePoleView openmx_core_poles_view(OpenMXCoreContext* context)
{
  if (!context || !context->poles) return {};
  return {openmx_scf_poles_view(context->poles.get()), context->egac_layout, &context->mu_history};
}
