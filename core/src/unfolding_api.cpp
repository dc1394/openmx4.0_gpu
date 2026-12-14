#include "calculation_context.hpp"

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

namespace {

void refresh(OpenMXCoreContext& context)
{
  const auto& input=context.unfolding_input;
  auto& view=context.unfolding_view;
  view.settings=input.settings;
  view.atom_map=input.atom_map.empty() ? nullptr : input.atom_map.data();
  view.kpoints=input.kpoints.empty() ? nullptr : input.kpoints.data();
  view.path=input.path.empty() ? nullptr : input.path.data();
}

}  // namespace

extern "C" int openmx_core_unfolding_read(OpenMXCoreContext* context, OpenMXKeywordFiles* files,
    const OpenMXIoUnfoldingCell* cell, const OpenMXIoUnfoldingStreams* streams,
    char* error, std::size_t capacity)
{
  if (error && capacity) *error='\0';
  try {
    if (!context || context->implementation.finished())
      throw std::invalid_argument("unfolding input requires an unfinished context");
    if (!cell) throw std::invalid_argument("unfolding input requires the cell");
    const OpenMXIoUnfoldingStreams quiet{};
    // Read aside so that a failed allocation keeps the previous input.
    openmx::io::UnfoldingInput input;
    const int status=openmx::io::read_unfolding(files,*cell,streams ? *streams : quiet,input);
    context->unfolding_input=std::move(input);
    refresh(*context);
    return status;
  } catch (const std::exception& e) {
    if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error,capacity,"unexpected unfolding input failure");
  }
  return -1;
}

extern "C" const OpenMXUnfoldingInput* openmx_core_unfolding(OpenMXCoreContext* context)
{
  return context ? &context->unfolding_view : nullptr;
}
