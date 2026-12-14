#include "calculation_context.hpp"

#include <cstdio>
#include <exception>
#include <stdexcept>

extern "C" OpenMXIoWannier* openmx_core_wannier_settings(OpenMXCoreContext* context)
{
  return context ? &context->wannier_settings : nullptr;
}

extern "C" int openmx_core_wannier_projectors_allocate(OpenMXCoreContext* context,
    const OpenMXWannierShape* shape, OpenMXWannierProjectors* views, char* error, std::size_t capacity)
{
  if (error && capacity) *error='\0';
  try {
    if (!context || !shape || !views || context->wannier_projectors || context->implementation.finished())
      throw std::invalid_argument("Wannier projector allocation requires an unfinished empty context, shape and views");
    if (shape->kinds<0 || shape->functions<=0 || shape->text_capacity<2)
      throw std::invalid_argument("invalid Wannier projector dimensions");
    auto owner=std::make_unique<openmx::core::compat::WannierProjectorsOwner>(
      static_cast<std::size_t>(shape->kinds),static_cast<std::size_t>(shape->functions),
      static_cast<std::size_t>(shape->text_capacity));
    *views=owner->views();
    context->wannier_projectors=std::move(owner);
    return 1;
  } catch (const std::exception& e) {
    if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error,capacity,"unexpected Wannier projector allocation failure");
  }
  return 0;
}

extern "C" int openmx_core_wannier_projectors_get(OpenMXCoreContext* context,
    OpenMXWannierProjectors* views, char* error, std::size_t capacity)
{
  if (error && capacity) *error='\0';
  if (!context || !views || context->implementation.finished()) {
    if (error && capacity) std::snprintf(error,capacity,"missing or finished Wannier calculation context");
    return 0;
  }
  *views=context->wannier_projectors ? context->wannier_projectors->views() : OpenMXWannierProjectors{};
  return 1;
}

extern "C" void openmx_core_wannier_projectors_release(OpenMXCoreContext* context)
{
  if (context) context->wannier_projectors.reset();
}
