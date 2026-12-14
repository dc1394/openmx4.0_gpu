#include "calculation_context.hpp"

#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>

extern "C" OpenMXIoDispersion* openmx_core_dispersion_settings(OpenMXCoreContext* context)
{
  return context ? &context->dispersion_settings : nullptr;
}

extern "C" OpenMXDispersionTables* openmx_core_dispersion_tables(OpenMXCoreContext* context)
{
  return context ? &context->dispersion_tables : nullptr;
}

extern "C" int openmx_core_dispersion_tables_allocate(OpenMXCoreContext* context, int version,
    int species, char* error, std::size_t capacity)
{
  if (error && capacity) *error='\0';
  try {
    if (!context || context->implementation.finished())
      throw std::invalid_argument("dispersion tables require an unfinished context");
    if ((version!=2 && version!=3) || species<1)
      throw std::invalid_argument("dispersion tables need version 2 or 3 and at least one species");
    auto owner=std::make_unique<openmx::core::compat::DispersionTablesOwner>(
      version,static_cast<std::size_t>(species));
    context->dispersion_tables=owner->views();
    context->dispersion_owner=std::move(owner);
    return 1;
  } catch (const std::exception& e) {
    if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error,capacity,"unexpected dispersion table allocation failure");
  }
  return 0;
}

extern "C" void openmx_core_dispersion_tables_release(OpenMXCoreContext* context)
{
  if (!context) return;
  context->dispersion_tables=OpenMXDispersionTables{};
  context->dispersion_owner.reset();
}
