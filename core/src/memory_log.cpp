#include "calculation_context.hpp"

#include <cerrno>
#include <cstring>
#include <new>

extern "C" OpenMXMemoryLog* openmx_core_memory_log(OpenMXCoreContext* context)
{
  return context ? &context->memory_log : nullptr;
}

namespace {
// Latch the first error. Losing an optional diagnostic must not interrupt
// a collective calculation or turn later writes into null stream accesses.
void failure(OpenMXMemoryLog& log, int code)
{
  int expected = 0;
  log.error.compare_exchange_strong(expected, code ? code : EIO);
}

void line(OpenMXMemoryLog& log, const char* label, double mib)
{
  if (std::fprintf(log.file.get(), "Memory: %-45s %10.2f MBytes\n", label, mib) < 0 ||
      std::fflush(log.file.get()))
    failure(log, errno);
}
} // namespace

extern "C" void openmx_memory_begin(OpenMXMemoryLog* log, int enabled,
                                     const char* directory, const char* name, int rank)
{
  if (!log) return;
  log->file.reset();
  log->path.clear();
  log->sections.clear();
  log->total = 0;
  log->error = 0;
  log->enabled = enabled != 0;
  if (!log->enabled) return;
  if (!directory || !name || !*name || rank < 0) {
    failure(*log, EINVAL);
    return;
  }
  try {
    log->path = std::string(directory) + name + ".memory" + std::to_string(rank);
    log->file.reset(std::fopen(log->path.c_str(), "w"));
    if (!log->file) failure(*log, errno);
  } catch (const std::bad_alloc&) {
    failure(*log, ENOMEM);
  } catch (...) {
    failure(*log, EIO);
  }
}

extern "C" int openmx_memory_enabled(const OpenMXMemoryLog* log)
{
  return log && log->enabled;
}

extern "C" int openmx_memory_first(OpenMXMemoryLog* log, const char* section)
{
  if (!openmx_memory_enabled(log) || !section) return 0;
  try {
    std::lock_guard<std::mutex> guard(log->mutex);
    if (!log->file || log->error || log->sections.find(section) != log->sections.end()) return 0;
    log->sections.emplace(section);
    return 1;
  } catch (const std::bad_alloc&) {
    failure(*log, ENOMEM);
  } catch (...) {
    failure(*log, EIO);
  }
  return 0;
}

extern "C" void openmx_memory_record(OpenMXMemoryLog* log, const char* name, std::size_t bytes)
{
  if (!openmx_memory_enabled(log)) return;
  try {
    std::lock_guard<std::mutex> guard(log->mutex);
    if (!log->file || log->error) return;
    if (!name) {
      failure(*log, EINVAL);
      return;
    }
    const double mib = static_cast<double>(bytes) / (1024 * 1024);
    log->total += mib;
    line(*log, name, mib);
  } catch (...) {
    failure(*log, EIO);
  }
}

extern "C" int openmx_memory_finish(OpenMXMemoryLog* log, char* error, std::size_t capacity)
{
  if (error && capacity) *error = '\0';
  if (!openmx_memory_enabled(log)) return 1;
  log->enabled = false;
  if (log->file && !log->error) line(*log, "total", static_cast<double>(log->total));
  if (log->file && std::fclose(log->file.release())) failure(*log, errno);
  if (log->error && error && capacity)
    std::snprintf(error, capacity, "cannot write %s: %s", log->path.c_str(), std::strerror(log->error));
  return log->error == 0;
}
