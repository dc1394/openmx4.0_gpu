#include <openmx/io/geometry_restart.h>

#include <climits>
#include <cstdio>
#include <memory>

namespace {
using File = std::unique_ptr<std::FILE,decltype(&std::fclose)>;

bool valid_format(OpenMXIoGeometryFormat format) {
  return format==OPENMX_IO_GEO_SD || format==OPENMX_IO_GEO_SEQUENCE || format==OPENMX_IO_GEO_EF_SCALE;
}

bool valid_sequence(const OpenMXIoGeometryState& s) {
  return s.local_iteration>0 && s.local_iteration<INT_MAX &&
         s.descent_steps>=0 && s.descent_steps<INT_MAX &&
         s.accelerated_steps>=0 && s.accelerated_steps<INT_MAX &&
         (s.accelerated==0 || s.accelerated==1);
}

// The same field order defines the reader and the writer. A steepest
// descent record must leave both the DIIS schedule and EF predictor intact.
template<class State,class Transfer>
bool transfer(State& s, OpenMXIoGeometryFormat format, Transfer field) {
  if (format==OPENMX_IO_GEO_EF_SCALE)
    return field(&s.previous_energy,1) && field(&s.ef_scale,1);
  if (format==OPENMX_IO_GEO_SEQUENCE &&
      !(field(&s.local_iteration,1) && field(&s.descent_steps,1) &&
        field(&s.accelerated_steps,1) && field(&s.accelerated,1) && field(&s.period,1)))
    return false;
  return field(&s.correct_position,1) && field(&s.scaling,1) &&
         field(&s.user_step,1) && field(s.energy,10);
}
} // namespace

extern "C" int openmx_io_read_geometry_state(const char* path, OpenMXIoGeometryFormat format,
                                             OpenMXIoGeometryState* state) {
  if (!path || !state || !valid_format(format)) return 0;
  File file(std::fopen(path,"rb"),std::fclose);
  if (!file) return 0;
  auto pending=*state;
  if (!transfer(pending,format,[&](auto* data, size_t count) {
    return std::fread(data,sizeof(*data),count,file.get())==count;
  })) return 0;
  if (std::fgetc(file.get())!=EOF || std::ferror(file.get()) ||
      (format==OPENMX_IO_GEO_SEQUENCE && !valid_sequence(pending))) return 0;
  *state=pending;
  return 1;
}

extern "C" int openmx_io_write_geometry_state(const char* path, OpenMXIoGeometryFormat format,
                                              const OpenMXIoGeometryState* state) {
  if (!path || !state || !valid_format(format) ||
      (format==OPENMX_IO_GEO_SEQUENCE && !valid_sequence(*state))) return 0;
  File file(std::fopen(path,"wb"),std::fclose);
  if (!file) return 0;
  if (!transfer(*state,format,[&](const auto* data, size_t count) {
    return std::fwrite(data,sizeof(*data),count,file.get())==count;
  })) return 0;
  return std::fclose(file.release())==0;
}
