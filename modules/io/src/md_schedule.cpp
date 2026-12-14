#include <openmx/io/md_schedule.h>
#include <openmx/io/species.hpp> // openmx_io_keyword_files_current
#include "number.hpp"

#include <climits>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>

extern "C" int openmx_io_read_md_schedule(OpenMXKeywordFiles* files, OpenMXIoMDControl control,
    OpenMXIoMDSchedule* out, char* message, size_t capacity)
{
  if (message && capacity) *message='\0';
  if (!files || !out) return -1;
  auto* file=openmx_io_keyword_files_current(files);
  if (!file) return -1;
  const bool scaling=control==OPENMX_IO_MD_VELOCITY_SCALING;
  const bool pressure=control==OPENMX_IO_MD_PRESSURE;
  if (!scaling && !pressure && control!=OPENMX_IO_MD_THERMOSTAT) return -1;
  const char* name=pressure ? "MD.CellPressureControl" : "MD.TempControl";
  auto fail=[&](const char* reason,int row=0) {
    if (message && capacity) {
      if (row) std::snprintf(message,capacity,"%s row %d: %s\n",name,row,reason);
      else std::snprintf(message,capacity,"%s: %s\n",name,reason);
    }
    return -1;
  };
  try {
    const auto lines=file->block(name);
    if (!lines) return file->find(std::string("<")+name) ? fail("missing closing tag") : 0;

    // Keep whitespace-separated records, including a count on the same
    // line as the first point. The old reader ignored the rest of the
    // line after the final field, including free-form annotations.
    std::istringstream input;
    std::size_t line=0;
    auto number=[&](auto& value) {
      std::string token;
      while (!(input>>token)) {
        if (line==lines->size()) return false;
        const auto& text=(*lines)[line++];
        input.clear();
        input.str(text.substr(0,text.find('#')));
      }
      return openmx::io::detail::decimal(token,value);
    };

    OpenMXIoMDSchedule schedule{};
    if (!number(schedule.count) || schedule.count<1 || schedule.count>OPENMX_IO_MAX_MD_POINTS)
      return fail("expected a count of 1..29");
    for (int i=0;i<schedule.count;++i) {
      auto& p=schedule.points[i];
      if (!number(p.step) || p.step<0 || p.step>INT_MAX ||
          (control!=OPENMX_IO_MD_THERMOSTAT && p.step!=std::floor(p.step)) ||
          (i && p.step<=schedule.points[i-1].step))
        return fail("expected increasing, nonnegative steps",i+1);
      if (scaling && (!number(p.interval) || p.interval<=0))
        return fail("expected a positive scaling interval",i+1);
      if (!number(p.value) || (!pressure && p.value<0))
        return fail(pressure ? "invalid pressure" : "invalid temperature",i+1);
      if (scaling && !number(p.retention)) return fail("invalid scaling coefficient",i+1);
    }
    for (;line<lines->size();++line) {
      const auto pos=(*lines)[line].find_first_not_of(" \t");
      if (pos!=std::string::npos && (*lines)[line][pos]!='#') return fail("extra rows");
    }
    *out=schedule;
    return 1;
  } catch (...) {
    return fail("could not read schedule");
  }
}
