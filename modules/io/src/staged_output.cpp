#include <openmx/io/staged_output.hpp>
#include "staged_file.hpp"

namespace openmx::io {
void write_staged(const std::string& target, const std::function<void(std::FILE*)>& writer)
{
  detail::StagedFile output(target+".tmp");
  writer(output.stream());
  output.close();
  output.install(target);
}
}
