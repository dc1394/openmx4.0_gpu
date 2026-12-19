// OpenMX example selection and reporting, originally in Maketest.c and
// Runtest.c by T. Ozaki.
#include <openmx/io/examples.h>
#include <openmx/io/keyword_file.hpp>

#include "examples.hpp"
#include "staged_file.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace openmx::io::examples {
namespace {
namespace fs = std::filesystem;

struct Mode {
  std::string_view suffix;
  const char *directory;
  Quantity quantity;
  bool generate = false;
};

std::optional<Mode> select(std::string_view command)
{
  constexpr std::string_view make = "-maketest", run = "-runtest";
  const bool generate = command.starts_with(make);
  if (!generate && !command.starts_with(run)) return std::nullopt;
  command.remove_prefix(generate ? make.size() : run.size());
  constexpr Mode modes[] = {
      {"", "input_example", Quantity::energy}, {"L", "large_example", Quantity::energy},
      {"L2", "large2_example", Quantity::energy}, {"L3", "large3_example", Quantity::energy},
      {"G", "geoopt_example", Quantity::energy}, {"C", "cellopt_example", Quantity::energy},
      {"CWF", "cwf_example", Quantity::cwf}, {"WF", "wf_example", Quantity::wannier},
      {"NEGF", "negf_example", Quantity::transport}, {"CDDF", "cddf_example", Quantity::dielectric},
      {"DCLNO", "dclno_example", Quantity::energy}};
  for (auto mode : modes) {
    if (command == mode.suffix) {
      mode.generate = generate;
      return mode;
    }
  }
  return std::nullopt;
}

Example describe(const std::string& path, const Mode& mode)
{
  KeywordFile file(path);
  std::string name, directory;
  file.string("System.Name",name,"default");
  file.string("System.CurrentDirectory",directory,"./");
  if (directory == "./") file.string("System.CurrrentDirectory",directory,"./");
  if (file.error_count() || name.empty() || name == "." || name == ".." ||
      fs::path(name).has_parent_path())
    throw std::runtime_error("invalid example name or output directory in " + path);
  // An output must never be compared with itself or overwrite its reference.
  const fs::path out(directory), ref(mode.directory);
  if (fs::equivalent(out,ref))
    throw std::runtime_error("example output directory coincides with references in " + path);
  if (mode.quantity == Quantity::dielectric) {
    int enabled = 0;
    if (file.logical("CDDF.start",enabled,0) != Lookup::found || !enabled)
      throw std::runtime_error("CDDF.start must be enabled in " + path);
  }
  return {path,(out/name).string(),(ref/name).string(),mode.quantity};
}

void visit(const Mode& mode, OpenMXIoExampleRun run, void *user, std::FILE *messages)
{
  std::vector<std::string> inputs;
  for (const auto& item : fs::directory_iterator(mode.directory)) {
    const auto path = item.path().string();
    if (path.ends_with(".dat") && item.is_regular_file()) inputs.push_back(path);
  }
  if (inputs.empty() || inputs.size() > INT_MAX)
    throw std::runtime_error(std::string("invalid number of .dat inputs in ") + mode.directory);
  std::sort(inputs.begin(),inputs.end());
  const std::string result = "runtest"+std::string(mode.suffix)+".result";
  if (messages)
    std::fprintf(messages," %2zu dat files are found in the directory '%s'.\n",inputs.size(),mode.directory);
  std::optional<detail::StagedFile> report;
  if (!mode.generate) report.emplace(result+".tmp");
  double total = 0;
  int index = 0;
  for (const auto& path : inputs) {
    const auto example = describe(path,mode);
    if (run(user,path.c_str(),mode.generate) != 1)
      throw std::runtime_error("example calculation failed for " + path);
    if (mode.generate) generate(example);
    else {
      total += compare(example,++index,report->stream());
      if (!std::isfinite(total)) throw std::runtime_error("elapsed time overflow in " + path);
      // The suite monitor resets its per-case timeout on each complete row.
      if (std::fflush(report->stream()) || std::ferror(report->stream()))
        detail::io_error("cannot write",result);
    }
  }
  if (report) {
    if (mode.quantity != Quantity::dielectric)
      std::fprintf(report->stream(),"\n\nTotal elapsed time (s) %11.2f\n",total);
    report->close();
    report->install(result);
    if (messages) std::fprintf(messages,"\nThe comparison can be found in a file '%s'.\n\n\n",result.c_str());
  } else if (messages) {
    std::fprintf(messages,"\nGenerated reference files are stored in the directory '%s'.\n\n\n",mode.directory);
  }
}
} // namespace
} // namespace openmx::io::examples

extern "C" int openmx_io_is_example_command(const char *command)
{
  return command && openmx::io::examples::select(command).has_value();
}

extern "C" int openmx_io_run_examples(const char *command, OpenMXIoExampleRun run, void *user,
    std::FILE *messages, char *error, size_t capacity)
{
  using namespace openmx::io::examples;
  if (error && capacity) *error = '\0';
  try {
    const auto mode = select(command ? command : "");
    if (!mode || !run) throw std::invalid_argument("invalid OpenMX example command or callback");
    visit(*mode,run,user,messages);
    return 1;
  } catch (const std::exception& issue) {
    if (error && capacity) std::snprintf(error,capacity,"%s",issue.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error,capacity,"unexpected OpenMX example failure");
  }
  return 0;
}
