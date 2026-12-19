// Output fields and normalization follow OpenMX 4.0 Runtest.c (T. Ozaki).
#include "examples.hpp"
#include "number.hpp"
#include "staged_file.hpp"
#include <openmx/io/keyword_file.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace openmx::io::examples {
namespace {
using detail::StagedFile;

[[noreturn]] void invalid(const std::string& path, const std::string& reason)
{
  throw std::runtime_error(path+": "+reason);
}

std::string_view token(std::string_view& line)
{
  constexpr auto space = " \t\r\n";
  const auto begin = line.find_first_not_of(space);
  line.remove_prefix(begin == line.npos ? line.size() : begin);
  const auto end = line.find_first_of(space);
  const auto item = line.substr(0,end);
  line.remove_prefix(item.size());
  return item;
}

template<class T>
T number(std::string_view& line, const std::string& path)
{
  T value;
  if (!detail::decimal(token(line),value)) invalid(path,"missing or invalid number");
  return value;
}

std::optional<double> optional_value(KeywordFile& file, const char *key)
{
  double value;
  const auto status = file.real(key,value,0);
  if (status == Lookup::invalid) invalid(file.path(),std::string("invalid ")+key);
  if (status == Lookup::found) return value;
  return std::nullopt;
}

double required(KeywordFile& file, const char *key)
{
  const auto value = optional_value(file,key);
  if (!value) invalid(file.path(),std::string("missing ")+key);
  return *value;
}

struct Result {
  std::array<int,3> grid{};
  int atoms = 0;
  double energy = 0, force = 0;
  std::optional<double> first, second;
};

Result read_result(KeywordFile& file, Quantity kind)
{
  Result result;
  if (const auto value = optional_value(file,"Utot.")) {
    result.energy = *value;
  } else {
    // Cluster-LNO writes the total using the alternate "Utot = value" format.
    std::array<std::string,2> fields;
    if (file.strings("Utot",fields,{}) != Lookup::found || fields[0] != "=" ||
        !detail::decimal(fields[1],result.energy))
      invalid(file.path(),"missing or invalid Utot");
  }
  const char *keys[] = {"Num.Grid1.","Num.Grid2.","Num.Grid3."};
  for (int i = 0; i < 3; ++i) {
    if (file.integer(keys[i],result.grid[i],0) != Lookup::found || result.grid[i] <= 0)
      invalid(file.path(),std::string("missing or invalid ")+keys[i]);
  }
  const auto rows = file.block("coordinates.forces");
  if (!rows || rows->empty()) invalid(file.path(),"missing coordinates.forces block");
  std::string_view header = rows->front();
  result.atoms = number<int>(header,file.path());
  if (result.atoms <= 0 || rows->size()-1 != static_cast<std::size_t>(result.atoms))
    invalid(file.path(),"invalid coordinates.forces count");
  for (std::size_t i = 1; i < rows->size(); ++i) {
    std::string_view line = (*rows)[i];
    if (number<int>(line,file.path()) != static_cast<int>(i) || token(line).empty())
      invalid(file.path(),"invalid atom in coordinates.forces");
    for (int axis = 0; axis < 3; ++axis) number<double>(line,file.path());
    const double x = number<double>(line,file.path());
    const double y = number<double>(line,file.path());
    const double z = number<double>(line,file.path());
    if (!token(line).empty()) invalid(file.path(),"unexpected field in coordinates.forces");
    result.force += x+y+z;
  }
  if (!std::isfinite(result.force)) invalid(file.path(),"invalid total force");
  if (kind == Quantity::cwf) result.first = required(file,"DM_func.");
  if (kind == Quantity::wannier) {
    result.first = required(file,"Sum.of.Spreads.");
    result.second = required(file,"Total.Omega.=");
  }
  if (kind == Quantity::transport) {
    result.first = optional_value(file,"Sum.Eigentrans.k0.E0.S0");
    result.second = optional_value(file,"Max.Currentdensity");
  }
  return result;
}

double difference(double x, double y)
{
  const double value = std::abs(x-y);
  if (!std::isfinite(value)) throw std::runtime_error("non-finite example difference");
  return value;
}

void compare_result(std::FILE *report, const Example& example, int index, double seconds,
                    const Result& value, const Result& reference)
{
  if (value.atoms != reference.atoms) invalid(example.input,"different atom counts");
  if (value.first.has_value() != reference.first.has_value() ||
      value.second.has_value() != reference.second.has_value())
    invalid(example.input,"transport output fields differ from reference");
  if (value.grid != reference.grid)
    std::fputs("  Invalid comparison due to the different number of grids.\n"
               "  You may use a different radix for FFT.\n",report);
  std::fprintf(report,"%4d  %-32.30s Elapsed time(s)=%8.2f  ",index,example.input.c_str(),seconds);
  const auto delta = [](auto x, auto y) { return difference(x.value_or(0),y.value_or(0)); };
  const double first = delta(value.first,reference.first);
  const double second = delta(value.second,reference.second);
  if (example.quantity == Quantity::cwf) {
    std::fprintf(report,"diff DM_func=%15.12f\n",first);
  } else if (example.quantity == Quantity::wannier) {
    std::fprintf(report,"diff spread=%15.12f  diff Omega=%15.12f\n",first,second);
  } else {
    std::fprintf(report,"diff Utot=%15.12f  diff Force=%15.12f\n",
                 difference(value.energy,reference.energy),difference(value.force,reference.force));
    if (example.quantity == Quantity::transport)
      std::fprintf(report,"                                       diff EigenChannel=%15.12f  diff CurrentDensity=%15.12f\n",
                   first,second);
  }
}

struct Spectrum {
  std::string path, line;
  std::ifstream input;
  std::array<double,29> values{};

  explicit Spectrum(std::string file) : path(std::move(file)), input(path)
  {
    if (!input) invalid(path,"cannot open dielectric spectrum");
    for (int i = 0; i < 3; ++i)
      if (!std::getline(input,line) || !line.starts_with('#')) invalid(path,"missing spectrum header");
  }

  void read(int columns)
  {
    if (!std::getline(input,line)) invalid(path,"short dielectric spectrum");
    std::string_view row = line;
    for (int i = 0; i < columns; ++i) values[i] = number<double>(row,path);
    if (!token(row).empty()) invalid(path,"unexpected spectrum column");
  }

  void finish()
  {
    while (std::getline(input,line)) {
      std::string_view row = line;
      if (!token(row).empty()) invalid(path,"extra spectrum row");
    }
    if (input.bad() || !input.eof()) invalid(path,"cannot read dielectric spectrum");
  }
};

// Both input files and all dimensions must be valid before a difference
// can be reported. Read one complete pair at a time, including the dc row.
std::array<double,2> spectra(const Example& example, bool compare)
{
  KeywordFile file(example.input);
  int points, spin;
  constexpr Choice modes[] = {{"off",0},{"on",1},{"nc",3}};
  if (file.choice("scf.SpinPolarization",spin,modes) == Lookup::invalid ||
      file.integer("CDDF.frequency.grid.total_number",points,10000) == Lookup::invalid || points <= 0)
    invalid(example.input,"invalid optical dimensions");
  const int columns = spin ? 29 : 11;
  const double maximum = optional_value(file,"CDDF.maximum_energy").value_or(10);
  const double minimum = optional_value(file,"CDDF.minimum_energy").value_or(0);
  const double normalization = 10.0*(maximum-minimum);
  if (!(normalization > 0) || !std::isfinite(normalization))
    invalid(example.input,"invalid optical energy range");
  std::array<double,2> result{};
  for (int i = 0; i < 2; ++i) {
    const char *ext = i ? ".df_im" : ".df_re";
    Spectrum value(example.output+ext);
    std::optional<Spectrum> reference;
    if (compare) reference.emplace(example.reference+ext);
    double total = 0;
    for (std::size_t k = 0; k <= static_cast<std::size_t>(points); ++k) {
      value.read(columns);
      if (reference) {
        reference->read(columns);
        for (int j = 0; j < columns; ++j)
          total += difference(value.values[j],reference->values[j]);
      }
    }
    value.finish();
    if (reference) reference->finish();
    result[i] = total/normalization;
    if (!std::isfinite(result[i])) invalid(value.path,"overflow comparing dielectric spectra");
  }
  return result;
}

double elapsed(KeywordFile& file)
{
  const double seconds = required(file,"Elapsed.Time.");
  if (seconds < 0) invalid(file.path(),"negative elapsed time");
  return seconds;
}

void stage_reference(StagedFile& stage, const std::string& path)
{
  auto source = detail::open_file(path,"rb");
  std::array<char,16384> buffer;
  while (const auto n = std::fread(buffer.data(),1,buffer.size(),source.get()))
    if (std::fwrite(buffer.data(),1,n,stage.stream()) != n) detail::io_error("cannot copy",path);
  if (std::ferror(source.get())) detail::io_error("cannot read",path);
  stage.close();
}
} // namespace

void generate(const Example& example)
{
  const bool optical = example.quantity == Quantity::dielectric;
  KeywordFile file(example.output+".out");
  elapsed(file);
  if (optical) spectra(example,false);
  else read_result(file,example.quantity);
  const char *extensions[] = {".out",".df_re",".df_im"};
  const int count = optical ? 3 : 1;
  std::array<std::optional<StagedFile>,3> stages;
  for (int i = 0; i < count; ++i) {
    const auto target = example.reference+extensions[i];
    const auto status = std::filesystem::symlink_status(target);
    if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
      invalid(target,"invalid reference target");
    stages[i].emplace(target+".tmp");
    stage_reference(*stages[i],example.output+extensions[i]);
  }
  for (int i = 0; i < count; ++i) stages[i]->install(example.reference+extensions[i]);
}

double compare(const Example& example, int index, std::FILE *report)
{
  KeywordFile file(example.output+".out");
  const double seconds = elapsed(file);
  if (example.quantity == Quantity::dielectric) {
    const auto difference = spectra(example,true);
    std::fprintf(report,"%4d  %-42.40s Elapsed time(s)=%8.2f  diff Real=%15.12f  diff Imag=%15.12f\n",
                 index,example.input.c_str(),seconds,difference[0],difference[1]);
  } else {
    KeywordFile reference(example.reference+".out");
    compare_result(report,example,index,seconds,read_result(file,example.quantity),
                   read_result(reference,example.quantity));
  }
  return seconds;
}
} // namespace openmx::io::examples
