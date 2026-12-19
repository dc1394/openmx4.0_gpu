#include <openmx/io/optical_output.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
using openmx::io::OpticalRow;
using openmx::io::write_optical_spectrum;

void require(bool ok, const char* message)
{
  if (!ok) throw std::runtime_error(message);
}

struct Directory {
  fs::path path = fs::temp_directory_path() / ("openmx-optical-" +
      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  Directory() { require(fs::create_directory(path), "cannot reserve test directory"); }
  ~Directory() { std::error_code ignored; fs::remove_all(path, ignored); }
};

OpticalRow sample(std::size_t k)
{
  OpticalRow row{};
  row.energy_ev = k*0.25;
  int index = 0;
  for (auto* tensor : {&row.conductivity_real, &row.conductivity_imag,
                       &row.dielectric_real, &row.dielectric_imag}) {
    tensor->total.fill(++index);
    tensor->mean = -index;
    tensor->spin[0].fill(2*index);
    tensor->spin[1].fill(3*index);
  }
  for (auto* property : {&row.refractive_index, &row.extinction, &row.absorption,
                         &row.reflection, &row.transmission})
    property->fill(++index);
  return row;
}

void layout(const std::string& prefix, int channels)
{
  std::size_t next = 0;
  write_optical_spectrum(prefix, channels, 3, [&](std::size_t k) {
    require(k == next++, "output recomputed or skipped a row");
    return sample(k);
  });
  require(next == 3, "wrong row count");
  int index = 0;
  for (const char* suffix : {".cd_re", ".cd_im", ".df_re", ".df_im", ".refractive_index",
                             ".extinction", ".absorption", ".reflection", ".transmission"}) {
    const bool tensor = ++index <= 4;
    std::ifstream input(prefix + suffix);
    std::string line;
    for (int h=0; h<3; ++h) {
      require(std::getline(input,line) && line.starts_with('#'), "missing header");
      if (h == 1) require((line.find("trace") != std::string::npos) == tensor, "wrong trace header");
    }
    for (int k=0; k<3; ++k) {
      require(bool(std::getline(input,line)), "missing data row");
      std::istringstream in(line);
      std::vector<double> values;
      for (double x; in >> x;) values.push_back(x);
      const std::size_t count = tensor ? (channels == 2 ? 29 : 11) : 10;
      require(in.eof() && values.size() == count && values[0] == 0.25*k, "wrong columns");
      for (int i=1; i<=9; ++i) {
        require(values[i] == index, "wrong property");
        if (tensor && channels == 2)
          require(values[10+i] == 2*index && values[19+i] == 3*index, "wrong spin order");
      }
      if (tensor) require(values[10] == -index, "missing mean");
    }
    require(!std::getline(input,line), "unexpected rows");
  }
}

void failure(const fs::path& dir, const std::string& prefix, std::string_view test)
{
  const auto original = prefix + ".cd_re";
  std::ofstream(original) << "original";
  const auto obstacle = prefix + (test == "blocked" ? ".transmission" : ".absorption.tmp");
  if (test == "blocked" || test == "existing") fs::create_directory(obstacle);
  try {
    write_optical_spectrum(prefix, 2, 3, [&](std::size_t k) {
      auto row = sample(k);
      if (test == "invalid" && k == 2) row.dielectric_real.spin[1][8] = std::numeric_limits<double>::infinity();
      if (test == "grid" && k == 2) row.energy_ev = 0.0;
      if (test == "producer" && k == 1) throw std::runtime_error("producer failed");
      return row;
    });
  } catch (const std::exception& e) {
    if (test == "blocked" || test == "existing") {
      require(fs::is_directory(obstacle), "obstacle was removed");
      require(std::string_view(e.what()).find(obstacle) != std::string_view::npos, "missing path");
    }
    std::string content;
    require(std::ifstream(original) >> content && content == "original", "old result overwritten");
    for (const auto& item : fs::directory_iterator(dir))
      require(item.path() == original || item.path() == obstacle, "staged file leaked");
    return;
  }
  throw std::runtime_error("unexpected success");
}
} // namespace

int main(int argc, char** argv) try {
  require(argc == 2, "specify case");
  Directory dir;
  const auto prefix = (dir.path / "spectrum").string();
  if (std::string_view(argv[1]) == "layout") {
    layout(prefix, 1);
    layout(prefix, 2);
  } else {
    failure(dir.path, prefix, argv[1]);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
