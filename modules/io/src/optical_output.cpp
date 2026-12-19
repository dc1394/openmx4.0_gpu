#include <openmx/io/optical_output.hpp>
#include "staged_file.hpp"
#include <cmath>
#include <filesystem>
#include <optional>
#include <stdexcept>

namespace openmx::io {
namespace {
template<class T>
struct ColumnSet {
  const char* suffix;
  const char* title;
  T OpticalRow::*field;
};
using Tensor = ColumnSet<OpticalTensor>;
using Property = ColumnSet<OpticalComponents>;

constexpr std::array tensors{
    Tensor{".cd_re", "conductivity tensor (real part) , unit = Siemens/meter = Mho/meter = 1/(Ohm*meter)",
           &OpticalRow::conductivity_real},
    Tensor{".cd_im", "conductivity tensor (imaginary part) , unit = Siemens/meter = Mho/meter = 1/(Ohm*meter)",
           &OpticalRow::conductivity_imag},
    Tensor{".df_re", "dielectric function (real part)", &OpticalRow::dielectric_real},
    Tensor{".df_im", "dielectric function (imaginary part)", &OpticalRow::dielectric_imag}};
constexpr std::array properties{
    Property{".refractive_index", "refractive index", &OpticalRow::refractive_index},
    Property{".extinction", "extinction coefficient", &OpticalRow::extinction},
    Property{".absorption", "absorption coefficient (unit = 10^6 1/m)", &OpticalRow::absorption},
    Property{".reflection", "reflection coefficient (%)", &OpticalRow::reflection},
    Property{".transmission", "transmission coefficient (%)", &OpticalRow::transmission}};

void header(std::FILE* stream, const char* title, bool tensor, bool spin)
{
  std::fprintf(stream, "# %s\n", title);
  if (spin) {
    std::fputs("# index: energy-grid=1, xx~zz=2~10, trace=11, up-xx ~ up-zz=12~20, down-xx ~ down-zz=21~29\n", stream);
  } else {
    std::fputs("# index: energy-grid=1, xx=2, xy=3, xz=4, yx=5, yy=6, yz=7, zx=8, zy=9, zz=10", stream);
    std::fputs(tensor ? ", trace=11\n" : "\n", stream);
  }
  std::fputs("#energy-grid(eV)     xx            xy            xz            yx            yy"
             "            yz            zx            zy            zz", stream);
  if (tensor) std::fputs("   (xx+yy+zz)/3", stream);
  if (spin) {
    std::fputs("        up-xx         up-xy         up-xz         up-yx         up-yy         up-yz"
               "         up-zx         up-zy         up-zz", stream);
    std::fputs("       down-xx       down-xy       down-xz       down-yx       down-yy       down-yz"
               "       down-zx       down-zy       down-zz", stream);
  }
  std::fputc('\n', stream);
}

void components(std::FILE* stream, const OpticalComponents& v)
{
  for (double x : v)
    if (!std::isfinite(x)) throw std::invalid_argument("non-finite optical component");
  std::fprintf(stream, "  %12.7f  %12.7f  %12.7f  %12.7f  %12.7f  %12.7f  %12.7f  %12.7f  %12.7f",
               v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
}
} // namespace

void write_optical_spectrum(const std::string& prefix, int channels, std::size_t samples,
                            const std::function<OpticalRow(std::size_t)>& row)
{
  if (prefix.empty() || prefix.find('\0') != std::string::npos ||
      (channels != 1 && channels != 2) || !samples || !row)
    throw std::invalid_argument("invalid optical output path or dimensions");

  constexpr auto count = tensors.size() + properties.size();
  std::array<std::string, count> targets;
  std::array<std::optional<detail::StagedFile>, count> files;
  auto prepare = [&](std::size_t i, const auto& set, bool tensor) {
    auto& target = targets[i];
    target = prefix + set.suffix;
    const auto status = std::filesystem::symlink_status(target);
    if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
      throw std::runtime_error("optical output is not a regular file: " + target);
    files[i].emplace(target + ".tmp");
    header(files[i]->stream(), set.title, tensor, tensor && channels == 2);
  };
  for (std::size_t i=0; i<tensors.size(); ++i) prepare(i, tensors[i], true);
  for (std::size_t i=0; i<properties.size(); ++i) prepare(tensors.size()+i, properties[i], false);

  double previous = 0;
  for (std::size_t k=0; k<samples; ++k) {
    const auto data = row(k);
    if (!std::isfinite(data.energy_ev) || (k ? data.energy_ev <= previous : data.energy_ev != 0))
      throw std::invalid_argument("invalid optical energy grid");
    previous = data.energy_ev;
    for (std::size_t i=0; i<tensors.size(); ++i) {
      auto* stream = files[i]->stream();
      const auto& tensor = data.*tensors[i].field;
      if (!std::isfinite(tensor.mean)) throw std::invalid_argument("non-finite optical trace");
      std::fprintf(stream, " %8.5f", data.energy_ev);
      components(stream, tensor.total);
      std::fprintf(stream, "  %12.7f", tensor.mean);
      if (channels == 2)
        for (const auto& spin : tensor.spin) components(stream, spin);
      std::fputc('\n', stream);
    }
    for (std::size_t i=0; i<properties.size(); ++i) {
      auto* stream = files[tensors.size()+i]->stream();
      std::fprintf(stream, " %8.5f", data.energy_ev);
      components(stream, data.*properties[i].field);
      std::fputc('\n', stream);
    }
    for (std::size_t i=0; i<count; ++i)
      if (std::ferror(files[i]->stream())) detail::io_error("cannot write", targets[i]);
  }
  for (auto& file : files) file->close();
  for (std::size_t i=0; i<count; ++i) files[i]->install(targets[i]);
}
} // namespace openmx::io
