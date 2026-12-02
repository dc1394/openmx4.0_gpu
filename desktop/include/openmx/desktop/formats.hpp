// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "bandpath.hpp"
#include <filesystem>
#include <functional>
#include <istream>
#include <memory>
#include <ostream>

namespace openmx::desktop {
PlotData read_band(std::istream &input, BandAxis *axis = nullptr);
PlotData read_dos_table(std::istream &input, int spin_channels = 0);
struct Cube {
  Structure structure;
  ScalarGrid grid;
  int dataset_id = 0;
  std::vector<int> dataset_ids;
};
Cube read_cube(std::istream &input, std::size_t dataset = 0, const std::function<bool()> &cancel = {});
Cube read_openmx_binary_cube(std::istream &input);
void write_cube(std::ostream &output, const Cube &cube);
struct FermiData {
  std::vector<ScalarGrid> bands;
  Cell reciprocal;
  int grid_type = 1;
};
FermiData read_frmsf(std::istream &input);
// OpenMX .md columns 8–10 hold the pre-integration ionic velocities in m/s.
Frame read_xyz_frame(std::istream &input, const Structure *reference = nullptr,
                     std::vector<Vec3> *velocities = nullptr);
void write_xyz(std::ostream &output, const Frame &frame);
// Offsets only: long trajectories do not keep every atom at every step in RAM.
class Trajectory {
public:
  explicit Trajectory(std::filesystem::path path, Structure reference = {});
  void refresh();
  void relocate(const std::filesystem::path &path) { path_ = path; }
  std::size_t size() const { return offsets_.size(); }
  Frame frame(std::size_t index, std::vector<Vec3> *velocities = nullptr) const;

private:
  std::filesystem::path path_;
  std::shared_ptr<const Structure> reference_;
  std::streamoff next_ = 0;
  std::vector<std::streampos> offsets_;
};
using CifBlockSelector = std::function<std::size_t(const std::vector<std::string>&)>;
Structure read_cif(std::istream &input, char *centering = nullptr, const CifBlockSelector &select = {});
Structure cif_primitive_cell(const Structure &conventional, char centering);
void write_cif(std::ostream &output, const Structure &structure);
void write_plot_csv(std::ostream &output, const PlotData &data);
} // namespace openmx::desktop
