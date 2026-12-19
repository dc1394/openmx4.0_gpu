#include <openmx/io/unfolding_output.hpp>
#include <array>
#include <cerrno>
#include <climits>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace openmx::io {
namespace {
struct FileCloser {
  void operator()(std::FILE* stream) const noexcept { std::fclose(stream); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

[[noreturn]] void io_error(const char* operation, const std::string& path)
{
  const int code = errno;
  throw std::system_error(code ? code : EIO, std::generic_category(), std::string(operation) + " " + path);
}

File open_file(const std::string& path, const char* mode)
{
  File file(std::fopen(path.c_str(), mode));
  if (!file) io_error("cannot open", path);
  return file;
}

void close_file(File& file, const std::string& path)
{
  const bool failed = std::ferror(file.get());
  if (std::fclose(file.release()) || failed) io_error("cannot finish writing", path);
}

void copy_file(const std::string& path, std::FILE* out, const std::string& target)
{
  auto in = open_file(path, "rb");
  std::array<char, 65536> buffer;
  for (;;) {
    const auto n = std::fread(buffer.data(), 1, buffer.size(), in.get());
    if (n && std::fwrite(buffer.data(), 1, n, out) != n) io_error("cannot write", target);
    if (n != buffer.size()) break;
  }
  if (std::ferror(in.get())) io_error("cannot read", path);
  if (std::fclose(in.release())) io_error("cannot close", path);
}

const char* angular_label(int l, int component)
{
  constexpr const char* labels[] = {
    "s          ", "px         ", "py         ", "pz         ",
    "d3z^2-r^2  ", "dx^2-y^2   ", "dxy        ", "dxz        ", "dyz        ",
    "f5z^2-3r^2 ", "f5xz^2-xr^2", "f5yz^2-yr^2", "fzx^2-zy^2 ", "fxyz       ",
    "fx^3-3*xy^2", "f3yx^2-y^3 ",
    "g1         ", "g2         ", "g3         ", "g4         ", "g5         ",
    "g6         ", "g7         ", "g8         ", "g9         "
  };
  if (l < 0 || l > 4 || component < 0 || component > 2*l)
    throw std::invalid_argument("invalid unfolding angular component");
  return labels[l*l+component];
}
} // namespace

// Files are removed only by the writer which successfully created them.
// A failed open must never remove the file or directory that blocked it.
class UnfoldingOutput::Fragment {
 public:
  explicit Fragment(std::string path)
      : path_(std::move(path)), file_(open_file(path_, "wbx")) {}
  ~Fragment() {
    file_.reset();
    if (!path_.empty()) std::remove(path_.c_str());
  }
  std::FILE* stream() const { return file_.get(); }
  void close() { close_file(file_, path_); }
  void install(const std::string& target) {
    if (std::rename(path_.c_str(), target.c_str())) io_error("cannot install", target);
    path_.clear();
  }
 private:
  std::string path_;
  File file_;
};

UnfoldingOutput::UnfoldingOutput(const char* directory, const char* name, int spin, int rank,
                                 int ranks, int orbitals)
    : spin_(spin), ranks_(ranks), orbitals_(orbitals)
{
  if (!directory || !name || !*name || ranks <= 0 || rank < 0 || rank >= ranks || orbitals <= 0 ||
      (spin != 0 && spin != 1 && spin != 3))
    throw std::invalid_argument("invalid unfolding output dimensions or path");
  name_ = name;
  prefix_ = directory + name_;
  for (int channel = 0; channel < (spin == 1 ? 2 : 1); ++channel) {
    const char* suffix = spin == 3 ? "" : channel == 0 ? "up" : "dn";
    targets_.push_back(prefix_ + ".unfold_tot" + suffix);
    targets_.push_back(prefix_ + ".unfold_orb" + suffix);
  }
  for (const auto& target : targets_)
    parts_.push_back(std::make_unique<Fragment>(part_name(target, rank)));
}

UnfoldingOutput::~UnfoldingOutput() = default;

std::string UnfoldingOutput::part_name(const std::string& target, int rank) const
{
  const auto id = std::to_string(rank);
  const auto width = std::to_string(ranks_).size();
  return target + "_" + std::string(width-id.size(), '0') + id;
}

void UnfoldingOutput::write(int channel, double distance, std::span<const double> energies,
                            double mu, double total, std::span<const double> weights) noexcept
{
  if (closed_ || failed_ || channel < 0 || std::size_t(channel) >= parts_.size()/2 ||
      weights.size() != std::size_t(orbitals_)) {
    failed_ = true;
    return;
  }
  auto* totals = parts_[2*channel]->stream();
  auto* orbitals = parts_[2*channel+1]->stream();
  for (const double e : energies) {
    const double energy = (e-mu) * OPENMX_IO_HARTREE_EV;
    std::fprintf(totals, "%f %f %10.7f\n", distance, energy, total);
    std::fprintf(orbitals, "%f %f ", distance, energy);
    for (const double weight : weights) std::fprintf(orbitals, "%e ", weight);
    std::fputc('\n', orbitals);
  }
}

void UnfoldingOutput::close()
{
  if (closed_ || failed_) throw std::runtime_error("invalid unfolding output state or channel");
  closed_ = true;
  failed_ = true;
  for (auto& part : parts_) part->close();
  failed_ = false;
}

void UnfoldingOutput::publish(const UnfoldingReport& report)
{
  if (!closed_ || failed_ || published_) throw std::logic_error("unfolding fragments are not ready");
  if (report.orbitals.size() != std::size_t(orbitals_) || report.points.empty() ||
      report.points.size() > INT_MAX || report.segments.empty())
    throw std::invalid_argument("inconsistent unfolding report shape");
  for (const auto& o : report.orbitals) {
    if (!o.species || !*o.species || o.atom <= 0 || o.radial < 0)
      throw std::invalid_argument("invalid unfolding orbital metadata");
    angular_label(o.angular, o.component);
  }

  // Finish every stream before replacing any existing result. The calling
  // solver keeps all ranks alive here, so an empty part is valid, a missing
  // one is an error, and the filenames sort in the original MPI rank order.
  auto targets = targets_;
  targets.push_back(prefix_ + ".unfold_plotexample");
  std::vector<std::unique_ptr<Fragment>> staged;
  for (std::size_t i = 0; i < targets.size(); ++i) {
    const auto& target = targets[i];
    if (std::filesystem::is_directory(target))
      throw std::runtime_error("unfolding target is a directory: " + target);
    auto part = std::make_unique<Fragment>(target + ".tmp");
    if (i == targets_.size()) {
      plot(part->stream(), report);
    } else {
      for (int rank = 0; rank < ranks_; ++rank)
        copy_file(part_name(target, rank), part->stream(), target);
    }
    part->close();
    staged.push_back(std::move(part));
  }
  const auto ev = prefix_ + ".EV";
  auto file = open_file(ev, "a");
  summary(file.get(), report);
  close_file(file, ev);
  for (std::size_t i = 0; i < staged.size(); ++i) staged[i]->install(targets[i]);
  published_ = true;
}

void UnfoldingOutput::plot(std::FILE* file, const UnfoldingReport& report) const
{
  const double lower = report.lower_bound * OPENMX_IO_HARTREE_EV;
  const double upper = report.upper_bound * OPENMX_IO_HARTREE_EV;
  const auto segments = report.segments;
  const double end = segments.back().end;
  for (const auto& segment : segments) {
    if (!std::memchr(segment.first, 0, sizeof(segment.first)) ||
        !std::memchr(segment.last, 0, sizeof(segment.last)))
      throw std::invalid_argument("unterminated unfolding path label");
  }
  std::fprintf(file, "set yrange [%f:%f]\nset ylabel 'Energy (eV)'\n", lower, upper);
  std::fprintf(file, "set xtics('%s' %f", segments.front().first, segments.front().start);
  for (std::size_t i = 0; i+1 < segments.size(); ++i) {
    if (std::strcmp(segments[i+1].first, segments[i].last) == 0)
      std::fprintf(file, ",'%s' %f", segments[i].last, segments[i].end);
    else
      std::fprintf(file, ",'%s/%s' %f", segments[i+1].first, segments[i].last, segments[i].end);
  }
  if (report.points.size() > 1) std::fprintf(file, ",'%s' %f", segments.back().last, end);
  std::fprintf(file, ")\n");
  if (end > 0.0) std::fprintf(file, "set xrange [0:%f]\n", end);
  else std::fprintf(file, "set xrange [-0.5:0.5]\n");
  std::fprintf(file, "set arrow nohead from 0,0 to %f,0\n", end);
  for (std::size_t i = 0; i+1 < segments.size(); ++i)
    std::fprintf(file, "set arrow nohead from %f,%f to %f,%f\n", segments[i].end, lower, segments[i].end, upper);
  std::fprintf(file, "set style circle radius 0\n");
  std::fprintf(file, "plot '%s.unfold_tot%s' using 1:2:($3)*0.05 notitle with circles lc rgb 'red'\n",
               name_.c_str(), spin_ == 3 ? "" : "up");
}

void UnfoldingOutput::summary(std::FILE* file, const UnfoldingReport& report) const
{
  const char* suffix = spin_ == 3 ? "" : spin_ == 1 ? "up(dn)" : "up";
  std::fprintf(file,
      "\n"
      "***********************************************************\n"
      "***********************************************************\n"
      "          Unfolding calculation for band structure         \n"
      "***********************************************************\n"
      "***********************************************************\n"
      "                                                                          \n"
      " Origin of the Reference cell is set to (%f %f %f) (Bohr).\n\n"
      " Unfolded weights at specified k points are stored in System.Name.unfold_tot%s.\n"
      " Individual orbital weights are stored in System.Name.unfold_orb%s.\n"
      " The format is: k_dis(Bohr^{-1})  energy(eV)  weight.\n\n"
      " The sequence for the orbital weights in System.Name.unfold_orb%s is given below.\n\n",
      report.origin[0], report.origin[1], report.origin[2], suffix, suffix, suffix);
  int previous = 0;
  for (int i = 0; i < orbitals_; ++i) {
    const auto& o = report.orbitals[i];
    const char* label = angular_label(o.angular, o.component);
    std::fprintf(file, "  %4d ", i+1);
    if (o.atom != previous)
      std::fprintf(file, "%4d %3s %d %s\n", o.atom, o.species, o.radial, label);
    else
      std::fprintf(file, "         %d %s\n", o.radial, label);
    previous = o.atom;
  }
  const int count = static_cast<int>(report.points.size());
  std::fprintf(file, "\n\n  The total number of calculated k points is %i.\n"
                     "  The number of calculated k points on each path is \n  For each path: (", count);
  for (const auto& segment : report.segments) std::fprintf(file, " %i", segment.count);
  std::fprintf(file, " )\n\n                 ka         kb         kc\n");
  for (int i = 0; i < count; ++i) {
    const auto& ref = report.points[i].reference;
    std::fprintf(file, "  %3d/%3d   %10.6f %10.6f %10.6f\n", i+1, count, ref[0], ref[1], ref[2]);
  }
  std::fputc('\n', file);
}

} // namespace openmx::io
