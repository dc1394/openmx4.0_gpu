// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <numeric>
#include <openmx/desktop/document.hpp>
#include <openmx/desktop/formats.hpp>
#include <gemmi/symmetry.hpp>
#include <regex>
#include <set>
#include <sstream>

namespace openmx::desktop {
namespace {
std::string token(std::istream &in) {
  std::string t;
  if (!(in >> t))
    throw std::runtime_error("Unexpected end of file.");
  return t;
}
double real(std::istream &in) { return number(token(in)); }
std::size_t count(std::istream &in, std::size_t limit = 100000000) {
  const double n = real(in);
  if (n < 0 || n > static_cast<double>(limit) || n != std::floor(n))
    throw std::runtime_error("Invalid or excessive item count.");
  return static_cast<std::size_t>(n);
}
std::size_t grid_count(std::array<std::size_t, 3> n) {
  std::size_t product = 1;
  for (auto d : n) {
    if (d < 1 || d > 64000000 || product > 64000000 / d)
      throw std::runtime_error("Grid exceeds 64 million samples.");
    product *= d;
  }
  return product;
}
Vec3 vector(std::istream &in) { return {real(in), real(in), real(in)}; }
void write_vector(std::ostream &o, Vec3 a) {
  o << a.x << ' ' << a.y << ' ' << a.z;
}
double tagged_number(const std::string &text, const std::string &key) {
  const auto p = text.find(key);
  if (p == text.npos)
    return std::numeric_limits<double>::quiet_NaN();
  std::istringstream in(text.substr(p + key.size()));
  try {
    return real(in);
  } catch (...) {
    return std::numeric_limits<double>::quiet_NaN();
  }
}
std::string atomic_symbol(int z) {
  const std::string symbols =
      "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe "
      "Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn "
      "Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W "
      "Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf "
      "Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og";
  std::istringstream in(symbols);
  std::string s;
  for (int i = 0; i <= z; ++i)
    if (!(in >> s))
      return "X";
  return s;
}
int atomic_number(const std::string &s) {
  for (int z = 1; z <= 118; ++z)
    if (atomic_symbol(z) == s)
      return z;
  throw std::runtime_error("Unknown element: " + s);
}
} // namespace
PlotData read_band(std::istream &in, BandAxis *axis) {
  in.imbue(std::locale::classic());
  const auto nb = count(in, 100000), spin = count(in, 1);
  const double mu = real(in);
  if (!nb)
    throw std::runtime_error("Empty band file.");
  Cell reciprocal;
  for (auto &a : reciprocal.a)
    a = vector(in) / bohr_angstrom;
  if (!reciprocal.valid())
    throw std::runtime_error("Invalid reciprocal lattice in Band file.");
  const auto ns = count(in, 10000);
  std::vector<BandSegment> segments;
  std::size_t nk = 0;
  for (std::size_t i = 0; i < ns; ++i) {
    BandSegment s;
    s.count = static_cast<int>(count(in, 10000000));
    s.begin = vector(in);
    s.end = vector(in);
    s.left = token(in);
    s.right = token(in);
    if (!s.count || nk + s.count > 10000000)
      throw std::runtime_error("Invalid band path length.");
    nk += s.count;
    segments.push_back(s);
  }
  if (!ns || nb > 64000000 / (nk * (spin + 1)))
    throw std::runtime_error("Band file is too large.");
  PlotData result;
  result.x_label = "k点経路 (Å⁻¹)";
  BandAxis sampled{reciprocal, std::move(segments)};
  result.ticks = band_ticks(sampled);
  result.y_label = "E - E_F (eV)";
  double distance = 0;
  for (const auto &s : sampled.segments) {
    const double length = norm(reciprocal.cartesian(s.end - s.begin));
    const auto first_curve = result.curves.size();
    for (std::size_t sp = 0; sp <= spin; ++sp)
      for (std::size_t b = 0; b < nb; ++b)
        result.curves.push_back({"band " + std::to_string(b + 1) +
                                     (spin ? (sp ? " down" : " up") : ""),
                                 {},
                                 {},
                                 static_cast<int>(sp)});
    for (int p = 0; p < s.count; ++p)
      for (std::size_t sp = 0; sp <= spin; ++sp) {
        if (count(in, 100000) != nb)
          throw std::runtime_error("Inconsistent band count.");
        const auto k = vector(in);
        const Vec3 expected =
            s.begin +
            (s.end - s.begin) * (s.count == 1 ? 0 : double(p) / double(s.count - 1));
        if (norm(k - expected) > 1e-7)
          throw std::runtime_error(
              "Band k points do not match their declared path.");
        const double x = distance + norm(reciprocal.cartesian(k - s.begin));
        for (std::size_t b = 0; b < nb; ++b) {
          auto &c = result.curves[first_curve + sp * nb + b];
          c.x.push_back(x);
          c.y.push_back((real(in) - mu) * hartree_ev);
        }
      }
    distance += length;
  }
  if (axis) *axis = std::move(sampled);
  return result;
}
PlotData read_dos_table(std::istream &in, int channels) {
  if (channels < 0 || channels > 2)
    throw std::runtime_error(
        "DOS spin channels must be zero (auto), one or two.");
  PlotData p;
  p.x_label = "E - E_F (eV)";
  p.y_label = "DOS (states/eV)";
  std::string line;
  std::size_t columns = 0;
  while (std::getline(in, line)) {
    auto t = tokens(line);
    if (t.empty())
      continue;
    std::vector<double> v;
    for (const auto &s : t)
      v.push_back(number(s));
    if (!channels) {
      if (v.size() == 2 || v.size() == 3)
        channels = 1;
      else if (v.size() == 5)
        channels = 2;
      else
        throw std::runtime_error("Cannot infer OpenMX DOS spin columns.");
    }
    if (v.size() < static_cast<std::size_t>(channels + 1))
      throw std::runtime_error("DOS table has too few columns.");
    if (!columns) {
      columns = v.size();
      for (std::size_t c = 1; c < columns; ++c)
        p.curves.push_back(
            {c <= static_cast<std::size_t>(channels)
                 ? (channels == 1 ? "DOS" : (c == 1 ? "DOS up" : "DOS down"))
                 : ((columns == static_cast<std::size_t>(2 * channels + 1))
                        ? (channels == 1
                               ? "integrated (states)"
                               : (c == 3 ? "integrated up (states)"
                                         : "integrated down (states)"))
                        : "column " + std::to_string(c)),
             {},
             {},
             channels == 2 ? int((c - 1) % 2) : 0});
    }
    if (v.size() != columns)
      throw std::runtime_error("Inconsistent DOS columns.");
    for (std::size_t c = 1; c < columns; ++c) {
      p.curves[c - 1].x.push_back(v[0]);
      p.curves[c - 1].y.push_back(v[c]);
    }
  }
  if (p.curves.empty())
    throw std::runtime_error("No numerical DOS rows.");
  return p;
}
Cube read_cube(std::istream &in, std::size_t dataset, const std::function<bool()> &cancel) {
  in.imbue(std::locale::classic());
  Cube c;
  std::string line, second;
  if (!std::getline(in, line) || !std::getline(in, second))
    throw std::runtime_error("Missing Cube comments.");
  c.grid.name = line;
  if (!std::getline(in, line))
    throw std::runtime_error("Missing Cube header.");
  std::istringstream header(line);
  const double signed_atoms = real(header);
  if (std::abs(signed_atoms) > 1000000 ||
      signed_atoms != std::floor(signed_atoms))
    throw std::runtime_error("Invalid Cube atom count.");
  const auto na = static_cast<std::size_t>(std::abs(signed_atoms));
  c.grid.origin = vector(header);
  std::size_t nv = 1;
  std::string rest;
  if (header >> rest) {
    double n = number(rest);
    if (n < 1 || n > 1024 || n != std::floor(n))
      throw std::runtime_error("Invalid Cube NVAL.");
    nv = static_cast<std::size_t>(n);
  }
  int sign = 0;
  for (std::size_t j = 0; j < 3; ++j) {
    const double n = real(in);
    if (n == 0 || std::abs(n) > 64000000 || n != std::floor(n))
      throw std::runtime_error("Invalid Cube axis.");
    const int this_sign = n < 0 ? -1 : 1;
    if (sign && sign != this_sign)
      throw std::runtime_error("Mixed Cube coordinate units.");
    sign = this_sign;
    c.grid.n[j] = static_cast<std::size_t>(std::abs(n));
    c.grid.steps.a[j] = vector(in);
  }
  const auto total = grid_count(c.grid.n);
  const double unit = sign > 0 ? bohr_angstrom : 1;
  c.grid.origin = c.grid.origin * unit;
  for (auto &a : c.grid.steps.a)
    a = a * unit;
  if (!c.grid.steps.valid())
    throw std::runtime_error("Singular Cube voxel axes.");
  for (std::size_t i = 0; i < na; ++i) {
    int z = static_cast<int>(count(in, 118));
    (void)real(in);
    Atom a;
    a.element = atomic_symbol(z);
    a.species = a.element;
    a.position = vector(in) * unit;
    c.structure.atoms.push_back(a);
  }
  std::vector<int> ids;
  if (signed_atoms < 0) {
    nv = count(in, 1024);
    if (!nv)
      throw std::runtime_error("Empty Cube orbital list.");
    for (std::size_t i = 0; i < nv; ++i)
      ids.push_back(static_cast<int>(count(in, 100000000)));
  }
  if (dataset >= nv || nv > 64000000 / total)
    throw std::runtime_error("Invalid Cube dataset selection or size.");
  if (ids.empty())
    for (std::size_t i = 0; i < nv; ++i)
      ids.push_back(static_cast<int>(i));
  c.dataset_ids = ids;
  c.dataset_id = ids.empty() ? int(dataset) : ids[dataset];
  c.grid.values.reserve(total);
  for (std::size_t i = 0; i < total; ++i) {
    if ((i % 4096) == 0 && cancel && cancel()) throw std::runtime_error("Cube loading cancelled.");
    for (std::size_t j = 0; j < nv; ++j) {
      double v = real(in);
      if (j == dataset)
        c.grid.values.push_back(v);
    }
  }
  return c;
}
Cube read_openmx_binary_cube(std::istream &in) {
  // Native Windows OpenMX writes two fixed strings, 32-bit counts and raw FP64.
  auto get = [&](void *bytes, std::size_t n) {
    if (!in.read(static_cast<char *>(bytes), static_cast<std::streamsize>(n)))
      throw std::runtime_error("Truncated OpenMX binary Cube.");
  };
  auto count32 = [&] {
    std::int32_t n;
    get(&n, sizeof(n));
    return n;
  };
  auto scalar = [&] {
    double value;
    get(&value, sizeof(value));
    if (!std::isfinite(value)) throw std::runtime_error("Nonfinite binary Cube data.");
    return value;
  };
  auto xyz = [&] { return Vec3{scalar(), scalar(), scalar()} * bohr_angstrom; };
  char title[201]{}, comment[200];
  get(title, 200); get(comment, 200);
  Cube c;
  c.grid.name = title;
  c.dataset_ids = {0};
  const auto atoms = count32();
  if (atoms < 0 || atoms > 1000000) throw std::runtime_error("Invalid binary Cube atom count.");
  c.grid.origin = xyz();
  for (std::size_t i = 0; i < 3; ++i) {
    const auto count = count32();
    if (count <= 0) throw std::runtime_error("Invalid binary Cube grid.");
    c.grid.n[i] = std::size_t(count);
    c.grid.steps.a[i] = xyz();
  }
  const auto total = grid_count(c.grid.n);
  if (!c.grid.steps.valid()) throw std::runtime_error("Singular binary Cube axes.");
  for (int i = 0; i < atoms; ++i) {
    const auto z = scalar();
    if (z < 0 || z > 118 || z != std::floor(z)) throw std::runtime_error("Invalid Cube atomic number.");
    (void)scalar();
    Atom a;
    a.species = a.element = atomic_symbol(static_cast<int>(z));
    a.position = xyz();
    c.structure.atoms.push_back(a);
  }
  c.grid.values.resize(total);
  get(c.grid.values.data(), total * sizeof(double));
  for (double v : c.grid.values)
    if (!std::isfinite(v)) throw std::runtime_error("Nonfinite binary Cube field.");
  return c;
}
void write_cube(std::ostream &o, const Cube &c) {
  if (grid_count(c.grid.n) != c.grid.values.size())
    throw std::runtime_error("Invalid Cube samples.");
  o.imbue(std::locale::classic());
  o << std::setprecision(16) << "OpenMX Desktop exported scalar field\n"
    << "Coordinates in bohr; scalar values retain their original units\n"
    << c.structure.atoms.size() << ' ';
  write_vector(o, c.grid.origin / bohr_angstrom);
  o << '\n';
  for (std::size_t j = 0; j < 3; ++j) {
    o << c.grid.n[j] << ' ';
    write_vector(o, c.grid.steps.a[j] / bohr_angstrom);
    o << '\n';
  }
  for (const auto &a : c.structure.atoms) {
    o << atomic_number(a.element) << " 0 ";
    write_vector(o, a.position / bohr_angstrom);
    o << '\n';
  }
  for (std::size_t i = 0; i < c.grid.values.size(); ++i) {
    o << c.grid.values[i] << ((i + 1) % 6 ? ' ' : '\n');
  }
  o << '\n';
}
FermiData read_frmsf(std::istream &in) {
  in.imbue(std::locale::classic());
  FermiData f;
  std::array<std::size_t, 3> n{count(in), count(in), count(in)};
  const auto total = grid_count(n);
  f.grid_type = static_cast<int>(count(in, 3));
  const auto bands = count(in, 100000);
  if (!bands || bands > 64000000 / total)
    throw std::runtime_error("Fermi mesh is too large.");
  for (auto &a : f.reciprocal.a)
    a = vector(in) / bohr_angstrom;
  if (!f.reciprocal.valid())
    throw std::runtime_error("Singular reciprocal cell.");
  for (std::size_t b = 0; b < bands; ++b) {
    ScalarGrid g;
    g.n = n;
    g.periodic = true;
    g.name = "band " + std::to_string(b + 1);
    Vec3 shift;
    for (std::size_t j = 0; j < 3; ++j) {
      g.steps.a[j] = f.reciprocal.a[j] / double(n[j]);
      shift[j] = f.grid_type == 0 ? (1 - double(n[j])) / (2 * double(n[j]))
                 : (f.grid_type == 2 || f.grid_type == 3) ? .5 / double(n[j])
                                                          : 0;
    }
    g.origin = f.reciprocal.cartesian(shift);
    g.values.reserve(total);
    for (std::size_t i = 0; i < total; ++i)
      g.values.push_back(real(in));
    f.bands.push_back(std::move(g));
  }
  // OpenMX writes an atomic projection after the complete energy block.
  std::string first_weight;
  if (in >> first_weight) {
    for (std::size_t b = 0; b < bands; ++b) {
      auto &w = f.bands[b].weights;
      w.resize(total);
      for (std::size_t i = 0; i < total; ++i)
        w[i] = (b == 0 && i == 0) ? number(first_weight) : real(in);
    }
  }
  return f;
}
Frame read_xyz_frame(std::istream &in, const Structure *reference, std::vector<Vec3> *velocities) {
  if (velocities) velocities->clear();
  Frame f;
  std::string line;
  while (std::getline(in, line) && trim(line).empty()) {
  }
  if (!in && trim(line).empty())
    throw std::runtime_error("End of trajectory.");
  const auto n = number(trim(line));
  if (n < 1 || n > 1000000 || n != std::floor(n))
    throw std::runtime_error("Invalid XYZ atom count.");
  if (!std::getline(in, f.comment))
    throw std::runtime_error("Incomplete trajectory header.");
  if (reference)
    f.structure = *reference;
  f.structure.atoms.clear();
  f.time_fs = tagged_number(f.comment, "time=");
  f.energy_ha = tagged_number(f.comment, "Energy=");
  f.temperature_k = tagged_number(f.comment, "Temperature=");
  f.scf_converged = tagged_number(f.comment, "scf_conv=") == 1;
  auto cp = f.comment.find("Cell_Vectors=");
  if (cp != f.comment.npos) {
    std::istringstream cell(f.comment.substr(cp + 13));
    for (auto &a : f.structure.cell.a)
      a = vector(cell);
    f.structure.periodic = true;
  } else {
    const auto lp = f.comment.find("Lattice=\"");
    if (lp != f.comment.npos) {
      const auto end = f.comment.find('"', lp + 9);
      if (end == std::string::npos)
        throw std::runtime_error("Unterminated XYZ Lattice attribute.");
      std::istringstream cell(f.comment.substr(lp + 9, end - lp - 9));
      for (auto &a : f.structure.cell.a)
        a = vector(cell);
      f.structure.periodic = true;
    }
  }
  if (f.structure.periodic && !f.structure.cell.valid())
    throw std::runtime_error("Invalid trajectory cell.");
  for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
    if (!std::getline(in, line))
      throw std::runtime_error("Incomplete trajectory frame.");
    const auto t = tokens(line);
    if (t.size() < 4)
      throw std::runtime_error("Incomplete XYZ atom row.");
    Atom a;
    if (reference && i < reference->atoms.size())
      a = reference->atoms[i];
    const std::string e = element_of(t[0]);
    if (reference && i < reference->atoms.size() && e != a.element)
      throw std::runtime_error(
          "Trajectory element order differs from the input.");
    a.element = e;
    if (a.species.empty())
      a.species = t[0];
    a.position = {number(t[1]), number(t[2]), number(t[3])};
    if (velocities) {
      if (t.size() < 10) throw std::runtime_error("The saved MD frame has no ionic velocity columns.");
      velocities->push_back({number(t[7]),number(t[8]),number(t[9])});
    }
    f.structure.atoms.push_back(std::move(a));
  }
  if (reference && !reference->atoms.empty() &&
      f.structure.atoms.size() != reference->atoms.size())
    throw std::runtime_error("Trajectory atom count differs from the input.");
  return f;
}
void write_xyz(std::ostream &o, const Frame &f) {
  o.imbue(std::locale::classic());
  o << std::setprecision(16) << f.structure.atoms.size() << '\n';
  if (f.structure.periodic) {
    o << "Lattice=\"";
    for (std::size_t i = 0; i < 3; ++i) {
      if (i)
        o << ' ';
      write_vector(o, f.structure.cell.a[i]);
    }
    o << "\" ";
  }
  o << "Properties=species:S:1:pos:R:3\n";
  for (const auto &a : f.structure.atoms) {
    o << a.element << ' ';
    write_vector(o, a.position);
    o << '\n';
  }
}
Trajectory::Trajectory(std::filesystem::path p, Structure ref)
    : path_(std::move(p)), reference_(std::make_shared<const Structure>(std::move(ref))) {
  refresh();
}
void Trajectory::refresh() {
  std::ifstream in(path_, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot open trajectory.");
  in.seekg(0, std::ios::end);
  const auto end = in.tellg();
  if (end < next_) { offsets_.clear(); next_ = 0; }
  if (end == next_) return;
  in.seekg(next_);
  std::string line;
  while (in && in.tellg() < end) {
    const auto pos = in.tellg();
    if (!std::getline(in, line)) break;
    if (trim(line).empty()) continue;
    if (in.eof()) break; // writer may still be writing the count
    const double atoms = number(trim(line));
    if (atoms < 1 || atoms > 1000000 || atoms != std::floor(atoms))
      throw std::runtime_error("Malformed trajectory count.");
    if (!std::getline(in, line)) break;
    bool complete = true;
    for (int i = 0; i < int(atoms); ++i) {
      if (!std::getline(in, line)) { complete = false; break; }
      if (in.eof()) {
        if (tokens(line).size() < 4) { complete = false; break; }
        // A growing MD file always ends a complete atom row with a newline.
        if (path_.extension() == ".md") { complete = false; break; }
      }
    }
    if (!complete) break; // retry this frame on the next poll
    offsets_.push_back(pos);
    next_ = in.eof() ? std::streamoff(end) : std::streamoff(in.tellg());
    if (offsets_.size() > 10000000)
      throw std::runtime_error("Trajectory exceeds ten million frames.");
  }
}
Frame Trajectory::frame(std::size_t i, std::vector<Vec3> *velocities) const {
  if (i >= offsets_.size())
    throw std::out_of_range("Trajectory frame.");
  std::ifstream in(path_, std::ios::binary);
  in.seekg(offsets_[i]);
  return read_xyz_frame(in, reference_->atoms.empty() ? nullptr : reference_.get(), velocities);
}
namespace {
// CIF 1.1 tokens, including quoted symmetry expressions and semicolon text.
struct CifToken {
  std::string text;
  bool bare;
  bool tag() const { return bare && text.starts_with('_'); }
  bool reserved() const {
    if (!bare) return false;
    const auto key = lower(text);
    return tag() || key=="loop_" || key=="stop_" || key=="global_" ||
           key.starts_with("data_") || key.starts_with("save_");
  }
};
std::vector<CifToken> cif_tokens(std::istream &in) {
  std::vector<CifToken> result;
  std::string line, multiline;
  bool semicolon = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line[0] == ';') {
      if (semicolon) {
        result.push_back({std::move(multiline),false});
        multiline.clear();
        semicolon = false;
      } else {
        semicolon = true;
        multiline = line.substr(1);
      }
      continue;
    }
    if (semicolon) {
      multiline += '\n';
      multiline += line;
      continue;
    }
    for (std::size_t i = 0; i < line.size();) {
      while (i < line.size() &&
             std::isspace(static_cast<unsigned char>(line[i])))
        ++i;
      if (i == line.size() || line[i] == '#')
        break;
      std::string t;
      const bool quoted = line[i] == '\'' || line[i] == '"';
      if (quoted) {
        const char q = line[i++];
        bool closed = false;
        while (i < line.size()) {
          if (line[i] == q &&
              (i + 1 == line.size() ||
               std::isspace(static_cast<unsigned char>(line[i + 1])))) {
            ++i;
            closed = true;
            break;
          }
          t += line[i++];
        }
        if (!closed)
          throw std::runtime_error("Unterminated CIF quote.");
      } else {
        while (i < line.size() &&
               !std::isspace(static_cast<unsigned char>(line[i])))
          t += line[i++];
      }
      result.push_back({std::move(t),!quoted});
      if (result.size() > 16000000)
        throw std::runtime_error("CIF token limit exceeded.");
    }
  }
  if (semicolon)
    throw std::runtime_error("Unterminated CIF text field.");
  return result;
}
double cif_number(std::string s) {
  const auto open = s.find('(');
  if (open != std::string::npos) {
    const auto close = s.find(')', open + 1);
    if (close == std::string::npos || close == open + 1 ||
        s.find_first_not_of("0123456789", open + 1) != close ||
        (close + 1 < s.size() && s[close + 1] != 'E' && s[close + 1] != 'e'))
      throw std::runtime_error("Invalid CIF standard uncertainty: " + s);
    s.erase(open, close - open + 1);
  }
  return number(s);
}
// Match the CIF coordinate-system code against the origin and axis setting
// in Gemmi's International Tables entry (e.g. b2, 2cab, H or R).
bool cif_setting_matches(const gemmi::SpaceGroup &group, const std::string &code) {
  std::string axes = group.qualifier;
  if (axes.empty() && group.crystal_system() == gemmi::CrystalSystem::Orthorhombic)
    axes = "abc";
  const auto origin = group.ext ? lower(std::string(1, group.ext)) : std::string{};
  if (code == origin + axes || (axes == "abc" && code == origin))
    return true;
  if (group.crystal_system() == gemmi::CrystalSystem::Monoclinic &&
      axes.size() == 1 && code == axes + "1")
    return true;
  return code == "h" && origin.empty() && group.is_reference_setting() &&
         group.crystal_system() == gemmi::CrystalSystem::Trigonal;
}
Vec3 nearest_fractional_image(Vec3 delta) {
  return {delta.x - std::round(delta.x), delta.y - std::round(delta.y),
          delta.z - std::round(delta.z)};
}
std::vector<Vec3> cif_orbit(const std::vector<gemmi::Op> &ops, Vec3 site, const Cell &cell,
                            double tolerance) {
  struct Mates { Vec3 first, offsets; int count; };
  std::vector<Mates> groups;
  for (const auto &op : ops) {
    const auto xyz = op.apply_to_xyz({site.x, site.y, site.z});
    Vec3 point{xyz[0], xyz[1], xyz[2]};
    auto same = std::find_if(groups.begin(), groups.end(), [&](const Mates &g) {
      return norm(cell.cartesian(nearest_fractional_image(point - g.first))) < tolerance;
    });
    if (same == groups.end()) {
      groups.push_back({point, {}, 1});
    } else {
      same->offsets = same->offsets + nearest_fractional_image(point - same->first);
      ++same->count;
    }
  }
  std::vector<Vec3> positions;
  for (const auto &g : groups) {
    // Average around one periodic image, so a special site at a cell boundary
    // stays on that boundary even when the CIF rounds the reported fractions.
    const auto f = g.first + g.offsets / double(g.count);
    positions.push_back({f.x - std::floor(f.x), f.y - std::floor(f.y), f.z - std::floor(f.z)});
  }
  return positions;
}
// Standard CIF and its DDLm aliases use either "_" or "." between the
// category and item. Keep values, in particular Hall symbols, untouched.
std::string cif_tag(std::string tag) {
  tag = lower(tag);
  std::replace(tag.begin(), tag.end(), '.', '_');
  return tag;
}
} // namespace
Structure read_cif(std::istream &in, char *centering, const CifBlockSelector &select) {
  const auto ts = cif_tokens(in);
  struct Block { std::string name; std::size_t first, end; bool sites; };
  std::vector<Block> blocks{{"",0,ts.size(),false}};
  for (std::size_t i=0; i<ts.size(); ++i) {
    if (!ts[i].bare) continue;
    const auto key = cif_tag(ts[i].text);
    if (key.starts_with("data_")) {
      blocks.back().end = i;
      blocks.push_back({ts[i].text.substr(5), i+1, ts.size(), false});
    } else if (key=="_atom_site_fract_x" || key=="_atom_site_cartn_x")
      blocks.back().sites = true;
  }
  std::erase_if(blocks, [](const auto &b){ return !b.sites; });
  if (blocks.empty()) throw std::runtime_error("原子座標を含むCIFデータブロックがありません。");
  std::size_t index = 0;
  if (blocks.size()>1 && select) {
    std::vector<std::string> names;
    for (const auto &b : blocks) names.push_back(b.name);
    index = select(names);
  }
  const auto &chosen = blocks.at(index);
  std::map<std::string, std::string> scalar;
  struct Loop {
    std::vector<std::string> keys;
    std::vector<std::vector<std::string>> rows;
  };
  std::vector<Loop> loops;
  for (std::size_t i = chosen.first; i < chosen.end;) {
    const auto s = ts[i].bare ? lower(ts[i].text) : std::string{};
    if (s == "loop_") {
      ++i;
      Loop loop;
      while (i < chosen.end && ts[i].tag())
        loop.keys.push_back(cif_tag(ts[i++].text));
      if (loop.keys.empty()) throw std::runtime_error("Empty CIF loop.");
      while (i < chosen.end && !ts[i].reserved()) {
        std::vector<std::string> row;
        for (std::size_t j = 0; j < loop.keys.size(); ++j) {
          if (i >= chosen.end || ts[i].reserved()) throw std::runtime_error("Incomplete CIF loop.");
          row.push_back(ts[i++].text);
        }
        loop.rows.push_back(std::move(row));
      }
      loops.push_back(std::move(loop));
    } else if (ts[i].tag()) {
      if (i + 1 >= chosen.end || ts[i+1].reserved()) throw std::runtime_error("Missing CIF scalar.");
      scalar[cif_tag(s)] = ts[i + 1].text;
      i += 2;
    } else if (s.starts_with("save_")) {
      throw std::runtime_error("CIF save frames are not supported.");
    } else ++i;
  }
  const auto get = [&](const std::string &k) {
    if (!scalar.contains(k))
      throw std::runtime_error("Missing CIF field: " + k);
    return cif_number(scalar.at(k));
  };
  const double a = get("_cell_length_a"), b = get("_cell_length_b"),
               c = get("_cell_length_c"),
               alpha = get("_cell_angle_alpha") * pi / 180,
               beta = get("_cell_angle_beta") * pi / 180,
               gamma = get("_cell_angle_gamma") * pi / 180;
  if (a <= 0 || b <= 0 || c <= 0 || alpha <= 0 || alpha >= pi || beta <= 0 ||
      beta >= pi || gamma <= 0 || gamma >= pi)
    throw std::runtime_error("Invalid CIF cell.");
  const double cy = c * (std::cos(alpha) - std::cos(beta) * std::cos(gamma)) /
                    std::sin(gamma),
               cx = c * std::cos(beta), cz2 = c * c - cx * cx - cy * cy;
  if (cz2 <= 0)
    throw std::runtime_error("Inconsistent CIF cell angles.");
  Structure result;
  result.periodic = true;
  result.cell.a = {Vec3{a, 0, 0},
                   Vec3{b * std::cos(gamma), b * std::sin(gamma), 0},
                   Vec3{cx, cy, std::sqrt(cz2)}};
  std::vector<std::string> ops;
  const Loop *sites = nullptr;
  for (const auto &l : loops) {
    for (std::size_t j = 0; j < l.keys.size(); ++j) {
      if (l.keys[j] == "_space_group_symop_operation_xyz" ||
          l.keys[j] == "_symmetry_equiv_pos_as_xyz")
        for (const auto &row : l.rows)
          ops.push_back(row[j]);
      if (l.keys[j] == "_atom_site_fract_x" ||
          l.keys[j] == "_atom_site_cartn_x")
        sites = &l;
    }
  }
  for (const auto &k :
       {"_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"})
    if (scalar.contains(k))
      ops.push_back(scalar[k]);
  if (ops.empty()) {
    auto field = [&](std::initializer_list<const char*> keys) -> std::string {
      for (const auto key : keys) {
        auto it = scalar.find(key);
        if (it != scalar.end() && it->second != "." && it->second != "?") return it->second;
      }
      return {};
    };
    const auto hall = field({"_space_group_name_hall", "_symmetry_space_group_name_hall"});
    const auto hm = field({"_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m",
                           "_space_group_name_h-m_full", "_space_group_name_h-m_ref"});
    const auto setting = lower(field({"_space_group_it_coordinate_system_code"}));
    const auto it = field({"_space_group_it_number", "_symmetry_int_tables_number"});
    gemmi::GroupOps group;
    if (!hall.empty()) {
      group = gemmi::symops_from_hall(hall.c_str());
    } else {
      const gemmi::SpaceGroup *sg = nullptr;
      if (!hm.empty()) {
        sg = gemmi::find_spacegroup_by_name(hm, alpha*180/pi, gamma*180/pi);
        if (!sg) throw std::runtime_error("未知の空間群名です。CIFに対称操作かHall記号を指定してください。");
      }
      if (!it.empty()) {
        const double n = cif_number(it);
        if (n < 1 || n > 230 || std::floor(n) != n || (sg && sg->number != int(n)))
          throw std::runtime_error("CIFの空間群名と国際番号を確認してください。");
        if (!sg) sg = &gemmi::get_spacegroup_reference_setting(int(n));
      }
      if (!sg) throw std::runtime_error("CIFに空間群または対称操作が必要です。");
      if (!setting.empty() && !cif_setting_matches(*sg, setting)) {
        const auto named = sg;
        sg = nullptr;
        for (const auto &candidate : gemmi::spacegroup_tables::main) {
          if (candidate.number == named->number && cif_setting_matches(candidate, setting)) {
            sg = &candidate;
            break;
          }
        }
        if (!sg || (hm.find(':') != std::string::npos && named != sg))
          throw std::runtime_error("空間群の座標設定を確認し、必要に応じて対称操作かHall記号を指定してください。");
      }
      group = sg->operations();
    }
    for (const auto &op : group) ops.push_back(op.triplet());
  }
  std::vector<gemmi::Op> symmetry_ops;
  for (const auto &triplet : ops) symmetry_ops.push_back(gemmi::parse_triplet(triplet));
  if (centering) {
    auto group = gemmi::split_centering_vectors(symmetry_ops);
    std::sort(group.cen_ops.begin(), group.cen_ops.end());
    group.cen_ops.erase(std::unique(group.cen_ops.begin(), group.cen_ops.end()), group.cen_ops.end());
    *centering = group.find_centering();
  }
  if (!sites)
    throw std::runtime_error("CIF has no atom-coordinate loop.");
  const auto column = [&](const std::string &k) -> int {
    auto i = std::find(sites->keys.begin(), sites->keys.end(), k);
    return i == sites->keys.end() ? -1
                                  : static_cast<int>(i - sites->keys.begin());
  };
  const bool frac = column("_atom_site_fract_x") >= 0;
  const auto prefix = frac ? "_atom_site_fract_" : "_atom_site_cartn_";
  const int ix = column(std::string(prefix) + "x"),
            iy = column(std::string(prefix) + "y"),
            iz = column(std::string(prefix) + "z"),
            occ = column("_atom_site_occupancy"),
            type = column("_atom_site_type_symbol"),
            label = column("_atom_site_label");
  int multiplicity = column("_atom_site_symmetry_multiplicity");
  if (multiplicity < 0) multiplicity = column("_atom_site_site_symmetry_multiplicity");
  if (ix < 0 || iy < 0 || iz < 0 || (type < 0 && label < 0))
    throw std::runtime_error("Incomplete CIF coordinates.");
  for (const auto &row : sites->rows) {
    if (occ >= 0 && std::abs(cif_number(row[occ]) - 1) > 1e-8)
      throw std::runtime_error(
          "部分占有のサイトがあります。占有サイトを決めた秩序構造を用意してください。");
    Vec3 f{cif_number(row[ix]), cif_number(row[iy]), cif_number(row[iz])};
    if (!frac)
      f = result.cell.fractional(f);
    const auto element = element_of(row[type >= 0 ? type : label]);
    (void)atomic_number(element);
    // The loose tolerance applies only to symmetry copies of this one row.
    // A second, independently reported site is compared at full precision.
    auto positions = cif_orbit(symmetry_ops, f, result.cell, 0.01);
    if (multiplicity >= 0 && row[multiplicity] != "." && row[multiplicity] != "?") {
      const double expected = cif_number(row[multiplicity]);
      if (expected != double(positions.size())) {
        positions = cif_orbit(symmetry_ops, f, result.cell, 1e-7);
        if (expected != double(positions.size()))
          throw std::runtime_error("CIFに記載されたサイト多重度と対称展開の結果が一致しません。");
      }
    }
    for (const auto &fractional : positions) {
      const auto position = result.cell.cartesian(fractional);
      bool duplicate = false;
      for (const auto &atom : result.atoms) {
        const auto delta = nearest_fractional_image(fractional - result.cell.fractional(atom.position));
        if (norm(result.cell.cartesian(delta)) < 1e-5) {
          if (atom.element != element)
            throw std::runtime_error(
                "CIF assigns different elements to one site.");
          duplicate = true;
          break;
        }
      }
      if (!duplicate) {
        Atom atom;
        atom.element = element;
        atom.species = element;
        atom.position = position;
        result.atoms.push_back(atom);
        if (result.atoms.size() > 1000000)
          throw std::runtime_error("Expanded CIF exceeds one million atoms.");
      }
    }
  }
  if (result.atoms.empty()) throw std::runtime_error("CIFに原子サイトがありません。");
  return result;
}
// CIF_constructAtom in OpenMX Viewer folds conventional-cell sites into the
// chosen primitive basis. Here the pure translations come from the actual CIF setting.
Structure cif_primitive_cell(const Structure &s, char centering) {
  if (centering == 'P') return s;
  // Match Viewer's axis order for the three base-centred settings. Gemmi's
  // standard F, I and obverse R bases already have that orientation.
  auto transform = gemmi::centred_to_primitive(centering == 'T' ? 'R' : centering);
  constexpr int d = gemmi::Op::DEN, h = d/2;
  if (centering == 'A') transform = {{{d,0,0}, {0,h,-h}, {0,h,h}}};
  if (centering == 'B') transform = {{{h,0,-h}, {0,d,0}, {h,0,h}}};
  if (centering == 'C') transform = {{{h,-h,0}, {h,h,0}, {0,0,d}}};
  if (centering == 'T') { // reverse rhombohedral setting
    for (int i=0; i<3; ++i) transform[2][i] *= -1;
    for (auto &row : transform) std::swap(row[0],row[1]);
  }
  Structure result;
  result.periodic = true;
  result.species = s.species;
  for (int i=0; i<3; ++i) {
    // The columns of Gemmi's change of basis are the new direct vectors.
    result.cell.a[i] = s.cell.cartesian(Vec3{double(transform[0][i]), double(transform[1][i]),
                                             double(transform[2][i])} / gemmi::Op::DEN);
  }
  const auto multiplicity = gemmi::centring_vectors(centering).size();
  std::vector<Vec3> positions;
  std::vector<std::size_t> copies;
  for (const auto &atom : s.atoms) {
    auto f = result.cell.fractional(atom.position);
    for (int i=0; i<3; ++i) {
      f[i] -= std::floor(f[i]);
      if (std::abs(f[i]-1.) < 1e-12) f[i]=0;
    }
    std::size_t i = 0;
    for (; i<positions.size(); ++i) {
      if (norm(result.cell.cartesian(nearest_fractional_image(f - positions[i]))) >= 1e-5)
        continue;
      if (result.atoms[i].species != atom.species)
        throw std::runtime_error("原始胞の同じサイトに異なる原子種があります。");
      ++copies[i];
      break;
    }
    if (i == positions.size()) {
      positions.push_back(f);
      copies.push_back(1);
      result.atoms.push_back(atom);
      result.atoms.back().position = result.cell.cartesian(f);
    }
  }
  if (std::any_of(copies.begin(), copies.end(), [&](auto n){ return n != multiplicity; }))
    throw std::runtime_error("原始胞の格子並進とCIFの原子サイトが一致しません。");
  return result;
}
void write_cif(std::ostream &o, const Structure &s) {
  if (!s.periodic || !s.cell.valid())
    throw std::runtime_error("CIF export needs a periodic cell.");
  const auto angle = [](Vec3 a, Vec3 b) {
    return std::acos(std::clamp(dot(a, b) / norm(a) / norm(b), -1.0, 1.0)) *
           180 / pi;
  };
  o.imbue(std::locale::classic());
  o << std::setprecision(16)
    << "data_OpenMX\n_space_group_name_H-M_alt 'P 1'\n_space_group_IT_number "
       "1\n_cell_length_a "
    << norm(s.cell.a[0]) << "\n_cell_length_b " << norm(s.cell.a[1])
    << "\n_cell_length_c " << norm(s.cell.a[2]) << "\n_cell_angle_alpha "
    << angle(s.cell.a[1], s.cell.a[2]) << "\n_cell_angle_beta "
    << angle(s.cell.a[2], s.cell.a[0]) << "\n_cell_angle_gamma "
    << angle(s.cell.a[0], s.cell.a[1])
    << "\nloop_\n_space_group_symop_operation_xyz\n'x,y,z'\nloop_\n_atom_site_"
       "label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_"
       "y\n_atom_site_fract_z\n_atom_site_occupancy\n";
  for (std::size_t i = 0; i < s.atoms.size(); ++i) {
    const auto &a = s.atoms[i];
    o << a.element << i + 1 << ' ' << a.element << ' ';
    write_vector(o, s.cell.fractional(a.position));
    o << " 1\n";
  }
}
void write_plot_csv(std::ostream &o, const PlotData &p) {
  o.imbue(std::locale::classic());
  o << "curve,spin,x,y\n" << std::setprecision(16);
  for (const auto &c : p.curves)
    for (std::size_t i = 0; i < c.x.size(); ++i) {
      std::string name = c.name;
      std::size_t pos = 0;
      while ((pos = name.find('"', pos)) != name.npos) {
        name.insert(pos, 1, '"');
        pos += 2;
      }
      o << '"' << name << "\"," << c.spin << ',' << c.x[i] << ',' << c.y[i]
        << '\n';
    }
}
} // namespace openmx::desktop
