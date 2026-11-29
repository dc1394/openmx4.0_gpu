// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <numeric>
#include <openmx/desktop/document.hpp>
#include <openmx/desktop/formats.hpp>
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
PlotData read_band(std::istream &in) {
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
  struct Segment {
    std::size_t n;
    Vec3 begin, end;
    std::string left, right;
  };
  const auto ns = count(in, 10000);
  std::vector<Segment> segments;
  std::size_t nk = 0;
  for (std::size_t i = 0; i < ns; ++i) {
    Segment s;
    s.n = count(in, 10000000);
    s.begin = vector(in);
    s.end = vector(in);
    s.left = token(in);
    s.right = token(in);
    if (!s.n || nk > 10000000 - s.n)
      throw std::runtime_error("Invalid band path length.");
    nk += s.n;
    segments.push_back(s);
  }
  if (!ns || nb > 64000000 / (nk * (spin + 1)))
    throw std::runtime_error("Band file is too large.");
  PlotData result;
  result.x_label = "k distance (1/Angstrom)";
  result.y_label = "E - E_F (eV)";
  double distance = 0;
  for (const auto &s : segments) {
    const double length = norm(reciprocal.cartesian(s.end - s.begin));
    result.ticks.push_back({distance, s.left});
    const auto first_curve = result.curves.size();
    for (std::size_t sp = 0; sp <= spin; ++sp)
      for (std::size_t b = 0; b < nb; ++b)
        result.curves.push_back({"band " + std::to_string(b + 1) +
                                     (spin ? (sp ? " down" : " up") : ""),
                                 {},
                                 {},
                                 static_cast<int>(sp)});
    for (std::size_t p = 0; p < s.n; ++p)
      for (std::size_t sp = 0; sp <= spin; ++sp) {
        if (count(in, 100000) != nb)
          throw std::runtime_error("Inconsistent band count.");
        const auto k = vector(in);
        const Vec3 expected =
            s.begin +
            (s.end - s.begin) * (s.n == 1 ? 0 : double(p) / double(s.n - 1));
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
    result.ticks.push_back({distance, s.right});
  }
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
Cube read_cube(std::istream &in, std::size_t dataset) {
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
  for (std::size_t i = 0; i < total; ++i)
    for (std::size_t j = 0; j < nv; ++j) {
      double v = real(in);
      if (j == dataset)
        c.grid.values.push_back(v);
    }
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
Frame read_xyz_frame(std::istream &in, const Structure *reference) {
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
    : path_(std::move(p)), reference_(std::move(ref)) {
  refresh();
}
void Trajectory::refresh() {
  std::ifstream in(path_, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot open trajectory.");
  std::vector<std::streampos> offsets;
  // Index headers and verify complete row counts; parse one frame only on
  // demand.
  std::string line;
  while (true) {
    const auto pos = in.tellg();
    if (!std::getline(in, line))
      break;
    if (trim(line).empty())
      continue;
    const double d = number(trim(line));
    if (d < 1 || d > 1000000 || d != std::floor(d))
      throw std::runtime_error("Malformed trajectory count.");
    bool complete = bool(std::getline(in, line));
    for (std::size_t i = 0; complete && i < static_cast<std::size_t>(d); ++i)
      complete = bool(std::getline(in, line));
    if (!complete)
      break;
    offsets.push_back(pos);
    if (offsets.size() > 10000000)
      throw std::runtime_error("Trajectory exceeds ten million frames.");
  }
  offsets_ = std::move(offsets);
}
Frame Trajectory::frame(std::size_t i) const {
  if (i >= offsets_.size())
    throw std::out_of_range("Trajectory frame.");
  std::ifstream in(path_, std::ios::binary);
  in.seekg(offsets_[i]);
  return read_xyz_frame(in, reference_.atoms.empty() ? nullptr : &reference_);
}
namespace {
// CIF 1.1 tokens, including quoted symmetry expressions and semicolon text.
std::vector<std::string> cif_tokens(std::istream &in) {
  std::vector<std::string> result;
  std::string line, multiline;
  bool semicolon = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line[0] == ';') {
      if (semicolon) {
        result.push_back(multiline);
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
      if (line[i] == '\'' || line[i] == '"') {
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
      result.push_back(t);
      if (result.size() > 16000000)
        throw std::runtime_error("CIF token limit exceeded.");
    }
  }
  if (semicolon)
    throw std::runtime_error("Unterminated CIF text field.");
  return result;
}
double cif_number(std::string s) {
  auto p = s.find('(');
  if (p != s.npos)
    s.erase(p);
  return number(s);
}
double rational(const std::string &s) {
  auto p = s.find('/');
  if (p == s.npos)
    return number(s);
  double d = number(s.substr(p + 1));
  if (d == 0)
    throw std::runtime_error("Zero symmetry denominator.");
  return number(s.substr(0, p)) / d;
}
double sym_coordinate(std::string expression, Vec3 f) {
  expression.erase(
      std::remove_if(
          expression.begin(), expression.end(),
          [](char c) { return std::isspace(static_cast<unsigned char>(c)); }),
      expression.end());
  if (expression.empty())
    throw std::runtime_error("Empty CIF symmetry coordinate.");
  double sum = 0;
  std::size_t p = 0;
  while (p < expression.size()) {
    double sign = 1;
    if (expression[p] == '+' || expression[p] == '-')
      sign = expression[p++] == '-' ? -1 : 1;
    auto e = expression.find_first_of("+-", p);
    if (e == expression.npos)
      e = expression.size();
    auto t = expression.substr(p, e - p);
    if (t.empty())
      throw std::runtime_error("Invalid CIF symmetry operation.");
    const auto v = t.find_first_of("xyzXYZ");
    double value = 0;
    if (v != t.npos) {
      if (t.find_first_of("xyzXYZ", v + 1) != t.npos)
        throw std::runtime_error("Nonlinear CIF symmetry operation.");
      const auto variable = lower(t.substr(v, 1));
      const int index = variable == "x" ? 0 : variable == "y" ? 1 : 2;
      auto before = t.substr(0, v);
      if (!before.empty() && before.back() == '*')
        before.pop_back();
      double coefficient = before.empty() ? 1 : rational(before);
      auto after = t.substr(v + 1);
      if (!after.empty()) {
        if (after.front() != '/')
          throw std::runtime_error("Invalid CIF symmetry coefficient.");
        const double den = number(after.substr(1));
        if (den == 0)
          throw std::runtime_error("Zero symmetry denominator.");
        coefficient /= den;
      }
      value = coefficient * f[index];
    } else
      value = rational(t);
    sum += sign * value;
    p = e;
  }
  return sum - std::floor(sum);
}
Vec3 symmetry(const std::string &operation, Vec3 f) {
  auto p = operation.find(','),
       q = operation.find(',', p == operation.npos ? 0 : p + 1);
  if (p == operation.npos || q == operation.npos ||
      operation.find(',', q + 1) != operation.npos)
    throw std::runtime_error("Invalid CIF symmetry triplet.");
  return {sym_coordinate(operation.substr(0, p), f),
          sym_coordinate(operation.substr(p + 1, q - p - 1), f),
          sym_coordinate(operation.substr(q + 1), f)};
}
} // namespace
Structure read_cif(std::istream &in) {
  const auto ts = cif_tokens(in);
  std::map<std::string, std::string> scalar;
  struct Loop {
    std::vector<std::string> keys;
    std::vector<std::vector<std::string>> rows;
  };
  std::vector<Loop> loops;
  int blocks = 0;
  for (std::size_t i = 0; i < ts.size();) {
    auto s = lower(ts[i]);
    if (s.starts_with("data_")) {
      if (++blocks > 1)
        throw std::runtime_error("Select a CIF containing one data block.");
      ++i;
    } else if (s == "loop_") {
      ++i;
      Loop loop;
      while (i < ts.size() && ts[i].starts_with('_'))
        loop.keys.push_back(lower(ts[i++]));
      if (loop.keys.empty())
        throw std::runtime_error("Empty CIF loop.");
      while (i < ts.size() && !ts[i].starts_with('_') &&
             lower(ts[i]) != "loop_" && !lower(ts[i]).starts_with("data_") &&
             !lower(ts[i]).starts_with("save_") && lower(ts[i]) != "stop_") {
        std::vector<std::string> row;
        for (std::size_t j = 0; j < loop.keys.size(); ++j) {
          if (i >= ts.size())
            throw std::runtime_error("Incomplete CIF loop.");
          row.push_back(ts[i++]);
        }
        loop.rows.push_back(std::move(row));
      }
      loops.push_back(std::move(loop));
    } else if (s.starts_with('_')) {
      if (i + 1 >= ts.size())
        throw std::runtime_error("Missing CIF scalar.");
      scalar[s] = ts[i + 1];
      i += 2;
    } else if (s == "stop_")
      ++i;
    else if (s.starts_with("save_"))
      throw std::runtime_error("CIF save frames are not supported.");
    else
      ++i;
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
    bool p1 = scalar.contains("_space_group_it_number") &&
              scalar["_space_group_it_number"] == "1";
    p1 = p1 || (scalar.contains("_symmetry_int_tables_number") &&
                scalar["_symmetry_int_tables_number"] == "1");
    for (const auto &k :
         {"_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m"})
      if (scalar.contains(k)) {
        auto s = lower(scalar[k]);
        s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
        p1 = p1 || s == "p1";
      }
    if (!p1)
      throw std::runtime_error(
          "CIF needs explicit symmetry operations or a declared P1 space "
          "group; an asymmetric unit cannot be imported as a full cell.");
    ops.push_back("x,y,z");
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
  if (ix < 0 || iy < 0 || iz < 0 || (type < 0 && label < 0))
    throw std::runtime_error("Incomplete CIF coordinates.");
  for (const auto &row : sites->rows) {
    if (occ >= 0 && std::abs(cif_number(row[occ]) - 1) > 1e-8)
      throw std::runtime_error(
          "Partial CIF occupancies require an explicit ordered structure.");
    Vec3 f{cif_number(row[ix]), cif_number(row[iy]), cif_number(row[iz])};
    if (!frac)
      f = result.cell.fractional(f);
    const auto element = element_of(row[type >= 0 ? type : label]);
    (void)atomic_number(element);
    for (const auto &op : ops) {
      auto transformed = symmetry(op, f);
      const auto position = result.cell.cartesian(transformed);
      bool duplicate = false;
      for (const auto &atom : result.atoms) {
        auto delta = result.cell.fractional(position - atom.position);
        for (std::size_t j = 0; j < 3; ++j)
          delta[j] -= std::round(delta[j]);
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
