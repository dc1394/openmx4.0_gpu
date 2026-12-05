// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cctype>
#include <charconv>
#include <openmx/desktop/bandpath.hpp>
#include <iomanip>
#include <locale>
#include <map>
#include <openmx/desktop/document.hpp>
#include <openmx/desktop/species_defaults.hpp>
#include <openmx/io/basis_spec.hpp>
#include <openmx/io/keyword_file.hpp>
#include <openmx/io/settings.hpp>
#include <set>
#include <sstream>

namespace openmx::desktop {
std::string trim(std::string_view s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == s.npos)
    return {};
  return std::string(
      s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1));
}
std::string lower(std::string_view s) {
  std::string r(s);
  for (char &c : r)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return r;
}
std::vector<std::string> tokens(std::string_view s) {
  std::istringstream in{std::string(s.substr(0, s.find('#')))};
  in.imbue(std::locale::classic());
  std::vector<std::string> r;
  std::string v;
  while (in >> v)
    r.push_back(v);
  return r;
}
int positive_count(const std::string &s) {
  int n = 0;
  const auto [end, error] = std::from_chars(s.data(), s.data()+s.size(), n);
  if (error != std::errc{} || end != s.data()+s.size() || n < 1)
    throw std::runtime_error("点数には正の整数を指定してください。");
  return n;
}
double number(std::string s) {
  std::replace(s.begin(), s.end(), 'D', 'e');
  std::replace(s.begin(), s.end(), 'd', 'e');
  std::istringstream in(s);
  in.imbue(std::locale::classic());
  double d = 0;
  char rest = 0;
  if (!(in >> d) || (in >> rest) || !std::isfinite(d))
    throw std::runtime_error("Invalid finite number: " + s);
  return d;
}
std::string decimal(double d) {
  if (!std::isfinite(d))
    throw std::runtime_error("Cannot write a nonfinite number.");
  std::ostringstream s;
  s.imbue(std::locale::classic());
  s << std::setprecision(16) << d;
  return s.str();
}
namespace {
struct Line {
  std::string content, ending;
};
std::vector<Line> lines(const std::string &text) {
  std::vector<Line> a;
  std::size_t p = 0;
  while (p < text.size()) {
    auto q = text.find('\n', p);
    if (q == text.npos) {
      a.push_back({text.substr(p), {}});
      break;
    }
    auto end = q;
    if (end > p && text[end - 1] == '\r')
      --end;
    a.push_back({text.substr(p, end - p), text.substr(end, q + 1 - end)});
    p = q + 1;
  }
  return a;
}
std::string join(const std::vector<Line> &a) {
  std::string s;
  for (const auto &l : a)
    s += l.content + l.ending;
  return s;
}
std::string newline(const std::vector<Line> &a) {
  for (const auto &l : a)
    if (!l.ending.empty())
      return l.ending;
  return "\n";
}
std::string first(const Line &l) {
  auto t = tokens(l.content);
  return t.empty() ? "" : lower(t[0]);
}
bool enabled(const std::string &v) {
  const auto s = lower(v);
  return s == "on" || s == "yes" || s == "true" || s == "1";
}
} // namespace
Document::Document(std::string text) : text_(std::move(text)) {
  if (text_.starts_with("\xef\xbb\xbf"))
    text_.erase(0, 3);
}
std::string Document::value(std::string_view key, std::string fallback) const {
  for (const auto &l : lines(text_)) {
    const auto t = tokens(l.content);
    if (!t.empty() && lower(t[0]) == lower(key)) {
      const auto p = l.content.find(t[0]) + t[0].size();
      return trim(
          std::string_view(l.content).substr(p, l.content.find('#', p) - p));
    }
  }
  return fallback;
}
std::vector<std::string> Document::block(std::string_view key) const {
  bool inside = false;
  std::vector<std::string> r;
  for (const auto &l : lines(text_)) {
    auto f = first(l);
    if (f == "<" + lower(key)) {
      if (inside)
        throw std::runtime_error("Nested block: " + std::string(key));
      inside = true;
      continue;
    }
    if (inside && f == lower(key) + ">")
      return r;
    if (inside)
      r.push_back(l.content);
  }
  if (inside)
    throw std::runtime_error("Unterminated block: " + std::string(key));
  return {};
}
void Document::apply_mo_defaults() {
  for (const auto &[key, fallback] : {std::pair{"MO.fileout", "off"},
                                     {"num.HOMOs", "3"}, {"num.LUMOs", "3"}})
    if (value(key).empty()) set(key, fallback);
  const auto points = block("MO.kpoint");
  if (value("MO.Nkpoint").empty())
    set("MO.Nkpoint", std::to_string(std::max<std::size_t>(1, points.size())));
  if (points.empty() && number(value("MO.Nkpoint")) == 1)
    set_block("MO.kpoint", {"0.0  0.0  0.0"});
}
void Document::set(std::string_view key, std::string_view v) {
  if (key.empty() || key.find_first_of(" \t\r\n#<>") != key.npos ||
      v.find_first_of("\r\n") != v.npos)
    throw std::runtime_error("Invalid scalar keyword.");
  auto a = lines(text_);
  bool found = false;
  for (auto &l : a)
    if (first(l) == lower(key)) {
      if (found)
        throw std::runtime_error("Duplicate keyword: " + std::string(key));
      found = true;
      const auto start = l.content.find_first_not_of(" \t");
      auto end = l.content.find_first_of(" \t", start);
      if (end == l.content.npos)
        end = l.content.size();
      const auto comment = l.content.find('#', end);
      l.content =
          l.content.substr(0, end) + "    " + std::string(v) +
          (comment == l.content.npos ? "" : "    " + l.content.substr(comment));
    }
  if (!found) {
    const auto nl = newline(a);
    if (!a.empty() && a.back().ending.empty())
      a.back().ending = nl;
    a.push_back({std::string(key) + "    " + std::string(v), nl});
  }
  text_ = join(a);
}
void Document::set_block(std::string_view key,
                         const std::vector<std::string> &rows) {
  auto a = lines(text_);
  const auto nl = newline(a);
  std::size_t begin = a.size(), end = a.size();
  bool closed = false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (first(a[i]) == "<" + lower(key)) {
      if (begin != a.size())
        throw std::runtime_error("Duplicate block: " + std::string(key));
      begin = i;
    }
    if (begin < a.size() && !closed && first(a[i]) == lower(key) + ">") {
      end = i;
      closed = true;
    }
  }
  if (begin < a.size() && !closed)
    throw std::runtime_error("Unterminated block: " + std::string(key));
  std::vector<Line> replacement{{"<" + std::string(key), nl}};
  for (const auto &row : rows) {
    if (row.find_first_of("\r\n") != row.npos)
      throw std::runtime_error("A block row must occupy one line.");
    replacement.push_back({row, nl});
  }
  replacement.push_back({std::string(key) + ">", nl});
  if (begin == a.size()) {
    if (!a.empty() && a.back().ending.empty())
      a.back().ending = nl;
    a.insert(a.end(), replacement.begin(), replacement.end());
  } else {
    replacement.front() = a[begin];
    replacement.back() = a[end];
    a.erase(a.begin() + static_cast<std::ptrdiff_t>(begin),
            a.begin() + static_cast<std::ptrdiff_t>(end + 1));
    a.insert(a.begin() + static_cast<std::ptrdiff_t>(begin),
             replacement.begin(), replacement.end());
  }
  text_ = join(a);
}
void Document::erase(std::string_view key) {
  auto a = lines(text_);
  bool in = false;
  a.erase(std::remove_if(a.begin(), a.end(),
                         [&](const Line &l) {
                           const auto f = first(l);
                           if (f == "<" + lower(key)) {
                             in = true;
                             return true;
                           }
                           if (f == lower(key) + ">") {
                             in = false;
                             return true;
                           }
                           return in || f == lower(key);
                         }),
          a.end());
  text_ = join(a);
}
std::string element_of(const std::string &s) {
  if (s.empty())
    return "X";
  std::string e(
      1, static_cast<char>(std::toupper(static_cast<unsigned char>(s[0]))));
  if (s.size() > 1 && s[1] >= 'a' && s[1] <= 'z')
    e += s[1];
  return e;
}
double covalent_radius(const std::string &e) {
  const std::map<std::string, double> r{
      {"H", .31},   {"B", .84},   {"C", .76},   {"N", .71},   {"O", .66},
      {"F", .57},   {"Si", 1.11}, {"P", 1.07},  {"S", 1.05},  {"Cl", 1.02},
      {"Ga", 1.22}, {"As", 1.19}, {"Fe", 1.32}, {"Ni", 1.24}, {"Cu", 1.32},
      {"Al", 1.21}, {"Au", 1.36}, {"Pt", 1.36}};
  auto it = r.find(e);
  return it == r.end() ? 1.3 : it->second;
}
Structure Document::structure() const {
  auto file = io::KeywordFile::from_text(text_);
  std::string error;
  auto s = io::read_settings(file, &error);
  if (!s || file.error_count())
    throw std::runtime_error(error.empty() ? "Malformed OpenMX structure."
                                           : error);
  if (s->atom_count < 1 ||
      s->atoms.size() != static_cast<std::size_t>(s->atom_count) ||
      s->species.empty())
    throw std::runtime_error(
        "A complete species table and atom block are required.");
  Structure r;
  r.periodic = s->unit_vectors_given;
  const double cu =
      s->unit_vectors_unit == io::LengthUnit::bohr ? bohr_angstrom : 1;
  for (std::size_t i = 0; i < 3; ++i)
    r.cell.a[i] = {s->unit_vectors[i][0] * cu, s->unit_vectors[i][1] * cu,
                   s->unit_vectors[i][2] * cu};
  const auto raw = block("Atoms.SpeciesAndCoordinates");
  std::set<std::string> names;
  std::map<std::string, std::string> elements;
  for (const auto &sp : s->species) {
    if (!names.insert(sp.name).second)
      throw std::runtime_error("Duplicate species: " + sp.name);
    r.species.push_back({sp.name, sp.basis, sp.pseudopotential,
                         sp.mass_given ? decimal(sp.mass) : ""});
    elements[sp.name] = species_element(r.species.back());
  }
  for (std::size_t i = 0; i < s->atoms.size(); ++i) {
    const auto &at = s->atoms[i];
    if (at.index != static_cast<int>(i + 1) || !names.contains(at.species))
      throw std::runtime_error("Invalid atom index or undefined species.");
    Atom a;
    a.species = at.species;
    a.element = elements.at(at.species);
    a.position = {at.position[0], at.position[1], at.position[2]};
    if (s->coordinates_unit == io::LengthUnit::fractional)
      a.position = r.cell.cartesian(a.position);
    else if (s->coordinates_unit == io::LengthUnit::bohr)
      a.position = a.position * bohr_angstrom;
    if (!finite(a.position))
      throw std::runtime_error("Nonfinite atom coordinate.");
    const auto t = tokens(raw.at(i));
    if (t.size() < 7)
      throw std::runtime_error(
          "Each atom requires coordinates and two spin charges.");
    a.extra.assign(t.begin() + 5, t.end());
    r.atoms.push_back(std::move(a));
  }
  if (r.periodic && !r.cell.valid())
    throw std::runtime_error("Invalid or singular cell.");
  if (s->coordinates_unit == io::LengthUnit::fractional && !r.periodic)
    throw std::runtime_error("Fractional coordinates need a unit cell.");
  for (const auto &row : block("MD.Fixed.XYZ")) {
    auto t = tokens(row);
    if (t.empty())
      continue;
    if (t.size() != 4)
      throw std::runtime_error("MD.Fixed.XYZ needs atom, x, y, z flags.");
    const auto id = number(t[0]);
    if (id < 1 || id > r.atoms.size() || std::floor(id) != id)
      throw std::runtime_error("Invalid fixed atom index.");
    for (int j = 0; j < 3; ++j) {
      if (t[j + 1] != "0" && t[j + 1] != "1")
        throw std::runtime_error("Fixed-axis flags must be zero or one.");
      r.atoms[static_cast<std::size_t>(id - 1)].fixed[j] = t[j + 1] == "1";
    }
  }
  return r;
}
void Document::set_structure(const Structure &s) {
  if (s.atoms.empty())
    throw std::runtime_error("A structure needs atoms.");
  Document next = *this;
  std::vector<std::string> rows;
  for (const auto &sp : s.species)
    rows.push_back(sp.name + "  " + sp.basis + "  " + sp.potential +
                   (sp.mass.empty() ? "" : "  " + sp.mass));
  next.set("Species.Number", std::to_string(rows.size()));
  next.set_block("Definition.of.Atomic.Species", rows);
  rows.clear();
  next.set("Atoms.Number", std::to_string(s.atoms.size()));
  const auto unit = lower(value("Atoms.SpeciesAndCoordinates.Unit", "Ang"));
  const bool fractional = s.periodic && unit == "frac";
  const bool bohr = unit == "au";
  next.set("Atoms.SpeciesAndCoordinates.Unit", fractional ? "Frac" : (bohr ? "AU" : "Ang"));
  const bool nc = lower(value("scf.SpinPolarization", "off")) == "nc";
  for (std::size_t i = 0; i < s.atoms.size(); ++i) {
    const auto &at = s.atoms[i];
    const Vec3 position = fractional ? s.cell.fractional(at.position) : at.position / (bohr ? bohr_angstrom : 1.);
    std::string row = std::to_string(i + 1) + "  " + at.species + "  " +
                      decimal(position.x) + "  " + decimal(position.y) + "  " + decimal(position.z);
    auto extra = at.extra;
    if (extra.size() < 2)
      throw std::runtime_error(
          "Specify up/down valence populations for each new atom.");
    if (nc && extra.size() < 7)
      extra.resize(7, "0");
    for (const auto &e : extra)
      row += "  " + e;
    rows.push_back(row);
  }
  next.set_block("Atoms.SpeciesAndCoordinates", rows);
  rows.clear();
  if (s.periodic) {
    if (!s.cell.valid())
      throw std::runtime_error("Invalid cell.");
    const bool cell_bohr = lower(value("Atoms.UnitVectors.Unit", "Ang")) == "au";
    next.set("Atoms.UnitVectors.Unit", cell_bohr ? "AU" : "Ang");
    for (const auto &vector : s.cell.a) {
      const auto a = vector / (cell_bohr ? bohr_angstrom : 1.);
      rows.push_back(decimal(a.x) + "  " + decimal(a.y) + "  " + decimal(a.z));
    }
    next.set_block("Atoms.UnitVectors", rows);
  } else
    next.erase("Atoms.UnitVectors");
  rows.clear();
  for (std::size_t i = 0; i < s.atoms.size(); ++i) {
    const auto &f = s.atoms[i].fixed;
    rows.push_back(std::to_string(i + 1) + "  " + (f[0] ? "1" : "0") + "  " +
                   (f[1] ? "1" : "0") + "  " + (f[2] ? "1" : "0"));
  }
  if (std::any_of(s.atoms.begin(), s.atoms.end(), [](const Atom &a) {
        return a.fixed[0] || a.fixed[1] || a.fixed[2];
      }))
    next.set_block("MD.Fixed.XYZ", rows);
  else
    next.erase("MD.Fixed.XYZ");
  (void)next.structure();
  text_ = std::move(next.text_);
}
Document make_cif_input(Structure crystal, const std::string &name, bool fractional, bool cuda) {
  initialize_species(crystal, "GGA-PBE");
  Document doc;
  doc.set("System.Name", name);
  doc.set("scf.XcType", "GGA-PBE");
  doc.set("scf.SpinPolarization", "off");
  doc.set("scf.EigenvalueSolver", "Band");
  doc.set("scf.eigen.lib", default_eigen_library(cuda));
  doc.set("scf.ElectronicTemperature", "300");
  doc.set("scf.energycutoff", "220");
  doc.set("scf.maxIter", "100");
  doc.set("scf.criterion", "1e-7");
  doc.set("MD.Type", "NOMD");
  doc.set("Dos.fileout", "off");
  doc.set("Dos.Erange", "-25 20");
  doc.set("Band.dispersion", "off");
  // save_files.js uses floor(|b_i| / 0.33) and a DOS mesh 1.6 times denser.
  const auto reciprocal = crystal.cell.reciprocal();
  std::string scf, dos;
  for (const auto &b : reciprocal.a) {
    const double n = std::max(1., std::floor(norm(b)/0.33));
    if (!std::isfinite(n) || 1.6*n > std::numeric_limits<int>::max())
      throw std::runtime_error("CIFの格子長から有効なkメッシュを作成できません。");
    if (!scf.empty()) { scf += " "; dos += " "; }
    scf += std::to_string(int(n));
    dos += std::to_string(int(std::round(1.6*n)));
  }
  doc.set("scf.Kgrid", scf);
  doc.set("Dos.Kgrid", dos);
  const auto path = viewer_band_path(crystal.cell);
  if (!path.segments.empty()) doc.set_band_path(band_rows(path.segments));
  doc.set("Atoms.SpeciesAndCoordinates.Unit", fractional ? "Frac" : "Ang");
  doc.set_structure(crystal);
  doc.apply_mo_defaults();
  return doc;
}
Structure supercell(const Structure &s, std::array<int, 3> n) {
  if (!s.periodic || !s.cell.valid())
    throw std::runtime_error("Supercells need a periodic structure.");
  std::size_t total = s.atoms.size();
  for (int r : n) {
    if (r < 1 || r > 100 || total > 1000000 / static_cast<std::size_t>(r))
      throw std::runtime_error("Supercell exceeds one million atoms.");
    total *= static_cast<std::size_t>(r);
  }
  Structure o = s;
  o.atoms.clear();
  o.atoms.reserve(total);
  for (int i = 0; i < n[0]; ++i)
    for (int j = 0; j < n[1]; ++j)
      for (int k = 0; k < n[2]; ++k)
        for (const auto &a : s.atoms) {
          Atom b = a;
          b.position =
              b.position + s.cell.cartesian({double(i), double(j), double(k)});
          o.atoms.push_back(std::move(b));
        }
  for (std::size_t i = 0; i < 3; ++i)
    o.cell.a[i] = s.cell.a[i] * n[i];
  return o;
}
void Document::set_band_path(const std::vector<std::string> &rows) {
  const auto segments = parse_band_segments(rows).size();
  auto next = *this;
  next.set_block("Band.kpath", rows);
  next.set("Band.Nkpath", std::to_string(segments));
  *this = std::move(next);
}
int Document::stdout_level() const {
  std::istringstream field(value("level.of.stdout", "1"));
  field.imbue(std::locale::classic());
  int level;
  if (!(field >> level) || !field.eof() || level < -1 || level > 3)
    throw std::runtime_error("level.of.stdout には -1 から 3 の整数を指定してください。");
  return level;
}
std::vector<std::string> Document::problems() const {
  std::vector<std::string> errors;
  Cell cell;
  try {
    stdout_level();
    const auto parsed = structure();
    cell = parsed.cell;
    for (const auto &species : parsed.species) {
      if (!io::parse_basis_spec(species.basis,
                                species.basis.find('>') != std::string::npos))
        errors.push_back("Select a valid PAO basis for species " +
                         species.name + ".");
      if (species.potential.empty() || species.potential == "UNASSIGNED")
        errors.push_back("Select a pseudopotential for species " +
                         species.name + ".");
      if (!potential_for_functional(species.potential,
                                    value("scf.XcType", "GGA-PBE")))
        errors.push_back("No matching pseudopotential for " +
                         species.potential + " and " +
                         value("scf.XcType", "GGA-PBE") +
                         "; its release and valence partition were preserved.");
    }
    for (const auto &atom : parsed.atoms) {
      for (std::size_t i = 0; i < 2; ++i)
        if (number(atom.extra.at(i)) < 0)
          errors.push_back("Initial spin populations must be nonnegative.");
    }
  } catch (const std::exception &e) {
    errors.push_back(e.what());
  }
  const auto spin = lower(value("scf.SpinPolarization", "off")),
             xc = lower(value("scf.XcType", "gga-pbe"));
  if (enabled(value("scf.SpinOrbit.Coupling", "off")) && spin != "nc")
    errors.push_back(
        "SOC requires noncollinear spin (scf.SpinPolarization NC).");
  if (xc == "hse06" || xc == "pbe0") {
    if (spin == "nc")
      errors.push_back("This OpenMX revision rejects noncollinear HSE06/PBE0.");
    if (enabled(value("scf.Hubbard.U", "off")))
      errors.push_back(
          "This OpenMX revision rejects hybrid DFT combined with Hubbard U.");
  }
  try {
    if (enabled(value("MO.fileout", "off"))) {
      for (const auto key : {"num.HOMOs","num.LUMOs"}) {
        const double n = number(value(key, "3"));
        if (n < 0 || n != std::floor(n) || n > std::numeric_limits<int>::max())
          errors.emplace_back("出力する軌道数には0以上の整数を指定してください。");
      }
      const auto rows = block("MO.kpoint");
      const auto n = positive_count(value("MO.Nkpoint", rows.empty() ? "1" : std::to_string(rows.size())));
      if (!rows.empty() && std::size_t(n) != rows.size())
        errors.emplace_back("MO.Nkpointが座標の行数と一致しません。");
      if (lower(value("scf.EigenvalueSolver","cluster")) == "cluster" && n != 1)
        errors.emplace_back("Clusterの軌道出力は1つのk点に対応します。");
      for (const auto &row : rows) {
        const auto coords = tokens(row);
        if (coords.size() != 3) throw std::runtime_error("軌道のk点には3つの座標を指定してください。");
        for (const auto &x : coords) number(x);
      }
    }
    const bool band = enabled(value("Band.dispersion", "off"));
    const bool dos = enabled(value("Dos.fileout", "off"));
    const bool gaussian = enabled(value("DosGauss.fileout", "off"));
    const bool surface = enabled(value("FermiSurfer.fileout", "off"));
    const auto solver = lower(value("scf.EigenvalueSolver", "cluster"));
    if (band) {
      if (input_band_axis(*this, cell).segments.empty())
        errors.emplace_back("バンド出力にはk点経路が必要です。Band.Nkpath を区間数に合わせてください。");
    }
    if ((band || surface || gaussian) && solver != "band")
      errors.emplace_back("バンド・フェルミ面・Gaussian DOSの計算にはBandソルバーを選んでください。");
    if (dos && gaussian)
      errors.emplace_back("Dos.fileout と DosGauss.fileout のどちらか一方を選んでください。");
    if (dos || gaussian || surface) {
      const auto mesh = tokens(value("Dos.Kgrid", value("scf.Kgrid", "1 1 1")));
      if (mesh.size() != 3) throw std::runtime_error("DOSのkメッシュに3つの正の整数を指定してください。");
      for (const auto &entry : mesh) positive_count(entry);
      const auto range = tokens(value("Dos.Erange", "-20 20"));
      if (range.size() != 2 || number(range[0]) >= number(range[1]))
        errors.emplace_back("DOSの最小エネルギーは最大エネルギーより小さくしてください。");
      if (gaussian && (number(value("DosGauss.Width","0.2")) <= 0 || positive_count(value("DosGauss.Num.Mesh","200")) < 2))
        errors.emplace_back("Gaussian幅は正、エネルギーの分割数は2以上にしてください。");
    }
  } catch (const std::exception &error) { errors.emplace_back(error.what()); }
  const auto md = lower(value("MD.Type", "nomd"));
  if (md == "neb" || md == "evslc" || md == "df" || md == "constraint_diis")
    errors.push_back(
        "This desktop version supports SCF, relaxation and MD only.");
  if (md.starts_with("nvt") || md.starts_with("npt")) {
    try {
      if (block("MD.TempControl").empty())
        errors.push_back("A thermostat calculation requires MD.TempControl.");
    } catch (const std::exception &e) {
      errors.push_back(e.what());
    }
  }
  if (md.starts_with("npt")) {
    try {
      if (block("MD.CellPressureControl").empty())
        errors.push_back("NPT requires MD.CellPressureControl (GPa).");
    } catch (const std::exception &e) {
      errors.push_back(e.what());
    }
  }
  return errors;
}
} // namespace openmx::desktop
