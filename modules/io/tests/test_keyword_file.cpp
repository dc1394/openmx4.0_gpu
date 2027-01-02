// Tests of the io package: behavioural agreement with the frozen Inputtools.c
// of OpenMX 4.0 (return codes, values, error counts and the diagnostics text),
// the C++ ownership semantics, and the boundary behaviour of the C interface.
#include <openmx/io/keyword_file.h>
#include <openmx/io/keyword_file.hpp>
#include <openmx/io/atoms.h>
#include <openmx/io/settings.h>
#include <openmx/io/settings.hpp>
#include <openmx/io/atoms.hpp>
#include <openmx/io/species.h>
#include <openmx/io/species.hpp>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include "Inputtools.h"   // the frozen original: one process-wide file stack
}

namespace {
using openmx::io::KeywordFile;
using openmx::io::KeywordFiles;
using openmx::io::Lookup;

void require(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }
void same(const std::string& what, long legacy, long library) {
  if (legacy != library) throw std::runtime_error(what + ": legacy " + std::to_string(legacy) + " vs library " + std::to_string(library));
}
void same_bits(const std::string& what, double legacy, double library) {
  if (std::memcmp(&legacy, &library, sizeof legacy) != 0) throw std::runtime_error(what + ": legacy " + std::to_string(legacy) + " vs library " + std::to_string(library));
}
void same(const std::string& what, const std::string& legacy, const std::string& library) {
  if (legacy != library) throw std::runtime_error(what + ": legacy '" + legacy + "' vs library '" + library + "'");
}

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    path = std::filesystem::temp_directory_path() / ("openmx-io-test-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(path);
  }
  ~TempDir() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
  std::string write(const std::string& name, const std::string& content) const {
    const std::filesystem::path file = path / name;
    std::ofstream(file, std::ios::binary) << content;
    return file.string();
  }
};

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}

const char* const basic_text =
  "System.Name   test1   # comment\n"
  "scf.maxIter   40\n"
  "scf.energycutoff   150.0\n"
  "scf.SpinPolarization   on\n"
  "scf.XcType   GGA-PBE\n"
  "Dos.Erange  -10.0 10.0\n"
  "scf.Kgrid   4 4 4\n"
  "strings.key  alpha beta gamma\n"
  "dup.key 1\n"
  "dup.key 2\n"
  "<Definition.of.Atomic.Species\n"
  " H   H5.0-s2p1   H_PBE19\n"
  " O   O5.0-s2p2d1 O_PBE19\n"
  "Definition.of.Atomic.Species>\n"
  "Atoms.Number  3\n"
  "<Atoms.SpeciesAndCoordinates\n"
  " 1  O  0.000 0.000 0.000  3.0 3.0\n"
  " 2  H  0.757 0.586 0.000  0.5 0.5\n"
  " 3  H -0.757 0.586 0.000  0.5 0.5\n"
  "Atoms.SpeciesAndCoordinates>\n"
  "<Broken.Block\n"
  " 1 2 3\n"
  "Not.The.Closing.Tag\n"
  "Tabbed.Key\t7\n"
  "Mixed.CASE.key  value\n"
  "empty.value\n"
  "bad.int  abc\n"
  "bad.double  x1.5\n"
  "bad.logical  maybe\n"
  "partial.vector  1.0 2.0\n"
  "int.with.suffix 12abc\n"
  "hex.int 0x1A\n"
  "sci.double 1.5e-3\n"
  "logical.false .FALSE.\n";

// Every lookup of the original API against the library, on the file open on
// both sides.  The original input_double returns 0 for an invalid value where
// every other lookup returns -1; the library returns -1 uniformly.
struct Pair {
  OpenMXKeywordFiles* lib;
  void integer(const char* key, int fallback) const {
    int a = 0, b = 0;
    same(std::string("int ") + key, input_int(key, &a, fallback), openmx_io_int(lib, key, &b, fallback));
    same(std::string("int value ") + key, a, b);
  }
  void real(const char* key, double fallback) const {
    double a = 0, b = 0;
    const int lib_code = openmx_io_double(lib, key, &b, fallback);
    same(std::string("double ") + key, input_double(key, &a, fallback), lib_code < 0 ? 0 : lib_code);
    same_bits(std::string("double value ") + key, a, b);
  }
  void logical(const char* key, int fallback) const {
    int a = 0, b = 0;
    same(std::string("logical ") + key, input_logical(key, &a, fallback), openmx_io_logical(lib, key, &b, fallback));
    same(std::string("logical value ") + key, a, b);
  }
  void string(const char* key, const char* fallback) const {
    char a[256], b[256];
    same(std::string("string ") + key, input_string(key, a, fallback), openmx_io_string(lib, key, b, sizeof b, fallback));
    same(std::string("string value ") + key, std::string(a), std::string(b));
  }
  void choice(const char* key) const {
    static const char* names[3] = {"LDA", "LSDA-CA", "GGA-PBE"};
    static int values[3] = {1, 2, 4};
    int a = 0, b = 0;
    same(std::string("string2int ") + key, input_string2int(key, &a, 3, const_cast<char**>(names), values),
         openmx_io_string2int(lib, key, &b, 3, names, values));
    same(std::string("string2int value ") + key, a, b);
  }
  void strings(const char* key, int count) const {
    std::vector<std::string> storage_a(count, std::string(64, '\0')), storage_b(count, std::string(64, '\0'));
    std::vector<char*> a, b;
    std::vector<const char*> defaults;
    for (int i = 0; i < count; ++i) { a.push_back(storage_a[i].data()); b.push_back(storage_b[i].data()); defaults.push_back("default"); }
    same(std::string("stringv ") + key, input_stringv(key, count, a.data(), const_cast<char**>(defaults.data())),
         openmx_io_stringv(lib, key, count, b.data(), 64, defaults.data()));
    for (int i = 0; i < count; ++i) same(std::string("stringv value ") + key, std::string(a[i]), std::string(b[i]));
  }
  void reals(const char* key, int count) const {
    std::vector<double> a(count), b(count), defaults(count, -1.0);
    same(std::string("doublev ") + key, input_doublev(key, count, a.data(), defaults.data()),
         openmx_io_doublev(lib, key, count, b.data(), defaults.data()));
    for (int i = 0; i < count; ++i) same_bits(std::string("doublev value ") + key, a[i], b[i]);
  }
  void integers(const char* key, int count) const {
    std::vector<int> a(count), b(count), defaults(count, -1);
    same(std::string("intv ") + key, input_intv(key, count, a.data(), defaults.data()),
         openmx_io_intv(lib, key, count, b.data(), defaults.data()));
    for (int i = 0; i < count; ++i) same(std::string("intv value ") + key, a[i], b[i]);
  }
  void errors(const char* when) const { same(std::string("error count ") + when, input_errorCount(), openmx_io_error_count(lib)); }
  void open(const std::string& path) const { same("open " + path, input_open(path.c_str()), openmx_io_open(lib, path.c_str())); }
  void close() const { same("close", input_close(), openmx_io_close(lib)); }
  // the two block idioms of Input_std.c: fscanf per line, and fgets per line followed by ungetc('\n')
  void block_fscanf(const char* opening, const char* closing, int lines) const {
    std::FILE* a = input_find(opening);
    std::FILE* b = openmx_io_find(lib, opening);
    require((a != nullptr) == (b != nullptr), std::string("find ") + opening);
    if (!a) return;
    for (int i = 0; i < lines; ++i) {
      char x[64], y[64], z[64], p[64], q[64], r[64];
      same(std::string("fscanf ") + opening, std::fscanf(a, "%63s %63s %63s", x, y, z), std::fscanf(b, "%63s %63s %63s", p, q, r));
      same("fscanf tokens", std::string(x) + y + z, std::string(p) + q + r);
    }
    same(std::string("last ") + closing, input_last(closing), openmx_io_last(lib, closing));
  }
  void block_fgets(const char* opening, const char* closing, int lines) const {
    std::FILE* a = input_find(opening);
    std::FILE* b = openmx_io_find(lib, opening);
    require(a && b, std::string("find ") + opening);
    for (int i = 0; i < lines; ++i) {
      char x[256], y[256];
      require(std::fgets(x, sizeof x, a) && std::fgets(y, sizeof y, b), "fgets");
      same("fgets line", std::string(x), std::string(y));
    }
    std::ungetc('\n', a);
    std::ungetc('\n', b);
    same(std::string("last after ungetc ") + closing, input_last(closing), openmx_io_last(lib, closing));
  }
};

void legacy() {
  TempDir dir;
  // The original prints its diagnostics with printf; the library writes the
  // same text to the diagnostics stream it was given.
  const std::string legacy_capture = (dir.path / "legacy-stdout.txt").string();
  const std::string library_capture = (dir.path / "library-diagnostics.txt").string();
  require(std::freopen(legacy_capture.c_str(), "w", stdout) != nullptr, "redirect stdout");
  std::FILE* diagnostics = std::fopen(library_capture.c_str(), "w");
  require(diagnostics != nullptr, "diagnostics file");
  OpenMXKeywordFiles* lib = openmx_io_keyword_files_create(14, diagnostics);
  require(lib != nullptr, "create");
  const Pair pair{lib};

  const std::string basic = dir.write("basic.dat", basic_text);
  std::string crlf_text = basic_text;
  for (std::size_t at = 0; (at = crlf_text.find('\n', at)) != std::string::npos; at += 2) crlf_text.replace(at, 1, "\r\n");
  const std::string crlf = dir.write("crlf.dat", crlf_text);
  const std::string second = dir.write("second.dat", "only.key 1\nbad.int zz\n");

  for (const std::string& path : {basic, crlf}) {
    pair.open(path);
    pair.errors("after open");
    pair.integer("scf.maxIter", 1);
    pair.integer("SCF.MAXITER", 1);
    pair.integer("scf.MaxIter ", 1);           // a trailing blank in the key never matches
    pair.integer("missing.key", 9);
    pair.integer("Tabbed.Key", 0);
    pair.integer("dup.key", 0);
    pair.integer("Atoms.Number", 0);
    pair.integer("empty.value", 5);
    pair.integer("bad.int", 5);
    pair.errors("after two invalid integers");
    pair.real("scf.energycutoff", 1.0);
    pair.real("sci.double", 0.0);
    pair.real("Dos.Erange", 0.0);               // the first of two numbers
    pair.real("bad.double", 2.5);
    pair.real("empty.value", 2.5);
    pair.logical("scf.SpinPolarization", 0);
    pair.logical("logical.false", 1);
    pair.logical("bad.logical", 1);
    pair.logical("empty.value", 1);
    pair.logical("missing.key", 1);
    pair.string("System.Name", "none");
    pair.string("Mixed.case.KEY", "none");
    pair.string("empty.value", "none");
    pair.string("missing.key", "none");
    pair.choice("scf.XcType");
    pair.choice("bad.logical");
    pair.choice("empty.value");
    pair.choice("missing.key");
    pair.strings("strings.key", 3);
    pair.strings("strings.key", 4);
    pair.strings("strings.key", 1);
    pair.strings("empty.value", 1);
    pair.reals("Dos.Erange", 2);
    pair.reals("partial.vector", 3);
    pair.reals("bad.double", 1);
    pair.reals("missing.key", 2);
    pair.integers("scf.Kgrid", 3);
    pair.integers("Tabbed.Key", 1);
    pair.integers("Tabbed.Key", 2);
    pair.integers("scf.kgrid", 4);
    pair.errors("after the scalar and vector lookups");
    pair.block_fscanf("<Definition.of.Atomic.Species", "Definition.of.Atomic.Species>", 2);
    pair.block_fscanf("<Definition.of.Atomic.Species", "Wrong.Closing.Tag>", 2);
    pair.block_fscanf("<Missing.Block", "Missing.Block>", 1);
    pair.block_fgets("<Atoms.SpeciesAndCoordinates", "Atoms.SpeciesAndCoordinates>", 3);
    pair.block_fscanf("<Broken.Block", "Broken.Block>", 1);
    pair.block_fscanf("logical.false", "anything", 0);   // the last line: nothing follows
    pair.close();
  }

  // nesting: the inner file resets the counter, its errors are kept after it closes
  pair.open(basic);
  pair.integer("bad.int", 0);
  pair.errors("outer file");
  pair.open(second);
  pair.errors("inner file just opened");
  pair.integer("bad.int", 0);
  pair.integer("only.key", 0);
  pair.integer("scf.maxIter", 0);   // the outer file's keys are not visible
  pair.errors("inner file");
  pair.close();
  pair.integer("bad.int", 0);
  pair.integer("scf.maxIter", 0);
  pair.errors("outer file again");
  pair.close();
  // a file that cannot be opened (the last step: the original then holds a null stream)
  pair.open((dir.path / "does-not-exist.dat").string());

  std::fflush(stdout);
  std::fclose(diagnostics);
  same("diagnostics text", slurp(legacy_capture), slurp(library_capture));
  openmx_io_keyword_files_destroy(lib);
  std::fprintf(stderr, "PASS io legacy agreement (%zu bytes of identical diagnostics)\n", slurp(legacy_capture).size());
}

void semantics() {
  TempDir dir;
  const std::string basic = dir.write("basic.dat", basic_text);
  {
    KeywordFile numbers(dir.write("numbers.dat",
      "scf.maxIter 1OO\nMD.maxIter 99999999999\nnegative -2147483649\n"
      "scf.ElectronicTemperature 3OO.0\nscf.Kgrid 4 4x 4\nDos.Erange -2 2e\n"
      "overflow 1e9999\nunderflow 1e-9999\nnan NaN\ninfinity -Inf\n"
      "bounds -2147483648 +2147483647\nscientific +.25E+2 # 25\n"));
    int value = 0;
    for (const char* key : {"scf.maxIter", "MD.maxIter", "negative"})
      require(numbers.integer(key, value, 7) == Lookup::invalid && value == 7, "invalid integer accepted");
    double real = 0;
    for (const char* key : {"scf.ElectronicTemperature", "overflow", "underflow", "nan", "infinity"})
      require(numbers.real(key, real, 3.5) == Lookup::invalid && real == 3.5, "invalid real accepted");
    int grid[3]{};
    double range[2]{};
    require(numbers.integers("scf.Kgrid", grid, {}) == Lookup::invalid && grid[1] == 0, "bad grid component");
    require(numbers.reals("Dos.Erange", range, {}) == Lookup::invalid && range[1] == 0, "bad exponent");
    require(numbers.error_count() == 10, "numeric diagnostic count");
    int bounds[2]{};
    require(numbers.integers("bounds", bounds, {}) == Lookup::found &&
            bounds[0] == -2147483647 - 1 && bounds[1] == 2147483647, "integer bounds");
    require(numbers.real("scientific", real, 0) == Lookup::found && real == 25, "signed exponent and comment");
    KeywordFile suffixes(basic);
    for (const char* key : {"int.with.suffix", "hex.int"})
      require(suffixes.integer(key, value, 7) == Lookup::invalid && value == 7, "partial integer accepted");
    require(suffixes.integers("hex.int", grid, {}) == Lookup::invalid, "partial vector integer accepted");
  }
  {
    KeywordFile file(basic);
    int n = 0;
    require(file.integer("scf.maxIter", n, 0) == Lookup::found && n == 40, "integer");
    require(file.integer("missing", n, 7) == Lookup::missing && n == 7, "missing keeps the fallback");
    require(file.integer("bad.int", n, 7) == Lookup::invalid && n == 7 && file.error_count() == 1, "invalid");
    require(file.messages().back() == "\nERROR, key=bad.int value=int\n\n", "message text");
    double d = 0;
    require(file.real("bad.double", d, 2.5) == Lookup::invalid && d == 2.5, "invalid real");
    require(file.messages().back() == "\nERROR, key=bad.double value=double\n\n", "real message text");
    std::string s;
    require(file.string("System.Name", s, "x") == Lookup::found && s == "test1", "string");
    const openmx::io::Choice choices[] = {{"lda", 1}, {"gga-pbe", 2}};
    require(file.choice("scf.XcType", n, choices) == Lookup::found && n == 2, "choice");
    require(file.choice("missing", n, choices) == Lookup::missing && n == 1, "choice fallback");
    std::string names[2];
    const std::string defaults[2] = {"a", "b"};
    require(file.strings("strings.key", names, defaults) == Lookup::found && names[1] == "beta", "strings");
    const auto species = file.block("Definition.of.Atomic.Species");
    require(species && species->size() == 2 && (*species)[0] == " H   H5.0-s2p1   H_PBE19", "block lines");
    require(!file.block("Missing.Block") && !file.block("Broken.Block"), "absent or unterminated blocks");
    require(KeywordFile::matches("abc", "ABC") && !KeywordFile::matches("ab", "abc") && !KeywordFile::matches("abc", "abd"), "matching rule");
    require(file.error_count() == 2, "error count after the block lookups");
    KeywordFile moved(std::move(file));
    require(moved.stream() != nullptr && file.stream() == nullptr && moved.error_count() == 2, "move");
    require(moved.close() == 0 && moved.stream() == nullptr && moved.close() == EOF, "explicit close");
  }
  bool threw = false;
  try { KeywordFile missing((dir.path / "none.dat").string()); } catch (const std::runtime_error&) { threw = true; }
  require(threw, "unopenable file throws");

  const std::string diag_path = (dir.path / "diag.txt").string();
  std::FILE* diag = std::fopen(diag_path.c_str(), "w");
  require(diag != nullptr, "diag");
  {
    KeywordFiles stack(2, diag);
    require(stack.depth() == 0 && stack.current() == nullptr && stack.close() == EOF, "empty stack");
    require(stack.open(basic) && stack.open(basic) && !stack.open(basic) && stack.depth() == 2, "capacity");
    require(stack.messages().back() == "input_open: can not open a further file. nestlevel=2\n", "capacity message");
    int n = 0;
    require(stack.current()->integer("bad.int", n, 0) == Lookup::invalid && stack.error_count() == 1, "stack errors");
    require(stack.close() == 0 && stack.error_count() == 1 && stack.depth() == 1, "errors survive close");
    require(stack.open(basic) && stack.error_count() == 0 && stack.total_errors() == 1, "only legacy counter resets");
    require(stack.close() == 0 && stack.depth() == 1, "close again");
    require(!stack.open((dir.path / "none.dat").string()) && stack.depth() == 1, "unopenable is not pushed");
    require(stack.messages().back() == "input_open: can not open " + (dir.path / "none.dat").string() + "\n", "open message");
    require(stack.total_errors() == 1 && stack.close() == 0 && stack.total_errors() == 1, "outer error survives failed open");
    require(stack.open(basic) && stack.total_errors() == 0, "next input starts clean");
  }
  std::fclose(diag);
  const std::string text = slurp(diag_path);
  require(text.find("nestlevel=2") != std::string::npos && text.find("ERROR, key=bad.int value=int") != std::string::npos, "diagnostics stream");
  std::fprintf(stderr, "PASS io semantics\n");
}

void invalid() {
  TempDir dir;
  const std::string basic = dir.write("basic.dat", basic_text);
  int n = 0;
  double d = 0;
  char text[4];
  require(openmx_io_int(nullptr, "k", &n, 1) == -1 && openmx_io_double(nullptr, "k", &d, 1) == -1, "null stack");
  require(openmx_io_find(nullptr, "k") == nullptr && openmx_io_last(nullptr, "k") == 0, "null stack blocks");
  require(openmx_io_depth(nullptr) == 0 && openmx_io_error_count(nullptr) == 0 && openmx_io_close(nullptr) == EOF, "null stack state");
  OpenMXKeywordFiles* files = openmx_io_keyword_files_create(0, nullptr);
  require(files != nullptr, "create with a capacity below one");
  require(openmx_io_int(files, "k", &n, 1) == -1 && openmx_io_open(files, nullptr) == 0, "nothing open");
  require(openmx_io_open(files, basic.c_str()) == 1 && openmx_io_open(files, basic.c_str()) == 0, "capacity one");
  require(openmx_io_int(files, nullptr, &n, 1) == -1 && openmx_io_int(files, "scf.maxIter", nullptr, 1) == -1, "null arguments");
  require(openmx_io_string(files, "System.Name", text, sizeof text, "fallback") == -1 && std::strcmp(text, "fal") == 0, "value too long: the fallback, cut to the capacity");
  require(openmx_io_string(files, "System.Name", text, 0, "x") == -1, "zero capacity");
  require(openmx_io_string2int(files, "scf.XcType", &n, 0, nullptr, nullptr) == -1, "no choices");
  require(openmx_io_doublev(files, "Dos.Erange", 2, nullptr, nullptr) == -1, "null vectors");
  require(openmx_io_doublev(files, "Dos.Erange", 0, nullptr, nullptr) == 1, "zero-length vector of a present key");
  require(openmx_io_intv(files, "missing", 0, nullptr, nullptr) == 0, "zero-length vector of a missing key");
  require(openmx_io_error_count(files) == 0, "argument errors are not file errors");
  require(openmx_io_cmpstring(nullptr, &n, 1, nullptr, nullptr) == 0, "cmpstring without input");
  openmx_io_keyword_files_destroy(files);
  std::fprintf(stderr, "PASS io invalid\n");
}

void species() {
  TempDir dir;
  const std::string good = dir.write("species.dat",
    "Species.Number 3\n"
    "<Definition.of.Atomic.Species\n"
    " H   H5.0-s2p1     H_PBE19   1.00794\n"
    "\tC   C5.0-s2p2d1   C_PBE19\n"
    " O   O5.0-s2p2d1   O_PBE19   15.9994 # comment\n"
    "Definition.of.Atomic.Species>\n");
  const std::string absent = dir.write("absent.dat", "Species.Number 1\n");
  const std::string unterminated = dir.write("open.dat", "<Definition.of.Atomic.Species\n H H5.0-s1 H_PBE19\n");
  const std::string short_line = dir.write("short.dat", "<Definition.of.Atomic.Species\n H H5.0-s1\nDefinition.of.Atomic.Species>\n");
  {
    KeywordFile file(good);
    std::string error;
    const auto species = openmx::io::read_species_definitions(file, 3, &error);
    require(species && species->size() == 3 && error.empty(), "three species");
    require((*species)[0].name == "H" && (*species)[0].basis == "H5.0-s2p1" && (*species)[0].pseudopotential == "H_PBE19", "fields");
    require((*species)[0].mass_given && (*species)[0].mass == 1.00794, "mass");
    require(!(*species)[1].mass_given && (*species)[1].mass == 0.0 && (*species)[1].name == "C", "no mass, tab-led line");
    require((*species)[2].mass_given && (*species)[2].mass == 15.9994, "mass before a comment");
    require(!openmx::io::read_species_definitions(file, 2, &error) && error == "Format error for Definition.of.Atomic.Species\n", "count mismatch");
    require(!openmx::io::read_species_definitions(file, 4, &error) && !error.empty(), "count too large");
    int n = 0;
    require(file.integer("Species.Number", n, 0) == Lookup::found && n == 3, "the file stays usable");
  }
  {
    KeywordFile file(absent);
    std::string error = "stale";
    require(!openmx::io::read_species_definitions(file, 1, &error) && error.empty(), "absent block: no error text");
  }
  {
    KeywordFile file(unterminated);
    std::string error;
    require(!openmx::io::read_species_definitions(file, 1, &error) && !error.empty(), "unterminated block");
  }
  {
    KeywordFile file(short_line);
    std::string error;
    require(!openmx::io::read_species_definitions(file, 1, &error) && !error.empty(), "a line with two tokens");
  }
  // C interface over the stack
  OpenMXKeywordFiles* lib = openmx_io_keyword_files_create(2, nullptr);
  char n0[32], n1[32], n2[32], b0[32], b1[32], b2[32], v0[32], v1[32], v2[32], message[120];
  char* names[3] = {n0, n1, n2};
  char* basis[3] = {b0, b1, b2};
  char* vps[3] = {v0, v1, v2};
  double mass[3] = {-1.0, -1.0, -1.0};
  require(openmx_io_read_species_definitions(lib, 3, names, basis, vps, mass, 32, message, sizeof message) == -1, "nothing open");
  require(openmx_io_open(lib, good.c_str()) == 1, "open");
  require(openmx_io_read_species_definitions(lib, 3, names, basis, vps, mass, 32, message, sizeof message) == 1, "C read");
  require(std::string(n1) == "C" && std::string(b2) == "O5.0-s2p2d1" && std::string(v0) == "H_PBE19", "C fields");
  require(mass[0] == 1.00794 && mass[1] == -1.0 && mass[2] == 15.9994 && message[0] == '\0', "C masses: absent keeps the old value");
  require(openmx_io_read_species_definitions(lib, 2, names, basis, vps, mass, 32, message, sizeof message) == -1, "C count mismatch");
  require(std::string(message) == "Format error for Definition.of.Atomic.Species\n", "C message");
  require(openmx_io_read_species_definitions(lib, 3, names, basis, vps, mass, 4, message, sizeof message) == -1, "C field too long");
  require(openmx_io_open(lib, absent.c_str()) == 1, "open absent");
  require(openmx_io_read_species_definitions(lib, 1, names, basis, vps, mass, 32, message, sizeof message) == 0, "C absent block");
  require(openmx_io_read_species_definitions(lib, 0, nullptr, nullptr, nullptr, nullptr, 32, message, sizeof message) == 0, "C absent, zero count");
  openmx_io_keyword_files_destroy(lib);
  std::fprintf(stderr, "PASS io species\n");
}

void atoms() {
  TempDir dir;
  const std::string collinear = dir.write("col.dat",
    "<Atoms.SpeciesAndCoordinates\n"
    " 1  O  0.000 0.000 0.000  3.0 3.0\n"
    " 2  H  0.757 0.586 0.000  0.5 0.5  on\n"
    " 3  H -0.757 0.586 1e-3   0.5\n"              // a short line: the down charge is missing
    "Atoms.SpeciesAndCoordinates>\n"
    "<LeftLeadAtoms.SpeciesAndCoordinates\n"
    " 1 H 1.25 0 0 0.5 0.5\n"
    "LeftLeadAtoms.SpeciesAndCoordinates>\n"
    "<RightLeadAtoms.SpeciesAndCoordinates\n"
    " 1 H 2.25 0 0 0.5 0.5xxx\n"
    "RightLeadAtoms.SpeciesAndCoordinates>\n");
  const std::string noncollinear = dir.write("nc.dat",
    "<Atoms.SpeciesAndCoordinates\n"
    " 1 Mn 0.0 0.0 0.0 8.0 5.0 90.0 0.0 90.0 0.0 1 off\n"
    " 2 O  1.5 0.0 0.0 3.0 3.0 45.0 30.0 0.0 0.0 0\n"
    "Atoms.SpeciesAndCoordinates>\n");
  {
    KeywordFile file(collinear);
    std::string error;
    const auto atoms = openmx::io::read_atom_definitions(file, 3, false, &error);
    require(atoms && atoms->size() == 3 && error.empty(), "three atoms");
    require((*atoms)[0].fields == 7 && (*atoms)[0].index == 1 && (*atoms)[0].species == "O", "first atom");
    require((*atoms)[0].position[2] == 0.0 && (*atoms)[0].spin[0] == 3.0 && (*atoms)[0].orbital_polarization.empty(), "first atom values");
    require((*atoms)[1].fields == 8 && (*atoms)[1].orbital_polarization == "on" && (*atoms)[1].position[0] == 0.757, "polarization keyword");
    require((*atoms)[2].fields == 6 && (*atoms)[2].position[2] == 1e-3 && (*atoms)[2].spin[0] == 0.5 && (*atoms)[2].spin[1] == 0.0, "short line keeps the default");
    require(!openmx::io::read_atom_definitions(file, 2, false, &error) && error == "Format error for Atoms.SpeciesAndCoordinates\n", "count mismatch");
  }
  {
    KeywordFile file(noncollinear);
    std::string error;
    const auto atoms = openmx::io::read_atom_definitions(file, 2, true, &error);
    require(atoms && atoms->size() == 2, "two non-collinear atoms");
    const openmx::io::AtomDefinition& mn = (*atoms)[0];
    require(mn.fields == 13 && mn.spin[0] == 8.0 && mn.spin_angle[0] == 90.0 && mn.orbital_angle[0] == 90.0 && mn.constraint == 1 && mn.orbital_polarization == "off", "non-collinear fields");
    require((*atoms)[1].fields == 12 && (*atoms)[1].spin_angle[1] == 30.0 && (*atoms)[1].constraint == 0 && (*atoms)[1].orbital_polarization.empty(), "no polarization keyword");
    const auto as_collinear = openmx::io::read_atom_definitions(file, 2, false, &error);
    // a collinear reading of a non-collinear line takes the next token as the polarization keyword, as sscanf("%s") did
    require(as_collinear && (*as_collinear)[0].fields == 8 && (*as_collinear)[0].orbital_polarization == "90.0", "collinear reading of a non-collinear line");
  }
  {
    const std::string bad = dir.write("bad.dat", "<Atoms.SpeciesAndCoordinates\n x H 0 0 0 1 1\nAtoms.SpeciesAndCoordinates>\n");
    KeywordFile file(bad);
    const auto atoms = openmx::io::read_atom_definitions(file, 1, false);
    require(atoms && (*atoms)[0].fields == 0, "a non-numeric index converts nothing");
    KeywordFile none(dir.write("none.dat", "Atoms.Number 1\n"));
    std::string error = "stale";
    require(!openmx::io::read_atom_definitions(none, 1, false, &error) && error.empty(), "absent block");
  }
  OpenMXKeywordFiles* lib = openmx_io_keyword_files_create(2, nullptr);
  OpenMXAtomDefinition c[3];
  char message[120];
  require(openmx_io_open(lib, collinear.c_str()) == 1, "open");
  require(openmx_io_read_atom_definitions(lib, 3, 0, c, message, sizeof message) == 1, "C read");
  require(c[1].fields == 8 && std::string(c[1].orbital_polarization) == "on" && c[2].spin[1] == 0.0 && c[0].index == 1, "C records");
  require(openmx_io_read_atom_definitions(lib, 1, 0, c, message, sizeof message) == -1 && std::string(message) == "Format error for Atoms.SpeciesAndCoordinates\n", "C count mismatch");
  require(openmx_io_read_atom_definitions(nullptr, 3, 0, c, message, sizeof message) == -1, "C null stack");
  require(openmx_io_read_atom_block(lib, "LeftLeadAtoms.SpeciesAndCoordinates", 1, 0, c, message, sizeof message) == 1
          && c[0].fields == 7 && c[0].index == 1 && c[0].position[0] == 1.25, "left lead");
  require(openmx_io_read_atom_block(lib, "RightLeadAtoms.SpeciesAndCoordinates", 1, 0, c, message, sizeof message) == -1
          && std::string(message) == "Format error for RightLeadAtoms.SpeciesAndCoordinates\n", "invalid lead charge");
  require(openmx_io_read_atom_block(lib, "Missing", 1, 0, c, message, sizeof message) == 0 && !message[0], "missing lead");
  openmx_io_keyword_files_destroy(lib);
  std::fprintf(stderr, "PASS io atoms\n");
}

void settings() {
  TempDir dir;
  const std::string input = dir.write("water.dat",
    "System.CurrrentDirectory  ./\n"
    "System.Name   water\n"
    "level.of.stdout 2\n"
    "DATA.PATH  /opt/DFT_DATA19\n"
    "Species.Number 2\n"
    "<Definition.of.Atomic.Species\n"
    " H  H5.0-s2p1    H_PBE19\n"
    " O  O5.0-s2p2d1  O_PBE19  15.9994\n"
    "Definition.of.Atomic.Species>\n"
    "Atoms.Number 3\n"
    "Atoms.SpeciesAndCoordinates.Unit  AU\n"
    "<Atoms.SpeciesAndCoordinates\n"
    " 1 O 0.0 0.0 0.0 3.0 3.0\n"
    " 2 H 1.43 1.1 0.0 0.5 0.5\n"
    " 3 H -1.43 1.1 0.0 0.5 0.5\n"
    "Atoms.SpeciesAndCoordinates>\n"
    "Atoms.UnitVectors.Unit  Ang\n"
    "<Atoms.Unitvectors\n"
    " 10.0 0.0 0.0\n"
    " 0.0 10.0 0.0\n"
    " 0.0 0.0 10.0  # a3: trailing text after the ninth number is skipped\n"
    "Atoms.Unitvectors>\n"
    "scf.SpinPolarization  off\n");
  {
    KeywordFile file(input);
    std::string error;
    const auto s = openmx::io::read_settings(file, &error);
    require(s && error.empty(), "settings read");
    require(s->system_name == "water" && s->stdout_level == 2 && s->data_path == "/opt/DFT_DATA19" && s->current_directory == "./", "system keywords");
    require(s->spin_polarization == openmx::io::SpinPolarization::off && s->species_count == 2 && s->species.size() == 2, "spin and species");
    require(s->species[1].mass_given && s->species[1].mass == 15.9994 && s->species[0].basis == "H5.0-s2p1", "species values");
    require(s->atom_count == 3 && s->atoms.size() == 3 && s->coordinates_unit == openmx::io::LengthUnit::bohr && s->atoms[1].position[0] == 1.43, "atoms");
    require(s->unit_vectors_given && s->unit_vectors_unit == openmx::io::LengthUnit::angstrom && s->unit_vectors[1][1] == 10.0 && s->unit_vectors[2][2] == 10.0, "unit vectors, a trailing comment ignored");
    const auto cell = openmx::io::read_unit_vectors(file, &error);
    require(cell && (*cell)[0][0] == 10.0 && error.empty(), "unit vectors alone");
  }
  {
    // defaults of an almost empty input, absent blocks, a non-collinear flag
    KeywordFile file(dir.write("empty.dat", "scf.SpinPolarization NC\n"));
    std::string error;
    const auto s = openmx::io::read_settings(file, &error);
    require(s && s->system_name == "default" && s->data_path == "../DFT_DATA19" && s->stdout_level == 1, "defaults");
    require(s->spin_polarization == openmx::io::SpinPolarization::noncollinear && s->species.empty() && s->atoms.empty() && !s->unit_vectors_given, "absent blocks");
    require(s->coordinates_unit == openmx::io::LengthUnit::angstrom && s->unit_vectors_unit == openmx::io::LengthUnit::angstrom, "unit defaults");
  }
  {
    for (const char* bad_text : {"Species.Number 2x\n", "level.of.stdout 9999999999999\n",
            "Atoms.Number -1\n","<Atoms.Unitvectors\n1 0 0\n0 1 0\n0 0 inf\nAtoms.Unitvectors>\n",
            "Species.Number 1\n<Definition.of.Atomic.Species\nH H5.0-s1 H_PBE19 nan\nDefinition.of.Atomic.Species>\n",
            "Atoms.Number 1\n<Atoms.SpeciesAndCoordinates\n1 H 0 0 1.4x 0.5 0.5\nAtoms.SpeciesAndCoordinates>\n"}) {
      KeywordFile invalid(dir.write("bad-setting.dat",bad_text));
      std::string reason;
      require(!openmx::io::read_settings(invalid,&reason) && !reason.empty(),"invalid numeric setting");
    }
    KeywordFile bad(dir.write("bad-unit.dat", "Atoms.UnitVectors.Unit  parsec\n"));
    std::string error;
    require(!openmx::io::read_settings(bad, &error) && error.find("Atoms.UnitVectors.Unit") != std::string::npos, "unknown unit");
    KeywordFile mismatch(dir.write("mismatch.dat", "Species.Number 1\n<Definition.of.Atomic.Species\n H H5.0-s1 H_PBE19\n O O5.0-s1 O_PBE19\nDefinition.of.Atomic.Species>\n"));
    require(!openmx::io::read_settings(mismatch, &error) && error == "Format error for Definition.of.Atomic.Species\n", "species count mismatch propagates");
    KeywordFile short_cell(dir.write("cell8.dat", "<Atoms.Unitvectors\n 1 0 0\n 0 1 0\n 0 0\nAtoms.Unitvectors>\n"));
    require(!openmx::io::read_unit_vectors(short_cell, &error) && error == "Format error for Atoms.Unitvectors\n", "eight numbers");
    KeywordFile long_cell(dir.write("cell4.dat", "<Atoms.Unitvectors\n 1 0 0\n 0 1 0\n 0 0 1\n 0 0 0\nAtoms.Unitvectors>\n"));
    require(!openmx::io::read_unit_vectors(long_cell, &error), "a fourth line");
    KeywordFile comment_inside(dir.write("cell-comment.dat", "<Atoms.Unitvectors\n 1 0 0 # a1\n 0 1 0\n 0 0 1\nAtoms.Unitvectors>\n"));
    require(!openmx::io::read_unit_vectors(comment_inside, &error), "text before the ninth number, which fscanf could not read either");
    KeywordFile one_line(dir.write("cell1.dat", "<Atoms.Unitvectors\n 1 0 0 0 1 0 0 0 1\nAtoms.Unitvectors>\n"));
    const auto cell = openmx::io::read_unit_vectors(one_line, &error);
    require(cell && (*cell)[2][2] == 1.0 && (*cell)[1][1] == 1.0, "nine numbers on one line, as fscanf accepted");
  }
  OpenMXKeywordFiles* lib = openmx_io_keyword_files_create(2, nullptr);
  double tv[3][3];
  char message[120];
  require(openmx_io_open(lib, input.c_str()) == 1, "open");
  require(openmx_io_read_unit_vectors(lib, tv, message, sizeof message) == 1 && tv[0][0] == 10.0 && tv[2][1] == 0.0, "C unit vectors");
  require(openmx_io_open(lib, dir.write("none.dat", "x 1\n").c_str()) == 1 && openmx_io_read_unit_vectors(lib, tv, message, sizeof message) == 0, "C absent block");
  require(openmx_io_read_unit_vectors(nullptr, tv, message, sizeof message) == -1, "C null stack");
  openmx_io_keyword_files_destroy(lib);
  std::fprintf(stderr, "PASS io settings\n");
}

void scf_overrides() {
  TempDir dir;
  OpenMXScfOverrides values{40, 6, .001, .4, -1., 1.e-6};
  const auto path = (dir.path / "H2O_SCF_keywords").string();
  auto read = [&] { return openmx_io_read_scf_overrides(path.c_str(), &values, nullptr); };
  require(!KeywordFile::try_open(path) && read() == 0 && values.max_iterations == 40,
          "absent overrides changed SCF input");
  require(openmx_io_read_scf_overrides(nullptr, &values, nullptr) == -1 &&
          openmx_io_read_scf_overrides(path.c_str(), nullptr, nullptr) == -1, "invalid override arguments");

  dir.write("H2O_SCF_keywords", "SCF.maxiter 12\nscf.Mixing.StartPulay 8\nscf.Min.Mixing.Weight 0.01\n"
                               "scf.Max.Mixing.Weight 0.5\nscf.Kerker.factor 1.5\nscf.criterion 2.e-8\n");
  require(read() == 1 && values.max_iterations == 12 && values.pulay_start == 8 &&
          values.minimum_weight == .01 && values.maximum_weight == .5 &&
          values.kerker_factor == 1.5 && values.criterion == 2.e-8, "incomplete SCF reload");
  dir.write("H2O_SCF_keywords", "scf.maxIter 7 # stop earlier\n");
  for (int step = 0; step < 256; ++step)
    require(read() == 1 && values.max_iterations == 7 && values.criterion == 2.e-8 &&
            values.pulay_start == 8 && values.kerker_factor == 1.5, "repeated partial SCF reload");
  for (const char* invalid : {"scf.maxIter 1OO", "scf.maxIter -7", "scf.maxIter 99999999999",
                              "scf.criterion -1", "scf.Kerker.factor nan", "scf.Mixing.StartPulay -1"}) {
    dir.write("H2O_SCF_keywords", std::string("scf.Max.Mixing.Weight 0.2\n") + invalid + "\n");
    require(read() == -1 && values.max_iterations == 7 && values.criterion == 2.e-8 &&
            values.maximum_weight == .5 && values.kerker_factor == 1.5 && values.pulay_start == 8,
            "malformed override committed part of an update");
  }
  dir.write("H2O_SCF_keywords", "scf.criterion 0\nscf.maxIter 0\n");
  require(read() == 1 && values.criterion == 0 && values.max_iterations == 0, "valid zero overrides");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string name = argc > 1 ? argv[1] : "legacy";
    if (name == "legacy") legacy();
    else if (name == "semantics") semantics();
    else if (name == "invalid") invalid();
    else if (name == "species") species();
    else if (name == "atoms") atoms();
    else if (name == "settings") settings();
    else if (name == "scf-overrides") scf_overrides();
    else throw std::runtime_error("unknown io test case");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
