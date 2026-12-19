#include <openmx/io/unfolding_output.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace {
namespace fs = std::filesystem;
using openmx::io::UnfoldingOutput;
using openmx::io::UnfoldingReport;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template<class F>
void fails(F action) {
  try { action(); }
  catch (const std::exception&) { return; }
  throw std::runtime_error("unexpected success");
}

std::string read(const fs::path& path) {
  std::ifstream in(path);
  require(in.good(), "missing output");
  return {std::istreambuf_iterator<char>(in), {}};
}

struct Directory {
  fs::path path;
  explicit Directory(std::string_view name)
      : path(fs::temp_directory_path() / ("openmx-io-" + std::string(name) + "-" +
                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
    require(fs::create_directory(path), "cannot reserve private directory");
  }
  ~Directory() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

struct Example {
  double origin[3] = {};
  OpenMXIoUnfoldingOrbital orbitals[2] = {{"Fe",1,0,0,0}, {"Fe",1,4,0,8}};
  OpenMXIoUnfoldingSample points[3] = {};
  OpenMXIoUnfoldingInterval path[2] = {{2,0,1,"G","M"}, {2,1,2,"A","X"}};
  UnfoldingReport report{origin,orbitals,points,path,-1,1};
  std::array<double,2> weights{0.25,0.5};
  std::array<double,1> energies{0.25};
};

void check(const fs::path& dir, std::string_view test) {
  const auto directory = dir.string() + "/";
  auto file = [&](const char* ext) { return dir / (std::string("test.") + ext); };
  Example e;
  if (test == "ordered") {
    std::vector<std::unique_ptr<UnfoldingOutput>> ranks;
    for (int i = 10; i >= 0; --i) {
      auto& rank = ranks.emplace_back(std::make_unique<UnfoldingOutput>(directory.c_str(),"test",0,i,11,2));
      if (i == 0 || i == 10) rank->write(0, i, e.energies, 0.25, 0.75, e.weights);
      rank->close();
    }
    require(fs::is_empty(file("unfold_totup_01")), "empty rank not retained");
    ranks.back()->publish(e.report);
    fails([&] { ranks.back()->publish(e.report); });
    ranks.clear();
    require(read(file("unfold_totup")) ==
            "0.000000 0.000000  0.7500000\n10.000000 0.000000  0.7500000\n", "rank order or format");
    require(read(file("unfold_orbup")) ==
            "0.000000 0.000000 2.500000e-01 5.000000e-01 \n"
            "10.000000 0.000000 2.500000e-01 5.000000e-01 \n", "orbital format");
    require(read(file("unfold_plotexample")).find("'A/M' 1.000000") != std::string::npos, "k discontinuity");
    const auto ev = read(file("EV"));
    require(ev.find("unfold_orbup.") != std::string::npos && ev.find("g9") != std::string::npos, "labels");
    require(std::distance(fs::directory_iterator(dir), {}) == 4, "temporary file leak");
  } else if (test == "spin") {
    for (int spin : {1, 1, 3}) {
      UnfoldingOutput out(directory.c_str(), "test", spin, 0, 1, 2);
      const double pair[] = {0.0, 1.0};
      out.write(0, 1., pair, 0., 0.5, e.weights);
      if (spin == 1) out.write(1, 2., e.energies, 0.25, 0.25, e.weights);
      out.close();
      out.publish(e.report);
      if (spin == 1)
        require(read(file("unfold_totdn")) == "2.000000 0.000000  0.2500000\n", "down channel");
    }
    require(read(file("unfold_totup")) == read(file("unfold_tot")), "spinor suffix");
    require(read(file("unfold_orbup")) == read(file("unfold_orb")), "spinor orbital suffix");
    require(read(file("EV")).find("System.Name.unfold_tot.") != std::string::npos, "spinor report");
    require(read(file("unfold_plotexample")).find("'test.unfold_tot'") != std::string::npos, "spinor plot");
  } else if (test == "missing") {
    std::ofstream(file("unfold_totup")) << "previous";
    {
      UnfoldingOutput host(directory.c_str(), "test", 0, 0, 2, 2);
      UnfoldingOutput peer(directory.c_str(), "test", 0, 1, 2, 2);
      host.close();
      peer.close();
      fs::remove(file("unfold_orbup_1"));
      fails([&] { host.publish(e.report); });
    }
    require(read(file("unfold_totup")) == "previous", "replaced old result");
    require(std::distance(fs::directory_iterator(dir), {}) == 1, "partial result");
  } else if (test == "blocked") {
    std::ofstream(file("unfold_orbdn_0")) << "busy";
    fails([&] { UnfoldingOutput out(directory.c_str(), "test", 1, 0, 1, 2); });
    require(read(file("unfold_orbdn_0")) == "busy", "overwrote foreign fragment");
    require(std::distance(fs::directory_iterator(dir), {}) == 1, "leaked file on open failure");
    std::ofstream(file("unfold_orbup.tmp")) << "foreign";
    UnfoldingOutput out(directory.c_str(), "test", 0, 0, 1, 2);
    out.close();
    fails([&] { out.publish(e.report); });
    require(read(file("unfold_orbup.tmp")) == "foreign", "replaced foreign stage");
    require(!fs::exists(file("unfold_totup.tmp")), "leaked stage");
  } else if (test == "invalid") {
    fails([&] { UnfoldingOutput out(directory.c_str(), "test", 2, 0, 1, 2); });
    {
      UnfoldingOutput out(directory.c_str(), "test", 3, 0, 1, 2);
      out.write(1, 0., e.energies, 0., 0., e.weights);
      fails([&] { out.close(); });
      fails([&] { out.publish(e.report); });
    }
    UnfoldingOutput out(directory.c_str(), "test", 0, 0, 1, 2);
    fails([&] { out.publish(e.report); });
    out.close();
    e.orbitals[1].component = 9;
    fails([&] { out.publish(e.report); });
    e.orbitals[1].component = 0;
    e.orbitals[0].species = nullptr;
    fails([&] { out.publish(e.report); });
    e.orbitals[0].species = "Fe";
    for (auto& c : e.path[1].last) c = 'X';
    fails([&] { out.publish(e.report); });
    require(!fs::exists(file("EV")) && !fs::exists(file("unfold_totup")), "partial report");
  } else throw std::runtime_error("unknown test");
}
} // namespace

int main(int argc, char** argv) try {
  require(argc == 2, "specify case");
  Directory dir(argv[1]);
  check(dir.path, argv[1]);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
