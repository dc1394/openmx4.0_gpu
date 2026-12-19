#include <openmx/io/examples.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

void check(bool ok, const std::string& message)
{
  if (!ok) throw std::runtime_error(message);
}

struct Scratch {
  fs::path before = fs::current_path();
  fs::path root = before/("io-examples-"+std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count()));
  Scratch() {
    check(fs::create_directory(root),"scratch directory");
    fs::current_path(root);
  }
  ~Scratch() {
    std::error_code ignored;
    fs::current_path(before,ignored);
    fs::remove_all(root,ignored);
  }
};

std::string read(const std::string& name)
{
  std::ifstream f(name);
  check(f.good(),"missing "+name);
  return {std::istreambuf_iterator<char>(f),{}};
}

struct Runner {
  std::vector<std::string> visited;
  bool generate = false;
  int fail_on = 0;

  static int run(void *data, const char *input, int generate)
  {
    auto& self = *static_cast<Runner*>(data);
    self.visited.emplace_back(input);
    if (self.fail_on == 2 && self.visited.size() == 2)
      check(read("runtest.result.tmp").find("a.dat") != std::string::npos,"invisible progress");
    return (generate == self.generate && static_cast<int>(self.visited.size()) != self.fail_on);
  }

  void invoke(const std::string& command, const std::string& expected = "")
  {
    visited.clear();
    generate = command.starts_with("-make");
    char error[512] = "?";
    const int status = openmx_io_run_examples(command.c_str(),run,this,nullptr,error,sizeof(error));
    if (expected.empty()) check(status == 1 && !error[0],command+" failed: "+error);
    else check(status == 0 && std::string(error).find(expected) != std::string::npos,
               command+" expected "+expected+", got "+error);
  }
};

const std::string output =
    "Elapsed.Time. 1.25\nUtot. -1.5\nNum.Grid1. 8\nNum.Grid2. 10\nNum.Grid3. 8\n"
    "<coordinates.forces\n 1\n 1 H 0 0 0 0.25 -0.5 1\ncoordinates.forces>\n";

void commands()
{
  for (const std::string prefix : {"-runtest","-maketest"}) {
    for (const char *suffix : {"","L","L2","L3","G","C","CWF","WF","NEGF","CDDF","DCLNO"})
      check(openmx_io_is_example_command((prefix+suffix).c_str()),prefix+suffix);
  }
  for (const char *other : {"","-runtestS","-maketestl","-runtestL4","-show","input.dat"})
    check(!openmx_io_is_example_command(other),"unexpected command");
  check(!openmx_io_is_example_command(nullptr),"null command");
  check(!openmx_io_run_examples("-runtest",nullptr,nullptr,nullptr,nullptr,0),"null callback");
  Runner runner;
  runner.invoke("-runtest","input_example");
  fs::create_directory("input_example");
  runner.invoke("-runtest","input_example");
  check(runner.visited.empty(),"ran without input");
}

void ordinary()
{
  fs::create_directory("input_example");
  fs::create_directory("results");
  std::ofstream("input_example/z.dat") << "System.Name z\nSystem.CurrrentDirectory results\n";
  std::ofstream("input_example/a.dat") << "System.Name a\n";
  std::ofstream("input_example/ignored.dat#") << "System.Name duplicate\n";
  std::ofstream("a.out") << output;
  std::ofstream("results/z.out") << output;
  Runner runner;
  runner.invoke("-maketest");
  check(read("input_example/z.out") == output,"reference copy");
  auto lno = output;
  lno.replace(lno.find("Utot."),5,"Utot =");
  std::ofstream("results/z.out") << lno;
  std::ofstream("a.out") << "Elapsed.Time. 0.5\nUtot. -1.0\nNum.Grid1. 9\nNum.Grid2. 10\nNum.Grid3. 8\n"
      "<coordinates.forces\n 1\n 1 H 0 0 0 0.25 -0.5 -1\ncoordinates.forces>\n";
  runner.invoke("-runtest");
  check(runner.visited == std::vector<std::string>{"input_example/a.dat","input_example/z.dat"},"order");
  const auto result = read("runtest.result");
  for (const char *text : {"different number of grids","0.500000000000","2.000000000000","1.75"})
    check(result.find(text) != std::string::npos,text);
  runner.fail_on = 2;
  runner.invoke("-runtest","z.dat");
  check(read("runtest.result") == result && !fs::exists("runtest.result.tmp"),"partial report");
  runner.fail_on = 0;
  std::ofstream("input_example/z.out") << output.substr(0,output.find("coordinates.forces>"));
  runner.invoke("-runtest","coordinates.forces");
  std::ofstream("input_example/z.out") << "Utot. invalid\n";
  runner.invoke("-runtest","Utot.");
  std::ofstream("input_example/a.dat") << "System.Name a\nSystem.CurrentDirectory input_example\n";
  runner.invoke("-maketest","coincides");
  std::ofstream("runtest.result.tmp") << "owned";
  runner.invoke("-runtest","runtest.result.tmp");
  check(read("runtest.result.tmp") == "owned" && read("runtest.result") == result,"blocked report");
}

void specialized()
{
  Runner runner;
  for (const std::string dir : {"cwf","wf","negf"}) {
    fs::create_directory(dir+"_example");
    std::ofstream(dir+"_example/test.dat") << "System.Name test\n";
    std::ofstream(dir+"_example/test.out") << output << "Sum.of.Spreads. 1\nTotal.Omega.= 2\nDM_func. 3\n";
  }
  std::ofstream("test.out") << output << "Sum.of.Spreads. 2\nTotal.Omega.= 4\nDM_func. 6\n";
  runner.invoke("-runtestWF");
  runner.invoke("-runtestCWF");
  runner.invoke("-runtestNEGF");
  check(read("runtestWF.result").find("2.000000000000") != std::string::npos,"Wannier");
  check(read("runtestCWF.result").find("3.000000000000") != std::string::npos,"CWF");
  std::ofstream("test.out",std::ios::app) << "Max.Currentdensity 1\n";
  runner.invoke("-runtestNEGF","transport");
  std::ofstream("negf_example/test.out",std::ios::app) << "Max.Currentdensity 5\n";
  runner.invoke("-runtestNEGF");
  check(read("runtestNEGF.result").find("4.000000000000") != std::string::npos,"NEGF");
}

void optical()
{
  fs::create_directory("cddf_example");
  const std::string header = "# real\n# index\n# energy\n";
  const std::string first = "0 0 0 0 0 0 0 0 0 0 0\n";
  const std::string last = "10 0 0 0 0 0 0 0 0 0 1\n";
  std::ofstream("cddf_example/s.dat") << "System.Name s\nCDDF.start on\nCDDF.frequency.grid.total_number 1\n";
  std::ofstream("s.out") << output;
  std::ofstream("s.df_re") << header+first+last;
  std::ofstream("s.df_im") << header+first+last;
  Runner runner;
  runner.invoke("-maketestCDDF");
  check(read("cddf_example/s.df_im") == header+first+last,"missing imaginary spectrum");
  std::ofstream("s.df_re") << header+first+"10 0 0 0 0 0 0 0 0 0 2\n";
  runner.invoke("-runtestCDDF");
  const auto result = read("runtestCDDF.result");
  check(result.find("0.010000000000") != std::string::npos,"last datum counted twice");
  for (const std::string& invalid : {first,header+first,header+first+last+first,
       header+first+"10 NaN 0 0 0 0 0 0 0 0 2\n",header+first+last+"extra",
       header+first+"10 0 0\n",header+first+"10 0 0 0 0 0 0 0 0 0 1 2\n"}) {
    std::ofstream("cddf_example/s.df_im") << invalid;
    runner.invoke("-runtestCDDF","s.df_im");
    check(read("runtestCDDF.result") == result,"published an invalid comparison");
  }
  std::ofstream("cddf_example/s.df_im.tmp") << "blocked";
  runner.invoke("-maketestCDDF","s.df_im.tmp");
  check(read("cddf_example/s.df_re") == header+first+last &&
        !fs::exists("cddf_example/s.df_re.tmp") && !fs::exists("cddf_example/s.out.tmp"),
        "published a partial reference");
}
} // namespace

int main(int argc, char **argv)
{
  try {
    Scratch scratch;
    const std::string test = argc == 2 ? argv[1] : "";
    if (test == "commands") commands();
    else if (test == "ordinary") ordinary();
    else if (test == "specialized") specialized();
    else if (test == "optical") optical();
    else throw std::runtime_error("unknown example test");
    return 0;
  } catch (const std::exception& issue) {
    std::cerr << issue.what() << '\n';
    return 1;
  }
}
