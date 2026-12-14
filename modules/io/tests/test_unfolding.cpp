#include <openmx/io/unfolding.hpp>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr char path[]="io-test-unfolding.dat";
constexpr double bohr=OPENMX_IO_BOHR_RADIUS_ANGSTROM;
constexpr double hartree=OPENMX_IO_HARTREE_EV;

void require(bool value,const char* message) {
  if (!value) throw std::runtime_error(message);
}

std::string drain(FILE* stream) {
  std::string text;
  std::rewind(stream);
  for (int c;(c=std::fgetc(stream))!=EOF;) text.push_back(static_cast<char>(c));
  std::fclose(stream);
  return text;
}

struct Result {
  int status=0;
  int errors=0;
  std::string messages, details, path_details;
  openmx::io::UnfoldingInput input;
};

OpenMXIoUnfoldingCell cell(int angstrom=1,int atoms=3,const char* unsupported=nullptr) {
  OpenMXIoUnfoldingCell c{};
  for (int i=0;i<3;++i)
    for (int j=0;j<3;++j) c.cell[i][j]=i==j ? 10.0+i : 0.5*j;
  c.angstrom=angstrom;
  c.atom_count=atoms;
  c.unsupported_solver=unsupported;
  return c;
}

Result parse(const std::string& text,const OpenMXIoUnfoldingCell& c=cell()) {
  std::ofstream(path)<<text;
  std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>
      files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  require(files && openmx_io_open(files.get(),path)==1,"test input not readable");
  Result r;
  OpenMXIoUnfoldingStreams streams{std::tmpfile(),std::tmpfile(),std::tmpfile()};
  require(streams.messages && streams.details && streams.path_details,"streams not writable");
  // Start from garbage: the reader replaces everything.
  r.input.settings.enabled=7;
  r.input.atom_map.assign(5,-3);
  r.input.kpoints.resize(4);
  r.status=openmx::io::read_unfolding(files.get(),c,streams,r.input);
  r.errors=openmx_io_error_count(files.get());
  r.messages=drain(streams.messages);
  r.details=drain(streams.details);
  r.path_details=drain(streams.path_details);
  return r;
}

bool zero_settings(const OpenMXIoUnfolding& s) {
  for (int i=0;i<3;++i) {
    if (s.origin[i]) return false;
    for (int j=0;j<3;++j)
      if (s.reference_vectors[i][j]) return false;
  }
  return !s.enabled && !s.origin_given && !s.lower_bound && !s.upper_bound && !s.atom_count &&
         !s.kpoint_count && !s.desired_kpoints && !s.path_count && !s.path_given;
}

void disabled() {
  auto r=parse("Unfolding.LowerBound -3\nUnfolding.Nkpoint 4\n<Unfolding.Map\n1 0\nUnfolding.Map>\n");
  require(r.status==0 && !r.errors && r.messages.empty() && r.path_details.empty(),"disabled input rejected");
  require(r.details=="UnfoldBand.Nkpath=0\n","path count not reported");
  require(zero_settings(r.input.settings),"settings read although the unfolding is off");
  require(r.input.atom_map.empty() && r.input.kpoints.empty() && r.input.path.empty(),"stale lists kept");
  r=parse("");
  require(r.status==0 && zero_settings(r.input.settings),"empty input");
}

void defaults() {
  auto r=parse("Unfolding.Electronic.Band on\n");
  require(r.status==0 && !r.errors && r.messages.empty(),"defaults rejected");
  const auto& s=r.input.settings;
  const auto c=cell();
  require(s.enabled==1 && !s.origin_given && !s.kpoint_count && !s.desired_kpoints && !s.path_count &&
          !s.path_given,"switches and counts");
  for (int i=0;i<3;++i)
    for (int j=0;j<3;++j) require(s.reference_vectors[i][j]==c.cell[i][j],"reference vectors are not the cell");
  require(s.origin[0]==-0.9999900023114 && s.origin[1]==-0.9999900047614 && s.origin[2]==-0.9999900058914,
          "origin marker");
  require(s.lower_bound==-10.0/hartree && s.upper_bound==10.0/hartree,"energy window");
  require(s.atom_count==3 && r.input.atom_map==std::vector<int>({0,1,2}),"identity map");
  require(r.input.kpoints.empty() && r.input.path.empty(),"lists");
}

const char explicit_input[]=
  "Unfolding.Electronic.Band on\n"
  "<Unfolding.ReferenceVectors\n  1.0 0.0 0.0\n  0.0 2.0 0.0\n  0.5 0.0 3.0\nUnfolding.ReferenceVectors>\n"
  "<Unfolding.Referenceorigin\n  0.1 0.2 -0.3\nUnfolding.Referenceorigin>\n"
  "Unfolding.LowerBound -5.5\nUnfolding.UpperBound 2\n"
  "<Unfolding.Map\n  1 0\n  2 3\n  3 0x2\nUnfolding.Map>\n"
  "Unfolding.Nkpoint 3\nUnfolding.desired_totalnkpt 50\n"
  "<Unfolding.kpoint\n  G 0.0 0.0 0.0\n  X 0.5 0.0 0.0\n  M 0.5 0.5 0.0\nUnfolding.kpoint>\n"
  "UnfoldBand.Nkpath 2\n"
  "<UnfoldBand.kpath\n  0 0 0  0.5 0 0  G X\n  0.5 0 0  0.5 0.5 0  X M\nUnfoldBand.kpath>\n";

void explicit_angstrom() {
  auto r=parse(explicit_input);
  require(r.status==0 && !r.errors && r.messages.empty(),"explicit input rejected");
  const auto& s=r.input.settings;
  require(s.enabled==1 && s.origin_given==1 && s.atom_count==3,"switches");
  const double vectors[3][3]={{1.0,0.0,0.0},{0.0,2.0,0.0},{0.5,0.0,3.0}};
  for (int i=0;i<3;++i)
    for (int j=0;j<3;++j) require(s.reference_vectors[i][j]==vectors[i][j]/bohr,"reference vectors in Bohr");
  require(s.origin[0]==0.1/bohr && s.origin[1]==0.2/bohr && s.origin[2]==-0.3/bohr,"origin in Bohr");
  require(s.lower_bound==-5.5/hartree && s.upper_bound==2.0/hartree,"window in Hartree");
  // %i reads the map, as in the original reader.
  require(r.input.atom_map==std::vector<int>({0,3,2}),"atom map");
  require(s.kpoint_count==3 && s.desired_kpoints==50 && r.input.kpoints.size()==3,"k points");
  require(!std::strcmp(r.input.kpoints[0].label,"G") && !std::strcmp(r.input.kpoints[2].label,"M") &&
          r.input.kpoints[1].k[0]==0.5 && r.input.kpoints[2].k[1]==0.5 && r.input.kpoints[2].k[2]==0.0,
          "k point values");
  require(s.path_count==2 && s.path_given==1 && r.input.path.size()==2,"path");
  const auto& second=r.input.path[1];
  require(second.k[0][0]==0.5 && second.k[0][1]==0.0 && second.k[1][1]==0.5 &&
          !std::strcmp(second.label[0],"X") && !std::strcmp(second.label[1],"M"),"path values");
  require(r.details==
    "<Input_std>  Unfolding.kpoint  0    0.000000    0.000000    0.000000\n"
    "<Input_std>  Unfolding.kpoint  1    0.500000    0.000000    0.000000\n"
    "<Input_std>  Unfolding.kpoint  2    0.500000    0.500000    0.000000\n"
    "UnfoldBand.Nkpath=2\n","details");
  require(r.path_details==
    "kpath\n"
    "(0.000000 0.000000 0.000000) (0.500000 0.000000 0.000000) G X\n"
    "(0.500000 0.000000 0.000000) (0.500000 0.500000 0.000000) X M\n","path details");
}

void explicit_bohr() {
  auto r=parse(explicit_input,cell(0));
  require(r.status==0,"atomic units rejected");
  const auto& s=r.input.settings;
  require(s.reference_vectors[2][0]==0.5 && s.reference_vectors[1][1]==2.0 && s.origin[2]==-0.3,
          "atomic units converted");
}

void format_errors() {
  auto r=parse(
    "Unfolding.Electronic.Band on\n"
    "<Unfolding.ReferenceVectors\n 1 0 0\n 0 1 0\n 0 0 1\nReferenceVectors>\n"
    "<Unfolding.Referenceorigin\n 0 0 0\nUnfolding.Referenceorigin\n"
    "Unfolding.LowerBound 1\nUnfolding.UpperBound 1\n"
    "<Unfolding.Map\n 1 0\n 3 1\n 3 -1\nUnfolding.Map>\n"
    "Unfolding.desired_totalnkpt -2\n"
    "Unfolding.Nkpoint 1\n<Unfolding.kpoint\n G 0 0 0\nkpoint>\n"
    "UnfoldBand.Nkpath 1\n<UnfoldBand.kpath\n 0 0 0 1 1 1 G Z\nkpath>\n",cell(1,3));
  require(r.status==8,"format errors not counted");
  require(r.messages==
    "Format error in Unfolding.ReferenceVectors\n"
    "Format error in Unfolding.Referenceorigin\n"
    "Unfolding: Lower bound must be lower than the upper bound.\n"
    "Format error in Unfolding.Map! (Values cannot be negative.)\n"
    "Format error in Unfolding.Map! (Values cannot be negative.)\n"
    "Unfolding.desired_totalnkpt must be positive.\n"
    "Format error for Unfolding.kpoint\n"
    "Format error near UnfoldBand.kpath>\n","messages");
  require(r.input.settings.origin_given==1 && r.input.settings.path_given==1,"blocks read despite errors");
  require(r.input.atom_map==std::vector<int>({0,1,-1}),"map values kept");

  r=parse("UnfoldBand.Nkpath 2\n");
  require(r.status==1 && r.messages=="<UnfoldBand.kpath is necessary.\n","missing path block");
  require(!r.input.settings.path_given && r.input.path.size()==2 && r.path_details=="kpath\n",
          "missing path block state");
}

void unsupported_solver() {
  auto r=parse("Unfolding.Electronic.Band on\nUnfolding.Nkpoint 2\n<Unfolding.kpoint\n A 0 0 0\n B 1 0 0\n"
               "Unfolding.kpoint>\n",cell(1,2,"DC"));
  require(r.status==0 && !r.input.settings.enabled,"unfolding not switched off");
  require(r.messages==
    "Unfolding.fileout=ON is not supported in case of scf.EigenvalueSolver=DC\n"
    "Unfolding.fileout is changed to OFF\n","solver note");
  // The rest of the input is still read, as before.
  require(r.input.settings.kpoint_count==2 && !std::strcmp(r.input.kpoints[1].label,"B") &&
          r.input.atom_map.size()==2,"input after the note");
}

void fatal() {
  auto r=parse("Unfolding.Electronic.Band on\nUnfolding.Nkpoint -1\nUnfoldBand.Nkpath 1\n");
  require(r.status==-1 && r.messages=="Invalid Unfolding.Nkpoint.\n" && r.details.empty(),"negative count");
  r=parse("Unfolding.Electronic.Band on\nUnfolding.Nkpoint 2\n<Unfolding.kpoint\n G 0 0 0\n X 0.5 zero 0\n"
          "Unfolding.kpoint>\n");
  require(r.status==-1 && r.messages.empty() && r.input.kpoints.size()==2 &&
          !std::strcmp(r.input.kpoints[0].label,"G"),"unreadable k point");
  require(r.details=="<Input_std>  Unfolding.kpoint  0    0.000000    0.000000    0.000000\n",
          "k points before the failure");
  r=parse("UnfoldBand.Nkpath -2\n");
  require(r.status==-1 && r.details=="UnfoldBand.Nkpath=-2\n" && r.input.path.empty(),"negative path count");
  r=parse("UnfoldBand.Nkpath 1\n<UnfoldBand.kpath\n 0 0 0 1 1 G Z\nUnfoldBand.kpath>\n");
  require(r.status==-1 && r.path_details=="kpath\n","unreadable path line");
}

void labels_and_disabled_path() {
  const std::string label(600,'L');
  auto r=parse("UnfoldBand.Nkpath 1\n<UnfoldBand.kpath\n 0 0 0 1 1 1 "+label+" Z\nUnfoldBand.kpath>\n");
  // The scan stops at 499 characters and the rest of the label becomes the
  // second label; the closing tag skips what is left of the line.
  require(r.status==0 && std::strlen(r.input.path[0].label[0])==499 &&
          std::string(r.input.path[0].label[1])==std::string(101,'L'),"label capacity");
  r=parse("UnfoldBand.Nkpath 1\n<UnfoldBand.kpath\n 0 0 0 1 1 1 G Z\nUnfoldBand.kpath>\n");
  require(r.status==0 && !r.input.settings.enabled && r.input.settings.path_given==1 &&
          !std::strcmp(r.input.path[0].label[1],"Z") && r.input.path[0].k[1][2]==1.0,
          "path of a calculation without unfolding");
}

}  // namespace

int main() {
  try {
    disabled();
    defaults();
    explicit_angstrom();
    explicit_bohr();
    format_errors();
    unsupported_solver();
    fatal();
    labels_and_disabled_path();
    std::remove(path);
  } catch (const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n';
    return 1;
  }
  std::cout<<"PASS: unfolding keywords\n";
  return 0;
}
