// SPDX-License-Identifier: GPL-3.0-or-later
#include <fstream>
#include <functional>
#include <iostream>
#include <openmx/desktop/document.hpp>
#include <openmx/desktop/formats.hpp>
#include <openmx/desktop/species_defaults.hpp>
#include <openmx/desktop/surface.hpp>
#include <openmx/io/basis_spec.hpp>
#include <openmx/io/keyword_file.hpp>
#include <sstream>

using namespace openmx::desktop;
namespace {
void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}
void near(double a, double b, double tolerance = 1e-10) {
  require(std::abs(a - b) <= tolerance,
          "Expected " + decimal(b) + ", got " + decimal(a));
}
void rejects(const std::function<void()> &action) {
  bool failed = false;
  try {
    action();
  } catch (const std::exception &) {
    failed = true;
  }
  require(failed, "Expected rejection.");
}
std::string sample(const std::string &name) {
  std::ifstream f(std::filesystem::path(OPENMX_DESKTOP_SOURCE_DIR) / ".." /
                  "work" / "input_example" / name);
  require(bool(f), "Missing upstream example.");
  return {std::istreambuf_iterator<char>(f), {}};
}
std::string minimal() {
  return "System.Name Si\nSpecies.Number 1\n<Definition.of.Atomic.Species\nSi "
         "Si7.0-s2p2d1 Si_PBE19\nDefinition.of.Atomic.Species>\nAtoms.Number "
         "1\nAtoms.SpeciesAndCoordinates.Unit "
         "FRAC\n<Atoms.SpeciesAndCoordinates\n1 Si 0.25 0.5 0.75 2 "
         "2\nAtoms.SpeciesAndCoordinates>\nAtoms.UnitVectors.Unit "
         "AU\n<Atoms.UnitVectors\n4 0 0\n1 5 0\n0 1 6\nAtoms.UnitVectors>\n";
}
} // namespace
int main() {
  std::vector<std::pair<std::string, std::function<void()>>> tests;
  tests.push_back({"MO defaults round-trip without replacing explicit values", [] {
    Document d(minimal());
    d.apply_mo_defaults();
    require(d.value("MO.fileout") == "off" && d.value("num.HOMOs") == "3" && d.value("num.LUMOs") == "3" &&
            d.value("MO.Nkpoint") == "1" && d.block("MO.kpoint") == std::vector<std::string>{"0.0  0.0  0.0"},
            "Missing GUI MO defaults.");
    const auto text = d.text();
    d.apply_mo_defaults();
    require(text == d.text(), "MO defaults are not idempotent.");
    Document imported("MO.fileout on\nnum.LUMOs 0\n<MO.kpoint\n0 0 0\n.5 .5 0\nMO.kpoint>\n");
    imported.apply_mo_defaults();
    require(imported.value("MO.fileout") == "on" && imported.value("num.LUMOs") == "0" &&
            imported.value("MO.Nkpoint") == "2" && imported.block("MO.kpoint")[1] == ".5 .5 0", "Explicit MO controls changed.");
  }});
  tests.push_back({"OpenMX stdout levels", [] {
    Document deck(minimal());
    require(deck.stdout_level() == 1, "Missing level.of.stdout must use 1.");
    for (int level=-1; level<=3; ++level) {
      deck.set("LEVEL.OF.STDOUT", std::to_string(level));
      require(deck.stdout_level() == level, "Explicit stdout level lost.");
    }
    for (const auto *bad : {"-2", "4", "1.5", "1x", "1 2"}) {
      deck.set("level.of.stdout", bad);
      rejects([&]{ deck.stdout_level(); });
    }
  }});
  tests.push_back({"OpenMX binary MO Cube", [] {
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    std::string comments(400, '\0'); stream.write(comments.data(), 400);
    auto put = [&](auto x){ stream.write(reinterpret_cast<const char*>(&x), sizeof(x)); };
    put(std::int32_t{1});
    for (double x : {1.,0.,0.}) put(x);
    for (int i = 0; i < 3; ++i) {
      put(std::int32_t{2});
      for (int j = 0; j < 3; ++j) put(i == j ? .5 : 0.);
    }
    for (double x : {6.,0.,1.,2.,3.}) put(x);
    for (int i=0; i<8; ++i) put(double(i)-3.);
    stream.seekg(0);
    const auto c = read_openmx_binary_cube(stream);
    require(c.structure.atoms[0].element == "C" && c.grid.values.size()==8 && c.grid.values[0]==-3 &&
            c.grid.values[7]==4, "Binary field was not preserved.");
    near(c.grid.origin.x, bohr_angstrom);
    near(c.structure.atoms[0].position.z, 3*bohr_angstrom);
    std::istringstream bad(stream.str().substr(0,505));
    rejects([&]{ (void)read_openmx_binary_cube(bad); });
  }});
  tests.push_back(
      {"functional families preserve coordinates, basis and comments", [] {
         Document d(minimal());
         d.set_block(
             "Definition.of.Atomic.Species",
             {" Si  Si9.0-s3p3d2  Si_PBE19  28.0855 # custom basis and mass"});
         const auto coordinates = d.block("Atoms.SpeciesAndCoordinates");
         const auto cell = d.block("Atoms.UnitVectors");
         for (const auto &xc :
              {"LDA", "LSDA", "LSDA-PW", "PBE", "PBE0", "HSE06"}) {
           d.set_functional(xc);
           const auto s = d.structure();
           const auto expected = functional_family(xc) == PotentialFamily::ca
                                     ? "Si_CA19"
                                     : "Si_PBE19";
           require(s.species[0].potential == expected,
                   "Wrong pseudopotential family.");
           require(s.species[0].basis == "Si9.0-s3p3d2",
                   "Explicit basis was overwritten.");
           require(d.block("Atoms.SpeciesAndCoordinates") == coordinates &&
                       d.block("Atoms.UnitVectors") == cell,
                   "Family conversion changed geometry.");
           require(d.text().find("28.0855 # custom basis and mass") !=
                       std::string::npos,
                   "Mass or species comment was lost.");
         }
         d.set_functional("LSDA");
         require(d.value("scf.XcType") == "LSDA-CA",
                 "LSDA alias not normalized.");
       }});
  tests.push_back(
      {"hard soft and open-core potential round trips", [] {
         for (const auto &name :
              {"Fe_PBE19H", "Fe_PBE19S", "Cu_PBE19S", "Yb_PBE26_OC",
               "Dy_PBE19_OC", "Si_PBE19_2p"}) {
           const auto ca = potential_for_functional(name, "LDA");
           require(ca && ca->find("_CA") != std::string::npos,
                   "Matching CA file was not selected.");
           const auto pbe = potential_for_functional(*ca, "HSE06");
           require(pbe && *pbe == name,
                   "Release, H/S or core partition changed.");
         }
         require(!potential_for_functional("Fe_PBE13H", "LDA"),
                 "Invented a missing CA13 file.");
         require(potential_for_functional("my_custom_potential", "LDA") ==
                     "my_custom_potential",
                 "An unclassified custom potential was overwritten.");
       }});
  tests.push_back(
      {"missing pseudopotential counterpart remains visible as an error", [] {
         Document d(minimal());
         d.set_block("Definition.of.Atomic.Species",
                     {"Si Si7.0-s2p2d1 Si_PBE99"});
         d.set_functional("LDA");
         require(d.structure().species[0].potential == "Si_PBE99",
                 "Unknown version was silently replaced.");
         require(
             !d.problems().empty(),
             "Missing CA counterpart did not block calculation validation.");
       }});
  tests.push_back(
      {"official Standard recommendations and distinct H S partitions", [] {
         for (const auto &entry : standard_basis_catalog())
           require(bool(openmx::io::parse_basis_spec(entry.basis, false)),
                   "Invalid recommended basis syntax.");
         const auto h = standard_species("H", "LDA"),
                    c = standard_species("C", "PBE0");
         require(h && h->basis == "H6.0-s2p1" && h->potential == "H_CA19",
                 "Wrong H Standard default.");
         require(c && c->basis == "C6.0-s2p2d1" && c->potential == "C_PBE19",
                 "Wrong C Standard default.");
         const auto *hard = standard_basis("Fe_CA19H"),
                    *soft = standard_basis("Fe_PBE19S");
         require(hard && soft && hard->basis == "Fe5.5H-s3p2d1" &&
                     soft->basis == "Fe6.0S-s3p2d1",
                 "Hard and soft Standard rows were confused.");
         near(hard->valence, 16);
         near(soft->valence, 14);
         require(!standard_species("Pm", "GGA-PBE") &&
                     !standard_species("U", "LDA"),
                 "Invented a recommendation or a missing dataset.");
       }});
  tests.push_back(
      {"Quick and Precise use the recommended cutoff as well as orbital counts", [] {
         Document d(minimal());
         d.set_block("Definition.of.Atomic.Species", {"Si H6.0-s2p1 H_CA19 1.0 # label"});
         d.apply_bases(BasisQuality::Quick);
         require(d.block("Definition.of.Atomic.Species")[0] == "Si H5.0-s2 H_CA19 1.0 # label", "Wrong Quick H.");
         d.apply_bases(BasisQuality::Precise);
         require(d.block("Definition.of.Atomic.Species")[0] == "Si H7.0-s2p2d1 H_CA19 1.0 # label", "Wrong Precise H.");
         for (const auto &v : standard_basis_catalog())
           require(bool(openmx::io::parse_basis_spec(v.quick, false)) &&
                   bool(openmx::io::parse_basis_spec(v.precise, false)), "Invalid preset.");
       }});
  tests.push_back(
      {"band path changes are atomic and retain the user's labels", [] {
         Document d(minimal());
         d.set_band_path({"12 0 0 0 .5 .5 0 G X", "7 .5 .5 0 .5 .5 .5 X L"});
         const auto before = d.text();
         rejects([&] { d.set_band_path({"12x 0 0 0 .5 .5 0 G X"}); });
         rejects([&] { d.set_band_path({"12 0 0 0 NaN .5 0 G X"}); });
         require(before == d.text() && d.value("Band.Nkpath") == "2", "Damaged input on rejection.");
       }});
  tests.push_back(
      {"Standard application only edits species basis tokens", [] {
         Document d(minimal());
         d.set_block("Definition.of.Atomic.Species",
                     {"Si Si9.0-s3p3d2 Si_CA19 28.0855 # keep"});
         const auto coordinates = d.block("Atoms.SpeciesAndCoordinates");
         d.apply_standard_bases();
         require(d.structure().species[0].basis == "Si7.0-s2p2d1",
                 "Standard basis was not applied.");
         require(d.structure().species[0].potential == "Si_CA19" &&
                     d.text().find("28.0855 # keep") != std::string::npos,
                 "VPS, mass or comment changed.");
         require(d.block("Atoms.SpeciesAndCoordinates") == coordinates,
                 "Applying Standard changed coordinates.");
       }});
  tests.push_back(
      {"new species get Standard basis and neutral valence populations", [] {
         Structure s;
         for (const auto &element : {"C", "Fe", "C"}) {
           Atom atom;
           atom.element = element;
           atom.species = element;
           s.atoms.push_back(atom);
         }
         initialize_species(s, "LSDA-CA");
         require(s.species.size() == 2,
                 "Duplicate species definitions were created.");
         require(s.species[0].basis == "C6.0-s2p2d1" &&
                     s.species[1].potential == "Fe_CA19H",
                 "Imported species were not initialized.");
         near(number(s.atoms[0].extra[0]), 2);
         near(number(s.atoms[1].extra[0]), 8);
         s.atoms[1].extra = {"9", "7"};
         initialize_species(s, "GGA-PBE");
         require(s.atoms[1].extra == std::vector<std::string>({"9", "7"}),
                 "Explicit magnetic initialization was overwritten.");
       }});
  tests.push_back({"species labels do not determine the chemical element", [] {
                     Document d(minimal());
                     d.set_block("Definition.of.Atomic.Species",
                                 {"TM1 Fe6.0S-s3p2d1 Fe_PBE19S"});
                     d.set_block("Atoms.SpeciesAndCoordinates",
                                 {"1 TM1 0 0 0 7 7"});
                     require(d.structure().atoms[0].element == "Fe",
                             "Custom species label caused a wrong element.");
                   }});
  tests.push_back({"editor buffer uses upstream parser", [] {
                     auto k = openmx::io::KeywordFile::from_text(
                         "sCf.EnErGyCuToFf 240 # comment\n");
                     double v = 0;
                     k.real("scf.energycutoff", v, 0);
                     near(v, 240);
                   }});
  tests.push_back({"upstream methane round trip", [] {
                     auto text = sample("Methane.dat");
                     Document d(text);
                     auto s = d.structure();
                     require(s.atoms.size() == 5, "Methane has five atoms.");
                     require(d.text() == text, "Unedited text changed.");
                     d.set_structure(s);
                     const auto r = d.structure();
                     for (std::size_t i = 0; i < s.atoms.size(); ++i) {
                       near(norm(s.atoms[i].position - r.atoms[i].position), 0);
                       require(s.atoms[i].extra == r.atoms[i].extra,
                               "Spin fields changed.");
                     }
                   }});
  tests.push_back(
      {"upstream SOC input retains spin angles", [] {
         Document d(sample("GaAs.dat"));
         auto s = d.structure();
         require(s.atoms.at(0).extra.size() == 7, "NC fields missing.");
         d.set_structure(s);
         require(d.structure().atoms[0].extra == s.atoms[0].extra,
                 "NC fields changed.");
         require(d.problems().empty(), "Valid NC/SOC input rejected.");
       }});
  tests.push_back(
      {"case insensitive surgical scalar edit", [] {
         Document d(
             "# keep\r\nScF.EnergyCutoff 150 # Ry\r\nUnKnOwN.Flag x\r\n");
         d.set("scf.energycutoff", "200");
         require(d.text() == "# keep\r\nScF.EnergyCutoff    200    # "
                             "Ry\r\nUnKnOwN.Flag x\r\n",
                 "Unknown/comment/newline changed.");
       }});
  tests.push_back({"duplicate keywords do not partly mutate", [] {
                     Document d("A 1\nA 2\n");
                     auto before = d.text();
                     rejects([&] { d.set("a", "3"); });
                     require(d.text() == before,
                             "Rejected edit mutated the buffer.");
                   }});
  tests.push_back({"unterminated block rejected", [] {
                     Document d("<Atoms.UnitVectors\n1 0 0\n");
                     rejects([&] { d.set_block("Atoms.UnitVectors", {}); });
                   }});
  tests.push_back({"fractional AU triclinic conversion", [] {
                     Document d(minimal());
                     auto s = d.structure();
                     near(s.atoms[0].position.x, 1.5 * bohr_angstrom);
                     near(s.atoms[0].position.y, 3.25 * bohr_angstrom);
                     near(s.atoms[0].position.z, 4.5 * bohr_angstrom);
                     const auto f = s.cell.fractional(s.atoms[0].position);
                     near(f.x, .25);
                     near(f.y, .5);
                     near(f.z, .75);
                     auto b = s.cell.reciprocal();
                     for (std::size_t i = 0; i < 3; ++i)
                       for (std::size_t j = 0; j < 3; ++j)
                         near(dot(s.cell.a[i], b.a[j]), i == j ? 2 * pi : 0);
                   }});
  tests.push_back(
      {"supercell translation and fixed axes", [] {
         Document d(minimal());
         auto s = d.structure();
         s.atoms[0].fixed = {true, false, true};
         auto c = supercell(s, {2, 3, 1});
         require(c.atoms.size() == 6, "Wrong supercell atom count.");
         near(c.cell.determinant() / s.cell.determinant(), 6);
         for (const auto &a : c.atoms)
           require(a.fixed == s.atoms[0].fixed, "Fixed axes lost.");
         d.set_structure(c);
         require(d.structure().atoms.size() == 6, "Supercell DAT failed.");
         require(d.structure().atoms[5].fixed == s.atoms[0].fixed,
                 "DAT fixed axes lost.");
       }});
  tests.push_back({"singular cells and invalid numbers rejected", [] {
                     Cell c;
                     rejects([&] { (void)c.reciprocal(); });
                     rejects([] { (void)number("nan"); });
                     rejects([] { (void)number("1.2garbage"); });
                     near(number("2.5D-2"), .025);
                   }});
  tests.push_back({"SOC and hybrid combination validation", [] {
                     Document d(minimal());
                     d.set("scf.SpinOrbit.Coupling", "on");
                     require(!d.problems().empty(), "Collinear SOC accepted.");
                     d.set("scf.SpinPolarization", "NC");
                     require(d.problems().empty(), "NC SOC rejected.");
                     d.set("scf.XcType", "HSE06");
                     require(!d.problems().empty(),
                             "Unsupported hybrid/NC accepted.");
                   }});
  tests.push_back({"band path and collinear spins", [] {
                     std::istringstream in(
                         "2 1 0.1\n1 0 0 0 1 0 0 0 1\n1\n2 0 0 0 0.5 0 0 G "
                         "X\n2 0 0 0\n0.1 0.2\n2 0 0 0\n0.11 0.21\n2 0.5 0 "
                         "0\n0.15 0.25\n2 0.5 0 0\n0.16 0.26\n");
                     auto p = read_band(in);
                     require(p.curves.size() == 4, "Wrong band/spin count.");
                     near(p.curves[0].y[0], 0);
                     near(p.curves[2].y[0], .01 * hartree_ev);
                     near(p.curves[0].x[1], .5 / bohr_angstrom);
                     require(p.curves[2].spin == 1, "Down spin lost.");
                   }});
  tests.push_back(
      {"truncated band rejected", [] {
         std::istringstream in(
             "1 0 0\n1 0 0 0 1 0 0 0 1\n1\n2 0 0 0 .5 0 0 G X\n1 0 0 0\n");
         rejects([&] { (void)read_band(in); });
       }});
  tests.push_back({"input axis maps a reference cell in AU and preserves disconnected ticks", [] {
    Document d(minimal());
    d.set_block("Band.kpath.UnitCell", {"8 0 0", "0 8 0", "0 0 8"});
    d.set_band_path({"3 0 0 0 .5 0 0 Gamma X", "5 0 .5 0 0 .5 .5 Y Z"});
    const auto crystal = d.structure();
    const auto axis = input_band_axis(d, crystal.cell);
    const auto ticks = band_ticks(axis);
    require(ticks.size()==3 && ticks[0].second=="Gamma" && ticks[1].second=="X | Y" && ticks[2].second=="Z",
            "Disconnected segments or labels lost.");
    near(ticks[1].first, pi/(8*bohr_angstrom));
    near(ticks[2].first, 2*ticks[1].first);
    d.set_structure(crystal);
    require(same_band_sampling(axis, input_band_axis(d, d.structure().cell)), "Geometry rewrite moved the reference path.");
    auto changed = axis;
    changed.segments[0].left = "Custom";
    require(same_band_sampling(axis,changed), "A label edit invalidated the energies.");
    changed.segments[0].end.z += .25;
    require(!same_band_sampling(axis,changed), "An energy curve was assigned to a different endpoint.");
    changed = axis;
    changed.segments[0].count++;
    require(!same_band_sampling(axis,changed), "A new sampling density reused old bands.");
    d.set("Band.Nkpath","3");
    rejects([&]{(void)input_band_axis(d,crystal.cell);});
  }});
  tests.push_back({"fcc Al input matches the Windows engine reciprocal lattice", [] {
    const Cell al{{Vec3{0,2.025,2.025},Vec3{2.025,0,2.025},Vec3{2.025,2.025,0}}};
    BandAxis input{al.reciprocal(), {{2,{0,0,0},{.5,0,.5},"G","X"}}};
    // Reciprocal vector components in bohr^-1 from the native two-rank Al calculation.
    std::istringstream file("1 0 0\n-.820967584151 .820967584151 .820967584151\n"
       ".820967584151 -.820967584151 .820967584151\n.820967584151 .820967584151 -.820967584151\n"
       "1\n2 0 0 0 .5 0 .5 G X\n1 0 0 0\n0.1\n1 .5 0 .5\n0.2\n");
    BandAxis output;
    const auto plot = read_band(file, &output);
    near(plot.curves[0].x.back(),2*pi/4.05,1e-10);
    require(same_band_sampling(input,output), "False mismatch between Angstrom and OpenMX Bohr.");
    for (auto &row : output.reciprocal.a) row = row * 1.0002;
    require(!same_band_sampling(input,output), "A genuinely different lattice reused Al energies.");
  }});
  tests.push_back({"Viewer CIF export for conventional and primitive NaCl", [] {
    std::istringstream in("data_salt\n_space_group_name_H-M_alt 'F m -3 m'\n"
      "_cell_length_a 5.64\n_cell_length_b 5.64\n_cell_length_c 5.64\n_cell_angle_alpha 90\n"
      "_cell_angle_beta 90\n_cell_angle_gamma 90\nloop_\n_atom_site_type_symbol\n_atom_site_fract_x\n"
      "_atom_site_fract_y\n_atom_site_fract_z\nNa 0 0 0\nCl .5 .5 .5\n");
    char center = 0;
    const auto conventional = read_cif(in, &center);
    const auto primitive = cif_primitive_cell(conventional, center);
    require(center=='F' && conventional.atoms.size()==8 && primitive.atoms.size()==2, "Incorrect fcc cell contents.");
    near(primitive.cell.determinant()*4, conventional.cell.determinant());
    require(primitive.atoms[0].element=="Na" && primitive.atoms[1].element=="Cl","Lost salt stoichiometry.");
    const auto conv = make_cif_input(conventional, "salt", false);
    const auto prim = make_cif_input(primitive, "salt", true);
    require(prim.value("scf.eigen.lib")=="elpa2" &&
            make_cif_input(primitive,"salt",true,true).value("scf.eigen.lib")=="gpusolver",
            "New CIF input used the wrong backend diagonalizer.");
    require(conv.value("scf.Kgrid")=="3 3 3" && prim.value("scf.Kgrid")=="5 5 5" &&
            prim.value("Dos.Kgrid")=="8 8 8", "Meshes ignore the cell basis.");
    require(conv.value("Atoms.SpeciesAndCoordinates.Unit")=="Ang" && prim.value("Atoms.SpeciesAndCoordinates.Unit")=="Frac",
            "Selected coordinate type was lost.");
    const auto reconstructed = prim.structure();
    near(norm(reconstructed.atoms[1].position-primitive.atoms[1].position),0,1e-8);
    require(prim.value("MO.fileout")=="off" && prim.value("Band.dispersion")=="off" && prim.problems().empty(),
            "Invalid CIF calculation defaults.");
    const auto path = input_band_axis(prim,reconstructed.cell);
    require(path.segments.size()==10 && path.segments[0].left=="G" && path.segments[0].right=="X" &&
            path.segments[1].right=="W" && path.segments[9].left=="U" && path.segments[9].right=="X",
            "Expected the fcc path in the selected primitive reciprocal basis.");
    require(conv.value("Band.Nkpath")=="6", "Conventional cubic Brillouin zone expected.");
    near(norm(path.reciprocal.cartesian(path.segments[0].end)),2*pi/5.64,1e-9);
  }});
  tests.push_back({"CIF pure translations reduce base, body and rhombohedral settings", [] {
    const Cell cell{{Vec3{4,0,0},Vec3{-2,2*std::sqrt(3.),0},Vec3{0,0,9}}};
    const std::vector<std::pair<char,std::vector<Vec3>>> translations{
      {'P',{}}, {'A',{{0,.5,.5}}}, {'B',{{.5,0,.5}}}, {'C',{{.5,.5,0}}}, {'I',{{.5,.5,.5}}},
      {'R',{{2./3,1./3,1./3},{1./3,2./3,2./3}}}, {'T',{{1./3,2./3,1./3},{2./3,1./3,2./3}}}};
    for (const auto &[center, shifts] : translations) {
      Structure s; s.periodic=true; s.cell=cell;
      const Vec3 site{.17,.37,.23};
      Atom at; at.element=at.species="Si"; at.position=cell.cartesian(site); s.atoms.push_back(at);
      for (const auto t : shifts) { at.position=cell.cartesian(site+t); s.atoms.push_back(at); }
      const auto p = cif_primitive_cell(s,center);
      require(p.atoms.size()==1,"Incorrect primitive multiplicity.");
      near(p.cell.determinant()*s.atoms.size(),s.cell.determinant());
      const auto f = p.cell.fractional(p.atoms[0].position);
      for (int j=0;j<3;++j) require(f[j]>=-1e-10 && f[j]<1+1e-10,"Primitive site outside cell.");
      auto delta = p.cell.fractional(s.atoms[0].position-p.atoms[0].position);
      for (int j=0;j<3;++j) near(delta[j],std::round(delta[j]));
    }
  }});
  tests.push_back({"CIF skips publication metadata and selects the requested coordinate block", [] {
    const std::string fields = "\n_space_group_IT_number 1\n_cell_length_a 6\n_cell_length_b 6\n_cell_length_c 6\n"
       "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\nloop_\n_atom_site_label\n"
       "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n";
    const auto text = "data_publication\n_publ_section\n;title\ndata_fictitious\n_atom_site_fract_x\n;\n"
        "data_first" + fields + "'data_label' Si 0 0 0\ndata_second" + fields + "'_site' C .25 0 0\n";
    std::istringstream first(text), second(text);
    require(read_cif(first).atoms.at(0).element=="Si","Metadata was parsed as a structure.");
    const auto choice = read_cif(second,nullptr,[](const auto &names) {
      require(names==std::vector<std::string>{"first","second"},"Wrong coordinate block names.");
      return 1;
    });
    require(choice.atoms.size()==1 && choice.atoms[0].element=="C","Mixed CIF blocks.");
    near(choice.atoms[0].position.x,1.5);
  }});
  tests.push_back({"Viewer reciprocal paths reproduce the upstream Bravais variants", [] {
    std::ifstream input(std::filesystem::path(OPENMX_DESKTOP_SOURCE_DIR)/"tests"/"data"/"viewer-paths.txt");
    std::string line;
    while (input.peek()=='#') std::getline(input,line);
    int cases = 0;
    std::string name;
    std::size_t segments;
    while (input>>name>>segments) {
      Cell cell;
      for (auto &v : cell.a) input>>v.x>>v.y>>v.z;
      const auto actual = viewer_band_path(cell);
      require((actual.lattice.empty()?"NONE":actual.lattice)==name && actual.segments.size()==segments,
              "Viewer lattice or segment count mismatch for "+name);
      for (const auto &s : actual.segments) {
        std::string left,right;
        Vec3 from,to;
        input>>left>>right>>from.x>>from.y>>from.z>>to.x>>to.y>>to.z;
        require(s.left==left && s.right==right && norm(from-s.begin)<1e-8 && norm(to-s.end)<1e-8,
                "Viewer endpoint mismatch for "+name+" "+left+"-"+right);
      }
      require(bool(input),"Incomplete Viewer path fixture.");
      ++cases;
    }
    require(cases==26,"Missing Viewer path reference cases.");
  }});
  tests.push_back({"Viewer meshes and paths track anisotropic cells and permuted axes", [] {
    const Cell c{{Vec3{0,0,25},Vec3{3,0,0},Vec3{-1.5,1.5*std::sqrt(3.),0}}};
    const auto hex = viewer_band_path(c);
    require(hex.lattice=="HEX" && hex.segments.front().right=="M", "Lost hexagonal axis permutation.");
    // Equal conventional a,b in a nonstandard F-tetragonal basis cannot be
    // treated as ORCF or MCLC. A manual path is preferable to wrong labels.
    const Cell nonstandard{{Vec3{0,2,3},Vec3{2,0,3},Vec3{2,2,0}}};
    require(viewer_band_path(nonstandard).segments.empty(), "Misidentified a nonstandard tetragonal basis.");
    const auto axis = c.reciprocal();
    const auto first = axis.cartesian(hex.segments.front().end);
    near(first.z,0);
    near(norm(first),2*pi/(3*std::sqrt(3.)));
    Structure s; s.cell=c; s.periodic=true;
    Atom atom; atom.species=atom.element="C"; s.atoms.push_back(atom);
    const auto d=make_cif_input(s,"layer",true);
    require(d.value("scf.Kgrid")=="1 7 7" && d.value("Dos.Kgrid")=="2 11 11","Vacuum direction mesh incorrect.");
  }});
  tests.push_back({"DOS channels and CSV quoting", [] {
                     std::istringstream in(
                         "# example\n-1 2 3 4 5\n0 6 7 8 9\n");
                     auto p = read_dos_table(in, 2);
                     require(p.curves.size() == 4, "DOS columns lost.");
                     near(p.curves[1].y[1], 7);
                     p.curves[0].name = "a,\"b";
                     std::ostringstream out;
                     write_plot_csv(out, p);
                     require(out.str().find("\"a,\"\"b\"") != std::string::npos,
                             "CSV not quoted.");
                   }});
  tests.push_back(
      {"Cube atomic units and grid order", [] {
         std::istringstream in("grid\ncomment\n1 1 2 3\n2 1 0 0\n2 0 1 0\n2 0 "
                               "0 1\n6 0 2 3 4\n0 1 2 3 4 5 6 7\n");
         auto c = read_cube(in);
         near(c.grid.origin.x, bohr_angstrom);
         near(c.structure.atoms[0].position.x, 2 * bohr_angstrom);
         near(c.grid.values[c.grid.index(1, 0, 1)], 5);
         std::ostringstream out;
         write_cube(out, c);
         std::istringstream back(out.str());
         auto r = read_cube(back);
         require(r.grid.values == c.grid.values, "Cube scalar values changed.");
         near(norm(r.grid.origin - c.grid.origin), 0);
       }});
  tests.push_back(
      {"Cube Angstrom and interleaved datasets", [] {
         std::istringstream in(
             "grid\ncomment\n-1 0 0 0\n-2 1 0 0\n-2 0 1 0\n-2 0 0 1\n1 0 1 0 "
             "0\n2 7 9\n0 10 1 11 2 12 3 13 4 14 5 15 6 16 7 17\n");
         auto c = read_cube(in, 1);
         require(c.dataset_id == 9, "Wrong MO dataset ID.");
         require(c.dataset_ids == std::vector<int>({7, 9}),
                 "Cube dataset choices lost their orbital IDs.");
         near(c.grid.steps.a[0].x, 1);
         near(c.grid.values[7], 17);
       }});
  tests.push_back(
      {"malformed Cube size and truncation", [] {
         std::istringstream in(
             "grid\ncomment\n0 0 0 0\n99999999 1 0 0\n2 0 1 0\n2 0 0 1\n");
         rejects([&] { (void)read_cube(in); });
       }});
  tests.push_back(
      {"OpenMX variable-cell MD frames", [] {
         std::istringstream in(
             "1\ntime= 1 Energy= -2 Temperature= 300 Cell_Vectors= 2 0 0 0 3 0 "
             "0 0 4 scf_conv=1\nSi .1 .2 .3 0 0 0\n1\ntime= 2 Energy= -3 "
             "Cell_Vectors= 4 0 0 0 3 0 0 0 4 scf_conv=0\nSi .2 .2 .3\n");
         auto a = read_xyz_frame(in), b = read_xyz_frame(in);
         near(a.structure.cell.a[0].x, 2);
         near(b.structure.cell.a[0].x, 4);
         near(a.temperature_k, 300);
         near(b.energy_ha, -3);
         require(a.scf_converged && !b.scf_converged, "SCF flag lost.");
       }});
  tests.push_back({"extended XYZ cell round trip", [] {
                     Frame f;
                     f.structure = Document(minimal()).structure();
                     std::ostringstream o;
                     write_xyz(o, f);
                     std::istringstream in(o.str());
                     auto r = read_xyz_frame(in);
                     near(norm(r.structure.cell.a[2] - f.structure.cell.a[2]),
                          0);
                   }});
  tests.push_back({"trajectory indexes complete frames only", [] {
                     const auto path = std::filesystem::temp_directory_path() /
                                       "openmx-desktop-trajectory-test.md";
                     {
                       std::ofstream o(path, std::ios::binary);
                       o << "1\ntime= 1\nSi 0 0 0\n1\ntime= 2\n";
                     }
                     Trajectory t(path);
                     require(t.size() == 1, "Incomplete live frame indexed.");
                     {
                       std::ofstream o(path, std::ios::app | std::ios::binary);
                       o << "Si 1 0 0\n";
                     }
                     t.refresh();
                     require(t.size() == 2, "Completed live frame missing.");
                     near(t.frame(1).structure.atoms[0].position.x, 1);
                     std::filesystem::remove(path);
                   }});
  tests.push_back(
      {"CIF P1 round trip", [] {
         const auto s = Document(minimal()).structure();
         std::ostringstream o;
         write_cif(o, s);
         std::istringstream in(o.str());
         auto r = read_cif(in);
         require(r.atoms.size() == 1, "CIF atom lost.");
         near(std::abs(r.cell.determinant()), std::abs(s.cell.determinant()));
         near(norm(r.cell.fractional(r.atoms[0].position) - Vec3{.25, .5, .75}),
              0);
       }});
  tests.push_back(
      {"CIF expands inversion and fractional translations", [] {
         std::istringstream in(
             "data_test\n_cell_length_a 4\n_cell_length_b 4\n_cell_length_c "
             "4\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma "
             "90\nloop_\n_space_group_symop_operation_xyz\n'x,y,z'\n'-x+1/"
             "2,-y,-z'\nloop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_"
             "atom_site_fract_y\n_atom_site_fract_z\nSi .1(2) .2 .3\n");
         auto s = read_cif(in);
         require(s.atoms.size() == 2, "Symmetry not expanded.");
         auto f = s.cell.fractional(s.atoms[1].position);
         near(f.x, .4);
         near(f.y, .8);
         near(f.z, .7);
       }});
  tests.push_back({"CIF H-M, Hall and international number give the same fcc salt cell", [] {
    const std::string cell = "_cell_length_a 5.64\n_cell_length_b 5.64\n_cell_length_c 5.64\n"
      "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n";
    const std::string sites = "loop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
                              "Na 0 0 0\nCl .5 .5 .5\n";
    for (const auto tag : {"_space_group.name_H-M_alt 'F m -3 m'", "_symmetry_Int_Tables_number 225",
                           "_space_group_name_Hall '-F 4 2 3'"}) {
      std::istringstream input("data_salt\n"+cell+tag+"\n"+sites);
      auto crystal = read_cif(input);
      require(crystal.atoms.size() == 8, "fcc conventional cell must contain four formula units.");
      initialize_species(crystal, "GGA-PBE");
      Document d; d.set_structure(crystal);
      const auto roundtrip = Document(d.text()).structure();
      near(roundtrip.cell.determinant(), std::pow(5.64,3));
      require(roundtrip.species.size() == 2 && roundtrip.atoms.size() == 8, "Conversion lost atoms/species.");
      for (size_t i=0;i<8;++i) near(norm(roundtrip.atoms[i].position - crystal.atoms[i].position),0);
    }
  }});
  tests.push_back({"CIF alternate monoclinic setting and measured values", [] {
    const std::string cell = "data_test\n_cell_length_a 5.10(2)\n_cell_length_b 5.2e0(1)\n_cell_length_c 5.4\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 100\n_cell_angle_gamma 90\n";
    const std::string sites = "\nloop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
        "Si1 1.2(1)e-1 0.23 0.31\n";
    auto crystal = [&](const std::string &group) {
      std::istringstream input(cell + group + sites);
      return read_cif(input);
    };
    const auto actual = crystal("_space_group_IT_number 14\n_space_group_IT_coordinate_system_code b2");
    const auto named = crystal("_symmetry_space_group_name_H-M 'P 1 21/n 1'");
    require(actual.atoms.size() == 4 && named.atoms.size() == 4, "Invalid general-position multiplicity.");
    for (std::size_t i = 0; i < 4; ++i) near(norm(actual.atoms[i].position - named.atoms[i].position), 0);
    near(actual.cell.fractional(actual.atoms.front().position).x, .12);
    rejects([&]{ (void)crystal("_space_group_IT_number 14\n_space_group_IT_coordinate_system_code b9"); });
  }});
  tests.push_back({"rounded CIF special positions preserve magnesium iodide stoichiometry", [] {
    const std::string cell = "data_MgI2\n_space_group_IT_number 164\n"
        "_cell_length_a 4.1537\n_cell_length_b 4.1537\n_cell_length_c 6.862\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 120\n";
    const std::string sites = "loop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
        "_atom_site_fract_z\n_atom_site_symmetry_multiplicity\nMg 0 1 1 1\nI .3333 .6667 .75763 ";
    for (const std::string multiplicity : {"?", "2"}) {
      std::istringstream input(cell + sites + multiplicity);
      const auto crystal = read_cif(input);
      require(crystal.atoms.size() == 3 && crystal.atoms[1].element == "I" && crystal.atoms[2].element == "I",
              "Rounded third-coordinate generated extra iodine atoms.");
      const auto first = crystal.cell.fractional(crystal.atoms[1].position);
      near(first.x, 1.0/3); near(first.y, 2.0/3); near(first.z, .75763);
    }
    std::istringstream invalid(cell + sites + "5");
    rejects([&]{ (void)read_cif(invalid); });
  }});
  tests.push_back(
      {"CIF rejects ambiguous asymmetric units", [] {
         std::istringstream in(
             "data_x\n_cell_length_a 4\n_cell_length_b 4\n_cell_length_c "
             "4\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma "
             "90\nloop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_"
             "site_fract_y\n_atom_site_fract_z\nSi 0 0 0\n");
         rejects([&] { (void)read_cif(in); });
       }});
  tests.push_back({"analytic planar isosurface and interpolated weights", [] {
                     ScalarGrid g;
                     g.n = {2, 2, 2};
                     g.steps.a = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
                     for (int x = 0; x < 2; ++x)
                       for (int y = 0; y < 2; ++y)
                         for (int z = 0; z < 2; ++z) {
                           g.values.push_back(x);
                           g.weights.push_back(y);
                         }
                     const auto mesh = isosurface(g, .25);
                     require(!mesh.empty(), "Plane not found.");
                     double area = 0;
                     for (const auto &t : mesh) {
                       for (std::size_t j = 0; j < 3; ++j) {
                         near(t.p[j].x, .25);
                         near(t.weight[j], t.p[j].y);
                       }
                       area +=
                           norm(cross(t.p[1] - t.p[0], t.p[2] - t.p[0])) / 2;
                     }
                     near(area, 1);
                     rejects([&] { (void)isosurface(g, .25, 0, 1); });
                   }});
  tests.push_back({"periodic surface includes boundary cells", [] {
                     ScalarGrid g;
                     g.n = {2, 2, 2};
                     g.periodic = true;
                     g.steps.a = {Vec3{.5, 0, 0}, Vec3{0, .5, 0},
                                  Vec3{0, 0, .5}};
                     for (int x = 0; x < 2; ++x)
                       for (int y = 0; y < 2; ++y)
                         for (int z = 0; z < 2; ++z)
                           g.values.push_back(x);
                     auto m = isosurface(g, .5);
                     bool wrap = false;
                     for (const auto &t : m)
                       for (const auto &p : t.p)
                         wrap = wrap || p.x > .5;
                     require(wrap, "Periodic wrap surface omitted.");
                   }});
  tests.push_back(
      {"first BZ clips without connecting opposite faces", [] {
         Cell b;
         b.a = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
         Triangle t{
             {Vec3{.4, 0, 0}, Vec3{.6, .1, 0}, Vec3{.6, -.1, 0}}, {0, 1, 1}, 0};
         auto m = first_brillouin_zone({t}, b);
         require(m.size() >= 2, "BZ boundary was not split.");
         double area = 0;
         for (const auto &tri : m) {
           for (const auto &p : tri.p)
             require(std::abs(p.x) <= .50000001 && std::abs(p.y) <= .50000001 &&
                         std::abs(p.z) <= .50000001,
                     "Vertex outside BZ.");
           area += norm(cross(tri.p[1] - tri.p[0], tri.p[2] - tri.p[0])) / 2;
         }
         near(area, .02);
       }});
  tests.push_back({"FermiSurfer shifts, ordering and projections", [] {
                     for (int flag : {0, 1, 2, 3}) {
                       std::ostringstream text;
                       text << "2 2 2\n"
                            << flag << "\n1\n1 0 0\n0 1 0\n0 0 1\n";
                       for (int i = 0; i < 8; ++i)
                         text << i << '\n';
                       for (int i = 0; i < 8; ++i)
                         text << 100 + i << '\n';
                       std::istringstream in(text.str());
                       const auto f = read_frmsf(in);
                       near(f.bands[0].values[f.bands[0].index(1, 0, 1)], 5);
                       near(f.bands[0].weights[5], 105);
                       near(f.bands[0].origin.x, (flag == 0   ? -.25
                                                  : flag == 1 ? 0
                                                              : .25) /
                                                     bohr_angstrom);
                     }
                   }});
  tests.push_back(
      {"single-point periodic axis extrudes a two-dimensional mesh", [] {
         ScalarGrid g;
         g.n = {2, 2, 1};
         g.periodic = true;
         g.steps.a = {Vec3{.5, 0, 0}, Vec3{0, .5, 0}, Vec3{0, 0, 1}};
         g.values = {0, 0, 1, 1};
         const auto mesh = isosurface(g, .5);
         require(!mesh.empty(), "Periodic single-point axis was rejected.");
         double maximum_z = 0;
         for (const auto &t : mesh)
           for (const auto &p : t.p)
             maximum_z = std::max(maximum_z, p.z);
         near(maximum_z, 1);
       }});
  tests.push_back(
      {"DOS auto-detects spins independently of the current input", [] {
         std::istringstream in("0 1 -2 3 4\n1 2 -3 4 5\n");
         const auto p = read_dos_table(in);
         require(p.curves[1].spin == 1 && p.curves[1].name == "DOS down",
                 "Spin channels inferred incorrectly.");
         require(p.curves[2].name.starts_with("integrated"),
                 "Integrated column mislabeled as DOS.");
       }});
  int failed = 0;
  for (const auto &[name, run] : tests) {
    try {
      run();
      std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
      ++failed;
      std::cerr << "FAIL " << name << ": " << e.what() << '\n';
    }
  }
  std::cout << tests.size() - failed << '/' << tests.size() << " passed\n";
  return failed ? 1 : 0;
}
