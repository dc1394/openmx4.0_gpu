# OpenMX Desktop for Windows — development branch

This directory contains a C++20 / Qt 6 desktop application and independent
scientific-file/geometry tests. It builds independently of the Linux application.

**This is not a complete Windows OpenMX distribution. Native CPU/CUDA/MPI
calculation engines have not been ported or bundled. The Run control stays
disabled until a verified native runtime is present. No calculations or results
are simulated.**

The requested target is Windows 11 x64, CPU and NVIDIA CUDA, MPI and multiple
GPUs, with a self-contained ZIP. The development machine specified by the user
is an i9-13900K, RTX 4070 Ti 12 GB, and 128 GB RAM.

## Build the independent core

In an x64 Native Tools Command Prompt for Visual Studio 2022:

```powershell
cmake -S desktop -B build/desktop-core -DOPENMX_DESKTOP_BU…4870 tokens truncated… for (int r : n) {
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
std::vector<std::string> Document::problems() const {
  std::vector<std::string> errors;
  try {
    const auto parsed = structure();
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
