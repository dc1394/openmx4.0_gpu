// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cctype>
#include <iterator>
#include <openmx/desktop/document.hpp>
#include <openmx/desktop/species_defaults.hpp>

namespace openmx::desktop {
std::span<const BasisRecommendation> standard_basis_catalog() {
  // Quick, Standard, Precise and valence charges, OpenMX manual, database Ver. 2019:
  // https://www.openmx-square.org/openmx_man3.9jp/node27.html (2026-11-29).
  // Separate H/S rows are intentional; their valence partitions differ.
  static constexpr BasisRecommendation table[] = {
      {"E", "Kr10.0-s2p1d1", 0, "Kr10.0-s1p1", "Kr10.0-s2p2d1f1"},
      {"H_PBE19", "H6.0-s2p1", 1, "H5.0-s2", "H7.0-s2p2d1"},
      {"He_PBE19", "He8.0-s2p1", 2, "He8.0-s1p1", "He10.0-s2p2d1"},
      {"Li_PBE19", "Li8.0-s3p2", 3, "Li8.0-s3p1", "Li8.0-s3p2d1"},
      {"Be_PBE19", "Be7.0-s2p2", 2, "Be7.0-s2p1", "Be7.0-s3p2d1"},
      {"B_PBE19", "B7.0-s2p2d1", 3, "B7.0-s2p2", "B7.0-s3p2d2"},
      {"C_PBE19", "C6.0-s2p2d1", 4, "C6.0-s2p2", "C6.0-s3p2d2"},
      {"N_PBE19", "N6.0-s2p2d1", 5, "N6.0-s2p2", "N6.0-s3p2d2"},
      {"O_PBE19", "O6.0-s2p2d1", 6, "O6.0-s2p2", "O6.0-s3p2d2"},
      {"F_PBE19", "F6.0-s2p2d1", 7, "F6.0-s2p2", "F6.0-s3p3d2f1"},
      {"Ne_PBE19", "Ne9.0-s2p2d1", 8, "Ne9.0-s2p2", "Ne9.0-s3p2d2"},
      {"Na_PBE19", "Na9.0-s3p2d1", 9, "Na9.0-s3p2", "Na9.0-s3p2d2"},
      {"Mg_PBE19", "Mg9.0-s3p2d1", 8, "Mg9.0-s2p2", "Mg9.0-s3p2d2"},
      {"Al_PBE19", "Al7.0-s2p2d1", 3, "Al7.0-s2p1d1", "Al7.0-s3p2d2"},
      {"Si_PBE19", "Si7.0-s2p2d1", 4, "Si7.0-s2p1d1", "Si7.0-s3p3d2"},
      {"P_PBE19", "P7.0-s2p2d1f1", 5, "P7.0-s2p2d1", "P7.0-s3p2d2f1"},
      {"S_PBE19", "S7.0-s2p2d1f1", 6, "S7.0-s2p2d1", "S7.0-s3p2d2f1"},
      {"Cl_PBE19", "Cl7.0-s2p2d1f1", 7, "Cl7.0-s2p2d1", "Cl7.0-s3p2d2f1"},
      {"Ar_PBE19", "Ar9.0-s2p2d1f1", 8, "Ar9.0-s2p2d1", "Ar9.0-s3p2d2f1"},
      {"K_PBE19", "K10.0-s3p2d1", 9, "K10.0-s3p2", "K10.0-s3p2d2"},
      {"Ca_PBE19", "Ca9.0-s3p2d1", 10, "Ca9.0-s3p2", "Ca9.0-s3p2d2"},
      {"Sc_PBE19", "Sc9.0-s3p2d1", 11, "Sc9.0-s2p2d1", "Sc9.0-s3p2d2"},
      {"Ti_PBE19", "Ti7.0-s3p2d1", 12, "Ti7.0-s2p2d1", "Ti7.0-s3p2d2f1"},
      {"V_PBE19", "V6.0-s3p2d1", 13, "V6.0-s2p2d1", "V6.0-s3p2d2f1"},
      {"Cr_PBE19", "Cr6.0-s3p2d1", 14, "Cr6.0-s2p2d1", "Cr6.0-s3p2d2f1"},
      {"Mn_PBE19", "Mn6.0-s3p2d1", 15, "Mn6.0-s2p2d1", "Mn6.0-s3p2d2f1"},
      {"Fe_PBE19H", "Fe5.5H-s3p2d1", 16, "Fe5.5H-s2p2d1", "Fe5.5H-s3p2d2f1"},
      {"Fe_PBE19S", "Fe6.0S-s3p2d1", 14, "Fe6.0S-s2p2d1", "Fe6.0S-s3p2d2f1"},
      {"Co_PBE19H", "Co6.0H-s3p2d1", 17, "Co6.0H-s2p2d1", "Co6.0H-s3p2d2f1"},
      {"Co_PBE19S", "Co6.0S-s3p2d1", 15, "Co6.0S-s2p2d1", "Co6.0S-s3p2d2f1"},
      {"Ni_PBE19H", "Ni6.0H-s3p2d1", 18, "Ni6.0H-s2p2d1", "Ni6.0H-s3p2d2f1"},
      {"Ni_PBE19S", "Ni6.0S-s3p2d1", 16, "Ni6.0S-s2p2d1", "Ni6.0S-s3p2d2f1"},
      {"Cu_PBE19H", "Cu6.0H-s3p2d1", 19, "Cu6.0H-s2p2d1", "Cu6.0H-s3p2d2f1"},
      {"Cu_PBE19S", "Cu6.0S-s3p2d1", 11, "Cu6.0S-s2p1d1", "Cu6.0S-s3p2d2f1"},
      {"Zn_PBE19H", "Zn6.0H-s3p2d1", 20, "Zn6.0H-s2p2d1", "Zn6.0H-s3p2d2f1"},
      {"Zn_PBE19S", "Zn6.0S-s3p2d1", 12, "Zn6.0S-s2p1d1", "Zn6.0S-s3p2d2f1"},
      {"Ga_PBE19", "Ga7.0-s3p2d2", 13, "Ga7.0-s2p2d1", "Ga7.0-s3p2d2f1"},
      {"Ge_PBE19", "Ge7.0-s3p2d2", 4, "Ge7.0-s2p1d1", "Ge7.0-s3p2d2f1"},
      {"As_PBE19", "As7.0-s3p2d2", 15, "As7.0-s3p2d1", "As7.0-s3p2d2f1"},
      {"Se_PBE19", "Se7.0-s3p2d2", 6, "Se7.0-s3p2d1", "Se7.0-s3p2d2f1"},
      {"Br_PBE19", "Br7.0-s3p2d2", 7, "Br7.0-s3p2d1", "Br7.0-s3p2d2f1"},
      {"Kr_PBE19", "Kr10.0-s3p2d2", 8, "Kr10.0-s2p2d1", "Kr10.0-s3p2d2f1"},
      {"Rb_PBE19", "Rb11.0-s3p2d2", 9, "Rb11.0-s2p2d1", "Rb11.0-s3p2d2f1"},
      {"Sr_PBE19", "Sr10.0-s3p2d2", 10, "Sr10.0-s2p2d1", "Sr10.0-s3p3d2f1"},
      {"Y_PBE19", "Y10.0-s3p2d2", 11, "Y10.0-s3p2d1", "Y10.0-s3p3d2f1"},
      {"Zr_PBE19", "Zr7.0-s3p2d2", 12, "Zr7.0-s3p2d1", "Zr7.0-s3p2d2f1"},
      {"Nb_PBE19", "Nb7.0-s3p2d2", 13, "Nb7.0-s3p2d1", "Nb7.0-s3p2d2f1"},
      {"Mo_PBE19", "Mo7.0-s3p2d2", 14, "Mo7.0-s3p2d1", "Mo7.0-s3p2d2f1"},
      {"Tc_PBE19", "Tc7.0-s3p2d2", 15, "Tc7.0-s3p2d1", "Tc7.0-s3p2d2f1"},
      {"Ru_PBE19", "Ru7.0-s3p2d2", 14, "Ru7.0-s3p2d1", "Ru7.0-s3p2d2f1"},
      {"Rh_PBE19", "Rh7.0-s3p2d2", 15, "Rh7.0-s3p2d1", "Rh7.0-s3p2d2f1"},
      {"Pd_PBE19", "Pd7.0-s3p2d2", 16, "Pd7.0-s3p2d1", "Pd7.0-s3p2d2f1"},
      {"Ag_PBE19", "Ag7.0-s3p2d2", 17, "Ag7.0-s3p2d1", "Ag7.0-s3p2d2f1"},
      {"Cd_PBE19", "Cd7.0-s3p2d2", 12, "Cd7.0-s3p2d1", "Cd7.0-s3p2d2f1"},
      {"In_PBE19", "In7.0-s3p2d2", 13, "In7.0-s3p2d1", "In7.0-s3p2d2f1"},
      {"Sn_PBE19", "Sn7.0-s3p2d2", 14, "Sn7.0-s3p2d1", "Sn7.0-s3p2d2f1"},
      {"Sb_PBE19", "Sb7.0-s3p2d2", 15, "Sb7.0-s3p2d1", "Sb7.0-s3p2d2f1"},
      {"Te_PBE19", "Te7.0-s3p2d2f1", 16, "Te7.0-s3p2d2", "Te7.0-s3p3d2f1"},
      {"I_PBE19", "I7.0-s3p2d2f1", 7, "I7.0-s3p2d2", "I7.0-s3p3d2f1"},
      {"Xe_PBE19", "Xe11.0-s3p2d2", 8, "Xe11.0-s3p2d1", "Xe11.0-s3p2d2f1"},
      {"Cs_PBE19", "Cs12.0-s3p2d2", 9, "Cs12.0-s3p2d1", "Cs12.0-s3p2d2f1"},
      {"Ba_PBE19", "Ba10.0-s3p2d2", 10, "Ba10.0-s3p2d1", "Ba10.0-s3p2d2f1"},
      {"La_PBE19", "La8.0-s3p2d2f1", 11, "La8.0-s3p2d1f1", "La8.0-s3p3d2f1"},
      {"Ce_PBE19", "Ce8.0-s3p2d2f1", 12, "Ce8.0-s3p2d1f1", "Ce8.0-s3p3d2f1"},
      {"Pr_PBE19", "Pr8.0-s3p2d2f1", 13, "Pr8.0-s3p2d1f1", "Pr8.0-s3p3d2f1"},
      {"Nd_PBE19", "Nd8.0-s3p2d2f1", 14, "Nd8.0-s3p2d1f1", "Nd8.0-s3p3d2f1"},
      {"Pm_PBE19", "Pm8.0-s3p2d2f1", 15, "Pm8.0-s3p2d1f1", "Pm8.0-s3p3d2f1"},
      {"Sm_PBE19", "Sm8.0-s3p2d2f1", 16, "Sm8.0-s3p2d1f1", "Sm8.0-s3p3d2f1"},
      {"Dy_PBE19", "Dy8.0-s3p2d2f1", 20, "Dy8.0-s3p2d1f1", "Dy8.0-s3p3d2f1"},
      {"Ho_PBE19", "Ho8.0-s3p2d2f1", 21, "Ho8.0-s3p2d1f1", "Ho8.0-s3p3d2f1"},
      {"Lu_PBE19", "Lu8.0-s3p2d2f1", 11, "Lu8.0-s3p2d2", "Lu8.0-s3p3d2f1"},
      {"Hf_PBE19", "Hf9.0-s3p2d2f1", 12, "Hf9.0-s3p2d2", "Hf9.0-s3p3d2f1"},
      {"Ta_PBE19", "Ta7.0-s3p2d2f1", 13, "Ta7.0-s3p2d2", "Ta7.0-s3p3d2f1"},
      {"W_PBE19", "W7.0-s3p2d2f1", 12, "W7.0-s3p2d2", "W7.0-s3p3d2f1"},
      {"Re_PBE19", "Re7.0-s3p2d2f1", 15, "Re7.0-s3p2d2", "Re7.0-s3p3d2f1"},
      {"Os_PBE19", "Os7.0-s3p2d2f1", 14, "Os7.0-s3p2d2", "Os7.0-s3p3d2f1"},
      {"Ir_PBE19", "Ir7.0-s3p2d2f1", 15, "Ir7.0-s3p2d2", "Ir7.0-s3p3d2f1"},
      {"Pt_PBE19", "Pt7.0-s3p2d2f1", 16, "Pt7.0-s3p2d2", "Pt7.0-s3p3d2f1"},
      {"Au_PBE19", "Au7.0-s3p2d2f1", 17, "Au7.0-s3p2d2", "Au7.0-s3p3d2f1"},
      {"Hg_PBE19", "Hg8.0-s3p2d2f1", 18, "Hg8.0-s3p2d2", "Hg8.0-s3p3d2f1"},
      {"Tl_PBE19", "Tl8.0-s3p2d2f1", 19, "Tl8.0-s3p2d2", "Tl8.0-s3p3d2f1"},
      {"Pb_PBE19", "Pb8.0-s3p2d2f1", 14, "Pb8.0-s3p2d2", "Pb8.0-s3p3d2f1"},
      {"Bi_PBE19", "Bi8.0-s3p2d2f1", 15, "Bi8.0-s3p2d2", "Bi8.0-s3p3d2f1"},
  };
  return table;
}
namespace {
std::span<const std::string_view> available_potentials() {
  // Actual DFT_DATA19/VPS filenames at upstream d9712bdccf66, including
  // user-supplied 2026 open-core datasets. Never invent a missing counterpart.
  static constexpr std::string_view names[] = {
      "Ag_CA19",     "Ag_PBE19",
      "Al_CA19",     "Al_PBE19",
      "Al_PBE19_2p", "Ar_CA19",
      "Ar_PBE19",    "As_CA19",
      "As_PBE19",    "Au_CA19",
      "Au_PBE19",    "B_CA19",
      "B_CA19_1s",   "B_PBE19",
      "B_PBE19_1s",  "Ba_CA19",
      "Ba_PBE19",    "Be_CA19",
      "Be_PBE19",    "Bi_CA19",
      "Bi_PBE19",    "Br_CA19",
      "Br_PBE19",    "C02",
      "C1Si9",       "C2Si8",
      "C3Si7",       "C4Si6",
      "C5Si5",       "C6Si4",
      "C7Si3",       "C8Si2",
      "C9Si1",       "C_CA19",
      "C_CA19_1s",   "C_PBE19",
      "C_PBE19_1s",  "Ca_CA19",
      "Ca_PBE19",    "Cd_CA19",
      "Cd_PBE19",    "Ce_CA19",
      "Ce_PBE19",    "Cl_CA19",
      "Cl_PBE19",    "Co_CA19H",
      "Co_CA19S",    "Co_PBE19H",
      "Co_PBE19S",   "Cr_CA19",
      "Cr_PBE19",    "Cs_CA19",
      "Cs_PBE19",    "Cu_CA19H",
      "Cu_CA19S",    "Cu_PBE19H",
      "Cu_PBE19S",   "Dy_CA19",
      "Dy_CA19_OC",  "Dy_CA26_OC",
      "Dy_PBE19",    "Dy_PBE19_OC",
      "Dy_PBE26_OC", "E",
      "Er_CA26",     "Er_CA26_OC",
      "Er_PBE26",    "Er_PBE26_OC",
      "Eu_CA26",     "Eu_CA26_OC",
      "Eu_PBE26",    "Eu_PBE26_OC",
      "F_CA19",      "F_PBE19",
      "Fe_CA19H",    "Fe_CA19S",
      "Fe_PBE13H",   "Fe_PBE19H",
      "Fe_PBE19S",   "Ga_CA19",
      "Ga_PBE19",    "Gd_CA26",
      "Gd_CA26_OC",  "Gd_PBE26",
      "Gd_PBE26_OC", "Ge_CA19",
      "Ge_PBE19",    "H_CA19",
      "H_PBE19",     "He_CA19",
      "He_PBE19",    "Hf_CA19",
      "Hf_PBE19",    "Hg_CA19",
      "Hg_PBE19",    "Ho_CA19",
      "Ho_CA26_OC",  "Ho_PBE19",
      "Ho_PBE26_OC", "I_CA19",
      "I_PBE19",     "In_CA19",
      "In_PBE19",    "Ir0",
      "Ir1",         "Ir10",
      "Ir11",        "Ir12",
      "Ir2",         "Ir3",
      "Ir4",         "Ir5",
      "Ir6",         "Ir7",
      "Ir8",         "Ir9",
      "Ir_CA19",     "Ir_PBE19",
      "K_CA19",      "K_PBE19",
      "Kr_CA19",     "Kr_PBE19",
      "La_CA19",     "La_PBE19",
      "Li0",         "Li_CA19",
      "Li_PBE19",    "Li_PBE19_1s",
      "Lu_CA19",     "Lu_PBE19",
      "Mg_CA19",     "Mg_PBE19",
      "Mn_CA19",     "Mn_PBE19",
      "Mo_CA19",     "Mo_PBE19",
      "N0",          "N1",
      "N_CA19",      "N_CA19_1s",
      "N_PBE19",     "N_PBE19_1s",
      "Na_CA19",     "Na_PBE19",
      "Nb_CA19",     "Nb_PBE19",
      "Nd0_OC",      "Nd_CA19",
      "Nd_CA19_OC",  "Nd_PBE19",
      "Nd_PBE19_OC", "Ne_CA19",
      "Ne_PBE19",    "Ni_CA19H",
      "Ni_CA19S",    "Ni_PBE19H",
      "Ni_PBE19S",   "O_CA19",
      "O_CA19_1s",   "O_PBE19",
      "O_PBE19_1s",  "Os0",
      "Os_CA19",     "Os_PBE19",
      "P_CA19",      "P_PBE19",
      "Pb_CA19",     "Pb_PBE19",
      "Pd_CA19",     "Pd_PBE19",
      "Pd_PBE19_3d", "Po_CA19",
      "Po_PBE19",    "Pt_CA19",
      "Pt_PBE19",    "Pt_Sch",
      "Rb_CA19",     "Rb_PBE19",
      "Re_CA19",     "Re_PBE19",
      "Rh_CA19",     "Rh_PBE19",
      "Rn_CA19",     "Rn_PBE19",
      "Ru_CA19",     "Ru_PBE19",
      "S_CA19",      "S_CA19_2p",
      "S_PBE19",     "S_PBE19_2p",
      "Sb_CA19",     "Sb_PBE19",
      "Sc_CA19",     "Sc_PBE19",
      "Se0",         "Se_CA19",
      "Se_PBE19",    "Se_PBE19_3d",
      "Si_CA19",     "Si_CA19H",
      "Si_CA19_2p",  "Si_CA19_SCH2p",
      "Si_PBE19",    "Si_PBE19H",
      "Si_PBE19_2p", "Si_PBE19_SCH2p",
      "Sm_CA19",     "Sm_CA19_OC",
      "Sm_CA26_OC",  "Sm_PBE19",
      "Sm_PBE19_OC", "Sm_PBE26_OC",
      "Sn_CA19",     "Sn_PBE19",
      "Sr_CA19",     "Sr_PBE19",
      "Ta_CA19",     "Ta_PBE19",
      "Tb_CA26",     "Tb_CA26_OC",
      "Tb_PBE26",    "Tb_PBE26_OC",
      "Tc0",         "Tc_CA19",
      "Tc_PBE19",    "Te_CA19",
      "Te_PBE19",    "Ti_CA19",
      "Ti_PBE19",    "Tl_CA19",
      "Tl_PBE19",    "Tm_CA26",
      "Tm_CA26_OC",  "Tm_PBE26",
      "Tm_PBE26_OC", "V_CA19",
      "V_PBE19",     "W_CA19",
      "W_PBE19",     "Xe_CA19",
      "Xe_PBE19",    "Y_CA19",
      "Y_PBE19",     "Yb_CA26",
      "Yb_CA26_OC",  "Yb_PBE24",
      "Yb_PBE26",    "Yb_PBE26_OC",
      "Zn_CA19H",    "Zn_CA19S",
      "Zn_PBE19H",   "Zn_PBE19S",
      "Zr_CA19",     "Zr_PBE19",
  };
  return names;
}
std::optional<std::string> available_name(const std::string &candidate) {
  for (const auto name : available_potentials())
    if (lower(name) == lower(candidate))
      return std::string(name);
  return std::nullopt;
}
void replace_token(std::string &row, std::size_t token,
                   std::string_view value) {
  std::size_t pos = 0;
  for (std::size_t index = 0;; ++index) {
    while (pos < row.size() &&
           std::isspace(static_cast<unsigned char>(row[pos])))
      ++pos;
    const auto begin = pos;
    while (pos < row.size() && row[pos] != '#' &&
           !std::isspace(static_cast<unsigned char>(row[pos])))
      ++pos;
    if (begin == pos)
      throw std::runtime_error("Incomplete species row.");
    if (index == token) {
      row.replace(begin, pos - begin, value);
      return;
    }
  }
}
} // namespace
std::string canonical_functional(std::string_view value) {
  const auto name = lower(trim(value));
  if (name == "lda")
    return "LDA";
  if (name == "lsda" || name == "lsda-ca")
    return "LSDA-CA";
  if (name == "lsda-pw")
    return "LSDA-PW";
  if (name == "pbe" || name == "gga-pbe")
    return "GGA-PBE";
  if (name == "pbe0")
    return "PBE0";
  if (name == "hse06")
    return "HSE06";
  return trim(value);
}
PotentialFamily functional_family(std::string_view value) {
  const auto name = canonical_functional(value);
  if (name == "LDA" || name == "LSDA-CA" || name == "LSDA-PW")
    return PotentialFamily::ca;
  if (name == "GGA-PBE" || name == "PBE0" || name == "HSE06")
    return PotentialFamily::pbe;
  return PotentialFamily::unspecified;
}
std::optional<std::string> potential_for_functional(std::string_view value,
                                                    std::string_view xc) {
  const auto family = functional_family(xc);
  std::string name(value);
  const auto folded = lower(name);
  auto position = folded.find("_pbe");
  std::size_t length = 4;
  auto original = PotentialFamily::pbe;
  if (position == folded.npos) {
    position = folded.find("_ca");
    length = 3;
    original = PotentialFamily::ca;
  }
  if (position == folded.npos || family == PotentialFamily::unspecified ||
      family == original)
    return name;
  // Preserve the release, H/S partition, open-core and core-hole suffixes.
  name.replace(position, length,
               family == PotentialFamily::ca ? "_CA" : "_PBE");
  return available_name(name);
}
const BasisRecommendation *standard_basis(std::string_view potential) {
  const auto pbe = potential_for_functional(potential, "GGA-PBE");
  if (!pbe)
    return nullptr;
  for (const auto &entry : standard_basis_catalog())
    if (lower(entry.potential) == lower(*pbe))
      return &entry;
  return nullptr;
}
std::optional<Species> standard_species(std::string_view element,
                                        std::string_view functional) {
  for (const auto &entry : standard_basis_catalog()) {
    const auto name =
        std::string(entry.potential.substr(0, entry.potential.find('_')));
    if (name != element)
      continue;
    const auto potential =
        potential_for_functional(entry.potential, functional);
    if (potential && available_name(*potential))
      return Species{std::string(element), std::string(entry.basis), *potential,
                     ""};
  }
  return std::nullopt;
}
std::string species_element(const Species &species) {
  if (species.potential == "E")
    return "E";
  if (species.basis != "UNASSIGNED" && !species.basis.empty())
    return element_of(species.basis);
  if (species.potential != "UNASSIGNED" && !species.potential.empty())
    return element_of(species.potential);
  return element_of(species.name);
}
void initialize_species(Structure &structure, std::string_view functional) {
  for (auto &atom : structure.atoms) {
    if (atom.species.empty())
      atom.species = atom.element;
    auto species =
        std::find_if(structure.species.begin(), structure.species.end(),
                     [&](const Species &s) { return s.name == atom.species; });
    if (species == structure.species.end()) {
      auto defaults = standard_species(atom.element, functional);
      auto entry = defaults.value_or(
          Species{atom.species, "UNASSIGNED", "UNASSIGNED", ""});
      entry.name = atom.species;
      structure.species.push_back(std::move(entry));
      species = std::prev(structure.species.end());
    } else if (species->basis == "UNASSIGNED" ||
               species->potential == "UNASSIGNED") {
      const auto defaults = standard_species(atom.element, functional);
      if (species->potential == "UNASSIGNED" && defaults)
        species->potential = defaults->potential;
      if (species->basis == "UNASSIGNED")
        if (const auto *basis = standard_basis(species->potential))
          species->basis = basis->basis;
    }
    if (atom.extra.size() < 2) {
      const auto *basis = standard_basis(species->potential);
      const auto population = decimal(basis ? basis->valence / 2 : 0);
      atom.extra = {population, population};
    }
  }
}
void Document::set_functional(std::string_view functional) {
  Document next = *this;
  const auto canonical = canonical_functional(functional);
  next.set("scf.XcType", canonical);
  auto rows = next.block("Definition.of.Atomic.Species");
  bool changed = false;
  for (auto &row : rows) {
    const auto fields = tokens(row);
    if (fields.size() < 3)
      continue;
    if (const auto potential = potential_for_functional(fields[2], canonical);
        potential && *potential != fields[2]) {
      replace_token(row, 2, *potential);
      changed = true;
    }
  }
  if (changed)
    next.set_block("Definition.of.Atomic.Species", rows);
  *this = std::move(next);
}
void Document::apply_standard_bases() { apply_bases(BasisQuality::Standard); }

void Document::apply_bases(BasisQuality quality) {
  Document next = *this;
  auto rows = next.block("Definition.of.Atomic.Species");
  bool changed = false;
  for (auto &row : rows) {
    const auto fields = tokens(row);
    if (fields.size() < 3)
      continue;
    const auto *entry = standard_basis(fields[2]);
    if (!entry) continue;
    const auto basis = quality == BasisQuality::Quick ? entry->quick :
                       quality == BasisQuality::Precise ? entry->precise : entry->basis;
    if (fields[1] != basis) {
      replace_token(row, 1, basis);
      changed = true;
    }
  }
  if (changed)
    next.set_block("Definition.of.Atomic.Species", rows);
  *this = std::move(next);
}
} // namespace openmx::desktop
