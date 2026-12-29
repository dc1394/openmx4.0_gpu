#pragma once

#include "atom_partition.hpp"
#include "charge_prediction.hpp"
#include "memory_log.hpp"
#include "spin_spiral.hpp"
#include "pao_compat.hpp"
#include "species_compat.hpp"
#include "vps_compat.hpp"
#include "product_compat.hpp"
#include "neutral_grid_compat.hpp"
#include "neutral_grid_metadata.hpp"
#include "vna_matrix_compat.hpp"
#include "electronic_matrix_compat.hpp"
#include "local_basis_compat.hpp"
#include "wannier_projectors.hpp"
#include "dispersion_tables.hpp"
#include "native_resources.hpp"
#include <openmx_core_mixing.h>
#include <openmx/scf/gram.hpp>
#include <openmx/scf/adaptive.h>
#include <openmx_core_energy.h>
#include <openmx_core_dynamics.h>
#include <openmx_core_chemical.h>
#include <openmx_core_poles.h>
#include <openmx_core_cwf.h>
#include <openmx_core_optical_settings.h>
#include <openmx_core_unfolding.h>
#include <openmx/io/unfolding.hpp>
#include "cwf_observables.hpp"
#include "grid_assembly.hpp"
#include "olg_cache.hpp"
#include <openmx/core/orbital_optimization.hpp>
#include <openmx/core/radial.hpp>
#include <openmx/basis/quadrature.hpp>
#include <openmx/basis/real_harmonics.hpp>
#ifdef OPENMX_TEST_SCF_HISTORY
#include "../tests/difference_trial.hpp"
#endif

struct OpenMXResidualGram {
  openmx::scf::ResidualGram matrix;
#ifdef OPENMX_TEST_SCF_HISTORY
  std::unique_ptr<openmx::test::DifferenceTrial> trial;
#endif
};

// Private definition shared by C ABI modules. No implicit/default context.
// Declaration order keeps the runtime alive until all calculation storage has
// been destroyed, including when an API entry unwinds after a failure.
struct OpenMXCoreContext {
  explicit OpenMXCoreContext(bool host_only = false) : implementation(host_only) {}
  OpenMXCoreContext(const OpenMXCoreContext&)=delete;
  OpenMXCoreContext& operator=(const OpenMXCoreContext&)=delete;
  OpenMXCoreContext(OpenMXCoreContext&&)=delete;
  OpenMXCoreContext& operator=(OpenMXCoreContext&&)=delete;
  openmx::core::Context implementation;
  OpenMXMemoryLog memory_log;
  std::unique_ptr<openmx::core::AtomDistribution> atom_distribution;
  // Immutable after initialization; native resources may borrow it until
  // their synchronous drain completes, before this owner is destroyed.
  std::unique_ptr<openmx::basis::GaussLegendreRule> radial_quadrature;
  std::unique_ptr<openmx::basis::GaussLegendreRule> neutral_quadrature;
  std::unique_ptr<openmx::basis::RealHarmonicTransform> real_harmonics;
  std::unique_ptr<openmx::core::compat::SpeciesOwner> species;
  std::unique_ptr<openmx::core::compat::PaoOwner> pao;
  std::unique_ptr<openmx::core::compat::VpsOwner> vps;
  std::unique_ptr<openmx::core::compat::ProductOwner> products;
  std::unique_ptr<openmx::core::compat::NeutralGridOwner> neutral_grid;
  std::unique_ptr<openmx::core::compat::NeutralGridMetadataOwner> neutral_grid_metadata;
  std::unique_ptr<openmx::core::compat::VnaMatrixOwner> vna_matrices;
  std::unique_ptr<openmx::core::compat::ElectronicMatrixOwner> electronic;
  std::unique_ptr<openmx::core::compat::LocalBasisOwner> local_basis;
  std::unique_ptr<openmx::core::OrbitalOptimization> orbital_optimization;
  std::unique_ptr<OpenMXGridWorkspace,GridWorkspaceDelete> grid;
  std::unique_ptr<openmx::core::OlgCache> olg_cache;
  std::unique_ptr<double[]> potential_storage;
  OpenMXResidualGram potential_gram, density_gram;
  OpenMXReciprocalHistory potential_history{};
  std::unique_ptr<double[]> dft_grid_storage;
  OpenMXDFTGrid dft_grid{};
  bool dft_grid_used=false;
  std::unique_ptr<openmx::core::SpinSpiralOverlap> spin_spiral;
  bool spin_spiral_used=false;
  // Fixed-size domain state needs no separate heap/group construction. Keep
  // it alive until all native states borrowing it have drained.
  OpenMXMixingHistory mixing_history{};
  OpenMXScfControl scf_control{};
  OpenMXAdaptiveScf adaptive_scf{};
  OpenMXNCInput nc_input{};
  OpenMXBandEnergies band_energies{};
  OpenMXEnergyComponents energy_components{};
  OpenMXThermodynamicEnergies thermodynamic_energies{};
  std::unique_ptr<double[]> coordinate_history;
  openmx::core::ChargePrediction charge_prediction;
  OpenMXDynamicsState dynamics{};
  OpenMXChemicalPotentials chemical{};
  struct PoleDelete {
    void operator()(OpenMXScfPoles* value) const noexcept { openmx_scf_poles_destroy(value); }
  };
  std::unique_ptr<OpenMXScfPoles, PoleDelete> poles;
  OpenMXCorePoleSettings pole_settings{};
  OpenMXEgacLayout egac_layout{};
  OpenMXScfMuHistory mu_history{};
  OpenMXCWFGrids cwf_grids{};
  OpenMXIoWannier wannier_settings{};
  std::unique_ptr<openmx::core::compat::WannierProjectorsOwner> wannier_projectors;
  OpenMXIoDispersion dispersion_settings{};
  OpenMXIoOptical optical_settings{};
  // The views borrow dispersion_owner's storage; release clears both.
  OpenMXDispersionTables dispersion_tables{};
  std::unique_ptr<openmx::core::compat::DispersionTablesOwner> dispersion_owner;
  // The view borrows unfolding_input's storage; a read or finish refreshes both.
  openmx::io::UnfoldingInput unfolding_input;
  OpenMXUnfoldingInput unfolding_view{};
  openmx::core::CwfObservables cwf_observables;
  NativeResourceGroups native_resources;
};
