#pragma once

#include <openmx/core/tensor.hpp>
#include "legacy_rows.hpp"
#include "openmx_core_dispersion.h"

#include <cstddef>

namespace openmx::core::compat {

// Species-pair coefficients of DFT-D2 or DFT-D3. Only the tables of the
// chosen version have storage; the others are empty.
class DispersionTablesOwner {
 public:
  DispersionTablesOwner(int version, std::size_t species)
    : version_(version), species_(species),
      c6ij_({d2(),d2()}), rsum_({d2(),d2()}),
      maxcn_({d3()}), r0ab_({d3(),d3()}), r2r4ab_({d3(),d3()}), rcovab_({d3(),d3()}),
      c6ab_({d3(),d3(),OPENMX_DFTD3_REFERENCES,OPENMX_DFTD3_REFERENCES,3}),
      c6ij_rows_(c6ij_.view()), rsum_rows_(rsum_.view()), r0ab_rows_(r0ab_.view()),
      r2r4ab_rows_(r2r4ab_.view()), rcovab_rows_(rcovab_.view()), c6ab_rows_(c6ab_.view()) {}
  DispersionTablesOwner(const DispersionTablesOwner&) = delete;
  DispersionTablesOwner& operator=(const DispersionTablesOwner&) = delete;

  // Fresh tables: the views of this owner, every scalar zero.
  OpenMXDispersionTables views() noexcept {
    OpenMXDispersionTables v{};
    v.version=version_;v.species=static_cast<int>(species_);
    if (version_==2) {
      v.c6ij=c6ij_rows_.data();v.rsum=rsum_rows_.data();
    } else {
      v.maxcn=maxcn_.data();v.r0ab=r0ab_rows_.data();v.r2r4ab=r2r4ab_rows_.data();
      v.rcovab=rcovab_rows_.data();v.c6ab=c6ab_rows_.data();
    }
    return v;
  }

 private:
  std::size_t d2() const noexcept { return version_==2 ? species_ : 0; }
  std::size_t d3() const noexcept { return version_==3 ? species_ : 0; }

  int version_;
  std::size_t species_;
  Tensor<double,2> c6ij_, rsum_;
  Tensor<int,1> maxcn_;
  Tensor<double,2> r0ab_, r2r4ab_, rcovab_;
  Tensor<double,5> c6ab_;
  Rows2<double> c6ij_rows_, rsum_rows_, r0ab_rows_, r2r4ab_rows_, rcovab_rows_;
  Rows5<double> c6ab_rows_;
};

} // namespace openmx::core::compat
