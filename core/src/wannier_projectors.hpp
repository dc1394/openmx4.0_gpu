#pragma once

#include <openmx/core/tensor.hpp>
#include "legacy_rows.hpp"
#include "openmx_core_wannier.h"

#include <algorithm>
#include <cstddef>

namespace openmx::core::compat {

// Projector lines of <Wannier.Initial.Projectors and the guide centres of the
// Wannier functions. Ragged rows of the legacy arrays (2l+1 harmonics, the
// functions of one line) are stored at their upper bound.
class WannierProjectorsOwner {
 public:
  WannierProjectorsOwner(std::size_t kinds, std::size_t functions, std::size_t text)
    : kinds_(kinds), functions_(functions), text_(text),
      species_name_({kinds,text}), name_({kinds,text}),
      position_({kinds,4}), z_direction_({kinds,4}), x_direction_({kinds,4}),
      count_({kinds}), species_({kinds}), count_l_({kinds,OPENMX_WANNIER_ANGULAR}),
      select_({kinds,OPENMX_WANNIER_MAX_PROJECTORS}),
      hybridize_({kinds,OPENMX_WANNIER_MAX_PROJECTORS,OPENMX_WANNIER_MAX_PROJECTORS}),
      rotation_({kinds,OPENMX_WANNIER_ANGULAR,OPENMX_WANNIER_HARMONICS,OPENMX_WANNIER_HARMONICS}),
      guide_({3,functions}),
      species_name_rows_(species_name_.view()), name_rows_(name_.view()),
      position_rows_(position_.view()), z_direction_rows_(z_direction_.view()),
      x_direction_rows_(x_direction_.view()), count_l_rows_(count_l_.view()),
      select_rows_(select_.view()), hybridize_rows_(hybridize_.view()),
      rotation_rows_(rotation_.view()), guide_rows_(guide_.view()) {
    std::fill(select_.data(),select_.data()+select_.size(),-1);
  }
  WannierProjectorsOwner(const WannierProjectorsOwner&) = delete;
  WannierProjectorsOwner& operator=(const WannierProjectorsOwner&) = delete;

  OpenMXWannierProjectors views() noexcept {
    OpenMXWannierProjectors v{};
    v.kinds=kinds_;v.functions=functions_;v.text_capacity=text_;
    v.species_name=species_name_rows_.data();v.name=name_rows_.data();
    v.position=position_rows_.data();v.z_direction=z_direction_rows_.data();
    v.x_direction=x_direction_rows_.data();
    v.count=count_.data();v.species=species_.data();v.count_l=count_l_rows_.data();
    v.select=select_rows_.data();v.hybridize=hybridize_rows_.data();
    v.rotation=rotation_rows_.data();v.guide=guide_rows_.data();
    return v;
  }

 private:
  std::size_t kinds_, functions_, text_;
  Tensor<char,2> species_name_, name_;
  Tensor<double,2> position_, z_direction_, x_direction_;
  Tensor<int,1> count_, species_;
  Tensor<int,2> count_l_, select_;
  Tensor<double,3> hybridize_;
  Tensor<double,4> rotation_;
  Tensor<double,2> guide_;
  Rows2<char> species_name_rows_, name_rows_;
  Rows2<double> position_rows_, z_direction_rows_, x_direction_rows_;
  Rows2<int> count_l_rows_, select_rows_;
  Rows3<double> hybridize_rows_;
  Rows4<double> rotation_rows_;
  Rows2<double> guide_rows_;
};

} // namespace openmx::core::compat
