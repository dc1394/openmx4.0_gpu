// Modified recursive bisection from OpenMX Set_Allocate_Atom2CPU (T. Ozaki).
#include "atom_partition.hpp"
#include "openmx_core_partition.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace openmx::core {
namespace {
using Input = OpenMXAtomPartitionInput;
struct Projection {
  const double *xyz;
  double value;
  int atom, order;
};

void weights(const Input& in, const OpenMXAtomPartition *previous, double *work)
{
  if (in.use_times) {
    if (!previous || previous->atoms != in.atoms || previous->ranks != in.ranks ||
        previous->rank != in.rank || (in.ranks > 1 && !in.reduce_times))
      throw std::invalid_argument("missing or inconsistent previous atom partition");

    // A halo can accumulate time on several ranks. Only its owner contributes.
    for (int i = 1; i <= previous->local; ++i) {
      const int atom = previous->local_to_global[i];
      const double seconds = previous->elapsed[atom];
      if (std::isfinite(seconds) && seconds > 0) work[atom] = seconds;
    }
    if (in.ranks > 1 && !in.reduce_times(in.data,work+1,in.atoms))
      throw std::runtime_error("atom timing reduction failed");
  }
  if (in.rank != 0) return;
  const double longest = *std::max_element(work+1,work+1+in.atoms);
  // Elapsed times may all be zero with coarse timers or an empty measurement.
  for (int i = 1; i <= in.atoms; ++i)
    work[i] = longest > 0 ? work[i]/longest : 1.0 + 1.0e-6*std::cos(double(i));
}

void project(const Input& in, std::span<Projection> atoms, const double *weight)
{
  // Retain the native normalization by atom count, including for timed splits.
  std::array<double,3> center{};
  for (auto& a : atoms)
    for (int i = 0; i < 3; ++i) center[i] += a.xyz[i]*weight[a.atom];
  for (auto& x : center) x /= double(atoms.size());

  double moment[9]{}, axis[3]{};
  for (auto& a : atoms) {
    const double w = weight[a.atom];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        moment[3*i+j] += w*(a.xyz[i]-center[i])*(a.xyz[j]-center[j]);
  }
  // Deliberately split degenerate principal moments, with one-based indices.
  for (int i = 1; i <= 3; ++i)
    for (int j = 1; j <= 3; ++j) {
      auto& m = moment[3*(i-1)+j-1];
      m = m - 1.0e-7*std::cos(double(i*j)) + 1.0e-7*std::sin(double(i+j));
      if (!std::isfinite(m)) throw std::overflow_error("non-finite atom moment");
    }
  if (!in.principal_axis(in.data,moment,axis))
    throw std::runtime_error("atom partition eigensolver failed");

  int order = 0;
  for (auto& a : atoms) {
    a.value = axis[0]*(a.xyz[0]-center[0]) + axis[1]*(a.xyz[1]-center[1])
            + axis[2]*(a.xyz[2]-center[2]);
    if (!std::isfinite(a.value)) throw std::runtime_error("non-finite atom projection");
    a.order = order++;
  }
  // Stable ties without allocating a second sort buffer.
  std::sort(atoms.begin(),atoms.end(),[](const Projection& a, const Projection& b) {
    return a.value == b.value ? a.order < b.order : a.value < b.value;
  });
}

void split(const Input& in, std::span<Projection> atoms, int start, int ranks,
           const double *weight, int *owners)
{
  if (ranks == 1) {
    const int owner = in.group_roots && in.atoms <= in.ranks
        ? openmx_rank_group_root(in.ranks,in.atoms,start) : start;
    for (auto& a : atoms) owners[a.atom] = owner;
    return;
  }
  project(in,atoms,weight);
  const int right = ranks/2, left = ranks-right;
  double sum = 0;
  for (auto& a : atoms) sum += weight[a.atom];
  const bool equal = sum == 0;
  const double target = (equal ? double(atoms.size()) : sum)*left/ranks;
  double running = 0, best = std::numeric_limits<double>::infinity();
  int cut = left;
  for (int k = 0; k < int(atoms.size()); ++k) {
    running += equal ? 1.0 : weight[atoms[k].atom];
    const double diff = std::abs(target-running);
    if (diff < best) {
      best = diff;
      cut = k+1;
    }
  }
  // Each descendant rank needs at least one atom. Preserve the native
  // fallback to 'left' even if the right child is the one that is too small.
  if (cut < left || int(atoms.size())-cut < right) cut = left;
  split(in,atoms.first(cut),start,left,weight,owners);
  split(in,atoms.subspan(cut),start+left,right,weight,owners);
}

void assign(const Input& in, const double *weight, int *owners)
{
  const int active = std::min(in.atoms,in.ranks);
  if (active == 1) {
    std::fill_n(owners+1,in.atoms,0);
    return;
  }
  if (!in.position || !in.principal_axis)
    throw std::invalid_argument("missing atom partition geometry or eigensolver");
  std::vector<Projection> atoms;
  atoms.reserve(in.atoms);
  for (int i = 1; i <= in.atoms; ++i) {
    const auto *xyz = in.position(in.data,i);
    if (!xyz || !std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]))
      throw std::invalid_argument("missing or non-finite atom coordinates");
    atoms.push_back({xyz,0,i,0});
  }
  split(in,atoms,0,active,weight,owners);
}
}  // namespace

AtomDistribution::AtomDistribution(const Input& in, const OpenMXAtomPartition *previous)
{
  if (in.atoms < 1 || in.atoms > INT_MAX-2 || in.rank < 0 || in.rank >= in.ranks ||
      (in.ranks > 1 && !in.broadcast) || (in.use_times != 0 && in.use_times != 1) ||
      (in.group_roots != 0 && in.group_roots != 1))
    throw std::invalid_argument("invalid atom partition parameters");
  elapsed_.resize(in.atoms+1);
  owners_.resize(in.atoms+1);
  weights(in,previous,elapsed_.data());
  if (in.rank == 0) assign(in,elapsed_.data(),owners_.data());
  if (in.ranks > 1 && !in.broadcast(in.data,owners_.data()+1,in.atoms))
    throw std::runtime_error("atom owner broadcast failed");

  std::vector<int> counts(in.ranks);
  for (int i = 1; i <= in.atoms; ++i) {
    const int owner = owners_[i];
    if (owner < 0 || owner >= in.ranks)
      throw std::invalid_argument("atom owner outside communicator");
    ++counts[owner];
  }
  // HNL and VNA force exchanges rely on ascending global atom numbers.
  const int local = counts[in.rank];
  local_.resize(local+2);
  for (int i = 1, k = 0; i <= in.atoms; ++i)
    if (owners_[i] == in.rank) local_[++k] = i;

  if (in.rank == 0 && in.report) {
    std::vector<double> total(in.ranks);
    for (int i = 1; i <= in.atoms; ++i) total[owners_[i]] += elapsed_[i];
    in.report(in.data,in.ranks,counts.data(),total.data());
  }
  std::fill(elapsed_.begin(),elapsed_.end(),0.0);
  view_ = {in.atoms,in.ranks,in.rank,local,*std::max_element(counts.begin(),counts.end()),
           owners_.data(),local_.data(),elapsed_.data()};
}
}  // namespace openmx::core
