#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace openmx::scf {

// A single real-valued component of an experimental Pulay history. The
// current vector stays in double. Store older - newer just once per push,
// so a window shift never requantizes a previously stored difference.
template<class Storage>
class DifferenceHistory {
  static_assert(std::is_same_v<Storage, float> || std::is_same_v<Storage, double>);
  static constexpr bool normalized = std::is_same_v<Storage, float>;

 public:
  DifferenceHistory(std::size_t capacity, std::size_t points)
      : capacity_(capacity), points_(points) {
    if (capacity == 0) throw std::invalid_argument("empty history capacity");
    if (points > head_.max_size() || (points && capacity - 1 > differences_.max_size() / points))
      throw std::length_error("history dimensions overflow");
    head_.resize(points);
    differences_.resize((capacity - 1) * points);
    if constexpr (normalized) scale_.resize(capacity - 1);
  }

  void clear() noexcept { size_ = first_ = 0; }
  std::size_t size() const noexcept { return size_; }

  // Payload only. Excludes vector metadata, temporary reconstruction
  // space, the Gram matrix and other storage owned by the calculation.
  std::size_t payload_bytes() const noexcept {
    return (head_.size() + scale_.size()) * sizeof(double) + differences_.size() * sizeof(Storage);
  }

  void push(std::span<const double> current) {
    if (current.size() != points_) throw std::invalid_argument("history width mismatch");
    const bool diff = size_ && capacity_ > 1;
    double peak = 0.;
    for (std::size_t i = 0; i < points_; ++i) {
      if (!finite(current[i])) throw std::domain_error("nonfinite history value");
      if (diff) {
        const double d = head_[i] - current[i];
        if (!finite(d)) throw std::overflow_error("history difference overflow");
        if constexpr (normalized) peak = std::max(peak, std::abs(d));
      }
    }
    // Commit only after validation. A zero row needs no division by zero.
    if (diff) {
      first_ = first_ ? first_ - 1 : capacity_ - 2;
      if constexpr (normalized) scale_[first_] = peak ? peak : 1.;
      for (std::size_t i = 0; i < points_; ++i) {
        double d = head_[i] - current[i];
        if constexpr (normalized) d /= scale_[first_];
        differences_[first_ * points_ + i] = static_cast<Storage>(d);
      }
    }
    std::copy(current.begin(), current.end(), head_.begin());
    if (size_ < capacity_) ++size_;
  }

  // Visit newest first. Each view is valid only until the callback returns.
  template<class Visit>
  void restore(std::span<double> scratch, Visit visit) const {
    if (scratch.size() != points_) throw std::invalid_argument("history scratch width mismatch");
    if (size_ == 0) return;
    std::copy(head_.begin(), head_.end(), scratch.begin());
    std::size_t slot = first_;
    for (std::size_t age = 0; age < size_; ++age) {
      if (age) {
        for (std::size_t i = 0; i < points_; ++i) {
          double d = differences_[slot * points_ + i];
          if constexpr (normalized) d *= scale_[slot];
          scratch[i] += d;
          if (!finite(scratch[i])) throw std::overflow_error("history reconstruction overflow");
        }
        if (++slot == capacity_ - 1) slot = 0;
      }
      visit(age, std::span<const double>(scratch));
    }
  }

 private:
  static bool finite(double x) noexcept {
    static_assert(std::numeric_limits<double>::is_iec559);
    constexpr std::uint64_t exponent = 0x7ff0000000000000ULL;
    return (std::bit_cast<std::uint64_t>(x) & exponent) != exponent;
  }
  std::size_t capacity_, points_, size_ = 0, first_ = 0;
  std::vector<double> head_, scale_;
  std::vector<Storage> differences_;
};

}  // namespace openmx::scf
