#pragma once
#include <cstdint>

namespace openmx::core::partition {
// Positive sizes, zero-based indices. The inverse matches floor division
// even when the longer intervals are scattered among the shorter ones.
constexpr int boundary(int i, int n, int p) noexcept {
  return int(std::int64_t(i) * n / p);
}
constexpr int owner(int index, int n, int p) noexcept {
  return int(((std::int64_t(index) + 1) * p - 1) / n);
}
}
