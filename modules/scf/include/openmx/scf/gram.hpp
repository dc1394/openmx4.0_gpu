#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace openmx::scf {

// Weighted residuals are columns within each spin. Column zero is scratch,
// column one is the current residual, followed by older residuals.
struct ResidualColumns {
  std::size_t slots, spins, points;
  std::span<const double> real, imaginary;
};

// A single history owns both the rank-local work buffers and the previously
// reduced matrix. Callers supply synchronous BLAS and reduction operations.
class ResidualGram {
public:
  template<class Product, class Sum>
  void compute(const ResidualColumns& r, int iteration, int active, bool fast,
               std::span<double> matrix, Product product, Sum sum)
  {
    const bool previous = valid_;
    valid_ = false;
    constexpr auto limit = std::numeric_limits<int>::max();
    if (r.slots < 3 || r.slots > limit / r.slots || r.spins < 1 || r.spins > 3 ||
        r.points > limit || active < 1 || std::size_t(active) > r.slots - 2 || iteration < 1 ||
        r.real.size() / r.slots / r.spins < r.points ||
        r.imaginary.size() / r.slots / r.spins < r.points ||
        matrix.size() / r.slots < r.slots)
      throw std::invalid_argument("invalid reciprocal DIIS Gram dimensions");

    const bool row = fast && previous && last_ == iteration - 1 &&
                     (active == used_ || active == used_ + 1) &&
                     r.slots == slots_ && r.spins == spins_ && r.points == points_;
    const auto n = std::size_t(active);
    const auto size = r.slots * r.slots;
    const auto blocks = fast ? 3u : 2u;
    if (size > work_.max_size() / blocks)
      throw std::length_error("reciprocal DIIS Gram workspace overflow");
    if (work_.size() < blocks * size) work_.resize(blocks * size);

    auto* local = work_.data();
    auto* reduced = local + size;
    auto* cache = reduced + size;
    const auto cols = n + 1;
    const auto count = row ? cols : cols * cols;
    std::fill_n(local, count, 0.0);
    // Empty MPI partitions must join the collective without passing a zero
    // leading dimension to BLAS. Preserve the real/imaginary accumulation order.
    if (r.points) {
      for (std::size_t s = 0; s < r.spins; ++s) {
        const auto offset = s * r.slots * r.points;
        product(row, int(r.points), int(cols), r.real.data() + offset, local);
        product(row, int(r.points), int(cols), r.imaginary.data() + offset, local);
      }
    }
    sum(local, reduced, int(count));

    // Output is a padded row-major matrix. Older pairs already contain the
    // MPI sum. In the incremental case only the first row and column are new.
    for (std::size_t i = 0; i < n; ++i) {
      auto* out = matrix.data() + i * r.slots;
      if (!row) {
        std::copy_n(reduced + (i + 1) * cols + 1, n, out);
      } else if (i == 0) {
        std::copy_n(reduced + 1, n, out);
      } else {
        out[0] = reduced[i + 1];
        std::copy_n(cache + (i - 1) * r.slots, n - 1, out + 1);
      }
    }
    if (fast) {
      for (std::size_t i = 0; i < n; ++i)
        std::copy_n(matrix.data() + i * r.slots, n, cache + i * r.slots);
      slots_ = r.slots;
      spins_ = r.spins;
      points_ = r.points;
      last_ = iteration;
      used_ = active;
      valid_ = true;
    }
  }

private:
  std::vector<double> work_;
  std::size_t slots_{}, spins_{}, points_{};
  int last_{}, used_{};
  bool valid_{};
};

}  // namespace openmx::scf
