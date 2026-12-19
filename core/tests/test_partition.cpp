#include <openmx_core_partition.h>
#include <array>
#include <climits>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void check_groups() {
  for (int ranks = 1; ranks <= 128; ++ranks) {
    for (int groups = 1; groups <= ranks; ++groups) {
      int covered = 0;
      for (int group = 0; group < groups; ++group) {
        const int first = ranks * group / groups;
        const int end = ranks * (group + 1) / groups;
        require(openmx_rank_group_root(ranks, groups, group) == first, "wrong atom owner");
        for (int rank = first; rank < end; ++rank) {
          const auto split = openmx_rank_group(ranks, groups, rank);
          require(split.index == group && split.root == first && split.size == end - first,
                  "wrong group for rank");
          ++covered;
        }
      }
      require(covered == ranks, "incomplete group coverage");
    }
  }
  const auto tail = openmx_rank_group(INT_MAX, INT_MAX - 1, INT_MAX - 1);
  require(tail.size == 2 && tail.index == INT_MAX - 2 && tail.root == INT_MAX - 2,
          "group bounds overflow");
  require(openmx_rank_group_root(INT_MAX, INT_MAX, INT_MAX - 1) == INT_MAX - 1,
          "owner overflow");
  require(!openmx_rank_group(3, 4, 0).size && !openmx_rank_group(4, 0, 0).size &&
          !openmx_rank_group(3, 1, -1).size && !openmx_rank_group(3, 1, 3).size &&
          openmx_rank_group_root(3, 4, 1) == -1 && openmx_rank_group_root(3, 2, 2) == -1 &&
          openmx_rank_group_root(3, 2, -1) == -1, "invalid group accepted");
}

void check_ranges() {
  std::array<int, 65> first{}, last{};
  for (int ranks = 1; ranks <= 64; ++ranks) {
    for (int rows : {0, 1, ranks - 1, ranks, ranks + 1, 696, 1000000000, INT_MAX}) {
      first[ranks] = last[ranks] = 99;
      require(openmx_eigenvector_ranges(rows, ranks, first.data(), last.data(), ranks),
              "valid row count rejected");
      int covered = 0;
      for (int r = 0; r < ranks; ++r) {
        if (r >= rows) {
          require(first[r] == 1 && last[r] == -2, "wrong idle rank sentinel");
          continue;
        }
        const auto end = rows < ranks ? r + 1 : std::int64_t(rows) * (r + 1) / ranks;
        require(first[r] == covered + 1 && last[r] == end, "invalid row interval");
        covered = last[r];
      }
      require(covered == rows && first[ranks] == 99 && last[ranks] == 99,
              "wrong output extent");
    }
  }
  const auto a = first, b = last;
  require(!openmx_eigenvector_ranges(4, 2, first.data(), last.data(), 1) &&
          !openmx_eigenvector_ranges(4, 0, first.data(), last.data(), 2) &&
          !openmx_eigenvector_ranges(-1, 2, first.data(), last.data(), 2) &&
          !openmx_eigenvector_ranges(4, 2, nullptr, last.data(), 2) &&
          !openmx_eigenvector_ranges(4, 2, first.data(), first.data(), 2) &&
          first == a && last == b, "failed request modified ranges");
}
}

int main() try {
  check_groups();
  check_ranges();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
