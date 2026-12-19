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

void check_offsets() {
  std::array<int,5> widths{0,3,0,2,0}, starts{};
  require(openmx_packed_offsets(5,widths.data(),0,starts.data()) == 5 &&
          starts == std::array<int,5>{0,0,3,3,5}, "zero-based displacements");
  require(openmx_packed_offsets(5,widths.data(),1,widths.data()) == 5 &&
          widths == std::array<int,5>{1,1,4,4,6}, "in-place one-based starts");
  widths = {0,INT_MAX-1,0,1,0};
  require(openmx_packed_offsets(5,widths.data(),0,starts.data()) == INT_MAX &&
          starts.back() == INT_MAX, "packed int limit");
  const auto old = widths;
  require(openmx_packed_offsets(5,widths.data(),1,widths.data()) == -1 && widths == old,
          "offset overflow changed input");
  const auto saved = starts;
  widths.back() = 1;
  require(openmx_packed_offsets(5,widths.data(),0,starts.data()) == -1, "sum overflow");
  widths.back() = -1;
  require(openmx_packed_offsets(5,widths.data(),0,starts.data()) == -1 &&
          openmx_packed_offsets(-1,widths.data(),0,starts.data()) == -1 &&
          openmx_packed_offsets(1,nullptr,0,starts.data()) == -1 &&
          openmx_packed_offsets(1,widths.data(),0,nullptr) == -1 &&
          openmx_packed_offsets(1,widths.data(),2,starts.data()) == -1 &&
          openmx_packed_offsets(0,nullptr,1,nullptr) == 0 && starts == saved,
          "invalid offset input");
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

void check_layouts() {
  std::array<int, 131> sizes{}, ids{}, counts{}, roots{};
  for (int ranks = 1; ranks <= 128; ++ranks) {
    for (int groups = 1; groups <= ranks + 2; ++groups) {
      sizes[ranks] = ids[ranks] = counts[groups] = roots[groups] = -1;
      require(openmx_contiguous_rank_layout(ranks, groups, sizes.data(), ids.data(),
                                            counts.data(), roots.data()), "contiguous layout");
      const bool shared = groups > ranks;
      for (int g = 0; g < groups; ++g) {
        const int start = shared ? 0 : ranks * g / groups;
        const int end = shared ? ranks : ranks * (g + 1) / groups;
        require(roots[g] == start && counts[g] == end - start, "contiguous group metadata");
        for (int r = start; r < end; ++r)
          require(ids[r] == (shared ? 0 : g) && sizes[r] == end - start, "contiguous rank metadata");
      }
      if (!shared) {
        require(openmx_cyclic_rank_layout(ranks, groups, ids.data(), counts.data()), "cyclic layout");
        for (int r = 0; r < ranks; ++r) require(ids[r] == r % groups, "cyclic rank index");
        for (int g = 0; g < groups; ++g)
          require(counts[g] == ranks / groups + (g < ranks % groups), "cyclic group size");
      }
      require(sizes[ranks] == -1 && ids[ranks] == -1 && counts[groups] == -1 && roots[groups] == -1,
              "layout wrote past the requested extent");
    }
  }
  const auto a = sizes, b = ids, c = counts, d = roots;
  require(!openmx_contiguous_rank_layout(0, 2, sizes.data(), ids.data(), counts.data(), roots.data()) &&
          !openmx_contiguous_rank_layout(3, 0, sizes.data(), ids.data(), counts.data(), roots.data()) &&
          !openmx_contiguous_rank_layout(3, 1, sizes.data(), ids.data(), counts.data(), nullptr) &&
          !openmx_cyclic_rank_layout(2, 3, ids.data(), counts.data()) &&
          !openmx_cyclic_rank_layout(2, 0, ids.data(), counts.data()) &&
          !openmx_cyclic_rank_layout(2, 1, nullptr, counts.data()) &&
          sizes == a && ids == b && counts == c && roots == d, "invalid rank layout");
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
  check_offsets();
  check_groups();
  check_layouts();
  check_ranges();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
