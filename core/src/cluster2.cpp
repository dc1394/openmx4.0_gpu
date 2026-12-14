#include <openmx_core_cluster2.h>
#include <algorithm>
#include <bit>
#include <climits>
#include <cstdio>
#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
template<class F>
int checked(char* error, size_t capacity, F action) noexcept {
  try {
    if (error && capacity) error[0]=0;
    action();
    return 1;
  } catch (const std::exception& ex) {
    if (error && capacity) std::snprintf(error, capacity, "%s", ex.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error, capacity, "Cluster2 callback failed");
  }
  return 0;
}

void require(bool valid, const char* reason) {
  if (!valid) throw std::invalid_argument(reason);
}

// Build column-compressed storage in O(order + entries). A stable counting
// pass preserves first occurrence within a column, including periodic images.
// Numerical summation still follows the original MPI packing order per pole.
void compress(OpenMXCluster2View& v) {
  const int n=v.shape.order, entries=v.shape.entries;
  const auto* order = v.permutation + size_t(v.depth)*n;
  std::fill_n(v.inverse,n,-1);
  for (int i=0; i<n; ++i) {
    const int j=order[i];
    require(j>=0 && j<n && v.inverse[j]<0,"invalid Cluster2 permutation");
    v.inverse[j]=i;
  }

  std::vector<int> next(n), by_column(entries), last(n,-1);
  for (int i=0; i<entries; ++i) {
    require(v.row[i]>=0 && v.row[i]<n && v.column[i]>=0 && v.column[i]<n,
            "invalid Cluster2 matrix coordinate");
    ++next[v.column[i]];
  }
  std::exclusive_scan(next.begin(),next.end(),next.begin(),0);
  for (int i=0; i<entries; ++i) by_column[next[v.column[i]]++]=i;

  int count=0, first=0;
  for (int col=0; col<n; ++col) {
    v.column_offsets[col]=count;
    for (; first<next[col]; ++first) {
      const int source=by_column[first], row=v.row[source];
      if (last[row]<v.column_offsets[col]) {
        last[row]=count;
        v.transpose[count]=col;  // temporary column of each unique slot
        v.rows[count++]=row;
      }
      v.slots[source]=last[row];
    }
  }
  v.column_offsets[n]=count;

  // Group the unique slots by row. For a symmetric pattern, the row and
  // column lengths agree. Lookup both directions without a dense n*n table.
  std::copy_n(v.column_offsets,n,next.begin());
  for (int j=0; j<count; ++j) {
    const int row=v.rows[j];
    require(next[row]<v.column_offsets[row+1],"asymmetric Cluster2 row counts");
    by_column[next[row]++]=j;
  }
  std::fill(last.begin(),last.end(),-1);
  for (int col=0; col<n; ++col) {
    const int begin=v.column_offsets[col], end=v.column_offsets[col+1];
    for (int j=begin; j<end; ++j) last[v.rows[j]]=j;
    for (int j=begin; j<end; ++j) {
      const int original=by_column[j];
      const int opposite=last[v.transpose[original]];
      require(opposite>=begin,"asymmetric Cluster2 matrix pattern");
      v.transpose[original]=opposite;
    }
  }
}
} // namespace

extern "C" int openmx_core_cluster2_partition(OpenMXCluster2View* view, int width,
    OpenMXCluster2Dissect dissect, void* arguments, char* error, size_t capacity) {
  return checked(error,capacity,[&] {
    require(view && view->shape.atoms>0 && view->shape.atoms<INT_MAX && width>0 &&
            view->depth>=0 && view->divisions>0 && dissect,"invalid Cluster2 partition");
    const size_t stride=size_t(view->shape.atoms)+1, levels=size_t(view->depth)+1;
    const size_t bounds=levels*view->divisions;
    std::vector<int> order(levels*stride), first_b(bounds), last_b(bounds), first_c(bounds), last_c(bounds);
    for (size_t l=0; l<levels; ++l) std::iota(order.data()+l*stride,order.data()+(l+1)*stride,0);
    std::vector<int> local(stride), orbital(stride), degree(stride);
    auto neighbors=std::make_unique_for_overwrite<int[]>(stride*width);
    auto cells=std::make_unique_for_overwrite<int[]>(stride*width);
    std::vector<double> coordinates(4*stride);
    std::vector<int> forward(4*stride), reverse(4*stride), minimum(stride), maximum(stride), tail(stride);
    OpenMXCluster2Partition tmp{int(stride),width,order.data(),first_b.data(),last_b.data(),
        first_c.data(),last_c.data(),local.data(),orbital.data(),degree.data(),neighbors.get(),cells.get(),
        coordinates.data(),forward.data(),reverse.data(),minimum.data(),maximum.data(),tail.data()};
    require(dissect(view,&tmp,arguments)==1,"Cluster2 nested dissection failed");
  });
}

extern "C" int openmx_core_cluster2_index(OpenMXCluster2View* view, char* error, size_t capacity) {
  return checked(error,capacity,[&] {
    require(view && view->shape.order>0 && view->shape.entries>0 && view->depth>=0 &&
            view->permutation && view->row && view->column && view->column_offsets &&
            view->inverse && view->slots && view->rows && view->transpose,"missing Cluster2 workspace");
    compress(*view);
  });
}

extern "C" int openmx_core_cluster2_run(OpenMXCluster2Shape shape, OpenMXCluster2Operation operation,
                                        void* arguments, char* error, size_t capacity) {
  return checked(error,capacity,[&] {
    const auto [atoms,n,entries,spins,poles,ranks]=shape;
    require(atoms>0 && atoms<INT_MAX && n>0 && n<INT_MAX && entries>0 && ranks>0 &&
            (spins==1 || spins==2) && poles>0 && poles<=INT_MAX/spins && operation,
            "invalid Cluster2 dimensions or callback");
    const int divisions=int(std::bit_floor(std::max(1u,unsigned(atoms)/20)));
    const int depth=std::bit_width(unsigned(divisions))-1;
    const size_t levels=depth+1, bounds=levels*divisions;
    std::vector<int> atom(size_t(atoms)+1), counts(ranks), offsets(ranks);
    std::vector<int> perm(levels*n), first_b(bounds), last_b(bounds), first_c(bounds), last_c(bounds);
    for (size_t l=0; l<levels; ++l) std::iota(perm.data()+l*n,perm.data()+(l+1)*n,0);
    auto h=std::make_unique_for_overwrite<double[]>(size_t(spins)*entries);
    auto s=std::make_unique_for_overwrite<double[]>(entries);
    std::vector<double> dm(size_t(spins)*entries), wrg(size_t(spins)*poles);
    auto row=std::make_unique_for_overwrite<int[]>(entries);
    auto column=std::make_unique_for_overwrite<int[]>(entries);
    auto slots=std::make_unique_for_overwrite<int[]>(entries);
    auto rows=std::make_unique_for_overwrite<int[]>(entries);
    auto transpose=std::make_unique_for_overwrite<int[]>(entries);
    std::vector<int> column_offsets(size_t(n)+1), inverse(n);
    OpenMXCluster2View view{shape,depth,divisions,atom.data(),counts.data(),offsets.data(),
        h.get(),s.get(),dm.data(),wrg.data(),perm.data(),first_b.data(),last_b.data(),
        first_c.data(),last_c.data(),row.get(),column.get(),column_offsets.data(),inverse.data(),
        slots.get(),rows.get(),transpose.get()};
    require(operation(&view,arguments)==1,"Cluster2 operation failed");
  });
}
