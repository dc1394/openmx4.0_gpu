#include "openmx_core_olg.h"
#include "host_olg_kernels.hpp"
#include <climits>
#include <cstdint>

namespace {
// A rejected request must not write any part of the output.
bool valid_lists(const OpenMXOlgLists& lists, size_t count) {
  if(count>INT_MAX || lists.nc<0 || lists.cells<0 || lists.cpy<0 ||
     (lists.nc && (!lists.grid || !lists.cell))) return false;
  if(!count || !lists.nc) return true;
  if(!lists.cells || !lists.shifts || !lists.periodic) return false;
  const size_t side=2*size_t(lists.cpy)+1;
  if(side>PTRDIFF_MAX/sizeof(int)/side/side || size_t(lists.cells)>PTRDIFF_MAX/sizeof(int)/3) return false;
  return true;
}
bool valid_neighbours(const OpenMXOlgLists& l,const OpenMXOlgNeighbours& n,
                      size_t count,const int* map,size_t extent) {
  if(!valid_lists(l,count)) return false;
  for(size_t i=0;i<count;++i) {
    if(l.nc && (n.cell[i]<0 || n.cell[i]>=l.cells))return false;
    if(map) {
      const int g=n.grid[i];
      if(g<0 || size_t(g)>=extent || map[g]<-1 || map[g]>=l.nc)return false;
    }
  }
  return true;
}
}

extern "C" int openmx_core_olg_intersect(const OpenMXOlgLists* lists,const OpenMXOlgQuery* queries,
    size_t count,int* out,int mode) {
  const auto* kernels=openmx::core::host::openmx_host_olg_kernels(mode);
  if(!kernels || !lists)return 0;
  if(count && (!queries || !out))return 0;
  if(!valid_lists(*lists,count))return 0;
  if(lists->nc)for(size_t i=0;i<count;++i)
    if(queries[i].cell<0 || queries[i].cell>=lists->cells)return 0;
  kernels->intersect(*lists,queries,count,out);
  return 1;
}

extern "C" int openmx_core_olg_intersect_lists(const OpenMXOlgLists* lists,const OpenMXOlgNeighbours* neighbours,
    size_t count,int* out,int mode) {
  const auto* kernels=openmx::core::host::openmx_host_olg_kernels(mode);
  if(!kernels || !lists || !neighbours)return 0;
  if(count && (!neighbours->grid || !neighbours->cell || !out))return 0;
  if(!valid_neighbours(*lists,*neighbours,count,nullptr,0))return 0;
  kernels->intersect_lists(*lists,*neighbours,count,out);
  return 1;
}

namespace {
bool map_arguments(const OpenMXOlgLists* lists,const int* map,size_t extent) {
  if(!lists || !map || lists->nc<0 || (lists->nc>0 && !lists->grid))return false;
  for(int i=0;i<lists->nc;++i)if(lists->grid[i]<0 || size_t(lists->grid[i])>=extent)return false;
  return true;
}
}
extern "C" int openmx_core_olg_map_fill(const OpenMXOlgLists* lists,int* map,size_t extent,int mode) {
  if(!openmx::core::host::openmx_host_olg_kernels(mode) || !map_arguments(lists,map,extent))return 0;
  for(int i=lists->nc-1;i>=0;--i)map[lists->grid[i]]=i;  // descending: the leftmost entry wins
  return 1;
}
extern "C" int openmx_core_olg_map_reset(const OpenMXOlgLists* lists,int* map,size_t extent,int mode) {
  if(!openmx::core::host::openmx_host_olg_kernels(mode) || !map_arguments(lists,map,extent))return 0;
  for(int i=0;i<lists->nc;++i)map[lists->grid[i]]=-1;
  return 1;
}
extern "C" int openmx_core_olg_intersect_map(const OpenMXOlgLists* lists,const OpenMXOlgNeighbours* neighbours,
    const int* map,size_t extent,size_t count,int* out,int mode) {
  const auto* kernels=openmx::core::host::openmx_host_olg_kernels(mode);
  if(!kernels || !lists || !neighbours || !map)return 0;
  if(count && (!neighbours->grid || !neighbours->cell || !out))return 0;
  if(!valid_neighbours(*lists,*neighbours,count,map,extent))return 0;
  kernels->intersect_map(*lists,*neighbours,map,extent,count,out);
  return 1;
}

extern "C" int openmx_core_olg_pairs(const OpenMXOlgLists* lists,const OpenMXOlgNeighbours* neighbours,
    const int* map,size_t extent,size_t count,int* center_out,int* neighbour_out,size_t* found,int mode) {
  const auto* kernels=openmx::core::host::openmx_host_olg_kernels(mode);
  if(!kernels || !lists || !neighbours || !found)return 0;
  if(count && (!neighbours->grid || !neighbours->cell || !center_out || !neighbour_out))return 0;
  if(!valid_neighbours(*lists,*neighbours,count,map,extent))return 0;
  *found=kernels->pairs(*lists,*neighbours,map,extent,count,center_out,neighbour_out);
  return 1;
}
