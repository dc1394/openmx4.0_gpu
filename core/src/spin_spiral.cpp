#include "spin_spiral.hpp"
#include "partition.hpp"
#include "calculation_context.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <exception>
#include <memory>
#include <utility>

using openmx::core::partition::boundary;
using openmx::core::partition::owner;

extern "C" OpenMXSpinSpiralPlan openmx_spin_spiral_plan(int points,int ranks,int rank,
    int iteration,int force_refresh,int* roots,size_t capacity)
{
  if(points<=0 || rank<0 || rank>=ranks || !roots || capacity<size_t(points))return {};
  if(points<=ranks) {
    for(int k=0;k<points;++k)roots[k]=boundary(k,ranks,points);
    return {owner(rank,ranks,points),1,1,iteration==1 || force_refresh!=0};
  }
  for(int k=0;k<points;++k)roots[k]=owner(k,points,ranks);
  const int first=boundary(rank,points,ranks);
  return {first,boundary(rank+1,points,ranks)-first,0,1};
}

extern "C" int openmx_spin_spiral_group(int points,int ranks,int target,
    int* members,size_t capacity)
{
  if(points<=0 || points>ranks || target<0 || target>=ranks ||
     !members || capacity<size_t(points))return 0;
  members[0]=target;
  int k=owner(target,ranks,points);
  for(int i=1;i<points;++i) {
    if(++k==points)k=0;
    const int start=boundary(k,ranks,points);
    const int width=boundary(k+1,ranks,points)-start;
    members[i]=start+target%width;
  }
  return 1;
}

extern "C" int openmx_spin_spiral_states(int n,double electrons)
{
  if(n<=0 || n>(INT_MAX-2)/2 || !std::isfinite(electrons) || electrons<0)return 0;
  // Clamp before converting to int. The two padded entries are not states.
  if(electrons>=2*n)return 2*n;
  const double empty=0.2*electrons;
  const double requested=electrons+(empty<60.0 ? 200.0 : std::trunc(empty));
  return requested>=2*n ? 2*n : int(requested);
}

namespace {
size_t mesh_size(const OpenMXSpinSpiralMeshInput& mesh, openmx::core::KPointMesh::Reduction reduction) {
  const bool reduced = reduction == openmx::core::KPointMesh::Reduction::inversion;
  if (reduced && mesh.mode != 1)
    throw std::invalid_argument("inversion reduction requires the shifted regular mesh");
  if(mesh.mode==2) {
    if(mesh.special_count<=0 || !mesh.weights || !mesh.special[0] ||
       !mesh.special[1] || !mesh.special[2])
      throw std::invalid_argument("missing noncollinear special points");
    return size_t(mesh.special_count);
  }
  if((mesh.mode!=1 && mesh.mode!=3) || !std::isfinite(mesh.shift))
    throw std::invalid_argument("invalid noncollinear mesh mode or shift");
  int count=1;
  for(int length:mesh.dimensions) {
    if(length<=0 || count>INT_MAX/length)
      throw std::length_error("invalid noncollinear mesh extent");
    count*=length;
  }
  return reduced ? (size_t(count)+1)/2 : size_t(count);
}
}

openmx::core::KPointMesh::KPointMesh(const OpenMXSpinSpiralMeshInput& mesh, Reduction reduction)
    : points_({3,mesh_size(mesh,reduction)}),weights_(points_.extent(1))
{
  auto& grid=view_;
  const size_t count=points_.extent(1);
  grid.count=int(count);
  grid.weights=weights_.data();
  for(int axis=0;axis<3;++axis)grid.coordinates[axis]=points_.data()+axis*count;
  if(mesh.mode==2) {
    for(size_t i=0;i<count;++i) {
      if(mesh.weights[i]<=0)throw std::invalid_argument("invalid noncollinear weight");
      weights_[i]=mesh.weights[i];
      grid.total_weight+=weights_[i];
      for(int axis=0;axis<3;++axis) {
        const double value=mesh.special[axis][i];
        if(!std::isfinite(value))throw std::invalid_argument("invalid noncollinear coordinate");
        points_.data()[axis*count+i]=value;
      }
    }
    return;
  }

  // The last axis varies fastest in both band solvers.
  const double shift[3]={mesh.shift,-mesh.shift,2*mesh.shift};
  for(int axis=0;axis<3;++axis) {
    const int length=mesh.dimensions[axis];
    grid.dimensions[axis]=length;
    auto& coordinates=axes_[axis];
    coordinates.resize(length);
    for(int i=0;i<length;++i) {
      const double position=mesh.mode==3 ? double(i)/length : -0.5+(2.0*i+1)/(2.0*length);
      coordinates[i]=length==1 ? 0.0 : position+shift[axis];
    }
    grid.axes[axis]=coordinates.data();
  }
  // The old inversion map (i,j,k) -> (nx-1-i,ny-1-j,nz-1-k)
  // pairs flat index p with total-1-p. Each representative lies in the
  // first half, with a single central point for odd total size.
  const size_t total = size_t(grid.dimensions[0])*grid.dimensions[1]*grid.dimensions[2];
  const bool reduced = reduction == Reduction::inversion;
  for (size_t point=0; point<count; ++point) {
    const size_t ij = point/grid.dimensions[2];
    points_.data()[point] = axes_[0][ij/grid.dimensions[1]];
    points_.data()[count+point] = axes_[1][ij%grid.dimensions[1]];
    points_.data()[2*count+point] = axes_[2][point%grid.dimensions[2]];
    weights_[point] = reduced && point != total-1-point ? 2 : 1;
  }
  grid.total_weight=double(total);
}

struct OpenMXNoncollinearMesh {
  explicit OpenMXNoncollinearMesh(const OpenMXSpinSpiralMeshInput& input) : mesh(input) {}
  openmx::core::KPointMesh mesh;
};

extern "C" OpenMXNoncollinearMesh* openmx_noncollinear_mesh_create(
    const OpenMXSpinSpiralMeshInput* input,OpenMXSpinSpiralMesh* view,char* error,size_t capacity)
{
  try {
    if(!input || !view)throw std::invalid_argument("missing mesh input or view");
    auto owner=std::make_unique<OpenMXNoncollinearMesh>(*input);
    *view=owner->mesh.view();
    if(error && capacity)*error='\0';
    return owner.release();
  } catch(const std::exception& e) {
    if(error && capacity)std::snprintf(error,capacity,"noncollinear mesh: %s",e.what());
  } catch(...) {
    if(error && capacity)std::snprintf(error,capacity,"cannot allocate noncollinear mesh");
  }
  return nullptr;
}

extern "C" void openmx_noncollinear_mesh_destroy(OpenMXNoncollinearMesh* mesh)
{
  delete mesh;
}

namespace openmx::core {
SpinSpiralOverlap::SpinSpiralOverlap(int n, bool report_memory,const OpenMXSpinSpiralMeshInput& mesh)
    : mesh_(mesh),
      matrices_({2,size_t(n)+1,size_t(n)+1}),
      eigenvalues_({2,size_t(n)+1}),rows_(2*(size_t(n)+1))
{
  const size_t pitch=matrices_.extent(2);
  for(size_t row=0;row<rows_.size();++row)
    rows_[row]=matrices_.data()+row*pitch;
  view_={n,report_memory,eigenvalues_.data(),eigenvalues_.data()+pitch,
         rows_[0],rows_[pitch],rows_.data(),rows_.data()+pitch,mesh_.view()};
}
}

extern "C" OpenMXSpinSpiralOverlap* openmx_core_prepare_spin_spiral(
    OpenMXCoreContext* context,int n,const OpenMXSpinSpiralMeshInput* mesh,char* error,size_t capacity)
{
  // The band solver also uses one-based spinor arrays of length 2*n+2.
  if(!context || !mesh || n<=0 || n>(INT_MAX-2)/2) {
    if(error && capacity)std::snprintf(error,capacity,"invalid spin-spiral context, mesh or orbital count");
    return nullptr;
  }
  try {
    auto next=std::make_unique<openmx::core::SpinSpiralOverlap>(n,!context->spin_spiral_used,*mesh);
    context->spin_spiral=std::move(next);
    context->spin_spiral_used=true;
    if(error && capacity)*error='\0';
    return context->spin_spiral->view();
  } catch(const std::exception& e) {
    if(error && capacity)std::snprintf(error,capacity,"spin-spiral overlap: %s",e.what());
  } catch(...) {
    if(error && capacity)std::snprintf(error,capacity,"cannot allocate spin-spiral overlap");
  }
  return nullptr;
}

extern "C" void openmx_core_release_spin_spiral(OpenMXCoreContext* context)
{
  if(context)context->spin_spiral.reset();
}
