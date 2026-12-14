#include <openmx_core_spin_spiral.h>
#include <climits>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok,const char* message) {
  if(!ok)throw std::runtime_error(message);
}
void near(double value,double expected) {
  require(std::abs(value-expected)<1e-14,"incorrect k-point coordinate");
}
using Axis=std::vector<double>;
void check_grid(OpenMXCoreContext* c,int mode,double shift,const Axis& x,const Axis& y,const Axis& z) {
  char error[128]{};
  const OpenMXSpinSpiralMeshInput spec{mode,{int(x.size()),int(y.size()),int(z.size())},
                                    shift,0,{},nullptr};
  auto* view=openmx_core_prepare_spin_spiral(c,3,&spec,error,sizeof(error));
  require(view,error);
  const auto& mesh=view->mesh;
  OpenMXSpinSpiralMesh optical{};
  std::unique_ptr<OpenMXNoncollinearMesh,decltype(&openmx_noncollinear_mesh_destroy)> owner(
      openmx_noncollinear_mesh_create(&spec,&optical,error,sizeof(error)),openmx_noncollinear_mesh_destroy);
  require(bool(owner),error);
  require(optical.count==mesh.count && optical.total_weight==mesh.total_weight,
          "standalone optical mesh has incorrect weights");
  require(mesh.count==int(x.size()*y.size()*z.size()) && mesh.total_weight==mesh.count,
          "full noncollinear mesh was reduced");
  const Axis* axes[]={&x,&y,&z};
  for(int a=0;a<3;++a) {
    require(mesh.axes[a] && mesh.dimensions[a]==spec.dimensions[a],"invalid axis shape");
    for(int i=0;i<mesh.dimensions[a];++i)near(mesh.axes[a][i],(*axes[a])[i]);
  }
  int k=0;
  for(double a:x)for(double b:y)for(double d:z) {
    near(mesh.coordinates[0][k],a);
    near(mesh.coordinates[1][k],b);
    near(mesh.coordinates[2][k],d);
    for(int axis=0;axis<3;++axis) near(optical.coordinates[axis][k],mesh.coordinates[axis][k]);
    require(optical.weights[k]==1,"missing optical weight");
    require(mesh.weights[k++]==1,"non-unit weight on full mesh");
  }
}

void full_mesh(OpenMXCoreContext* c) {
  const Axis zero{0.0}, gamma2{0,0.5}, regular2{-0.25,0.25};
  const Axis gamma3{0,1.0/3,2.0/3}, regular3{-1.0/3,0,1.0/3};
  for(int mode:{1,3}) {
    const auto& two=mode==3 ? gamma2 : regular2;
    const auto& three=mode==3 ? gamma3 : regular3;
    check_grid(c,mode,0,two,zero,zero);
    check_grid(c,mode,0,zero,three,zero);
    check_grid(c,mode,0,zero,zero,three);
    check_grid(c,mode,0,three,three,three);
    check_grid(c,mode,0.125,zero,zero,zero);
  }
  check_grid(c,3,0.125,{0.125,0.625},{-0.125,5.0/24,13.0/24},{0.25,7.0/12,11.0/12});
  check_grid(c,1,0.125,{-0.125,0.375},{-11.0/24,-0.125,5.0/24},{-1.0/12,0.25,7.0/12});
}

void special_mesh(OpenMXCoreContext* c) {
  char error[128]{};
  double x[]={0,0.25,0.5},y[]={0,0.125,0.25},z[]={0,-0.125,-0.25};
  int weights[]={2,3,5};
  OpenMXSpinSpiralMeshInput spec{2,{9,3,1},0.125,3,{x,y,z},weights};
  auto* view=openmx_core_prepare_spin_spiral(c,2,&spec,error,sizeof(error));
  require(view,error);
  const auto& mesh=view->mesh;
  require(mesh.count==3 && mesh.total_weight==10,"incorrect special point count or weight");
  OpenMXSpinSpiralMesh optical{};
  std::unique_ptr<OpenMXNoncollinearMesh,decltype(&openmx_noncollinear_mesh_destroy)> owner(
      openmx_noncollinear_mesh_create(&spec,&optical,error,sizeof(error)),openmx_noncollinear_mesh_destroy);
  require(bool(owner),error);
  for(int k=0;k<3;++k) {
    require(!mesh.axes[k] && mesh.weights[k]==weights[k],"incorrect special point metadata");
    near(mesh.coordinates[0][k],x[k]);
    near(mesh.coordinates[1][k],y[k]);
    near(mesh.coordinates[2][k],z[k]);
  }
  x[1]=1;
  weights[1]=0;
  require(mesh.coordinates[0][1]==0.25 && mesh.weights[1]==3,"borrowed input retained");
  require(optical.count==3 && optical.total_weight==10 && optical.coordinates[0][1]==0.25 &&
          optical.weights[1]==3,"invalid special points for optics");
  auto reject=[&](OpenMXSpinSpiralMeshInput bad) {
    *error=0;
    require(!openmx_noncollinear_mesh_create(&bad,&optical,error,sizeof(error)) && *error,
            "invalid optical mesh accepted");
    require(optical.count==3 && optical.weights[1]==3,"failed creation damaged the optical mesh");
    *error=0;
    require(!openmx_core_prepare_spin_spiral(c,2,&bad,error,sizeof(error)) && *error,
            "invalid mesh accepted");
    require(mesh.count==3 && mesh.coordinates[0][1]==0.25 && mesh.weights[1]==3,
            "failed replacement destroyed the previous mesh");
  };
  reject(spec);
  weights[1]=3;
  z[1]=std::numeric_limits<double>::quiet_NaN();
  reject(spec);
  spec.special[2]=nullptr;
  reject(spec);
  reject({3,{1,1,0},0,0,{},nullptr});
  reject({1,{INT_MAX,2,2},0,0,{},nullptr});
  reject({4,{1,2,3},0,0,{},nullptr});
  reject({3,{1,1,1},std::numeric_limits<double>::infinity(),0,{},nullptr});
}
void states() {
  require(openmx_spin_spiral_states(1,1)==2 && openmx_spin_spiral_states(41,16)==82,
          "solver included spinor padding in the selected states");
  require(openmx_spin_spiral_states(300,300)==360 &&
          openmx_spin_spiral_states(300,299.9)==499 &&
          openmx_spin_spiral_states(300,309.5)==370,"changed empty-state rule");
  require(openmx_spin_spiral_states(3,std::numeric_limits<double>::max())==6,
          "state count was converted to int before clipping");
  require(!openmx_spin_spiral_states(0,0) && !openmx_spin_spiral_states(INT_MAX,1) &&
          !openmx_spin_spiral_states(8,-1) &&
          !openmx_spin_spiral_states(8,std::numeric_limits<double>::quiet_NaN()),
          "invalid spinor dimensions accepted");
}
}

int main() try {
  char error[128]{};
  std::unique_ptr<OpenMXCoreContext,decltype(&openmx_core_destroy)>
      c(openmx_core_create_host(error,sizeof(error)),openmx_core_destroy);
  require(bool(c),error);
  states();
  full_mesh(c.get());
  special_mesh(c.get());
  return 0;
} catch(const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
