#include <openmx/core/grid_hamiltonian.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
void require(bool ok,const char* message) {
  if(!ok)throw std::runtime_error(message);
}

template<class T>
auto upload(const Kokkos::DefaultExecutionSpace& exec,const std::vector<T>& data) {
  Kokkos::View<T*> view(Kokkos::view_alloc(exec,Kokkos::WithoutInitializing,"packed input"),data.size());
  Kokkos::View<const T*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged> host(data.data(),data.size());
  Kokkos::deep_copy(exec,view,host);
  return view;
}

void run(int spins) {
  constexpr int extent=7;
  const std::vector<OpenMXGridPairShape> pairs{{2,3,15},{1,6,0},{7,4,91}};
  std::vector<size_t> pa{0},pb{0},pw{0};
  for(auto p:pairs) {
    pa.push_back(pa.back()+p.points*p.n0);
    pb.push_back(pb.back()+p.points*p.n1);
    pw.push_back(pw.back()+p.points*spins);
  }
  auto samples=[](size_t length,double x) {
    std::vector<double> v(length);
    for(size_t i=0;i<length;++i)v[i]=std::sin(double(i)+x);
    return v;
  };
  const auto a=samples(pa.back(),.1),b=samples(pb.back(),.4),w=samples(pw.back(),.7);
  std::vector<double> reference(pairs.size()*spins*extent*extent,-1.0);
  OpenMXGridHamiltonianBatch task{pairs.size(),spins,extent,.155,pairs.data(),
      pa.data(),pb.data(),pw.data(),a.data(),b.data(),w.data(),reference.data()};
  ++pb.back();
  require(!openmx_core_grid_hamiltonian_batch(&task,OPENMX_GRID_SCALAR),"bad final offset accepted");
  require(std::all_of(reference.begin(),reference.end(),[](double v){return v==-1.;}),"partial publication");
  --pb.back();
  require(openmx_core_grid_hamiltonian_batch(&task,OPENMX_GRID_SCALAR),"scalar batch failed");
  Kokkos::DefaultExecutionSpace exec;
  const auto shapes=upload(exec,pairs);
  const auto da=upload(exec,a),db=upload(exec,b),dw=upload(exec,w);
  const auto oa=upload(exec,pa),ob=upload(exec,pb),ow=upload(exec,pw);
  Kokkos::View<double*> out("result",reference.size());
  Kokkos::deep_copy(exec,out,-1.);
  task={pairs.size(),spins,extent,task.volume,shapes.data(),oa.data(),ob.data(),ow.data(),
        da.data(),db.data(),dw.data(),out.data()};
  openmx::core::submit_grid_hamiltonian(exec,task);
  auto result=Kokkos::create_mirror(out);
  Kokkos::deep_copy(exec,result,out);
  exec.fence();
  for(size_t i=0;i<reference.size();++i)
    require(std::abs(reference[i]-result(i))<=1.e-13,"packed quadrature or zero padding mismatch");
  task.count=SIZE_MAX;
  try {openmx::core::submit_grid_hamiltonian(exec,task);}
  catch(const std::length_error&) {return;}
  throw std::runtime_error("oversize device task accepted");
}
}
int main() {
  Kokkos::ScopeGuard runtime(Kokkos::InitializationSettings().set_disable_warnings(true));
  for(int spins:{1,2,4})run(spins);
  std::cout<<Kokkos::DefaultExecutionSpace::name()<<" packed Hamiltonian PASS\n";
}
