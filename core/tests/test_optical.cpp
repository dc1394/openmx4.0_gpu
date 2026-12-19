#include <openmx_core_optical.h>
#include <openmx_core_solver_workspace.h>
#include <limits>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Z = std::complex<double>;
constexpr dcomplex pad{13.,-209.};

void require(bool ok, const char *reason)
{
  if (!ok) throw std::runtime_error(reason);
}

void compare(dcomplex z, Z ref)
{
  require(std::abs(Z(z.r,z.i) - ref) < 1e-12, "spinor matrix element");
}

void spinor(int n, bool parallel)
{
  const int m = 2*n, stride = m+1;
  std::vector<double> x((n+1)*(n+1), 77.);
  std::vector<dcomplex> h(stride*stride,pad), work(h);
  OpenMXOpticalSpinor buffers{n,x.data(),x.size(),h.data(),h.size(),work.data(),work.size()};

  // Build the full spin blocks independently. Indices are zero
  // based here; H is deliberately complex and nonsymmetric.
  std::vector<double> full(m*m);
  std::vector<Z> orig(m*m);
  for (int i=0; i<n; ++i) {
    for (int j=0; j<n; ++j) {
      const double z = (2*i-3*j+1)/16.;
      x[(j+1)*(n+1)+i+1] = z;
      for (int s=0; s<2; ++s) full[(i+s*n)*m+2*j+s] = z;
    }
  }
  for (int i=0; i<m; ++i) {
    for (int j=0; j<m; ++j) {
      const Z z(5*i+j,-7*j+i);
      orig[i*m+j] = z;
      h[(i+1)*stride+j+1] = {z.real(),z.imag()};
    }
  }
  const auto run = [&](auto kernel, int count) {
    const int workers = parallel ? 4 : 1;
    std::array<int,4> failed{};
    auto apply = [&](int worker) {
      for (int j=worker+1; j<=count; j+=workers)
        if (!kernel(&buffers,j)) failed[worker] = 1;
    };
    if (parallel) {
      std::vector<std::thread> threads;
      for (int i=0; i<workers; ++i) threads.emplace_back(apply,i);
      for (auto &t: threads) t.join();
    } else apply(0);
    for (const int flag: failed) require(!flag,"valid spinor row rejected");
  };
  run(openmx_optical_spinor_right,n);
  run(openmx_optical_spinor_left,n);
  for (int i=0; i<m; ++i) {
    for (int j=0; j<m; ++j) {
      Z z{};
      for (int a=0; a<m; ++a)
        for (int b=0; b<m; ++b)
          z += full[a*m+i] * orig[a*m+b] * full[b*m+j];
      compare(h[(j+1)*stride+i+1],z);
    }
  }
  for (int i=1; i<=n; ++i)
    for (int j=1; j<i; ++j) std::swap(x[i*(n+1)+j],x[j*(n+1)+i]);
  run(openmx_optical_spinor_back,m);
  for (int state=0; state<m; ++state) {
    for (int i=0; i<m; ++i) {
      Z z{};
      for (int j=0; j<m; ++j) {
        const auto v = h[(state+1)*stride+j+1];
        z += full[i*m+j]*Z(v.r,v.i);
      }
      compare(work[(state+1)*stride+i+1],z);
    }
  }
  for (const auto *v : {&h,&work}) {
    for (int i=0; i<stride; ++i) {
      compare((*v)[i],Z(pad.r,pad.i));
      compare((*v)[i*stride],Z(pad.r,pad.i));
    }
  }
}

void transitions()
{
  // The last two empty states are degenerate. Both belong to the
  // response, including when the separation equals the energy window.
  const double levels[] = {-5.,-1.,2.,2.,9.};
  require(openmx_optical_active_states(levels,5,0.,50.,3.) == 4,"degenerate edge");
  require(openmx_optical_active_states(levels,3,0.,50.,3.) == 3,"final transition");
  require(openmx_optical_active_states(levels,5,0.,50.,2.999) == 0,"outside window");
  require(openmx_optical_active_states(levels,5,0.,0.,100.) == 0,"equal occupations");
  require(openmx_optical_active_states(nullptr,0,0.,1.,0.) == 0,"empty spectrum");
  require(openmx_optical_active_states(nullptr,1,0.,1.,0.) == -1 &&
          openmx_optical_active_states(levels,-1,0.,1.,0.) == -1 &&
          openmx_optical_active_states(levels,1,NAN,1.,0.) == -1,"invalid spectrum");
  const double bad[] = {1.,INFINITY};
  require(openmx_optical_active_states(bad,2,0.,1.,0.) == -1,"infinite eigenvalue");

  // Explicit all-pairs control, including a permuted spectrum.
  std::array<double,8> energies{-4.,-2.,-2.,-0.25,0.25,0.25,1.,5.};
  for (int trial=0; trial<18; ++trial) {
    for (double beta: {0.5,7.5,100.0}) {
      const auto f = [beta](double e) {
        const double x = (e-0.25)*beta;
        if (x < -30.0) return 1.;
        if (x > 30.0) return 0.;
        return 1./(1.+std::exp(x));
      };
      for (int step=0; step<37; ++step) {
        const double cutoff = step*0.25;
        int count=0;
        for (int j=1; j<8; ++j)
          for (int i=0; i<j; ++i)
            if (std::abs(energies[i]-energies[j]) <= cutoff && f(energies[i]) != f(energies[j]))
              count = j+1;
        require(openmx_optical_active_states(energies.data(),8,0.25,beta,cutoff) == count,
                "state count differs from all pairs");
      }
    }
    std::next_permutation(energies.begin(),energies.end());
  }
}

void partitions()
{
  for (int states: {0,1,2,3,18,46341,65536,INT_MAX}) {
    for (int ranks: {1,2,3,4,8,18,257}) {
      const uint64_t pairs = uint64_t(states)*states;
      uint64_t next=0;
      for (int rank=0; rank<ranks; ++rank) {
        OpenMXOpticalPairs block{};
        require(openmx_optical_pairs(states,rank,ranks,&block) && block.states == states &&
                block.first == next && block.end-block.first ==
                pairs/ranks + (uint64_t(rank) < pairs%ranks),"pair partition");
        next = block.end;
      }
      require(next == pairs,"incomplete transition coverage");
    }
  }
  OpenMXOpticalPairs block{1,2,3};
  require(!openmx_optical_pairs(-1,0,1,&block) && !openmx_optical_pairs(1,-1,1,&block) &&
          !openmx_optical_pairs(1,1,1,&block) && !openmx_optical_pairs(1,0,0,&block) &&
          !openmx_optical_pairs(1,0,1,nullptr) &&
          block.first==1 && block.end==2 && block.states==3,"invalid pair partition");
}

struct Transition {
  double gap, weight, energy;
  bool diagonal;
};
constexpr Transition cases[] = {
    {0.0,0.0,0.0007,true}, {0.0,0.0,0.0007,false},
    {4.0e-7,-0.9,0.07,false}, {-1.0e-6,0.3,-0.01,false},
    {0.2,-0.2,0.0,false}, {-0.09,0.6,0.01,false}, {0.05,0.0,0.0,false}
};
constexpr double beta = 1500;
constexpr double p[2][6] = {{0.11,0.2,0.23,-0.15,0.26,0.16},{-0.26,0.08,0.07,0.11,-0.2,0.31}};

Z reference(int s, int i, int j, double omega, double width, int kind)
{
  const Z pi(p[s][i],p[s][3+i]), pj(p[s][j],p[s][3+j]);
  Z sum{};
  for (const auto &t : cases) {
    const double e = std::exp(std::min(100.,t.energy*beta));
    const double derivative = -beta*e/((1+e)*(1+e));
    const double shifted = t.gap+omega;
    const bool close = std::abs(t.gap) < 1.e-6;
    const double factor = close ?
      (t.diagonal ? -derivative : derivative)/(omega*omega+width*width) :
      t.weight/(t.gap*(shifted*shifted+width*width));
    const Z z = pi*std::conj(pj)*Z(width,shifted);
    sum += kind ? factor/(close ? omega : t.gap)*Z(0.,-1.)*z : factor*z;
  }
  return sum;
}

void near(dcomplex z, Z expected)
{
  require(std::abs(Z(z.r,z.i)-expected) < 2.e-12*std::max(1.,std::abs(expected)),
          "incorrect optical response");
}

int response_test(OpenMXSolverInvocation *owner, void *, double *result)
{
  char error[128]{};
  OpenMXOpticalResponse r{};
  for (int mode : {0,1,3}) {
    for (int points : {1,2,63,64,65,131}) {
      require(openmx_optical_response_init(owner,mode,points,0.45,0.02,&r,error,sizeof(error)),error);
      const int channels = mode == 0 ? 1 : 2;
      const auto stride = std::size_t(std::max(2,points)+1);
      require(r.channels == channels && r.points == points && r.stride == stride &&
              r.size == 18*channels*stride && r.step == 0.45/points && r.width == 0.02,
              "invalid optical shape");
      const auto add = [&](int channel) {
        for (const auto &t : cases)
          if (!openmx_optical_add(&r,channel,p[channel],t.gap,t.weight,t.energy,beta,t.diagonal))
            return false;
        return true;
      };
      if (channels == 2) {
        bool ok = false;
        std::thread worker([&] { ok=add(1); });
        const bool main_ok = add(0);
        worker.join();
        require(ok && main_ok,"parallel channels");
      } else require(add(0),"optical addition");

      require(!openmx_optical_scale(&r,0.,1.) && !openmx_optical_scale(&r,1.,-1.),
              "invalid units");
      require(openmx_optical_scale(&r,23.,4.) && openmx_optical_extrapolate(&r),
              "optical scale/dc");
      for (int kind=0; kind<2; ++kind) {
        const double scale = 4599847.9907856912/(23.*4.)/(kind ? 366044.28814557 : 1.);
        for (int s=0; s<channels; ++s) {
          for (int ij=0; ij<9; ++ij) {
            const auto *row = r.values+((kind*channels+s)*9+ij)*stride;
            const auto ref = [&](int k) {
              return reference(s,ij/3,ij%3,k*0.45/points,0.02,kind)*scale;
            };
            for (std::size_t k=1; k<stride; ++k) near(row[k],ref(k));
            near(row[0],2.*ref(1)-ref(2));
          }
        }
      }
      // A second calculation on the same owner starts from zero.
      require(openmx_optical_response_init(owner,mode,points,0.45,0.02,&r,error,sizeof(error)),error);
      for (std::size_t i=0; i<r.size; ++i) compare(r.values[i],{});
    }
  }
  const auto *original = r.values;
  const auto reject = [&](int mode, int points, double range, double width) {
    require(!openmx_optical_response_init(owner,mode,points,range,width,&r,error,sizeof(error)) &&
            error[0] && r.values == original,"invalid optical grid accepted");
  };
  reject(2,12,0.2,0.1);
  reject(1,0,0.2,0.1);
  reject(3,1,-1.,0.1);
  reject(0,2,0.2,0.);
  reject(0,3,0.2,std::numeric_limits<double>::infinity());
  reject(1,1,std::numeric_limits<double>::quiet_NaN(),0.5);
  const auto accepted = [&](int channel) {
    return openmx_optical_add(&r,channel,p[0],0.1,1.0,0.02,beta,0);
  };
  require(!accepted(-1) && !accepted(r.channels),"invalid optical channel");
  require(!openmx_optical_write(&r,1.,nullptr,"test",nullptr,0) &&
          !openmx_optical_write(&r,1.,"","",error,sizeof(error)) &&
          !openmx_optical_write(&r,0.,"","test",error,sizeof(error)),
          "invalid optical output accepted");
  --r.size;
  require(!accepted(0) && !openmx_optical_scale(&r,1.,1.) && !openmx_optical_extrapolate(&r) &&
          !openmx_optical_write(&r,1.,"","test",error,sizeof(error)),
          "short optical view");
  *result = 1.;
  return 1;
}

void responses()
{
  double result = 0;
  char error[256]{};
  require(openmx_core_solver_run(1,response_test,nullptr,&result,error,sizeof(error)),error);
  require(result == 1.,"optical invocation");
}

void block_offsets()
{
  int first[6]{}, last[6]{};
  const int ranks[] = {3,2,3,0};
  const int starts[] = {0,2,3,5,7};
  int pairs[] = {2,3,4,5,0,1,7};
  require(openmx_optical_block_offsets(6,4,7,ranks,starts,pairs,first,last)==22,
          "invalid total number of orbital pairs");
  const int expected[] = {12,14,8,17,22,0,1};
  const int lo[] = {1,1,9,13,1,1}, hi[] = {8,0,12,22,0,0};
  require(std::equal(pairs,pairs+7,expected) && std::equal(first,first+6,lo) &&
          std::equal(last,last+6,hi),"invalid rank or block order");
  require(openmx_optical_block_offsets(1,0,0,nullptr,starts,nullptr,first,last)==0 &&
          first[0]>last[0],"empty topology");

  const int bad[] = {0,2,1,4,7};
  require(openmx_optical_block_offsets(3,4,7,ranks,starts,pairs,first,last)<0 &&
          openmx_optical_block_offsets(4,4,7,ranks,bad,pairs,first,last)<0 &&
          openmx_optical_block_offsets(4,4,6,ranks,starts,pairs,first,last)<0,
          "invalid topology accepted");
  int huge[] = {INT_MAX,1};
  require(openmx_optical_block_offsets(5,1,2,ranks,starts,huge,first,last)<0 &&
          huge[0]==INT_MAX && huge[1]==1,"pair count overflow");
  huge[1] = 0;
  require(openmx_optical_block_offsets(5,1,2,ranks,starts,huge,first,last)==INT_MAX &&
          first[3]==1 && last[3]==INT_MAX && first[4]>last[4],"last empty rank");
}

void gradient_block()
{
  constexpr int rows=3, columns=7, stride=11, points=4, samples=5;
  constexpr double volume=0.037;
  float gradient[points][3][rows]{}, right[points][stride]{}, halo[samples][stride]{};
  const int left_index[samples]={1,2,3,1,0};
  int right_index[samples]={3,2,0,3,1};
  for (int p=0; p<points; ++p) {
    for (int d=0; d<3; ++d)
      for (int i=0; i<rows; ++i)
        gradient[p][d][i] = float((1+p*9-d*4+i)*0.13);
    for (int j=0; j<stride; ++j) right[p][j] = float((j-4*p)*0.31);
  }
  for (int p=0; p<samples; ++p)
    std::copy_n(right[right_index[p]],stride,halo[p]);
  constexpr int count=3*rows*columns;
  std::array<double,count+1> output;
  OpenMXOpticalGradientBlock b{rows,columns,samples,points,points,stride,left_index,right_index,
      &gradient[0][0][0],&right[0][0],output.data(),count,volume};
  const auto check = [&] {
    output.fill(-17.0);
    require(openmx_optical_gradient_block(&b),"optical gradient block");
    for (int i=0; i<rows; ++i) {
      for (int j=0; j<columns; ++j) {
        for (int d=0; d<3; ++d) {
          double sum=0.0;
          for (int p=0; p<samples; ++p)
            sum += double(gradient[left_index[p]][d][i])*right[right_index[p]][j];
          require(output[(i*3+d)*columns+j] == sum*volume,"gradient integration");
        }
      }
    }
    require(output.back()==-17.0,"gradient overrun");
  };
  check();
  right_index[4]=points;
  output.fill(2.0);
  require(!openmx_optical_gradient_block(&b) && output[0]==2.0,"invalid right grid index");
  right_index[4]=1;
  b.right_index=nullptr;
  require(!openmx_optical_gradient_block(&b),"truncated halo");
  b.right_points=samples;
  b.orbitals=&halo[0][0];
  check();
  double delta[points][3]{};
  for (int p=0; p<points; ++p)
    for (int d=0; d<3; ++d) delta[p][d] = (3*p-5*d)*0.7623921393;
  OpenMXOpticalPositionGrid positions{&delta[0][0],3*points,&right[0][0],stride};
  auto position = b;
  require(!openmx_optical_position_block(&position,&positions),"mixed optical grid inputs");
  position.gradient=nullptr;
  output.fill(-17.);
  for (bool local : {false,true}) {
    if (local) {
      position.right_index=right_index;
      position.right_points=points;
      position.orbitals=&right[0][0];
    }
    require(openmx_optical_position_block(&position,&positions),"position integral");
    for (int i=0; i<rows; ++i) {
      for (int d=0; d<3; ++d) {
        for (int j=0; j<columns; ++j) {
          double sum=0.;
          for (int p=0; p<samples; ++p) {
            const int q=left_index[p];
            sum += delta[q][d]*right[q][i]*right[right_index[p]][j];
          }
          require(std::abs(output[(i*3+d)*columns+j]-sum*volume)<1.e-13,
                  "position integration lost precision");
        }
      }
    }
    require(output.back()==-17.,"position overrun");
  }
  --positions.displacement_size;
  output.fill(-17.);
  require(!openmx_optical_position_block(&position,&positions) && output.front()==-17.,
          "truncated displacements");
  ++positions.displacement_size;
  positions.stride=rows-1;
  require(!openmx_optical_position_block(&position,&positions),"short position stride");
  b.left_points=points-1;
  require(!openmx_optical_gradient_block(&b),"invalid left grid index");
  b.left_points=points;
  --b.result_size;
  require(!openmx_optical_gradient_block(&b),"short gradient output");
  ++b.result_size;
  b.samples=0;
  b.gradient=b.orbitals=nullptr;
  b.left_index=nullptr;
  require(openmx_optical_gradient_block(&b) &&
          std::all_of(output.begin(),output.end()-1,[](double x){return x==0.0;}) &&
          output.back()==-17.0,"empty gradient overlap");
  output.fill(-12.);
  require(openmx_optical_position_block(&b,nullptr) && output.front()==0. && output[count-1]==0. &&
          output.back()==-12.,"empty position overlap");
}

void errors()
{
  double x[4]{};
  dcomplex h[9]{pad}, work[9]{pad};
  h[4] = work[4] = pad;
  OpenMXOpticalSpinor b{1,x,4,h,9,work,9};
  const auto reject = [&](OpenMXOpticalSpinor bad) {
    require(!openmx_optical_spinor_right(&bad,1) && !openmx_optical_spinor_left(&bad,1) &&
            !openmx_optical_spinor_back(&bad,1),"bad input accepted");
    compare(h[4],Z(pad.r,pad.i));
    compare(work[4],Z(pad.r,pad.i));
  };
  require(!openmx_optical_spinor_right(nullptr,1) && !openmx_optical_spinor_right(&b,0) &&
          !openmx_optical_spinor_left(&b,2) && !openmx_optical_spinor_back(&b,3),"invalid row");
  auto bad=b; bad.orbitals=INT_MAX; reject(bad);
  bad=b; bad.transform_size--; reject(bad);
  bad=b; bad.matrix_size--; reject(bad);
  bad=b; bad.work_size--; reject(bad);
  bad=b; bad.work=h; reject(bad);
  bad=b; bad.transform=nullptr; reject(bad);
}
} // namespace

int main()
{
  try {
    transitions();
    responses();
    block_offsets();
    gradient_block();
    partitions();
    errors();
    for (const int n: {1,2,5,8}) {
      spinor(n,false);
      spinor(n,true);
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
