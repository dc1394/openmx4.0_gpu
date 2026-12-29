// Test bridge for replaying strided rank-local snapshots in a Python driver.
#include <openmx/scf/difference_history.hpp>

namespace {
template<class T>
std::size_t replay(std::size_t count, std::size_t points, std::size_t stride,
                   const double* input, double* output) {
  openmx::scf::DifferenceHistory<T> history(count,points);
  for (std::size_t j=count;j;--j) history.push({input+(j-1)*stride,points});
  std::vector<double> scratch(points);
  history.restore(scratch,[&](std::size_t age,std::span<const double> row) {
    std::copy(row.begin(),row.end(),output+age*points);
  });
  return history.payload_bytes();
}
} // namespace

extern "C" std::size_t scf_test_history_replay(int bits,std::size_t count,
    std::size_t points,std::size_t stride,const double* input,double* output) {
  constexpr auto limit=std::numeric_limits<std::ptrdiff_t>::max()/sizeof(double);
  if (!input || !output || !points || !count || stride<points || count>limit/stride)
    return 0;
  try {
    if (bits==64) return replay<double>(count,points,stride,input,output);
    if (bits==32) return replay<float>(count,points,stride,input,output);
  } catch (...) { return 0; }
  return 0;
}
