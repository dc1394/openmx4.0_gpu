#include <openmx/scf/difference_history.hpp>
#include <array>
#include <cstdio>

namespace {
void check(bool ok) {
  if (!ok) throw std::runtime_error("difference history mismatch");
}

template<class Error, class F>
void rejects(F run) {
  try { run(); } catch (const Error&) { return; }
  throw std::runtime_error("accepted invalid history");
}

template<class T>
void test() {
  using History = openmx::scf::DifferenceHistory<T>;
  using Row = std::array<double,4>;
  Row scratch{};
  History h(3,4);
  check(h.payload_bytes() == 4*sizeof(double) + 8*sizeof(T) + (sizeof(T)==4 ? 16 : 0));
  std::vector<Row> inputs;
  auto verify = [&] {
    std::size_t seen = 0;
    h.restore(scratch,[&](std::size_t age,std::span<const double> row) {
      check(seen++ == age);
      const auto& ref = inputs[inputs.size()-1-age];
      for (std::size_t i=0;i<ref.size();++i)
        check(age==0 ? row[i]==ref[i] : std::abs(row[i]-ref[i])<=8*std::numeric_limits<T>::epsilon());
    });
    check(h.size()==std::min<std::size_t>(3,inputs.size()) && h.size()==seen);
  };
  verify();
  for (int j=0;j<15;++j) {
    const int k=j/2;  // identical successive rows, then a nonzero difference
    inputs.push_back({std::sin(k),std::cos(k),k*1.e-18,4.});
    h.push(inputs.back());
    verify();
  }
  rejects<std::domain_error>([&]{ h.push(Row{1.,2.,3.,std::numeric_limits<double>::infinity()}); });
  rejects<std::domain_error>([&]{ h.push(Row{std::numeric_limits<double>::quiet_NaN()}); });
  rejects<std::invalid_argument>([&]{ h.push({}); });
  rejects<std::invalid_argument>([&]{ h.restore({},[](auto,auto){}); });
  verify();
  h.clear();
  inputs.clear();
  verify();
  const double top=std::numeric_limits<double>::max();
  inputs.push_back({0.,0.,top,0.});
  h.push(inputs[0]);
  rejects<std::overflow_error>([&]{ h.push(Row{1.,1.,-top,0.}); });
  verify();
  History one(1,4);
  one.push(Row{top});
  one.push(Row{-top});
  one.restore(scratch,[&](auto age,auto row){ check(!age && row[0]==-top); });
  check(one.size()==1);
  History empty_rank(3,0);
  empty_rank.push({});
  empty_rank.push({});
  int empty_count=0;
  empty_rank.restore({},[&](auto,auto row){ ++empty_count; check(row.empty()); });
  check(empty_count==2);
  rejects<std::invalid_argument>([]{ History bad(0,1); });
  rejects<std::length_error>([]{ History bad(std::numeric_limits<std::size_t>::max(),3); });
}
} // namespace

int main() {
  try {
    test<double>();
    test<float>();
  } catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
  }
  return 0;
}
