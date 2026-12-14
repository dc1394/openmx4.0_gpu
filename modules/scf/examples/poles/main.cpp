#include <openmx/scf/poles.hpp>
#include <cmath>
#include <iostream>

// Analytic two-dimensional eigensystem for a one-pole example.
// See tests/test_lapack.cpp for arbitrary orders using LAPACK.
int solve_two(int n, double* a, double*, double* w, double*, void*)
{
  if (n != 2) return -1;
  w[0] = -0.5/std::sqrt(3.0);
  w[1] = -w[0];
  a[0] = a[2] = 1/std::sqrt(2.0);
  a[1] = 1/std::sqrt(6.0);
  a[3] = -a[1];
  return 0;
}

int main()
{
  const openmx::scf::PoleExpansion fraction(OPENMX_SCF_FERMI, 1, 0, solve_two);
  const auto& pole = fraction.density().front();
  std::cout << "First pole at i * " << pole.z.i << ", residue " << pole.residue.r << '\n';
  return std::abs(pole.residue.r + 1.5) < 1e-14 ? 0 : 1;
}
