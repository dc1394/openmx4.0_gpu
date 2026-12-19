#pragma once

#include <cstdio>
#include <string>

namespace openmx::io::examples {
enum class Quantity { energy, cwf, wannier, transport, dielectric };

struct Example {
  std::string input, output, reference;
  Quantity quantity;
};

// Validate a completed calculation before updating references, or write
// its comparison to the private report and return the elapsed seconds.
void generate(const Example& example);
double compare(const Example& example, int index, std::FILE *report);
} // namespace openmx::io::examples
