#pragma once

#include <openmx/scf/adaptive.h>

namespace openmx::scf {
// A positive lower limit is the common feasible interval [lower, nominal]
// of the orbital groups. Grid mixers use the unconstrained entry point.
OpenMXScfPrediction predict(OpenMXAdaptiveScf*, int history, int rows, const double* coefficients,
                            double nominal, int keep_nominal, const double* sums, double lower);
}
