// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
enum OpenMXWindowsForceOperation { OMX_GRID_TRACE, OMX_VNA_PROJECTOR, OMX_ION_PAIRS, OMX_NEUTRAL_POINTS };
/* Plain C ABI. Offsets are in doubles. Each input plane is contiguous. */
typedef struct {
    int op, rows, cols, spins, points, terms, fp32, derivative;
    unsigned long long offset[12];
    double separation, charge, origin_a, origin_b;
} OpenMXForceTask;
