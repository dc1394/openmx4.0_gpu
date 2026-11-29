// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <time.h>
struct tms { clock_t tms_utime, tms_stime, tms_cutime, tms_cstime; };
clock_t openmx_windows_times(struct tms *);
#define times openmx_windows_times
