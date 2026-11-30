// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <direct.h>
#include <sys/stat.h>
/* Windows creates a directory with the parent's access control list. */
#define mkdir(path, mode) _mkdir(path)
#include <stdlib.h>
/* Only used for jitter in the GPU memory retry paths of the legacy host
   sources; neither SCF nor MD initialization draws from this function. */
#define drand48() ((double)rand() / ((double)RAND_MAX + 1.0))

void openmx_windows_save_boundary(const char *input, const char *system);
