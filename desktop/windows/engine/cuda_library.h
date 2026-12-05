// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <windows.h>
#include <stddef.h>
FARPROC openmx_windows_cuda_symbol(const char *name, char *error, size_t capacity);
int openmx_windows_gpu_count(void);
