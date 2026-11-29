// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <direct.h>
#include <sys/stat.h>
/* Windows creates a directory with the parent's access control list. */
#define mkdir(path, mode) _mkdir(path)
