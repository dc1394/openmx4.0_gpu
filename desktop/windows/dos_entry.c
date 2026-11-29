/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <stdlib.h>
#endif
int openmx_dos_main(int argc, char **argv);
int main(int argc, char **argv) {
#ifdef _WIN32
  /* DosMain opens its binary .Dos.vec with "r". Prevent CR/LF translation. */
  _set_fmode(_O_BINARY);
  /* Its basename parser recognizes forward slashes on every platform. */
  for (int i = 1; i < argc; ++i)
    for (char *p = argv[i]; *p; ++p)
      if (*p == '\\')
        *p = '/';
#endif
  if (argc != 3) {
    fprintf(stderr, "Usage: OpenMXDos file.Dos.val file.Dos.vec\n");
    return 2;
  }
  return openmx_dos_main(argc, argv);
}
