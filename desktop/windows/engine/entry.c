// SPDX-License-Identifier: GPL-3.0-or-later
#include <fcntl.h>
#include <stdlib.h>
#include <stdio.h>
int openmx_calculation_main(int argc, char **argv);
int main(int argc, char **argv) {
    /* Several upstream binary results use fopen("w"/"r"); CR/LF translation
       or DOS EOF handling would corrupt their double and integer fields. */
    if (_set_fmode(_O_BINARY)) return EXIT_FAILURE;
    setvbuf(stdout, NULL, _IONBF, 0);
    return openmx_calculation_main(argc, argv);
}
