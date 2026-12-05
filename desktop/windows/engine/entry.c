// SPDX-License-Identifier: GPL-3.0-or-later
#include <fcntl.h>
#include <io.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

int openmx_calculation_main(int argc, char **argv);

/* MS-MPI supplies PMI_RANK to each worker before main. The GUI reads each
   stream independently so a switch of rank cannot split a partially written
   line. The per-job directory and these relative names are private to it. */
static int open_rank_stream(const char *rank, const char *suffix, FILE *stream, DWORD standard) {
    char name[64];
    snprintf(name, sizeof name, ".openmx-console/%s.%s", rank, suffix);
    if (!freopen(name, "wb", stream)) return 0;
    return SetStdHandle(standard, (HANDLE)_get_osfhandle(_fileno(stream))) != 0;
}

int main(int argc, char **argv) {
    /* Several upstream binary results use fopen("w"/"r"); CR/LF translation
       or DOS EOF handling would corrupt their double and integer fields. */
    if (_set_fmode(_O_BINARY)) return EXIT_FAILURE;
    if (getenv("OMX_DESKTOP_RANK_LOGS")) {
        const char *rank = getenv("PMI_RANK");
        if (!rank || !*rank || strlen(rank)>10 || rank[strspn(rank,"0123456789")] ||
            !open_rank_stream(rank, "out", stdout, STD_OUTPUT_HANDLE) ||
            !open_rank_stream(rank, "err", stderr, STD_ERROR_HANDLE)) {
            /* stderr may already have been closed by a failed freopen. */
            const char error[] = "OpenMX: cannot open this MPI rank's calculation log.\n";
            DWORD written;
            WriteFile(GetStdHandle(STD_ERROR_HANDLE), error, sizeof(error)-1, &written, NULL);
            return EXIT_FAILURE;
        }
    }
    /* MinGW formatted output on an unbuffered stream can write one byte per
       request. OpenMX flushes at its SCF, force, timing and completion reports. */
    static char output_buffer[32768];
    if (setvbuf(stdout, output_buffer, _IOFBF, sizeof output_buffer)) return EXIT_FAILURE;
    return openmx_calculation_main(argc, argv);
}
