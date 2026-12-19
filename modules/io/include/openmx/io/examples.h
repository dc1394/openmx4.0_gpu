#ifndef OPENMX_IO_EXAMPLES_H
#define OPENMX_IO_EXAMPLES_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The driver supplies the calculation, including any MPI coordination.
   The input path is valid only during this call. Return 1 on success. */
typedef int (*OpenMXIoExampleRun)(void *user, const char *path, int generate);

int openmx_io_is_example_command(const char *command);

/* Visit the selected directory in filename order. Only the process owning
   the report calls this function. Return 1 after publishing the report or
   generating the references, 0 on any input, calculation or output error.
   A failed comparison leaves the previous report in place. */
int openmx_io_run_examples(const char *command, OpenMXIoExampleRun run, void *user,
    FILE *messages, char *error, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
