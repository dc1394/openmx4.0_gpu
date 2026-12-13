#ifndef OPENMX_MPI_BYTES_H
#define OPENMX_MPI_BYTES_H

#include <limits.h>
#include <stddef.h>
#include <mpi.h>

static inline int OpenMX_BcastBytes(void *buffer, size_t bytes, int root, MPI_Comm comm)
{
    unsigned char *p = (unsigned char *)buffer;
    while (bytes > (size_t)INT_MAX) {
        int rc = MPI_Bcast(p, INT_MAX, MPI_BYTE, root, comm);
        if (rc != MPI_SUCCESS) return rc;
        p += INT_MAX;
        bytes -= INT_MAX;
    }
    return MPI_Bcast(p, (int)bytes, MPI_BYTE, root, comm);
}

#endif
