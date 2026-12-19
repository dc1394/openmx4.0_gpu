#ifndef OPENMX_RECIPROCAL_MPI_H
#define OPENMX_RECIPROCAL_MPI_H
#include <mpi.h>
#include "openmx_core_reciprocal_archive.h"

/* The communicator variable must outlive the synchronous Fourier run. */
OpenMXReciprocalTeam OpenMX_ReciprocalTeam(MPI_Comm *comm, int host);
#endif
