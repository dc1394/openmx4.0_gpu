/**********************************************************************
  Get_OneD_HS_Col.c:

     Get_OneD_HS_Col.c is a subroutine to pack Hamiltonian or overlap blocks
     in communicator, local atom, neighbor, row and column order.

  Log of Get_OneD_HS_Col.c:

     29/Jan/2007  Released by T.Ozaki

***********************************************************************/

#include "openmx_common.h"
#include "openmx_hamiltonian_pack.h"
#include "openmx_core_partition.h"
#include <stdio.h>
#include <stdlib.h>

static void packing_failure(MPI_Comm comm, int rank, const char *message)
{
  fprintf(stderr, "Get_OneD_HS_Col (rank %d): %s\n", rank, message);
  MPI_Abort(comm, EXIT_FAILURE);
  abort();
}

static int gather_hs(MPI_Comm comm, const OpenMXHamiltonianPacking *input,
                     int set_flag, double ****matrix, double *packed, int *first_orbital,
                     int *order, int *counts, int *starts, int *atom_starts)
{
  int rank, ranks;
  MPI_Comm_size(comm, &ranks);
  MPI_Comm_rank(comm, &rank);
  const int local_size = OpenMX_HS_LocalSize(input);
  if (local_size < 0 || !counts || !starts || !atom_starts || !order || !first_orbital)
    packing_failure(comm, rank, "invalid topology, workspace or local matrix size");

  /* Both the atom order and the first orbital of each atom are one-based.
     Reuse the caller's counts before filling it with the matrix sizes. */
  const int local_atoms = input->local_atom_count;
  if (MPI_Allgather(&local_atoms, 1, MPI_INT, counts, 1, MPI_INT, comm) != MPI_SUCCESS ||
      openmx_packed_offsets(ranks, counts, 1, atom_starts) != input->atom_count)
    packing_failure(comm, rank, "inconsistent atom counts");
  const int *atoms = local_atoms ? input->local_to_global + 1 : &local_atoms;
  if (MPI_Allgatherv(atoms, local_atoms, MPI_INT, order, counts, atom_starts, MPI_INT, comm) != MPI_SUCCESS)
    packing_failure(comm, rank, "cannot gather atom order");

  for (int a = 1; a <= input->atom_count; ++a)
    first_orbital[a] = input->orbitals[input->species[a]];
  if (openmx_packed_offsets(input->atom_count, first_orbital+1, 1, first_orbital+1) < 0)
    packing_failure(comm, rank, "invalid orbital count");

  if (MPI_Allgather(&local_size, 1, MPI_INT, counts, 1, MPI_INT, comm) != MPI_SUCCESS)
    packing_failure(comm, rank, "cannot gather segment sizes");
  const int total = openmx_packed_offsets(ranks, counts, 0, starts);
  if (total < 0) packing_failure(comm, rank, "packed matrix exceeds MPI count range");
  if (!set_flag || !total) return total;

  /* Ranks own disjoint consecutive segments. Gather the original bits,
     including signed zero, without clearing or summing a replicated buffer. */
  if (!packed || !OpenMX_HS_PackLocal(input, matrix, packed + starts[rank], local_size,
                                     SET_HAMILTONIAN_PACK_ORDER_COL))
    packing_failure(comm, rank, "invalid local matrix segment");
  if (MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, packed, counts, starts, MPI_DOUBLE, comm) != MPI_SUCCESS)
    packing_failure(comm, rank, "cannot gather packed matrix");
  return total;
}

int Get_OneD_HS_Col(int set_flag, double ****RH, double *H1, int *MP,
                    int *order_GA, int *My_NZeros, int *is1, int *is2)
{
  const OpenMXHamiltonianPacking input = {
    .atom_count = atomnum, .local_atom_count = Matomnum, .local_to_global = M2G,
    .species = WhatSpecies, .orbitals = Spe_Total_CNO, .neighbor_count = FNAN, .neighbors = natn
  };
  return gather_hs(mpi_comm_level1, &input, set_flag, RH, H1, MP, order_GA, My_NZeros, is1, is2);
}
