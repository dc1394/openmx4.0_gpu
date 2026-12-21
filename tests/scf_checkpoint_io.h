/* Test-only rank-local snapshots. No addresses or cache handles on disk.
   Use trusted files from the same executable, input and placement only. */
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
typedef struct { FILE *file; int read; } ScfSnapshot;
static inline void scf_checkpoint_fail(const char *message)
{
    fprintf(stderr,"SCF checkpoint error: %s\n",message);
    MPI_Abort(MPI_COMM_WORLD,1);
    abort();
}
static inline void scf_transfer(ScfSnapshot *s, void *p, size_t bytes)
{
    if (bytes && (!p || (s->read ? fread(p,1,bytes,s->file) : fwrite(p,1,bytes,s->file))!=bytes))
        scf_checkpoint_fail("short transfer");
}
static inline void scf_same(ScfSnapshot *s, size_t expected)
{
    size_t actual=expected;
    scf_transfer(s,&actual,sizeof(actual));
    if (actual!=expected) scf_checkpoint_fail("layout, placement or precision mismatch");
}
void scf_checkpoint_band(ScfSnapshot *, OpenMXBandColState *);
