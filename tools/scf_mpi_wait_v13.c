/* Optional PMPI observer for the balanced DNA pilot. Build separately
   with the same mpicc as the tested program. Never linked to OpenMX.
   Times are inclusive blocking call times, not network idle estimates.
   File output follows PMPI_Finalize; avoid per-call I/O and extra barriers. */
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>

enum { WAIT, BARRIER, RECEIVE, GROUPS };
typedef struct { _Atomic uint64_t calls, ns; } Timer;
static Timer timers[GROUPS];
static _Thread_local unsigned depth;

static uint64_t stamp(clockid_t clock)
{
  struct timespec t;
  return clock_gettime(clock,&t) ? 0 : (uint64_t)t.tv_sec*1000000000u+t.tv_nsec;
}

#define OBSERVE(category, call) do {                                          \
    uint64_t start=depth++ ? 0 : stamp(CLOCK_MONOTONIC);                      \
    int code=(call);                                                          \
    if (--depth==0 && start) {                                                \
      uint64_t end=stamp(CLOCK_MONOTONIC);                                    \
      if (end>=start) {                                                       \
        atomic_fetch_add_explicit(&timers[category].ns,end-start,memory_order_relaxed); \
        atomic_fetch_add_explicit(&timers[category].calls,1,memory_order_relaxed);      \
      }                                                                       \
    }                                                                         \
    return code;                                                              \
  } while (0)

int MPI_Wait(MPI_Request *r, MPI_Status *s)
{ OBSERVE(WAIT,PMPI_Wait(r,s)); }
int MPI_Waitany(int n, MPI_Request *r, int *i, MPI_Status *s)
{ OBSERVE(WAIT,PMPI_Waitany(n,r,i,s)); }
int MPI_Waitall(int n, MPI_Request *r, MPI_Status *s)
{ OBSERVE(WAIT,PMPI_Waitall(n,r,s)); }
int MPI_Waitsome(int n, MPI_Request *r, int *m, int *i, MPI_Status *s)
{ OBSERVE(WAIT,PMPI_Waitsome(n,r,m,i,s)); }
int MPI_Barrier(MPI_Comm c)
{ OBSERVE(BARRIER,PMPI_Barrier(c)); }
int MPI_Recv(void *p, int n, MPI_Datatype t, int rank, int tag, MPI_Comm c, MPI_Status *s)
{ OBSERVE(RECEIVE,PMPI_Recv(p,n,t,rank,tag,c,s)); }

int MPI_Finalize(void)
{
  int rank=-1;
  PMPI_Comm_rank(MPI_COMM_WORLD,&rank);
  uint64_t end=stamp(CLOCK_REALTIME);
  int code=PMPI_Finalize();
  char name[80];
  snprintf(name,sizeof name,"mpi-wait.%d",rank);
  FILE *out=fopen(name,"wx");
  if (out) {
    fprintf(out,"%d %" PRIu64,rank,end);
    for (int j=0;j<GROUPS;++j)
      fprintf(out," %" PRIu64 " %" PRIu64,atomic_load(&timers[j].calls),atomic_load(&timers[j].ns));
    fputc('\n',out);
    if (!fclose(out)) return code;
  }
  fprintf(stderr,"rank %d could not save the DNA PMPI profile\n",rank);
  return code==MPI_SUCCESS ? MPI_ERR_OTHER : code;
}
