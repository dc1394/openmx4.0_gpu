/* Link the same MPI adapter and C++ archive implementation as the application.
   Species counts, restart contents and collective sizes are checked independently. */
#include "openmx_reciprocal_mpi.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  OpenMXReciprocalTeam native;
  OpenMXReciprocalRows rows;
  int kind, calls, reductions, packets, fail, first, count, shift;
  size_t sent;
} Trial;

static double value(int kind,size_t row,int col)
{
  return kind*100000000.0+row*1000000.0+col+.125;
}

static int generate(void *user,int species,char *error,size_t capacity)
{
  Trial *t=user;
  assert(species==t->first+t->calls && t->calls<t->count);
  ++t->calls;
  if (t->fail && species==2) {
    snprintf(error,capacity,"test generation failure");
    return 0;
  }
  const size_t *begin=t->rows.species_offsets;
  for (size_t i=begin[species];i<begin[species+1];++i) {
    const OpenMXReciprocalRow row=t->rows.row[i];
    for (int j=0;j<row.count;++j) row.values[j]=value(t->kind,i,j)+t->shift;
  }
  return 1;
}

static int minimum(void *user,int *ready)
{
  Trial *t=user;
  ++t->reductions;
  return t->native.minimum(t->native.user,ready);
}

static int exchange(void *user,double *packet,const int *counts,const int *offsets)
{
  Trial *t=user;
  int length=0;
  for (int r=0;r<t->native.ranks;++r) {
    assert(counts[r]>=0 && offsets[r]==length);
    length+=counts[r];
  }
  assert(length>0 && (size_t)length<=4*1024*1024/sizeof(double));
  const int me=t->native.rank;
  const size_t width=t->rows.row[0].count;
  const size_t lo=width*t->rows.species_offsets[t->first];
  const size_t hi=width*t->rows.species_offsets[t->first+t->count];
  for (int k=0;k<length;++k) {
    const size_t pos=t->sent+k;
    const int local=k>=offsets[me] && k<offsets[me]+counts[me];
    assert(local==(lo<=pos && pos<hi));
    if (local) assert(packet[k]==value(t->kind,pos/width,pos%width)+t->shift);
  }
  ++t->packets;
  t->sent+=length;
  return t->native.allgather(t->native.user,packet,counts,offsets);
}

static void set_rows(OpenMXReciprocalRows rows,double x)
{
  for (size_t i=0;i<rows.rows;++i)
    for (int j=0;j<rows.row[i].count;++j) rows.row[i].values[j]=x;
}

static void test(MPI_Comm comm,OpenMXCoreContext *core,OpenMXReciprocalArchiveInput in,
                 const char *directory,int large)
{
  int rank,peers;
  MPI_Comm_rank(comm,&rank);
  MPI_Comm_size(comm,&peers);
  char error[256],path[4096],temporary[4100];
  const char *suffix[]={"ftpao","ftnlp","ftPEvna","ftCvna","ftProPAO"};
  const char *name=large ? "wide" : "tables";
  int bytes=snprintf(path,sizeof(path),"%s%s_rst/%s.%s",directory,name,name,suffix[in.kind]);
  assert(bytes>300 && bytes<(int)sizeof(path));
  snprintf(temporary,sizeof(temporary),"%s.tmp",path);
  Trial t={0};
  t.kind=in.kind;
  t.native=OpenMX_ReciprocalTeam(&comm,peers-1);
  /* The host has no species at four ranks. Rank zero has two at two ranks. */
  assert(peers==1 || peers==2 || peers==4);
  t.first=peers==1 ? 0 : peers==2 ? 2*rank : rank;
  t.count=peers==1 ? 3 : peers==2 ? 2-rank : (rank<3);
  OpenMXReciprocalRun run={{rank,peers,peers-1,&t,minimum,exchange},directory,name,NULL};
  OpenMXReciprocalArchive *archive=openmx_core_reciprocal_archive_create(core,&in,&t.rows,error,sizeof(error));
  assert(archive);
  const size_t total=t.rows.rows*t.rows.row[0].count;
  enum { FRESH, REUSE, MISSING, SHORT, ONE_MISSING, FAILED, BLOCKED };
  for (int scenario=FRESH;scenario<=(large ? FRESH : BLOCKED);++scenario) {
    t.calls=t.packets=t.reductions=0;
    t.sent=0;
    t.fail=scenario==FAILED;
    t.shift=scenario==BLOCKED || t.fail ? 7 : 0;
    run.restart_name=scenario==REUSE || scenario==SHORT || scenario==MISSING ? name :
      scenario==ONE_MISSING ? (rank==peers-1 ? "missing" : name) : NULL;
    set_rows(t.rows,-1);
    if (rank==0) {
      if (scenario==MISSING) assert(!unlink(path));
      if (scenario==SHORT || scenario==BLOCKED) {
        FILE *f=fopen(scenario==SHORT ? path : temporary,"wb");
        assert(f && fputc('!',f)!=EOF && !fclose(f));
      }
    }
    MPI_Barrier(comm);
    int ok=openmx_core_reciprocal_archive_prepare(archive,&run,generate,&t,error,sizeof(error));
    assert(ok==!t.fail && !!error[0]==t.fail);
    assert(t.calls==(scenario==REUSE ? 0 : t.count));
    assert(t.reductions==(peers==1 ? 0 : 1+(run.restart_name && scenario!=REUSE)));
    const int transfer=peers>1 && scenario!=REUSE && !t.fail;
    assert(t.sent==(transfer ? total : 0));
    assert(t.packets==(transfer ? (large ? 4 : 1) : 0));
    if (ok)
      for (size_t i=0;i<t.rows.rows;++i)
        for (int j=0;j<t.rows.row[i].count;++j)
          assert(t.rows.row[i].values[j]==value(t.kind,i,j)+t.shift);

    MPI_Barrier(comm);
    if (rank==0) {
      FILE *f=fopen(path,"rb");
      assert(f);
      for (size_t i=0;i<t.rows.rows;++i)
        for (int j=0;j<t.rows.row[i].count;++j) {
          double x;
          assert(fread(&x,sizeof(x),1,f)==1 && x==value(t.kind,i,j));
        }
      assert(fgetc(f)==EOF && feof(f) && !fclose(f));
      if (scenario==BLOCKED) {
        f=fopen(temporary,"rb");
        assert(f && fgetc(f)=='!' && fgetc(f)==EOF && !fclose(f));
        assert(!unlink(temporary));
      }
      assert(access(temporary,F_OK)!=0);
    }
    MPI_Barrier(comm);
  }
  openmx_core_reciprocal_archive_destroy(archive);
}

int main(int argc,char **argv)
{
  MPI_Init(&argc,&argv);
  assert(argc==2);
  MPI_Comm comm=MPI_COMM_WORLD;
  const int maximum[]={2,1,2},projectors[]={2,0,3},spins[]={0,1,1};
  int n0[]={2,0,1},n1[]={1,2},n2[]={0,0,0}, *counts[]={n0,n1,n2};
  char error[256];
  OpenMXCoreContext *core=openmx_core_create_host(error,sizeof(error));
  assert(core);
  OpenMXPaoViews pao;
  OpenMXVpsViews vps;
  OpenMXProductViews products;
  const OpenMXPaoShape pshape={3,3,2,5,7};
  const OpenMXVpsShape vshape={3,2,4,5,7};
  const OpenMXNeutralProjectorShape neutral={3,2,9};
  const OpenMXProductShape product={3,9,maximum,counts};
  assert(openmx_core_pao_allocate(core,&pshape,&pao,error,sizeof(error)));
  assert(openmx_core_vps_allocate(core,&vshape,&neutral,&vps,error,sizeof(error)));
  assert(openmx_core_product_allocate(core,&product,&products,error,sizeof(error)));
  for (int kind=0;kind<5;++kind) {
    OpenMXReciprocalArchiveInput in={kind,3,4,5,maximum,counts,projectors,spins};
    test(comm,core,in,argv[1],0);
  }
  openmx_core_pao_release(core);
  /* Three rows slightly larger than four MiB cross both rank and packet boundaries. */
  const OpenMXPaoShape wide={3,1,1,5,524291};
  assert(openmx_core_pao_allocate(core,&wide,&pao,error,sizeof(error)));
  int one=1,*small[]={&one,&one,&one},zero[]={0,0,0};
  OpenMXReciprocalArchiveInput in={OPENMX_ARCHIVE_PAO,3,524291,0,zero,small,NULL,NULL};
  test(comm,core,in,argv[1],1);
  openmx_core_destroy(core);
  MPI_Finalize();
  return 0;
}
