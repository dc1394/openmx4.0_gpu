/* Only one subcommunicator enters OpenMX. An optional path runs real SCF. */
#include "openmx_api.h"
#include <string.h>

int main(int argc,char **argv)
{
    int rank,provided,failed=0,finalized=0,result;
    MPI_Comm group;
    char path[1024];
    memset(path,'a',sizeof path-1);
    path[sizeof path-1]=0;
    if (openmx_api(MPI_COMM_NULL,NULL,1)==0) return 1;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_SERIALIZED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_split(MPI_COMM_WORLD,rank==1,rank,&group);
    if (rank!=1) {
        failed |= openmx_api(group,path,1)==0;
        failed |= openmx_api(group,NULL,1)==0;
        failed |= openmx_api_f(MPI_Comm_c2f(group),"missing-input.dat",1)==0;
        failed |= openmx_api(group,"missing-input.dat",0)==0;
        if (argc==2) failed |= openmx_api(group,argv[1],1)!=0;
    }
    /* A parse failure on rank zero must bypass the same topology and GPU
       collectives as a successful parse on the other ranks. */
    if (argc==3) failed |= openmx_api(MPI_COMM_WORLD,argv[rank==0 ? 1 : 2],1)==0;
    MPI_Finalized(&finalized);
    if (finalized) return 1;
    MPI_Comm_free(&group);
    MPI_Allreduce(&failed,&result,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Finalize();
    if (openmx_api(MPI_COMM_NULL,NULL,1)==0) return 1;
    return result;
}
