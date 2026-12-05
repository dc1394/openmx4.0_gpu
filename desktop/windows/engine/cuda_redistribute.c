// SPDX-License-Identifier: GPL-3.0-or-later
/* The application owns block-cyclic matrices. On the active MPI grid,
   gather to the grid root for device-column distribution, and scatter
   the computed eigenvectors to OpenMX's original descriptor. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
extern void Cblacs_gridinfo(int,int *,int *,int *,int *);
extern void descinit_(int *,int *,int *,int *,int *,int *,int *,int *,int *,int *);
#define REDIST int *,int *,void *,int *,int *,int *,void *,int *,int *,int *,int *
extern void pdgemr2d_(REDIST);
extern void pzgemr2d_(REDIST);
typedef int (*device_eigen)(int,int,int,double *,double *,char *,size_t);

static device_eigen local_bridge(char *error,size_t cap) {
    static device_eigen run;
    if(run) return run;
    wchar_t path[32768];
    DWORD size=GetModuleFileNameW(NULL,path,32768);
    const wchar_t dll[]=L"openmx_cuda_dense.dll";
    wchar_t *last=size>0 && size<32768 ? wcsrchr(path,L'\\') : NULL;
    if(!last || (size_t)(last-path)+1+sizeof(dll)/sizeof(*dll)>32768) {snprintf(error,cap,"GPU runtime path too long");return NULL;}
    wcscpy(last+1,dll);
    HMODULE lib=LoadLibraryExW(path,NULL,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(lib) run=(device_eigen)(void*)GetProcAddress(lib,"openmx_cuda_eigen_v1");
    if(!run) snprintf(error,cap,"cannot load bundled cuSOLVER bridge (Windows error %lu)",(unsigned long)GetLastError());
    return run;
}
int openmx_windows_cuda_solve(int z,int n,void *a,int *da,double *w,void *q,int *dq,MPI_Comm ordered) {
    int nr,nc,row,col,ctxt=da[1],one=1,zero=0,info=0,dd[9];
    Cblacs_gridinfo(ctxt,&nr,&nc,&row,&col);
    const int root=row==0 && col==0;
    int ld=row==0?n:1;
    descinit_(dd,&n,&n,&n,&n,&zero,&zero,&ctxt,&ld,&info);
    if(info) return info;
    double placeholder[2]={0},*full=placeholder;
    char msg[384]="";
    device_eigen run=NULL;
    int count=1;
    if(root) {
        const char *s=getenv("OMX_DESKTOP_GPU_COUNT"); char *end=NULL;
        if(!s) s=getenv("OPENMX_WINDOWS_GPU_COUNT"); /* Older command-line launchers. */
        long c=s?strtol(s,&end,10):1;
        if(c<1 || c>32 || (s && (!end || *end))) {info=1;snprintf(msg,sizeof(msg),"invalid GPU count");}
        else count=(int)c;
        size_t unit=z?2*sizeof(double):sizeof(double);
        if(!info && ((size_t)n>SIZE_MAX/(size_t)n/unit || !(full=malloc((size_t)n*n*unit)))) {
            info=1;snprintf(msg,sizeof(msg),"insufficient host memory to redistribute the eigensystem");
        }
        if(!info && !(run=local_bridge(msg,sizeof(msg)))) info=1;
    }
    MPI_Bcast(&info,1,MPI_INT,0,ordered);
    if(!info) {
        if(z) pzgemr2d_(&n,&n,a,&one,&one,da,full,&one,&one,dd,&ctxt);
        else  pdgemr2d_(&n,&n,a,&one,&one,da,full,&one,&one,dd,&ctxt);
        if(root) info=run(z,n,count,full,w,msg,sizeof(msg));
        MPI_Bcast(&info,1,MPI_INT,0,ordered);
        if(!info) {
            MPI_Bcast(w,n,MPI_DOUBLE,0,ordered);
            if(z) pzgemr2d_(&n,&n,full,&one,&one,dd,q,&one,&one,dq,&ctxt);
            else  pdgemr2d_(&n,&n,full,&one,&one,dd,q,&one,&one,dq,&ctxt);
        }
    }
    if(root) {
        if(info) {fprintf(stderr,"OpenMX native CUDA: %s\n",msg);fflush(stderr);}
        else {
            /* Write through the engine's redirected CRT stream after the
               device solve and redistribution, including on a nonzero k-group root. */
            static int reported;
            if(!reported) {
                char record[96];
                int len=snprintf(record,sizeof record,"OPENMX_CUDA_SOLVE devices=%d solver=%s FP64\n",
                                 count,count==1?"cuSOLVERDn":"cuSOLVERMg");
                fwrite(record,1,(size_t)len,stdout);
                fflush(stdout);
                reported=1;
            }
        }
        if(full!=placeholder) free(full);
    }
    return info;
}
