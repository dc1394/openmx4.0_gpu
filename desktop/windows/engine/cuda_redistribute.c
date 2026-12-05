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

#include "cuda_library.h"
#ifdef OPENMX_WINDOWS_CUDA_EIGEN
#include "windows_matrix.h"
#endif

static INIT_ONCE dll_once=INIT_ONCE_STATIC_INIT;
static HMODULE library;
static BOOL CALLBACK load_library(PINIT_ONCE once,void *parameter,void **context) {
    wchar_t path[32768];
    DWORD size=GetModuleFileNameW(NULL,path,32768);
    const wchar_t dll[]=L"openmx_cuda_dense.dll";
    wchar_t *last=size>0 && size<32768 ? wcsrchr(path,L'\\') : NULL;
    if(!last || (size_t)(last-path)+1+sizeof(dll)/sizeof(*dll)>32768) {
        SetLastError(ERROR_INSUFFICIENT_BUFFER); return FALSE;
    }
    wcscpy(last+1,dll);
    library=LoadLibraryExW(path,NULL,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    return library!=NULL;
}
FARPROC openmx_windows_cuda_symbol(const char *name,char *error,size_t cap) {
    FARPROC fn=NULL;
    if(InitOnceExecuteOnce(&dll_once,load_library,NULL,NULL)) fn=GetProcAddress(library,name);
    if(!fn) snprintf(error,cap,"cannot load bundled CUDA function %s (Windows error %lu)",name,(unsigned long)GetLastError());
    return fn;
}
int openmx_windows_gpu_count(void) {
    const char *s=getenv("OMX_DESKTOP_GPU_COUNT");
    if(!s) s=getenv("OPENMX_WINDOWS_GPU_COUNT");
    if(!s) return 1;
    char *end;
    long n=strtol(s,&end,10);
    return n>=1 && n<=32 && *end=='\0' ? (int)n : 0;
}
static void completed_device_solve(int count) {
#ifdef OPENMX_WINDOWS_CUDA_EIGEN
    openmx_windows_stage_used(OMX_EIGEN);
#endif
    static int recorded;
    if(recorded || !getenv("OMX_DESKTOP_SOLVE_RECEIPT")) return;
    char path[80];
    snprintf(path,sizeof path,".openmx-console/cuda-solve-%d.ok",count);
    /* All grid roots share this fresh working directory. CREATE_NEW
       publishes a single empty receipt only after numerical success. */
    HANDLE file=CreateFileA(path,GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,NULL,
                            CREATE_NEW,FILE_ATTRIBUTE_NORMAL,NULL);
    if(file!=INVALID_HANDLE_VALUE) { CloseHandle(file); recorded=1; }
    else if(GetLastError()==ERROR_FILE_EXISTS) recorded=1;
    else fprintf(stderr,"OpenMX native CUDA: could not record the completed solve (Windows error %lu)\n",(unsigned long)GetLastError());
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
        count=openmx_windows_gpu_count();
        if(!count) {info=1;snprintf(msg,sizeof(msg),"invalid GPU count");}
        size_t unit=z?2*sizeof(double):sizeof(double);
        if(!info && ((size_t)n>SIZE_MAX/(size_t)n/unit || !(full=malloc((size_t)n*n*unit)))) {
            info=1;snprintf(msg,sizeof(msg),"insufficient host memory to redistribute the eigensystem");
        }
        if(!info && !(run=(device_eigen)(void*)openmx_windows_cuda_symbol("openmx_cuda_eigen_v1",msg,sizeof(msg)))) info=1;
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
        else completed_device_solve(count);
        if(full!=placeholder) free(full);
    }
    return info;
}
