// SPDX-License-Identifier: GPL-3.0-or-later
// POSIX test target only. Execute the same CUDA item arithmetic on the host
// inside real SCF/MD and use system BLAS for the force reductions.
#include "windows_matrix_stage.h"
#include "windows_forces.h"
#include "../cuda/force_kernel.cu"
#include <atomic>
#include <cstdio>
#include <cstdlib>
extern "C" void dgemm_(const char*,const char*,const int*,const int*,const int*,const double*,
                      const double*,const int*,const double*,const int*,const double*,double*,const int*);
namespace {
OpenMXWindowsStage active=OMX_STAGE_NONE;
MPI_Comm world;
int root,level,enabled;
const char *label;
std::atomic<bool> used{false};
}
extern "C" OpenMXWindowsStage openmx_windows_active_stage(){return active;}
extern "C" int openmx_windows_stage_enabled(OpenMXWindowsStage s){return s==active && enabled;}
extern "C" void openmx_windows_stage_begin(OpenMXWindowsStage s,MPI_Comm comm,int host,int,int verbosity,int yes,const char *name) {
    active=s;world=comm;root=host;level=verbosity;enabled=yes;label=name;used=false;
}
extern "C" void openmx_windows_stage_used(OpenMXWindowsStage s){if(s==active)used=true;}
extern "C" void openmx_windows_stage_end() {
    int local=used?1:0,any=0,rank;
    MPI_Comm_rank(world,&rank);MPI_Reduce(&local,&any,1,MPI_INT,MPI_MAX,root,world);
    if(rank==root) {
        if(level>0 && active!=OMX_FHNL)std::printf("  Force calculation #%s\n",label);
        if(auto *file=std::fopen("force-reference.txt","a")) {
            std::fprintf(file,"%s %d\n",label,any);std::fclose(file);
        }
    }
    active=OMX_STAGE_NONE;
}
extern "C" int openmx_windows_product(OpenMXWindowsStage s,int m,int n,int k,const double *a,int lda,
    const double *b,int ldb,double *c,int ldc) {
    if(!openmx_windows_stage_enabled(s))return 0;
    const char op='N';const double one=1.0,zero=0.0;
    dgemm_(&op,&op,&m,&n,&k,&one,a,&lda,b,&ldb,&zero,c,&ldc);return 1;
}
extern "C" int openmx_windows_force_items(OpenMXWindowsStage s,const OpenMXForceTask *q,int n,
        const double *in,size_t,double *out,size_t) {
    if(!openmx_windows_stage_enabled(s))return 0;
    for(int i=0;i<n;++i)force_item(*q,in,out,i);
    return 1;
}
