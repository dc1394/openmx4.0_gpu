#!/usr/bin/env python3
"""Exercise the shared nonlocal invocation wrapper without MPI/GPU.

The real C++ owner must release each call's worker tensors. A subsequent CPU
call must reset the GPU-use marker instead of inheriting the previous case.
"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CORE = Path(os.environ.get("OPENMX_CORE_LIBRARY", ROOT / "build/core-serial/libopenmx_core.so")).resolve(strict=True)


PREFIX = r'''
#include "openmx_nonlocal_entry.h"
#include "openmx_gpu_error.h"
#include <assert.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
static int requested_gpu;
void dtime(double *out){static double tick;*out=tick++;}
_Noreturn void openmx_gpu_fatal(const char *error,const char *file,int line){
  fprintf(stderr,"%s:%d: %s\n",file,line,error);abort();
}
void OpenMX_NonlocalEvaluate(SetNonlocalArguments *args,OpenMXSolverInvocation *owner){
  assert(!args->atomic && !args->reciprocal && !args->hamiltonian &&
         !args->projectors && !args->electronic && args->used_gpu==0);
#pragma omp parallel
  {
    const int worker=omp_get_thread_num();
    const size_t shape[4]={3,2,5,1};
    OpenMXSolverComplexTensor first,again;char error[256];
    assert(openmx_core_solver_complex(owner,worker,"nonlocal-hamiltonian",shape,&first,error,sizeof(error)));
    for(size_t i=0;i<30;++i)assert(first.values[i].r==0 && first.values[i].i==0);
    openmx_solver_complex_plane_row(&first,2,1)[4]=(dcomplex){17+worker,-3-worker};
    assert(openmx_core_solver_complex(owner,worker,"nonlocal-hamiltonian",shape,&again,error,sizeof(error)));
    assert(again.values==first.values && again.values[29].r==17+worker);
  }
  if (requested_gpu) args->used_gpu=1;
}
'''
MAIN = r'''
int main(void){
  const int sequence[]={1,0,0,1,1,0};int calls=0;
  omp_set_dynamic(0);
  for(int threads=1;threads<=8;threads*=2){
    omp_set_num_threads(threads);
    for(size_t i=0;i<sizeof(sequence)/sizeof(sequence[0]);++i){
      requested_gpu=sequence[i];
      int status=-1;
      assert(OpenMX_SetNonlocalWithStatus(NULL,NULL,NULL,NULL,NULL,NULL,&status)==1);
      assert(status==requested_gpu);
      assert(Set_Nonlocal(NULL,NULL,NULL,NULL,NULL,NULL)==1);
      calls+=2;
    }
  }
  printf("PASS: %d nonlocal invocations; per-call scratch, worker reuse and GPU-to-CPU status reset\n",calls);
}
'''

with tempfile.TemporaryDirectory(prefix="openmx-nonlocal-lifetime-") as directory:
    tmp = Path(directory)
    c = tmp / "nonlocal.c"
    exe = c.with_suffix("")
    c.write_text(PREFIX + MAIN)
    command = shlex.split(os.environ.get("CC", "cc")) + shlex.split(os.environ.get("CFLAGS", ""))
    subprocess.run(command + ["-std=c11", "-O2", "-fopenmp", "-I" + str(ROOT / "core/include"),
                   "-I" + str(ROOT / "source"), str(ROOT / "source/openmx_nonlocal_entry.c"),
                   str(c), str(CORE), "-Wl,-rpath," + str(CORE.parent), "-lm", "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
