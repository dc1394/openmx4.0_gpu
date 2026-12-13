#!/usr/bin/env python3
"""Check VNA budgets for all architectures. Physical grouping is covered by the MPI test."""
from native_source import native_source
import os
from pathlib import Path
import resource
import shlex
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
source = native_source(root / "source/Set_ProExpn_VNA.c")


def function(name):
    start = source.index(name)
    end = source.index("{", start) + 1
    depth = 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


prefix = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum {OPENMX_GPU_SUCCESS=0};
static int usable=1,memory_failure,memory_queries;
static size_t available;
static int gpu_rank_device_usable(void){return usable;}
static int OpenMX_GpuMemGetInfo(size_t *f,size_t *t){*f=available;*t=SIZE_MAX;memory_queries++;return memory_failure;}
'''
main = r'''
int main(void){
 int cases=0;
 const size_t reserve=(size_t)256*1024*1024;
 for(int sharing=0;sharing<=18;sharing++)for(int room=0;room<5;room++){
  available=room==0?0:room==1?reserve-1:room==2?reserve:room==3?reserve+1:reserve+18*1234567;
  size_t expected=available>reserve?(available-reserve)/(size_t)(sharing?sharing:1):0;
  assert(SetPro_GpuBatchBudget(sharing)==expected);cases++;
 }
 memory_queries=0;assert(SetPro_GpuBatchBudget(18)==1234567 && memory_queries==1);
 usable=0;assert(SetPro_GpuBatchBudget(18)==0 && memory_queries==1);
 usable=1;memory_failure=1;assert(SetPro_GpuBatchBudget(18)==0 && memory_queries==2);
 printf("PASS: %d VNA per-device budgets, invalid devices and failed queries\n",cases);
}
'''
body = function("static size_t SetPro_GpuBatchBudget(")
with tempfile.TemporaryDirectory(prefix="openmx-vna-budget-") as directory:
    p = Path(directory)
    (p / "check.c").write_text(prefix + body + main)
    subprocess.run(shlex.split(os.environ.get("CC", "cc")) + [
        "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        str(p / "check.c"), "-o", str(p / "check")], check=True)
    def sanitizer_stack():
        soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
        if soft == resource.RLIM_INFINITY:
            resource.setrlimit(resource.RLIMIT_STACK, (8*1024*1024, hard))

    subprocess.run([str(p / "check")], check=True, timeout=30, preexec_fn=sanitizer_stack)
