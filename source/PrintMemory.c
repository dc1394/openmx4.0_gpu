/**********************************************************************
  PrintMemory.c
  Memory reporting. Originally by H. Kino (2003) and T. Ozaki (2011).
***********************************************************************/

#include <stdio.h>
#include "openmx_common.h"

OpenMXMemoryLog *PrintMemory_Begin(OpenMXCoreContext *core, int enabled,
                                  const char *directory, const char *name, int rank)
{
  OpenMXMemoryLog *log = openmx_core_memory_log(core);
  openmx_memory_begin(log,enabled,directory,name,rank);
  if (enabled) PrintMemory_Fix(log);
  return log;
}

int PrintMemory_Finish(OpenMXMemoryLog *log)
{
  char error[1024];
  const int ok = openmx_memory_finish(log,error,sizeof(error));
  if (!ok) fprintf(stderr,"OpenMX memory report: %s\n",error);
  return ok;
}
