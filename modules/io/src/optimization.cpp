#include <openmx/io/optimization.h>

#include <cstdio>

extern "C" int openmx_io_read_optimization(OpenMXKeywordFiles* files, int neb,
    OpenMXIoOptimization* out, char* message, size_t capacity)
{
  if (message && capacity) *message='\0';
  if (!files || !out) return 0;
  auto fail=[&](const char* key,const char* expected) {
    if (message && capacity) std::snprintf(message,capacity,"%s: expected %s\n",key,expected);
    return 0;
  };
  OpenMXIoOptimization opt{};
  if (openmx_io_int(files,"MD.maxIter",&opt.max_iterations,1)<0 || opt.max_iterations<1)
    return fail("MD.maxIter","a positive iteration limit");
  if (openmx_io_double(files,"MD.Opt.criterion",&opt.force_tolerance,0.0003)<0)
    return fail("MD.Opt.criterion","a finite number");
  if (openmx_io_int(files,"MD.Opt.DIIS.History",&opt.diis_history,neb ? 3 : 2)<0 ||
      opt.diis_history<1 || opt.diis_history>19)
    return fail("MD.Opt.DIIS.History","a history length of 1..19");
  if (openmx_io_int(files,"MD.Opt.StartDIIS",&opt.diis_start,1)<0 || opt.diis_start<0)
    return fail("MD.Opt.StartDIIS","a nonnegative step");
  if (openmx_io_int(files,"MD.Opt.EveryDIIS",&opt.diis_period,200000)<0)
    return fail("MD.Opt.EveryDIIS","an integer");
  if (openmx_io_logical(files,"MD.Out.ABC",&opt.output_abc,0)<0)
    return fail("MD.Out.ABC","a logical value");
  if (openmx_io_logical(files,"geoopt.restart",&opt.restart,0)<0)
    return fail("geoopt.restart","a logical value");

  // NEB has always built the initial path Hessian with the Schlegel
  // model, independently of the optimizer chosen for individual images.
  opt.initial_hessian=1;
  if (!neb) {
    const char* const names[]={"Schlegel","iden","FF"};
    const int values[]={1,0,2};
    if (openmx_io_string2int(files,"MD.Opt.Init.Hessian",&opt.initial_hessian,3,names,values)<0)
      return fail("MD.Opt.Init.Hessian","Schlegel, iden or FF");
  }
  *out=opt;
  return 1;
}
