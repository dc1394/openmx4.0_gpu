/**********************************************************************
  diff_gcube.c

     diff_gcube.c is a program which calculates the difference between
     two densities stored in Gaussian cube files, and output the result
     to a file in the Gaussian cube format.

      Usage:

         ./diff_gcube input1.cube input2.cube output.cube 

      Definition of difference:

         input1 - input2 = output

  Log of diff_gcube.c:

     19/Apr/2004  Released by T.Ozaki 

***********************************************************************/

#include "openmx_cube.h"

int main(int argc, char **argv)
{
  return openmx_combine_cubes(argc,argv,-1);
}
