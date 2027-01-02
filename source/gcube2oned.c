/**********************************************************************
  gcube2oned.c

   gcube2oned.c is a program which transforms the data of 3D cube data
   to an 1D data along a chosen direction by integrating over the 
   remaining 2D. 

      Usage:

         ./gcube2oned input.cube axis_number

  Log of gcube2onede.c:

     05/Oct./2019  Released by T. Ozaki 

***********************************************************************/

#include "openmx_cube.h"

static int project(FILE *in, int axis)
{
  OpenMXCube cube;
  if (!openmx_cube_header(in,0,&cube,NULL,"")) return 0;
  for (int i=0; i<cube.atoms; ++i) {
    double atom[5];
    if (!openmx_cube_atom(in,0,atom)) return 0;
  }
  /* Accumulate one sum per plane. Preserve the original order of all
     summands within a plane for each of the three projections. */
  double *sum=calloc((size_t)cube.n[axis],sizeof(double));
  if (!sum) return 0;
  int pos[3];
  for (pos[0]=0; pos[0]<cube.n[0]; ++pos[0]) {
    for (pos[1]=0; pos[1]<cube.n[1]; ++pos[1]) {
      for (pos[2]=0; pos[2]<cube.n[2]; ++pos[2]) {
        double x;
        if (fscanf(in,"%lf",&x)!=1 || !isfinite(sum[pos[axis]]+=x)) {
          free(sum);
          return 0;
        }
      }
    }
  }
  int ok=openmx_cube_end(in,0);
  const double *v=cube.step[axis];
  const double step=0.529177249*sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
  const double area=(double)(cube.points/cube.n[axis]);
  for (int i=0; ok && i<cube.n[axis]; ++i)
    ok=printf("%5d %18.15f %18.15f\n",i,step*i,sum[i]/area)>0;
  free(sum);
  return ok && fflush(stdout)==0;
}

int main(int argc, char **argv)
{
  if (argc!=3 || strlen(argv[2])!=1 || argv[2][0]<'1' || argv[2][0]>'3') {
    fprintf(stderr,"Usage: %s input.cube axis_number (1, 2 or 3)\n",argv[0]);
    return EXIT_FAILURE;
  }
  FILE *in=fopen(argv[1],"r");
  int ok=in && project(in,argv[2][0]-'1');
  if (in && fclose(in)!=0) ok=0;
  if (!ok) fprintf(stderr,"Cannot project %s. Check cube data and output.\n",argv[1]);
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
