/**********************************************************************
  cube2xsf.c:

  Log of cube2xsf.c:

    30/Jun/2015  Released by Mitsuaki Kawamura 
***********************************************************************/

#include "openmx_cube.h"

#define BohrR 0.529177249

static void write_vectors(FILE *out, const OpenMXCube *cube)
{
  for (int i=0; i<3; ++i) {
    const double *v=cube->step[i];
    fprintf(out,"%20.12le%20.12le%20.12le\n",
            cube->n[i]*v[0]*BohrR,cube->n[i]*v[1]*BohrR,cube->n[i]*v[2]*BohrR);
  }
}

static int convert(FILE *in, FILE *out, int binary)
{
  OpenMXCube cube;
  if (!openmx_cube_header(in,binary,&cube,out,"#")) return 0;
  const int nx=cube.n[0], ny=cube.n[1], nz=cube.n[2];
  if (nx==INT_MAX || ny==INT_MAX || nz==INT_MAX) return 0;
  fprintf(out,"CRYSTAL\nPRIMVEC\n");
  write_vectors(out,&cube);
  fprintf(out,"CONVVEC\n");
  write_vectors(out,&cube);
  fprintf(out,"PRIMCOORD\n%2d  1\n",cube.atoms);
  for (int i=0; i<cube.atoms; ++i) {
    double atom[5];
    if (!openmx_cube_atom(in,binary,atom)) return 0;
    fprintf(out,"%3d  %12.6lf%12.6lf%12.6lf\n",(int)atom[0],
            (atom[2]-cube.origin[0])*BohrR,(atom[3]-cube.origin[1])*BohrR,
            (atom[4]-cube.origin[2])*BohrR);
  }
  fprintf(out,"BEGIN_BLOCK_DATAGRID_3D\nTransmission eigenchannel\nDATAGRID_3D_UNKNOWN\n");
  fprintf(out,"%12d %12d %12d\n",nx+1,ny+1,nz+1);
  fprintf(out,"%20.12le%20.12le%20.12le\n",0.0,0.0,0.0);
  write_vectors(out,&cube);

  /* XSF needs x fastest and one extra periodic plane on each side. */
  double *density=malloc(sizeof(*density)*cube.points);
  if (!density) return 0;
  int ok=1;
  if (binary) ok=fread(density,sizeof(double),cube.points,in)==cube.points;
  else for (size_t i=0; ok && i<cube.points; ++i) ok=fscanf(in,"%lf",&density[i])==1;
  ok=ok && openmx_cube_end(in,binary);
  for (int k=0; ok && k<=nz; ++k) {
    for (int j=0; ok && j<=ny; ++j) {
      for (int i=0; i<=nx; ++i) {
        size_t n=((size_t)(i%nx)*ny+(j%ny))*nz+(k%nz);
        if (!isfinite(density[n]) || fprintf(out,"%13.3E",density[n])<0) {
          ok=0;
          break;
        }
        if ((i+1)%6==0 || i==nx) fputc('\n',out);
      }
    }
  }
  free(density);
  fprintf(out,"END_DATAGRID_3D \nEND_BLOCK_DATAGRID_3D \n");
  return ok;
}

static int cube2xsf(FILE *in, FILE *out) { return convert(in,out,0); }
static int cube2xsf_bin(FILE *in, FILE *out) { return convert(in,out,1); }

int main(int argc, char **argv)
{
  if (argc<2) {
    fprintf(stderr,"Usage: %s file.cube[.bin] ...\n",argv[0]);
    return EXIT_FAILURE;
  }
  for (int i=1; i<argc; ++i) {
    const char *name=argv[i];
    int ok;
    printf("converting %s\n",name);
    if (openmx_ends_with(name,".cube"))
      ok=openmx_convert_file(name,".cube",".xsf",0,cube2xsf);
    else if (openmx_ends_with(name,".cube.bin"))
      ok=openmx_convert_file(name,".cube.bin",".xsf",0,cube2xsf_bin);
    else {
      fprintf(stderr,"Unsupported input file %s.\n",name);
      return EXIT_FAILURE;
    }
    if (!ok) return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
