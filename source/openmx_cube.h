#ifndef OPENMX_CUBE_H
#define OPENMX_CUBE_H

#include "openmx_conversion.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>

/* OpenMX scalar cubes contain two comment lines, four count/vector
   records, the atom list and one real per grid point (z fastest).
   The binary representation uses two 200-byte comments and native types. */
typedef struct {
  int atoms, n[3];
  double origin[3], step[3][3];
  size_t points;
} OpenMXCube;

static inline int openmx_cube_comment(FILE *in, int binary, FILE *out, const char *prefix)
{
  if (out) fputs(prefix,out);
  if (binary) {
    char comment[201]={0};
    if (fread(comment,1,200,in)!=200) return 0;
    if (out) {
      fputs(comment,out);
      if (!strchr(comment,'\n')) fputc('\n',out);
    }
    return 1;
  }
  int c;
  do {
    c=fgetc(in);
    if (c==EOF) return 0;
    if (out) fputc(c,out);
  } while (c!='\n');
  return 1;
}

static inline int openmx_cube_header(FILE *in, int binary, OpenMXCube *cube, FILE *out, const char *prefix)
{
  if (!openmx_cube_comment(in,binary,out,prefix) || !openmx_cube_comment(in,binary,out,prefix)) return 0;
  cube->points=1;
  for (int i=0; i<4; ++i) {
    int *count=i ? &cube->n[i-1] : &cube->atoms;
    double *v=i ? cube->step[i-1] : cube->origin;
    if (binary) {
      if (fread(count,sizeof(int),1,in)!=1 || fread(v,sizeof(double),3,in)!=3) return 0;
    }
    else {
      char token[64],*end;
      if (fscanf(in,"%63s",token)!=1 || strlen(token)==63) return 0;
      errno=0;
      long n=strtol(token,&end,10);
      if (*end || errno || n<0 || n>INT_MAX) return 0;
      *count=(int)n;
      if (fscanf(in,"%lf %lf %lf",v,v+1,v+2)!=3) return 0;
    }
    if (*count<0 || !isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2])) return 0;
    if (i) {
      if (!*count || cube->points>SIZE_MAX/sizeof(double)/(*count)) return 0;
      cube->points*=(size_t)*count;
    }
  }
  return 1;
}

static inline int openmx_cube_atom(FILE *in, int binary, double a[5])
{
  if (binary) {
    if (fread(a,sizeof(double),5,in)!=5) return 0;
  }
  else if (fscanf(in,"%lf %lf %lf %lf %lf",a,a+1,a+2,a+3,a+4)!=5) return 0;
  for (int i=0; i<5; ++i) if (!isfinite(a[i])) return 0;
  return a[0]>=INT_MIN && a[0]<=INT_MAX;
}

static inline int openmx_cube_end(FILE *in, int binary)
{
  int next=fgetc(in);
  if (!binary) while (next!=EOF && isspace(next)) next=fgetc(in);
  return next==EOF && !ferror(in);
}

/* Both inputs are traversed in file order. No density arrays need to be
   retained. This also permits a successfully computed result to replace
   one of the two input files. */
static inline int openmx_cube_arithmetic(FILE *first, FILE *second, FILE *out, int sign)
{
  OpenMXCube a,b;
  if (!openmx_cube_header(first,0,&a,out,"") || !openmx_cube_header(second,0,&b,NULL,"")) return 0;
  for (int i=0; i<3; ++i) {
    if (a.n[i]!=b.n[i]) {
      fprintf(stderr,"Cube grid dimensions differ.\n");
      return 0;
    }
    if (a.origin[i]!=b.origin[i] || a.step[i][0]!=b.step[i][0] ||
        a.step[i][1]!=b.step[i][1] || a.step[i][2]!=b.step[i][2]) {
      fprintf(stderr,"Warning: different cube origins or vectors. Using the first grid.\n");
    }
  }
  if (a.atoms!=b.atoms) fprintf(stderr,"Warning: different atom counts. Using the first atom list.\n");
  fprintf(out,"%5d %12.6f %12.6f %12.6f\n",a.atoms,a.origin[0],a.origin[1],a.origin[2]);
  for (int j=0; j<3; ++j)
    fprintf(out,"%5d %12.6f %12.6f %12.6f\n",a.n[j],a.step[j][0],a.step[j][1],a.step[j][2]);
  double atom[5];
  for (int i=0; i<a.atoms; ++i) {
    if (!openmx_cube_atom(first,0,atom)) return 0;
    fprintf(out,"%5.0f %12.6f %12.6f %12.6f %12.6f\n",atom[0],0.0,atom[2],atom[3],atom[4]);
  }
  for (int i=0; i<b.atoms; ++i) if (!openmx_cube_atom(second,0,atom)) return 0;
  for (size_t i=0; i<a.points; ++i) {
    double x,y;
    if (fscanf(first,"%lf",&x)!=1 || fscanf(second,"%lf",&y)!=1) return 0;
    const double value=x+sign*y;
    if (!isfinite(value) || fprintf(out,"%13.3E",value)<0) return 0;
    size_t k=i%a.n[2]+1;
    if (!(k%6) || k==(size_t)a.n[2]) fputc('\n',out);
  }
  return openmx_cube_end(first,0) && openmx_cube_end(second,0);
}

static inline int openmx_combine_cubes(int argc, char **argv, int sign)
{
  if (argc!=4) {
    fprintf(stderr,"Usage: %s input1.cube input2.cube output.cube\n",argv[0]);
    return EXIT_FAILURE;
  }
  FILE *a=fopen(argv[1],"r"),*b=fopen(argv[2],"r");
  char *tmp=NULL;
  FILE *out=a && b ? openmx_stage_output(argv[3],&tmp) : NULL;
  int ok=out && openmx_cube_arithmetic(a,b,out,sign);
  if (a && fclose(a)!=0) ok=0;
  if (b && fclose(b)!=0) ok=0;
  if (out) ok=openmx_finish_output(out,tmp,argv[3],ok);
  if (!ok) fprintf(stderr,"Cannot combine %s and %s into %s. Check cube data and paths.\n",
                   argv[1],argv[2],argv[3]);
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
#endif
