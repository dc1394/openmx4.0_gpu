#ifndef OPENMX_TRANSPORT_ARCHIVE_H
#define OPENMX_TRANSPORT_ARCHIVE_H

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Inputtools.h"
#include "openmx_failure.h"

/* TRAN_Output_Trans_HS writes one central region followed by two leads.
   Traverse both files in lockstep for bias interpolation. Only the central
   region has the four kinetic-energy planes, including in the second file. */
typedef struct {
  FILE *fp;
  const char *name;
  size_t remaining;
} OpenMXTranbFile;

typedef struct {
  OpenMXTranbFile first, second;
  double c1, c2;
} OpenMXTranbInput;

typedef struct {
  int atoms, species, cells, dimension;
  int *type, *orbitals, *neighbors, **atom, **cell, **translation;
  double *****overlap, *****hamiltonian, *****imaginary, *****kinetic;
} OpenMXTranbRegion;

typedef struct {
  int spin, *region, *original;
  double mu[3];
  OpenMXTranbRegion part[3];
} OpenMXTranb;

static inline void openmx_tranb_error(const OpenMXTranbFile *file, const char *reason)
{
  fprintf(stderr,"Invalid NEGF transport file %s (%s).\n",file->name,reason);
  openmx_fatal_exit();
}

static inline OpenMXTranbFile openmx_tranb_open(const char *name)
{
  OpenMXTranbFile file={fopen(name,"rb"),name,0};
  if (!file.fp) {
    perror(name);
    openmx_fatal_exit();
  }
  if (fseek(file.fp,0,SEEK_END)) openmx_tranb_error(&file,"cannot seek");
  long bytes=ftell(file.fp);
  if (bytes<0 || fseek(file.fp,0,SEEK_SET)) openmx_tranb_error(&file,"cannot read size");
  file.remaining=(size_t)bytes;
  return file;
}

static inline void openmx_tranb_read(OpenMXTranbFile *file, void *data, size_t n, size_t size)
{
  if (n>file->remaining/size || fread(data,size,n,file->fp)!=n)
    openmx_tranb_error(file,"incomplete record");
  file->remaining-=n*size;
}

static inline void *openmx_tranb_alloc(size_t count, size_t size)
{
  void *ptr=calloc(count,size);
  if (!ptr) {
    fprintf(stderr,"NEGF transport allocation failed.\n");
    openmx_fatal_exit();
  }
  return ptr;
}

/* Index zero and the unused tail of each neighbour table are padding.
   Two equivalent archives can have different padding and row strides. */
static inline void openmx_tranb_ints(OpenMXTranbInput *in, int *dst, int n, int n2,
                                     int skip, int active)
{
  if (n<skip+active || (in->second.fp && n2<skip+active))
    openmx_tranb_error(&in->first,"short neighbour table");
  openmx_tranb_read(&in->first,dst,n,sizeof(int));
  if (!in->second.fp) return;
  int buf[256];
  for (int start=0; start<n2; ) {
    int len=n2-start>256 ? 256 : n2-start;
    openmx_tranb_read(&in->second,buf,len,sizeof(int));
    for (int j=0; j<len; ++j) {
      int i=start+j;
      if (skip<=i && i<skip+active && dst[i]!=buf[j])
        openmx_tranb_error(&in->second,"incompatible interpolation layout");
    }
    start+=len;
  }
}

static inline int *openmx_tranb_vector(OpenMXTranbInput *in, int n, int skip)
{
  if ((size_t)n>in->first.remaining/sizeof(int))
    openmx_tranb_error(&in->first,"incomplete integer table");
  int *v=openmx_tranb_alloc(n,sizeof(int));
  openmx_tranb_ints(in,v,n,n,skip,n-skip);
  return v;
}

static inline int openmx_tranb_stride(OpenMXTranbFile *file)
{
  int max_neighbors;
  double scale;
  openmx_tranb_read(file,&max_neighbors,1,sizeof(int));
  openmx_tranb_read(file,&scale,1,sizeof(double));
  double width=max_neighbors*scale;
  if (max_neighbors<0 || !isfinite(scale) || scale<0 || !(width<INT_MAX))
    openmx_tranb_error(file,"invalid neighbour stride");
  return (int)width+1;
}

enum OpenMXTranbMatrix { OPENMX_TRANB_OVERLAP, OPENMX_TRANB_H, OPENMX_TRANB_KINETIC };

static inline double *****openmx_tranb_matrix(OpenMXTranbInput *in, const OpenMXTranbRegion *r,
                                              int planes, enum OpenMXTranbMatrix kind)
{
  double *****matrix=openmx_tranb_alloc(planes,sizeof(*matrix));
  for (int k=0; k<planes; ++k) {
    matrix[k]=openmx_tranb_alloc(r->atoms+1,sizeof(*matrix[k]));
    for (int a=1; a<=r->atoms; ++a) {
      int rows=r->orbitals[r->type[a]];
      matrix[k][a]=openmx_tranb_alloc(r->neighbors[a]+1,sizeof(*matrix[k][a]));
      for (int h=0; h<=r->neighbors[a]; ++h) {
        int cols=r->orbitals[r->type[r->atom[a][h]]];
        if ((size_t)rows>in->first.remaining/sizeof(double)/cols)
          openmx_tranb_error(&in->first,"incomplete matrix");
        size_t n=(size_t)rows*cols;
        double **block=openmx_tranb_alloc(rows,sizeof(*block));
        matrix[k][a][h]=block;
        block[0]=openmx_tranb_alloc(n,sizeof(double));
        for (int i=1; i<rows; ++i) block[i]=block[0]+(size_t)i*cols;
        openmx_tranb_read(&in->first,block[0],n,sizeof(double));
        for (size_t i=0; i<n; ++i) {
          if (!isfinite(block[0][i])) openmx_tranb_error(&in->first,"nonfinite matrix");
        }
        if (!in->second.fp) continue;
        /* Interpolate H and iHNL only. As in the original bias model,
           use the overlap from file two and the kinetic term from file one. */
        double buf[256];
        for (size_t start=0; start<n; ) {
          size_t len=n-start>256 ? 256 : n-start;
          openmx_tranb_read(&in->second,buf,len,sizeof(double));
          for (size_t j=0; j<len; ++j) {
            double *value=block[0]+start+j;
            if (!isfinite(buf[j])) openmx_tranb_error(&in->second,"nonfinite matrix");
            if (kind==OPENMX_TRANB_H) *value=in->c1*(*value)+in->c2*buf[j];
            if (kind==OPENMX_TRANB_OVERLAP) *value=buf[j];
            if (!isfinite(*value)) openmx_tranb_error(&in->second,"nonfinite interpolation");
          }
          start+=len;
        }
      }
    }
  }
  return matrix;
}

static inline void openmx_tranb_region(OpenMXTranbInput *in, OpenMXTranbRegion *r,
                                       int spin, int central)
{
  OpenMXTranbFile *file=&in->first;
  int n=r->atoms+1;
  r->type=openmx_tranb_vector(in,n,1);
  r->orbitals=openmx_tranb_vector(in,r->species,0);
  r->neighbors=openmx_tranb_vector(in,n,1);
  r->neighbors[0]=0;
  int width=openmx_tranb_stride(file);
  int width2=in->second.fp ? openmx_tranb_stride(&in->second) : 0;
  if ((size_t)n>file->remaining/sizeof(int)/2/width)
    openmx_tranb_error(file,"incomplete neighbour tables");
  int64_t dim=0;
  for (int a=1; a<n; ++a) {
    int type=r->type[a];
    if (type<0 || type>=r->species || r->orbitals[type]<=0 ||
        r->neighbors[a]<0 || r->neighbors[a]>=width)
      openmx_tranb_error(file,"invalid species or neighbour count");
    dim+=r->orbitals[type];
  }
  if (dim*(spin==3 ? 2 : 1)!=r->dimension)
    openmx_tranb_error(file,"inconsistent orbital dimension");
  r->atom=openmx_tranb_alloc(n,sizeof(*r->atom));
  r->cell=openmx_tranb_alloc(n,sizeof(*r->cell));
  for (int table=0; table<2; ++table) {
    int **rows=table ? r->cell : r->atom;
    for (int a=0; a<n; ++a) {
      rows[a]=openmx_tranb_alloc(width,sizeof(int));
      openmx_tranb_ints(in,rows[a],width,width2,0,a ? r->neighbors[a]+1 : 0);
      if (a==0) continue;
      for (int h=0; h<=r->neighbors[a]; ++h) {
        int index=rows[a][h];
        if (index<(table ? 0 : 1) || index>(table ? r->cells : r->atoms))
          openmx_tranb_error(file,"invalid neighbour index");
      }
    }
  }
  if ((size_t)(r->cells+1)>file->remaining/sizeof(int)/4)
    openmx_tranb_error(file,"incomplete cell translations");
  r->translation=openmx_tranb_alloc(r->cells+1,sizeof(*r->translation));
  for (int i=0; i<=r->cells; ++i) r->translation[i]=openmx_tranb_vector(in,4,1);
  r->overlap=openmx_tranb_matrix(in,r,4,OPENMX_TRANB_OVERLAP);
  r->hamiltonian=openmx_tranb_matrix(in,r,spin+1,OPENMX_TRANB_H);
  if (spin==3) r->imaginary=openmx_tranb_matrix(in,r,3,OPENMX_TRANB_H);
  if (central) r->kinetic=openmx_tranb_matrix(in,r,4,OPENMX_TRANB_KINETIC);
}

static inline void openmx_tranb_load(OpenMXTranb *archive, const char *path, const char *other,
                                     double c1, double c2, int nc, int print, double ev)
{
  OpenMXTranbInput in={0};
  *archive=(OpenMXTranb){0};
  in.first=openmx_tranb_open(path);
  if (other) in.second=openmx_tranb_open(other);
  in.c1=c1;
  in.c2=c2;
  int sizes[4], atoms[3], species[3], cells[3], bias;
  double first[3], second[3];
  openmx_tranb_ints(&in,sizes,4,4,0,4);
  archive->spin=sizes[0];
  if (nc ? sizes[0]!=3 : (sizes[0]!=0 && sizes[0]!=1))
    openmx_tranb_error(&in.first,"incompatible spin mode");
  openmx_tranb_read(&in.first,first,3,sizeof(double));
  if (other) openmx_tranb_read(&in.second,second,3,sizeof(double));
  for (int i=0; i<3; ++i) {
    archive->mu[i]=other ? c1*first[i]+c2*second[i] : first[i];
    if (!isfinite(archive->mu[i])) openmx_tranb_error(&in.first,"invalid chemical potential");
  }
  if (print) {
    if (other) {
      printf("The interpolation method is used to take account of the bias voltage.\n");
      printf("  Coefficients for the interpolation %10.6f %10.6f\n\n",c1,c2);
      printf("               First SCF calc.   Second SCF calc.  Interpolated\n");
      printf("  Left lead:  %15.12f   %15.12f   %15.12f (eV)\n",first[1]*ev,second[1]*ev,archive->mu[1]*ev);
      printf("  Right lead: %15.12f   %15.12f   %15.12f (eV)\n",first[2]*ev,second[2]*ev,archive->mu[2]*ev);
    }
    else {
      printf("\nChemical potentials used in the SCF calculation\n");
      printf("  Left lead:  %15.12f (eV)\n",first[1]*ev);
      printf("  Right lead: %15.12f (eV)\n",first[2]*ev);
    }
    fflush(stdout);
  }
  /* The bias flag is informational and may legitimately differ. */
  openmx_tranb_ints(&in,&bias,1,1,0,0);
  openmx_tranb_ints(&in,atoms,3,3,0,3);
  openmx_tranb_ints(&in,species,3,3,0,3);
  openmx_tranb_ints(&in,cells,3,3,0,3);
  for (int i=0; i<3; ++i) {
    OpenMXTranbRegion *r=&archive->part[i];
    r->atoms=atoms[i];
    r->species=species[i];
    r->cells=cells[i];
    r->dimension=sizes[i+1];
    /* Dense transport kernels use int indices for matrix products. */
    if (r->atoms<=0 || r->species<=0 || r->cells<0 || r->cells==INT_MAX ||
        r->dimension<=0 || r->dimension>INT_MAX/r->dimension || r->atoms>r->dimension)
      openmx_tranb_error(&in.first,"invalid dimensions");
  }
  archive->region=openmx_tranb_vector(&in,atoms[0]+1,1);
  archive->original=openmx_tranb_vector(&in,atoms[0]+1,1);
  for (int i=0; i<3; ++i) openmx_tranb_region(&in,&archive->part[i],archive->spin,i==0);
  for (int a=1; a<=atoms[0]; ++a) {
    int id=archive->original[a], region=archive->region[a];
    for (int k=1; k<=2; ++k) {
      if (region%10!=k+1 && region!=6) continue;
      OpenMXTranbRegion *lead=&archive->part[k], *center=&archive->part[0];
      if (id<1 || id>lead->atoms ||
          lead->orbitals[lead->type[id]]!=center->orbitals[center->type[a]])
        openmx_tranb_error(&in.first,"invalid electrode mapping");
    }
  }
  if (fclose(in.first.fp) || (other && fclose(in.second.fp)))
    openmx_tranb_error(&in.first,"cannot close file");
}

static inline void openmx_tranb_release_matrix(const OpenMXTranbRegion *r,
                                               double *****matrix, int planes)
{
  if (!matrix) return;
  for (int k=0; k<planes; ++k) {
    for (int a=1; a<=r->atoms; ++a) {
      for (int h=0; h<=r->neighbors[a]; ++h) {
        free(matrix[k][a][h][0]);
        free(matrix[k][a][h]);
      }
      free(matrix[k][a]);
    }
    free(matrix[k]);
  }
  free(matrix);
}

static inline void openmx_tranb_release(OpenMXTranb *archive)
{
  for (int i=0; i<3; ++i) {
    OpenMXTranbRegion *r=&archive->part[i];
    openmx_tranb_release_matrix(r,r->overlap,4);
    openmx_tranb_release_matrix(r,r->hamiltonian,archive->spin+1);
    openmx_tranb_release_matrix(r,r->imaginary,3);
    openmx_tranb_release_matrix(r,r->kinetic,4);
    for (int a=0; a<=r->atoms; ++a) {
      free(r->atom[a]);
      free(r->cell[a]);
    }
    for (int j=0; j<=r->cells; ++j) free(r->translation[j]);
    free(r->translation);
    free(r->atom);
    free(r->cell);
    free(r->type);
    free(r->orbitals);
    free(r->neighbors);
  }
  free(archive->region);
  free(archive->original);
}

/* Use the same two directory spellings and path limits as Input_std.
   The normal name is a stem. Interpolation file names include the suffix. */
static inline void openmx_tranb_from_input(OpenMXTranb *archive, const char *input,
                                           char *directory, char *name, int nc, int print, double ev)
{
  char stem[YOUSO10], one[YOUSO10], two[YOUSO10];
  char path[2*YOUSO10+8], other[2*YOUSO10+8];
  double weights[2], defaults[2]={1,0};
  int interpolate;
  if (!input_open(input)) openmx_fatal_exit();
  input_string_n("System.CurrentDirectory",directory,YOUSO10,"./");
  if (!strcmp(directory,"./"))
    input_string_n("System.CurrrentDirectory",directory,YOUSO10,"./");
  input_string_n("System.Name",name,YOUSO10,"default");
  size_t n=strlen(directory);
  if (!n || n+1>=YOUSO10) openmx_fatal_exit();
  if (directory[n-1]!='/') {
    directory[n++]='/';
    directory[n]='\0';
  }
  input_logical("NEGF.tran.interpolate",&interpolate,0);
  input_string_n("NEGF.tranb.file",stem,sizeof(stem),name);
  input_string_n("NEGF.tran.interpolate.file1",one,sizeof(one),"file1.tranb1");
  input_string_n("NEGF.tran.interpolate.file2",two,sizeof(two),"file2.tranb2");
  input_doublev("NEGF.tran.interpolate.coes",2,weights,defaults);
  if (input_errorCount() || n+2*strlen(name)+64>=YOUSO10 ||
      !isfinite(weights[0]+weights[1]) || fabs(weights[0]+weights[1]-1)>1.0e-9) {
    fprintf(stderr,"Invalid NEGF transport path or interpolation coefficients.\n");
    openmx_fatal_exit();
  }
  input_close();
  if (interpolate) {
    snprintf(path,sizeof(path),"%s%s",directory,one);
    snprintf(other,sizeof(other),"%s%s",directory,two);
  }
  else snprintf(path,sizeof(path),"%s%s.tranb",directory,stem);
  openmx_tranb_load(archive,path,interpolate ? other : NULL,weights[0],weights[1],nc,print,ev);
}
#endif
