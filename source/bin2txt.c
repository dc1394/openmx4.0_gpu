/**********************************************************************
  bin2txt.c:

  Log of bin2txt.c:

    29/Dec/2012  Released by T. Ozaki 
***********************************************************************/

#include "openmx_cube.h"

static int convert_cube(FILE *in, FILE *out)
{
  OpenMXCube cube;
  if (!openmx_cube_header(in,1,&cube,out,"")) return 0;
  fprintf(out,"%5d%12.6lf%12.6lf%12.6lf\n",cube.atoms,cube.origin[0],cube.origin[1],cube.origin[2]);
  for (int i=0; i<3; ++i)
    fprintf(out,"%5d%12.6lf%12.6lf%12.6lf\n",cube.n[i],cube.step[i][0],cube.step[i][1],cube.step[i][2]);
  for (int i=0; i<cube.atoms; ++i) {
    double a[5];
    if (!openmx_cube_atom(in,1,a)) return 0;
    fprintf(out,"%5d%12.6lf%12.6lf%12.6lf%12.6lf\n",(int)a[0],a[1],a[2],a[3],a[4]);
  }
  const size_t width=(size_t)cube.n[2];
  double *row=malloc(width*sizeof(double));
  if (!row) return 0;
  int ok=1;
  for (size_t i=0; ok && i<cube.points; i+=width) {
    ok=fread(row,sizeof(double),width,in)==width;
    for (size_t k=0; ok && k<width; ++k) {
      ok=isfinite(row[k]) && fprintf(out,"%13.3E",row[k])>0;
      if ((k+1)%6==0 || k+1==width) fputc('\n',out);
    }
  }
  free(row);
  return ok;
}

static int convert_xsf(FILE *fp1, FILE *fp2)
{
  int i,ct_AN,atomnum;
  int GridNum;
  double tv[4][4];
  double xyz[4];
  char clist[201]={0};
  double *dlist;

  if (fread(clist, sizeof(char), 200, fp1)!=200) return 0;
  fprintf(fp2,"%s",clist);
  if (fread(clist, sizeof(char), 200, fp1)!=200) return 0;
  fprintf(fp2,"%s",clist);

  if (fread(&tv[1][1], sizeof(double), 3, fp1)!=3) return 0;
  if (fread(&tv[2][1], sizeof(double), 3, fp1)!=3) return 0;
  if (fread(&tv[3][1], sizeof(double), 3, fp1)!=3) return 0;

  fprintf(fp2," %10.6f %10.6f %10.6f\n",tv[1][1], tv[1][2], tv[1][3]);
  fprintf(fp2," %10.6f %10.6f %10.6f\n",tv[2][1], tv[2][2], tv[2][3]);
  fprintf(fp2," %10.6f %10.6f %10.6f\n",tv[3][1], tv[3][2], tv[3][3]);

  if (fread(&atomnum, sizeof(int), 1, fp1)!=1) return 0;
  if (fread(&GridNum, sizeof(int), 1, fp1)!=1) return 0;
  if (GridNum<0 || GridNum>INT_MAX/6 || atomnum<0 || atomnum>=INT_MAX-GridNum) return 0;

  fprintf(fp2,"PRIMCOORD\n");
  fprintf(fp2,"%4d 1\n",atomnum+GridNum);

  /* fread Gxyz and fprintf them */

  for (ct_AN=1; ct_AN<=atomnum; ct_AN++){

    if (fread(clist, sizeof(char), 4, fp1)!=4) return 0;
    clist[4]=0;
    if (fread(&xyz[1], sizeof(double), 3, fp1)!=3) return 0;
    fprintf(fp2, "%s   %8.5f  %8.5f  %8.5f   0.0 0.0 0.0\n",
            clist,xyz[1],xyz[2],xyz[3]);
  }

  /* fread vector data on grid and fprintf them */

  dlist = (double*)malloc(sizeof(double)*GridNum*6);
  if (!dlist) return 0;
  if (fread(dlist, sizeof(double), GridNum*6, fp1)!=(size_t)(GridNum*6)) { free(dlist); return 0; }

  for (i=0; i<GridNum; i++){

    fprintf(fp2,"X %13.3E %13.3E %13.3E %13.3E %13.3E %13.3E\n",
            dlist[6*i  ],
            dlist[6*i+1],
            dlist[6*i+2],
            dlist[6*i+3],
            dlist[6*i+4],
            dlist[6*i+5]);
  }

  free(dlist);
  return 1;
}

static int convert_grid(FILE *fp1, FILE *fp2)
{
  int i,n,n1,n2,n3,Ngrid1,Ngrid2,Ngrid3;
  double x,y,z,*dlist;

  if (fread(&Ngrid1, sizeof(int), 1, fp1)!=1) return 0;
  if (fread(&Ngrid2, sizeof(int), 1, fp1)!=1) return 0;
  if (fread(&Ngrid3, sizeof(int), 1, fp1)!=1) return 0;
  if (Ngrid1<=0 || Ngrid2<=0 || Ngrid3<=0 || Ngrid2>INT_MAX/3/Ngrid3 || Ngrid1>INT_MAX/Ngrid2/Ngrid3) return 0;

  dlist = (double*)malloc(sizeof(double)*Ngrid2*Ngrid3*3);
  if (!dlist) return 0;

  n = 0;
  for (n1=0; n1<Ngrid1; n1++){

    if (fread(dlist, sizeof(double), Ngrid2*Ngrid3*3, fp1)!=(size_t)(Ngrid2*Ngrid3*3)) { free(dlist); return 0; }

    i = 0;
    for (n2=0; n2<Ngrid2; n2++){
      for (n3=0; n3<Ngrid3; n3++){
        x = dlist[i]; i++;
        y = dlist[i]; i++;
        z = dlist[i]; i++; n++;
        fprintf(fp2,"%5d  %19.12f %19.12f %19.12f\n", n-1,x,y,z);
      }
    }
  }

  free(dlist);
  return 1;
}

int main(int argc, char **argv)
{
  if (argc<2) {
    fprintf(stderr,"Usage: %s file.{cube,xsf,grid}.bin ...\n",argv[0]);
    return EXIT_FAILURE;
  }
  for (int i=1; i<argc; ++i) {
    const char *name=argv[i];
    int ok;
    printf("converting %s\n",name);
    if (openmx_ends_with(name,".cube.bin"))
      ok=openmx_convert_file(name,".bin","",1,convert_cube);
    else if (openmx_ends_with(name,".xsf.bin"))
      ok=openmx_convert_file(name,".bin","",1,convert_xsf);
    else if (openmx_ends_with(name,".grid.bin"))
      ok=openmx_convert_file(name,".bin","",1,convert_grid);
    else {
      fprintf(stderr,"Unsupported input file %s.\n",name);
      return EXIT_FAILURE;
    }
    if (!ok) return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
