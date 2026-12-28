#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "openmx_basis_harmonics.h"
#include "native_helpers.inc"

static void check(bool ok, int line)
{
  if (!ok) {
    fprintf(stderr,"Numerical regression at line %d\\n",line);
    exit(1);
  }
}
#define CHECK(expr) check((expr),__LINE__)

static void poles()
{
  // Y(1, +/-1) = -/+ sqrt(3/8pi) (x +/- iy) on the unit sphere.
  const double pi=acos(-1.0), scale=sqrt(3.0/(8*pi));
  const double angles[]={0,1e-10,pi-1e-10,pi};
  const double azimuths[]={0,.81,-1.9};
  for (double t : angles) for (double p : azimuths) for (int m=-1;m<=1;m+=2) {
    double value[2],dt[2],dp[2];
    OpenMX_TwoCenterSH(1,m,t,p,value,dt,dp);
    for (int i=0;i<2;++i) {
      const double azimuth=dp[i]/(fabs(sin(t))<1e-13 ? 1.0 : sin(t));
      const double x=cos(t)*cos(p)*dt[i]-sin(p)*azimuth;
      const double y=cos(t)*sin(p)*dt[i]+cos(p)*azimuth;
      CHECK(fabs(x-(i==0 ? -m*scale : 0))<1e-12);
      CHECK(fabs(y-(i==1 ? -scale : 0))<1e-12);
    }
  }
}

static void grid()
{
  // The gradient of a quadratic on a skew grid is exact at the centre.
  // Rotate both the cell and the gradient and check the accelerator layout.
  const double cell[][3]={{1.83,1.76,.06},{1.74,.05,1.81},{.04,1.79,1.75}};
  const int row[]={9,3,1};
  const double angles[]={0,.1,1.2};
  for (double t : angles) {
    double g[4][4]={},weights[27*27];
    const double gradient[]={2*cos(t)-sin(t),2*sin(t)+cos(t),-3};
    for (int k=0;k<3;++k) {
      g[k+1][1]=cos(t)*cell[k][0]-sin(t)*cell[k][1];
      g[k+1][2]=sin(t)*cell[k][0]+cos(t)*cell[k][1];
      g[k+1][3]=cell[k][2];
    }
    SXG_gradient_weights(g,weights);
    for (int d=0;d<3;++d) {
      double value=0;
      const double *w=weights+27*row[d];
      for (int k=0;k<27;++k) {
        double v=3;
        for (int j=0;j<3;++j) {
          const double x=(k/9-1)*g[1][j+1]+(k/3%3-1)*g[2][j+1]+(k%3-1)*g[3][j+1];
          v+=x*(gradient[j]+x);
        }
        CHECK(w[k]==-w[26-k]);
        value+=w[k]*v;
      }
      CHECK(fabs(value-gradient[d])<1e-12);
    }
  }
}

static void dynamics()
{
  for (int atom=1;atom<=1000;++atom) for (int axis=1;axis<=3;++axis) {
    const double u=langevin_uniform(23,atom,axis,0);
    CHECK(u>0 && u<1 && isfinite(log(u)));
    CHECK(u!=langevin_uniform(23,atom,axis,1));
    CHECK(u!=langevin_uniform(24,atom,axis,0));
    CHECK(u!=langevin_uniform(23,atom+1,axis,0));
  }
  double values[]={1,2,NAN};
  FILE *fp=tmpfile();
  CHECK(fp && geometry_block(fp,1,values,3));
  rewind(fp);
  double copy[4];
  CHECK(geometry_block(fp,0,copy,2) && copy[0]==1 && copy[1]==2);
  rewind(fp);
  CHECK(!geometry_block(fp,0,copy,3));
  rewind(fp);
  CHECK(!geometry_block(fp,0,copy,4));
  fclose(fp);
}

int main()
{
  poles();
  grid();
  dynamics();
}
