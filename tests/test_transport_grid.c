/* Interpolation uses the energy relative to the left lead. */
#include "openmx_transport_grid.h"
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

int main(void)
{
  const double up[]={-3,1,0.001}, down[]={1,-3,0.001}, equal[]={1,1,0.001};
  double mu[]={5,5}, f;
  int lower;
  CHECK(openmx_conductance_interval(up,3,mu,&lower,&f) && lower==1 && f==0.5);
  CHECK(openmx_conductance_interval(down,3,mu,&lower,&f) && lower==0 && f==0.5);
  CHECK(!openmx_conductance_interval(equal,3,mu,&lower,&f));
  CHECK(!openmx_conductance_interval(up,1,mu,&lower,&f));
  mu[1]=7;
  CHECK(openmx_conductance_interval(up,3,mu,&lower,&f) && lower==1 && f==1);
  CHECK(openmx_conductance_interval(down,3,mu,&lower,&f) && lower==0 && f==0);
  CHECK(openmx_conductance_interval(equal,2,mu,&lower,&f) && lower==0 && f==0);
  mu[1]=-1;
  CHECK(openmx_conductance_interval(up,3,mu,&lower,&f) && lower==0 && f==0);
  CHECK(openmx_conductance_interval(down,3,mu,&lower,&f) && lower==1 && f==1);
  mu[1]=-2;
  CHECK(!openmx_conductance_interval(up,3,mu,&lower,&f));
  mu[1]=8;
  CHECK(!openmx_conductance_interval(down,3,mu,&lower,&f));
  mu[1]=NAN;
  CHECK(!openmx_conductance_interval(up,3,mu,&lower,&f));
  double left,right;
  int steps;
  CHECK(!openmx_current_window(mu,100,0.02,1e-8,&left,&right,&steps));
  mu[1]=5;
  CHECK(openmx_current_window(mu,100,0.02,1e-8,&left,&right,&steps));
  CHECK(left==5 && right==5 && steps==0);
  mu[1]=4;
  CHECK(openmx_current_window(mu,100,0.02,1e-8,&left,&right,&steps));
  CHECK(left+right==9 && right>5 && steps==(int)((right-left)/0.02));
  CHECK(openmx_fermi_difference(mu,100,right)<1e-8);
  CHECK(openmx_fermi_difference(mu,100,right-0.002)>=1e-8);
  CHECK(!openmx_current_window(mu,0,0.02,1e-8,&left,&right,&steps));
  CHECK(!openmx_current_window(mu,100,0,1e-8,&left,&right,&steps));
  CHECK(!openmx_current_window(mu,100,1e-12,1e-8,&left,&right,&steps));
  CHECK(!openmx_current_window(mu,100,0.02,0,&left,&right,&steps));
  return 0;
}
