#include "openmx_wannier_rotation.h"
#include <stdio.h>

#define CHECK(e) do { if (!(e)) { fprintf(stderr,"line %d: %s\n",__LINE__,#e); return 1; } } while (0)

int main(void)
{
    double m[7][7],a,b,g;
    CHECK(!openmx_wannier_angles(0,0,0,1,0,0,&a,&b,&g));
    CHECK(!openmx_wannier_angles(1,0,0,1,0,0,&a,&b,&g));
    CHECK(!openmx_wannier_angles(0,0,1,NAN,0,0,&a,&b,&g));
    CHECK(openmx_wannier_angles(1,0,0,0,1,0,&a,&b,&g));
    CHECK(fabs(g-acos(0.0))<1e-15 && a==0);
    for (int l=0;l<=3;++l) {
        CHECK(openmx_wannier_rotation(0,0,0,l,m));
        for (int i=0;i<=2*l;++i) for (int j=0;j<=2*l;++j)
            CHECK(fabs(m[i][j]-(i==j))<1e-14);
        CHECK(openmx_wannier_rotation(0.8,1.3,2.2,l,m));
        for (int i=0;i<=2*l;++i) for (int j=0;j<=2*l;++j) {
            double dot=0;
            for (int k=0;k<=2*l;++k) dot+=m[i][k]*m[j][k];
            CHECK(fabs(dot-(i==j))<1e-14);
        }
    }
    CHECK(openmx_wannier_rotation(acos(0.),0,0,3,m));
    CHECK(fabs(m[0][0]-1)<1e-14 && fabs(m[3][3]+1)<1e-14);
    CHECK(fabs(m[2][1]+m[6][5])<1e-14 && fabs(m[2][1])>0.99);
    return 0;
}
