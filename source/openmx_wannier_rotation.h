/* Z-Y-Z Euler angles and OpenMX real spherical harmonic rotations. */
#ifndef OPENMX_WANNIER_ROTATION_H
#define OPENMX_WANNIER_ROTATION_H
#include <math.h>

static inline int openmx_wannier_angles(double zx,double zy,double zz,
    double xx,double xy,double xz,double *alpha,double *beta,double *gamma)
{
    const double zn=hypot(hypot(zx,zy),zz), xn=hypot(hypot(xx,xy),xz);
    if (!(zn>0) || !(xn>0) || !isfinite(zn) || !isfinite(xn)) return 0;
    zx/=zn; zy/=zn; zz/=zn;
    xx/=xn; xy/=xn; xz/=xn;
    if (fabs(zx*xx+zy*xy+zz*xz)>1e-6) return 0;

    const double radial=hypot(zx,zy);
    *beta=atan2(radial,zz);
    if (radial==0) {
        /* Only one in-plane rotation is determined at the poles. */
        *alpha=zz>0 ? atan2(xy,xx) : atan2(-xy,-xx);
        *gamma=0;
    } else {
        *alpha=atan2(zy,zx);
        /* Project x onto e_phi and e_theta, avoiding division by sin(alpha)
           or sin(beta), including for a frame in the xz plane. */
        const double ca=zx/radial, sa=zy/radial;
        *gamma=atan2(xy*ca-xx*sa,zz*(xx*ca+xy*sa)-radial*xz);
    }
    if (*alpha<0) *alpha+=2.0*acos(-1.0);
    if (*gamma<0) *gamma+=2.0*acos(-1.0);
    return 1;
}

/* U^H D^T U, retaining the original Wigner phase and the OpenMX order
   p=(x,y,z), d=(z2,x2-y2,xy,xz,yz), f=(0,1c,1s,2c,2s,3c,3s). */
static inline int openmx_wannier_rotation(double alpha,double beta,double gamma,
                                          int l,double out[7][7])
{
    typedef struct { double r,i; } Pair;
    const double fact[]={1.,1.,2.,6.,24.,120.,720.};
    const int columns[4][4]={{0},{2,0},{0,3,1},{0,1,3,5}};
    Pair u[7][7]={0}, d[7][7]={0}, t[7][7]={0};
    if (l<0 || l>3 || !isfinite(alpha) || !isfinite(beta) || !isfinite(gamma)) return 0;
    const int n=2*l+1;
    const double c=cos(beta/2),s=sin(beta/2),a=1/sqrt(2.);
    u[l][columns[l][0]].r=1.0;
    for (int m=1;m<=l;++m) {
        const int col=columns[l][m];
        u[l-m][col].r=u[l-m][col+1].i=(m%2 ? -a : a);
        u[l+m][col].r=a;
        u[l+m][col+1].i=-a;
    }
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
        const int p=l-i,m=l-j;
        const double scale=sqrt(fact[l+m]*fact[l-m]*fact[l+p]*fact[l-p]);
        double sum=0;
        for (int k=m>p ? m-p : 0;k<=l-p && k<=l+m;++k) {
            const int r=2*l+m-p-2*k, q=2*k+p-m;
            const double term=(r ? pow(c,r) : 1.)*(q ? pow(s,q) : 1.)
                           /(fact[l-p-k]*fact[l+m-k]*fact[k+p-m]*fact[k]);
            sum+=(k+p-m)%2 ? -term : term;
        }
        d[i][j].r=scale*sum*cos(p*alpha+m*gamma);
        d[i][j].i=-scale*sum*sin(p*alpha+m*gamma);
    }
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) for (int k=0;k<n;++k) {
        t[i][j].r+=u[k][i].r*d[j][k].r+u[k][i].i*d[j][k].i;
        t[i][j].i+=u[k][i].r*d[j][k].i-u[k][i].i*d[j][k].r;
    }
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
        double real=0,imag=0;
        for (int k=0;k<n;++k) {
            real+=t[i][k].r*u[k][j].r-t[i][k].i*u[k][j].i;
            imag+=t[i][k].r*u[k][j].i+t[i][k].i*u[k][j].r;
        }
        if (!isfinite(real) || !isfinite(imag) || fabs(imag)>1e-8) return 0;
        out[i][j]=real;
    }
    return 1;
}
#endif
