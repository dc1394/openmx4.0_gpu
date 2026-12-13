#ifndef OPENMX_EXX_ANDERSON_H
#define OPENMX_EXX_ANDERSON_H
#include <math.h>
#include <stddef.h>

enum { OPENMX_EXX_HISTORY=8, OPENMX_EXX_PANEL=128 };

/* Streaming Householder QR on [delta F | F]. Keep only the triangular
   factor between panels. Store the newest differences first so dropping
   older, dependent columns needs no second pass over the matrices. */
static inline int openmx_exx_anderson(int depth, int channels, size_t size,
    int latest, double *const *residual, double *coefficients)
{
    if (depth<=0 || depth>OPENMX_EXX_HISTORY || depth>latest ||
        channels<1 || channels>2 || !size || !residual || !coefficients) return 0;
    double a[OPENMX_EXX_HISTORY+1][OPENMX_EXX_PANEL+OPENMX_EXX_HISTORY]={{0}};
    for (int spin=0;spin<channels;++spin) {
        for (size_t first=0;first<size;) {
            const int n=size-first<OPENMX_EXX_PANEL ? (int)(size-first) : OPENMX_EXX_PANEL;
            const int rows=n+depth;
            for (int j=0;j<=depth;++j) {
                const int k=2*(latest-(j==depth?0:j))+spin;
                const double *newer=residual[k]+first;
                const double *older=j==depth ? NULL : residual[k-2]+first;
                for (int i=0;i<n;++i) a[j][depth+i]=newer[i]-(older ? older[i] : 0.0);
            }
            first+=(size_t)n;
            for (int j=0;j<depth;++j) {
                double *v=a[j];
                double scale=0.0;
                for (int i=j;i<rows;++i) {
                    if (!isfinite(v[i])) return 0;
                    if (fabs(v[i])>scale) scale=fabs(v[i]);
                }
                if (!scale) continue;
                double square=0.0;
                for (int i=j;i<rows;++i) {
                    v[i]/=scale;
                    square+=v[i]*v[i];
                }
                const double diag=-copysign(sqrt(square),v[j]);
                v[j]-=diag;
                const double inv=1.0/(diag*v[j]);
                for (int k=j+1;k<=depth;++k) {
                    double dot=0.0;
                    for (int i=j;i<rows;++i) dot+=v[i]*a[k][i];
                    const double weight=dot*inv;
                    for (int i=j;i<rows;++i) a[k][i]+=weight*v[i];
                }
                v[j]=diag*scale;
                for (int i=j+1;i<depth;++i) v[i]=0.0;
            }
        }
    }

    for (int d=depth;d>0;--d) {
        double largest=0.0,norm=0.0;
        for (int j=0;j<d;++j) if (fabs(a[j][j])>largest) largest=fabs(a[j][j]);
        int ok=1;
        for (int j=d-1;j>=0;--j) {
            if (!(fabs(a[j][j])>1e-6*largest)) {ok=0;break;}
            double rhs=a[depth][j];
            for (int k=j+1;k<d;++k) rhs-=a[k][j]*coefficients[d-1-k];
            const double c=rhs/a[j][j];
            /* Bound amplification of noise in nearly stationary builds. */
            norm+=fabs(c);
            if (!(norm<=32.0)) {ok=0;break;}
            coefficients[d-1-j]=c;
        }
        if (ok) return d;
    }
    return 0;
}
#endif
