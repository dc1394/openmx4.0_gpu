// SPDX-License-Identifier: GPL-3.0-or-later
#include "force_task.h"
#ifdef __CUDACC_RTC__
#define OMX_FORCE_INLINE __device__ __forceinline__
#else
#include <cmath>
#define OMX_FORCE_INLINE static inline
#endif

/* Same logarithmic four-sample Hermite interpolation and origin/Coulomb
   continuations as OpenMX VH_AtomF / Dr_VH_AtomF. */
OMX_FORCE_INLINE void neutral_potential(const OpenMXForceTask &q,const double *xv,const double *rv,
                                        const double *v,double x,double r,double &value,double &slope) {
    const int n=q.cols;
    if (x>=xv[n-1]) { value=q.charge/r; slope=-q.charge/r/r; return; }
    if (r<rv[0]) { value=q.origin_a*r*r+q.origin_b; slope=2*q.origin_a*r; return; }
    if (x<xv[0]) x=xv[0];
    const double scale=(n-1.0)/(xv[n-1]-xv[0]);
    const double t=scale*(x-xv[0]);
    if (t>=n-1.0) {value=v[n]; slope=0.5*(v[n+1]-v[n-1])*scale/r; return;}
    const int i=int(t);
    const double dt=t-i, a=v[i+3]-v[i]-3*(v[i+2]-v[i+1]);
    const double b=-v[i+3]+4*v[i+2]-5*v[i+1]+2*v[i], c=v[i+2]-v[i];
    value=0.5*((a*dt+b)*dt+c)*dt+v[i+1];
    slope=0.5*((3*a*dt+2*b)*dt+c)*scale/r;
}

OMX_FORCE_INLINE void force_item(const OpenMXForceTask &q,const double *a,double *out,int idx) {
    if(q.op==OMX_GRID_TRACE) {
        const double *dm=a, *neighbor=a+q.offset[1]+(size_t)idx*q.cols;
        const double *deriv=a+q.offset[2]+(size_t)idx*q.rows*3;
        const double *potential=a+q.offset[3]+(size_t)idx*q.spins;
        double f[3]={0,0,0};
        for(int s=0;s<q.spins;++s) {
            double v[3]={0,0,0};
            for(int i=0;i<q.rows;++i) {
                const double *row=dm+((size_t)s*q.rows+i)*q.cols;
                double d=0;
                for(int j=0;j<q.cols;++j) d+=neighbor[j]*row[j];
                for(int ax=0;ax<3;++ax) v[ax]+=deriv[i*3+ax]*d;
            }
            for(int ax=0;ax<3;++ax) f[ax]+=v[ax]*potential[s];
        }
        for(int ax=0;ax<3;++ax) out[(size_t)idx*3+ax]=f[ax];
    } else if(q.op==OMX_VNA_PROJECTOR) {
        const int m=idx/q.cols,n=idx%q.cols;
        const int k=q.points;
        for(int ax=0;ax<3;++ax) {
            const double *dc=a+q.offset[ax]+(size_t)m*k,*v=a+q.offset[3]+(size_t)n*k;
            double sum=0;
            for(int l=0;l<k;++l) {
                double first=dc[l]*v[l];
                if(q.fp32) first=(float)first;
                if(q.terms==1) sum+=first;
                else {
                    double second=a[q.offset[4]+(size_t)m*k+l]*a[q.offset[5+ax]+(size_t)n*k+l];
                    if(q.fp32) second=(float)second;
                    sum-=first+second;
                }
            }
            out[(size_t)idx*3+ax]=sum;
        }
    } else if(q.op==OMX_ION_PAIRS) {
        const double *pair=a+(size_t)5*idx;
        double r=pair[1]<1e-10?1e-10:pair[1], energy=pair[0]/r;
        out[(size_t)4*idx]=energy;
        for(int ax=0;ax<3;++ax) out[(size_t)4*idx+1+ax]=-(pair[2+ax]/r)*(energy/r);
    } else if(q.op==OMX_NEUTRAL_POINTS) {
        const double *p=a+q.offset[3]+(size_t)5*idx;
        double z=p[2]-q.separation,r2=p[0]*p[0]+p[1]*p[1]+z*z;
        double r=sqrt(r2),x=0.5*log(r2),v,d;
        if(r<1e-10)r=1e-10;
        neutral_potential(q,a,a+q.offset[1],a+q.offset[2],x,r,v,d);
        out[(size_t)idx*2]=p[4]*v*p[3];
        out[(size_t)idx*2+1]=q.derivative ? -p[4]*p[3]*d*z/r : 0.0;
    }
}
#ifdef __CUDACC_RTC__
extern "C" __global__ void openmx_force_items(OpenMXForceTask q,const double *a,double *out,int count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(unsigned)count) force_item(q,a,out,(int)i);
}
#endif
