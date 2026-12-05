// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the Windows integral packing and scatter against independent scalar
// quadratures. The real BLAS product here runs on the host so CI needs no GPU.
#include "windows_matrix.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

extern "C" void dgemm_(const char *,const char *,const int *,const int *,const int *,
                      const double *,const double *,const int *,const double *,const int *,
                      const double *,double *,const int *);
namespace {
OpenMXWindowsStage active;
int consumed, calls, reject;
void check(bool ok) { if (!ok) throw std::runtime_error("integral regression"); }
void near(double x,double y) { check(std::abs(x-y) <= 2e-12*(1+std::abs(y))); }
void begin(OpenMXWindowsStage which) { active=which; consumed=0; calls=0; reject=0; }
}
extern "C" int openmx_windows_stage_enabled(OpenMXWindowsStage s) { return active==s; }
extern "C" void openmx_windows_stage_used(OpenMXWindowsStage s) { check(active==s); ++consumed; }
extern "C" int openmx_windows_product(OpenMXWindowsStage s,int m,int n,int k,const double *a,int lda,
                                      const double *b,int ldb,double *c,int ldc) {
    if (!openmx_windows_stage_enabled(s) || ++calls==reject) return 0;
    const char op='N';
    const double one=1.0,zero=0.0;
    dgemm_(&op,&op,&m,&n,&k,&one,a,&lda,b,&ldb,&zero,c,&ldc);
    return 1;
}
namespace {
constexpr int points=9, combos=3, orders=4, ld=5, bld=11, outld=6;
void two_center(bool kinetic,bool onsite) {
    begin(kinetic ? OMX_OVERLAP : OMX_NONLOCAL);
    double k[points], left[points*ld],right[points*ld],sb[orders*bld],dsb[orders*bld];
    std::array<std::array<double,orders*outld>,4> result;
    for (auto &r: result) r.fill(42.0);
    const double h=0.37;
    for (int i=0;i<points;++i) {
        k[i]=0.21+0.3*i;
        for (int j=0;j<ld;++j) {
            left[i*ld+j]=std::sin(i-j*0.21);
            right[i*ld+j]=std::cos(0.17*i+j);
        }
        for (int l=0;l<orders;++l) {
            sb[l*bld+i]=std::cos(l-0.4*i);
            dsb[l*bld+i]=std::sin(l*0.8+i);
        }
    }
    OpenMXVnaOverlapRadial ov={points,orders,combos,onsite,h,k,left,right,ld,sb,dsb,bld,
                               {result[0].data(),result[1].data(),result[2].data(),result[3].data()},outld};
    OpenMXVnaNonlocalRadial nl={points,orders,combos,onsite,h,k,left,right,ld,sb,dsb,bld,
                                {result[0].data(),result[1].data()},outld};
    auto run=[&] { return kinetic ? openmx_windows_overlap(&ov) : openmx_windows_nonlocal(&nl); };
    check(run() && consumed==1);
    for (int t=0;t<(kinetic?4:2);++t) for (int l=0;l<orders;++l) {
        for (int j=0;j<outld;++j) {
            if (j>=combos) { check(result[t][l*outld+j]==42.0); continue; }
            double sum=0;
            const bool derivative=kinetic ? t>=2 : t==1;
            for (int i=0;i<points;++i) {
                double term=(i==0 || i==points-1 ? 0.5 : 1.0)*h*k[i]*k[i]*left[i*ld+j];
                term*=derivative ? k[i]*dsb[l*bld+i] : sb[l*bld+i];
                term*=right[i*ld+j];
                if (kinetic && t%2) term*=k[i]*k[i];
                if (!onsite || !derivative) sum+=term;
            }
            near(result[t][l*outld+j],sum);
        }
    }
    reject=calls+1; check(!run() && consumed==1);
    active=OMX_STAGE_NONE; check(!run() && consumed==1);
}
void vna() {
    begin(OMX_VNA);
    double t[points*ld], w[orders*2*bld], x[orders*outld], dx[orders*outld];
    for (int i=0;i<points*ld;++i) t[i]=std::sin(0.1*i);
    for (int i=0;i<orders*2*bld;++i) w[i]=std::cos(0.35*i);
    std::fill_n(x,orders*outld,42); std::fill_n(dx,orders*outld,42);
    OpenMXVnaContract q={points,combos,orders,ld,outld,t,w,w+bld,x,dx,2*bld};
    check(openmx_windows_vna(&q) && calls==2 && consumed==1);
    for (int m=0;m<orders;++m) for (int row=0;row<outld;++row) for (int d=0;d<2;++d) {
        const double actual=(d?dx:x)[m*outld+row];
        if (row>=combos) { check(actual==42); continue; }
        double sum=0;
        for (int i=0;i<points;++i) sum+=w[(2*m+d)*bld+i]*t[i*ld+row];
        near(actual,sum);
    }
    reject=calls+2; check(!openmx_windows_vna(&q) && consumed==1);
}
}
int main() {
    try {
        for (bool kinetic: {true,false}) for (bool onsite: {false,true}) two_center(kinetic,onsite);
        vna();
        std::puts("FP64 overlap, kinetic, nonlocal and VNA quadratures agree with scalar sums.");
    } catch (const std::exception &ex) {
        std::fprintf(stderr,"%s\n",ex.what()); return 1;
    }
}
