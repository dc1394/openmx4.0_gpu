#include "openmx_core_hermitian.h"
#include "allocation_faults.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
void check(bool ok, const char* message)
{
    if (ok) return;
    std::fprintf(stderr,"Hermitian selection: %s\n",message);
    std::exit(1);
}

constexpr int order=5, requested=3;
using Rows = std::array<std::array<dcomplex,order+2>,order>;
dcomplex* row(void* a,int i) { return (*static_cast<Rows*>(a))[order-1-i].data()+1; }
dcomplex input(int i, int j) { return {double(i+j+3),double(i-j)}; }
dcomplex vector(int i,int j) { return i==(j+1)%order ? dcomplex{0.6,0.8} : dcomplex{}; }
bool equal(dcomplex a,dcomplex b) { return a.r==b.r && a.i==b.i; }

void verify_input(const dcomplex* a)
{
    for (int i=0; i<order; ++i)
        for (int j=0; j<order; ++j)
            check(equal(a[j*order+i],input(i,j)),"packed input changed");
}

enum class Mode { normal, query, bad_work, partial, fail, unsorted, nan, bad_vector };

template<Mode mode>
void select_range(char* job,char* range,char* lower,int* n,dcomplex* a,int* ld,double*,double*,
                  int* first,int* last,double*,int* found,double* w,dcomplex* z,int* ldz,
                  dcomplex* work,int* lw,double* r,int* iw,int* failed,int* info)
{
    check(*n==order && *ld==order && *first==1 && *last==requested && *range=='I' &&
          *lower=='L' && *ldz==(*job=='V' ? order : 1),"range arguments");
    if (*lw==-1) {
        *info=mode==Mode::query ? -1 : 0;
        work->r=mode==Mode::bad_work ? std::numeric_limits<double>::infinity() : 40;
        return;
    }
    verify_input(a);
    check(*lw==40,"workspace query ignored");
    work[*lw-1]={};
    r[7*order-1]=0;
    iw[5*order-1]=0;
    failed[order-1]=0;
    std::fill_n(a,order*order,dcomplex{-9,-9});
    *found=mode==Mode::partial ? requested-1 : requested;
    *info=mode==Mode::fail ? 2 : 0;
    for (int j=0; j<*found; ++j) {
        w[j]=j-1;
        if (*job=='V') {
            for (int i=0; i<order; ++i) z[j*order+i]=vector(i,j);
        }
    }
    if (mode==Mode::unsorted) w[1]=-5;
    if (mode==Mode::nan) w[2]=std::numeric_limits<double>::quiet_NaN();
    if (mode==Mode::bad_vector) z[1]={};
}

template<bool fail>
int device(dcomplex* a,double* w,int n,int wanted)
{
    check(n==order && wanted==requested,"device dimensions");
    verify_input(a);
    for (int j=0; j<wanted; ++j) {
        w[j]=j-1;
        for (int i=0; i<n; ++i) a[j*n+i]=vector(i,j);
    }
    if (fail) {
        w[0]=-99;
        a[0]={4,5};
        return -7;
    }
    return 0;
}

void reduce(char*,int*,dcomplex* a,int*,double* d,double* e,dcomplex*,dcomplex* work,int* lw,int* info)
{
    *info=0;
    if (*lw==-1) { work->r=16; return; }
    verify_input(a);
    check(*lw>=16,"short reduction work");
    std::fill_n(e,order-1,0.0);
    for (int i=0; i<order; ++i) d[i]=i-1;
}

template<bool fail>
void qr(char* comp,int* n,double*,double*,double* z,int* ld,double*,int* info)
{
    check(*n==order,"retry order");
    if (*comp=='I') {
        check(*ld==order,"QR leading dimension");
        for (int i=0; i<order*order; ++i) z[i]=(i%(order+1)==0);
    }
    *info=fail ? 3 : 0;
}

void transform(char* side,char* lower,char* op,int* n,int* cols,dcomplex*,int*,dcomplex*,
               dcomplex* z,int* ld,dcomplex* work,int* lw,int* info)
{
    *info=0;
    if (*lw==-1) { work->r=22; return; }
    check(*side=='L' && *lower=='L' && *op=='N' && *n==order && *cols==requested &&
          *ld==order && *lw>=22,"back-transformation arguments");
    for (int j=0; j<*cols; ++j)
        for (int i=0; i<*n; ++i) {
            check(equal(z[j*order+i],{double(i==j),0}),"tridiagonal vectors");
            z[j*order+i]=vector(i,j);
        }
}

void exercise(OpenMXZheevx* select,OpenMXHermitianDevice* gpu,bool vectors,
              bool retry,bool success,long budget=-1)
{
    Rows a{};
    for (int i=0; i<order; ++i)
        for (int j=0; j<order; ++j) row(&a,i)[j]=input(i,j);
    const auto original=a;
    double w[requested+2]{12,12,12,12,12};
    OpenMXHermitianProblem p{order,requested,vectors,6.e-15,&a,row,w+1};
    OpenMXHermitianOps ops{select,gpu,retry ? reduce : nullptr,transform,
                           {OPENMX_DSTEQR,nullptr,nullptr,nullptr,success ? qr<false> : qr<true>}};
    char message[128];
    openmx::test::fail_allocation_after(budget);
    const int ok=openmx_core_hermitian_lowest(&p,&ops,message,sizeof(message));
    openmx::test::fail_allocation_after(-1);
    check(ok==success && (*message==0)==success,"solver status");
    for (int i=0; i<order; ++i)
        for (int j=0; j<order+2; ++j) {
            const bool change=success && vectors && j>0 && j<=requested;
            check(equal(a[i][j],change ? vector(order-i-1,j-1) : original[i][j]),
                  "matrix changed outside result");
        }
    for (int j=0; j<requested+2; ++j)
        check(w[j]==(success && j>0 && j<=requested ? j-2 : 12),"eigenvalue bounds");
    p.n=INT_MAX;
    check(!openmx_core_hermitian_lowest(&p,&ops,nullptr,0),"order overflow");
    p.n=order;
    p.wanted=order+1;
    check(!openmx_core_hermitian_lowest(&p,&ops,nullptr,0),"invalid range");
}
} // namespace

int main()
{
    for (bool vectors : {false,true}) {
        exercise(select_range<Mode::normal>,nullptr,vectors,false,true);
        exercise(nullptr,device<false>,vectors,false,true);
        exercise(nullptr,device<true>,vectors,true,true);
        exercise(nullptr,device<true>,vectors,true,false);
        for (OpenMXZheevx* bad : {select_range<Mode::query>,select_range<Mode::bad_work>,select_range<Mode::partial>,
                select_range<Mode::fail>,select_range<Mode::unsorted>,select_range<Mode::nan>}) {
            exercise(bad,nullptr,vectors,true,true);
            exercise(bad,nullptr,vectors,true,false);
        }
        for (long budget : {0,2,5})
            exercise(select_range<Mode::normal>,nullptr,vectors,false,false,budget);
    }
    exercise(select_range<Mode::bad_vector>,nullptr,true,true,true);
    exercise(select_range<Mode::bad_vector>,nullptr,true,true,false);
}
