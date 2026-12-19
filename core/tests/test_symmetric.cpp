#include "openmx_core_symmetric.h"
#include "allocation_faults.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
void check(bool ok, const char* what)
{
    if (!ok) {
        std::fprintf(stderr,"symmetric solver: %s\n",what);
        std::exit(1);
    }
}

constexpr int n=5, stride=n+2;
constexpr double guard=-1234.0;
using Matrix=std::array<double,stride*stride>;
double* row(void* m,int i) { return static_cast<Matrix*>(m)->data()+(i+1)*stride+1; }
double input(int i,int j) { return 100*i+j; }
double column(int i,int j) { return i==(j+1)%n ? -1 : 0; }
void verify(const double* a,bool device=false)
{
    for (int i=0; i<n; ++i)
        for (int j=device ? 0 : i; j<n; ++j)
            check(a[i*n+j]==input(std::min(i,j),std::max(i,j)),"overwritten input reused");
}

enum class Mode { ok, query, short_count, failed, duplicate, nan };
template<Mode mode>
void output(double* z,double* w,int count)
{
    for (int j=0; j<count; ++j) {
        w[j]=j+1;
        for (int i=0; i<n; ++i) z[j*n+i]=column(i,mode==Mode::duplicate ? 0 : j);
    }
    if (mode==Mode::nan) w[0]=std::numeric_limits<double>::quiet_NaN();
}

template<Mode mode>
void full(char* job,char* lower,int* order,double* a,int* ld,double* w,double* work,
          int* lw,int* ints,int* li,int* info)
{
    check(*job=='V' && *lower=='L' && *order==n && *ld==n,"full arguments");
    verify(a);
    *info=0;
    if (*lw==-1) {
        check(*li==-1,"integer query");
        *work=mode==Mode::query ? 1.e30 : 99;
        *ints=55;
        return;
    }
    check(*lw==99 && *li==55,"full workspace");
    work[*lw-1]=0;
    ints[*li-1]=0;
    output<mode>(a,w,n);
    if (mode==Mode::failed) *info=3;
}

template<Mode mode>
void select_range(char* job,char* range,char* lower,int* order,double* a,int* ld,double*,
                  double*,int* first,int* last,double*,int* found,double* w,double* z,
                  int* ldz,double* work,int* lw,int* ints,int* failed,int* info)
{
    check(*order==n && *first==1 && *ld==n && *ldz==n && *job=='V' && *range=='I' &&
          *lower=='L',"selection arguments");
    verify(a);
    *info=0;
    if (*lw==-1) {
        *work=mode==Mode::query ? 0 : 54;
        return;
    }
    check(*lw==54,"selection workspace");
    work[*lw-1]=0;
    ints[5*n-1]=failed[n-1]=0;
    std::fill_n(a,n*n,guard);
    *found=*last-(mode==Mode::short_count);
    output<mode>(z,w,*last);
    if (mode==Mode::failed) *info=1;
}

template<Mode mode>
int device(double* a,double* w,int order,int count)
{
    check(order==n,"device arguments");
    verify(a,true);
    output<mode>(a,w,count);
    return mode==Mode::failed ? -5 : 0;
}

void reduce(char* lower,int* order,double* a,int* ld,double* d,double* e,double*,
            double* work,int* lw,int* info)
{
    verify(a);
    *info=0;
    if (*lw==-1) { *work=12; return; }
    check(*lower=='L' && *order==n && *ld==n && *lw>=12,"reduction arguments");
    std::fill_n(a,n*n,-1.0);
    for (int i=0; i<n; ++i) d[i]=i+1;
    std::fill_n(e,n-1,0.0);
}

void qr(char* job,int* order,double*,double*,double* z,int* ld,double*,int* info)
{
    check(*job=='I' && *order==n && *ld==n,"QR arguments");
    *info=0;
    for (int i=0; i<n*n; ++i) z[i]=(i%(n+1)==0);
}

template<bool fail>
void transform(char* side,char* lower,char* op,int* order,int* cols,double* a,int*,
               double*,double* z,int* ld,double* work,int* lw,int* info)
{
    *info=0;
    if (*lw==-1) { *work=22; return; }
    check(*side=='L' && *lower=='L' && *op=='N' && *order==n && *ld==n &&
          *lw>=22 && a[0]==-1,"transformation arguments");
    for (int j=0; j<*cols; ++j)
        for (int i=0; i<n; ++i) {
            check(z[j*n+i]==(i==j),"tridiagonal vectors");
            z[j*n+i]=column(i,j);
        }
    if (fail) *info=-3;
}

void exercise(bool packed,int count,OpenMXDsyevd* all,OpenMXDsyevx* select,
              OpenMXSymmetricDevice* gpu,OpenMXDormtr* retry,bool success,long budget=-1)
{
    Matrix a;
    a.fill(guard);
    for (int i=0; i<n; ++i)
        for (int j=i; j<n; ++j) row(&a,i)[j]=input(i,j);
    Matrix expected=a;
    if (success)
        for (int j=0; j<count; ++j)
            for (int i=0; i<n; ++i)
                (packed ? expected[j*n+i] : row(&expected,i)[j])=column(i,j);
    std::array<double,n+2> w;
    w.fill(guard);
    OpenMXSymmetricProblem p{n,count,6.e-15,&a,row,w.data()+1,packed ? a.data() : nullptr};
    OpenMXSymmetricOps ops{select,gpu,reduce,retry,{OPENMX_DSTEQR,nullptr,nullptr,nullptr,qr},all};
    char error[128];
    openmx::test::fail_allocation_after(budget);
    const int ok=openmx_core_symmetric_lowest(&p,&ops,error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    check(ok==success && (*error==0)==success,"solver status");
    check(a==expected,"matrix output / guards");
    for (int k=0; k<n+2; ++k)
        check(w[k]==(success && k>0 && k<=count ? k : guard),"value output / guards");
    p.n=INT_MAX;
    check(!openmx_core_symmetric_lowest(&p,&ops,nullptr,0),"order overflow");
    p.n=n;
    p.row=[](void*,int)->double* { return nullptr; };
    check(!openmx_core_symmetric_lowest(&p,&ops,nullptr,0),"missing row");
}
} // namespace

int main()
{
    for (bool packed : {false,true}) {
        exercise(packed,n,full<Mode::ok>,nullptr,nullptr,nullptr,true);
        exercise(packed,3,full<Mode::ok>,select_range<Mode::ok>,nullptr,nullptr,true);
        exercise(packed,3,full<Mode::ok>,nullptr,nullptr,nullptr,false);
        exercise(packed,3,nullptr,nullptr,device<Mode::ok>,nullptr,true);
        exercise(packed,3,nullptr,nullptr,device<Mode::failed>,transform<false>,true);
        exercise(packed,3,nullptr,nullptr,device<Mode::nan>,transform<true>,false);
        exercise(packed,n,nullptr,nullptr,nullptr,transform<false>,true);
        for (OpenMXDsyevd* bad : {full<Mode::failed>,full<Mode::query>,full<Mode::duplicate>,full<Mode::nan>}) {
            exercise(packed,n,bad,select_range<Mode::ok>,nullptr,nullptr,true);
            exercise(packed,n,bad,nullptr,nullptr,nullptr,false);
        }
        for (OpenMXDsyevx* bad : {select_range<Mode::query>,select_range<Mode::failed>,
                select_range<Mode::duplicate>,select_range<Mode::nan>,select_range<Mode::short_count>}) {
            exercise(packed,3,nullptr,bad,nullptr,transform<false>,true);
            exercise(packed,3,nullptr,bad,nullptr,transform<true>,false);
        }
        for (long budget : {0,1,2,4,5})
            exercise(packed,3,nullptr,select_range<Mode::ok>,nullptr,nullptr,false,budget);
        for (long budget : {3,4})
            exercise(packed,n,full<Mode::ok>,select_range<Mode::ok>,nullptr,nullptr,true,budget);
    }
}
