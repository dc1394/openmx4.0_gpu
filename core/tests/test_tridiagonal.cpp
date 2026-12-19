#include "openmx_core_tridiagonal.h"
#include "allocation_faults.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
void check(bool ok, const char *message)
{
    if (ok) return;
    std::fprintf(stderr,"tridiagonal selection: %s\n",message);
    std::exit(1);
}

constexpr int order=5;
struct Result {
    std::array<double,4> values{{-1,-1,-1,-1}};
    int calls=0;
};

void store(void* context, int first, int count, const double* vectors, int n)
{
    auto& result=*static_cast<Result*>(context);
    check(first==3 && count==2 && n==order,"wrong output range");
    for (int k=0; k<count; ++k) {
        check(result.values[k+1]==first+k,"missing eigenvalue during publication");
        for (int i=0; i<n; ++i)
            check(vectors[k*n+i]==(i==first+k-1 ? 1 : 0),"wrong output vector");
    }
    ++result.calls;
}

enum class Mode { normal, fail, partial, nan, unsorted, bad_vector };
template<Mode mode>
void select(char* job,char* range,int* n,double* d,double* e,double*,double*,int* first,
            int* last,double* tol,int* found,double* w,double* z,int* ld,double*,int*,int*,int* info)
{
    check(*n==order && *job=='V' && *range=='I' && *first==3 && *last==4 && *ld==order &&
          *tol==1.e-14,"wrong selection");
    check(d[0]==1 && d[4]==5 && e[0]==0 && e[4]==0,"input copy");
    d[0]=e[0]=-99;
    *found=mode==Mode::partial ? 1 : 2;
    *info=mode==Mode::fail ? 1 : 0;
    w[0]=mode==Mode::unsorted ? 5 : 3;
    w[1]=mode==Mode::nan ? std::numeric_limits<double>::quiet_NaN() : 4;
    w[order-1]=-100; // LP64 LAPACK can use the full n-entry buffer.
    std::fill_n(z,2*order,0.0);
    z[2]=1;
    z[order+3]=mode==Mode::bad_vector ? 0 : 1;
}

void qr(char* comp,int* n,double*,double*,double* z,int* ld,double*,int* info)
{
    check(*comp=='I' && *n==order && *ld==order,"wrong QR dimensions");
    for (int i=0; i<order*order; ++i) z[i]=i%(order+1)==0;
    *info=0;
}

void exercise(OpenMXDstevx* vx,int method,bool success,long budget=-1)
{
    Result result;
    double d[]={1,2,3,4,5}, e[]={0,0,0,0};
    OpenMXTridiagonalRange p{order,3,4,1.e-14,d,e,result.values.data()+1,&result,store};
    OpenMXTridiagonalOps ops{method,nullptr,nullptr,vx,qr};
    char error[128];
    openmx::test::fail_allocation_after(budget);
    int ok=openmx_core_tridiagonal_range(&p,&ops,error,sizeof(error));
    openmx::test::fail_allocation_after(-1);
    check(ok==success && (!error[0])==success,"wrong status");
    check(d[0]==1 && e[0]==0,"inputs were modified");
    check(result.calls==(success ? 1 : 0),"partial vector publication");
    check(result.values[0]==-1 && result.values[3]==-1,"values buffer overrun");
    check(result.values[1]==(success ? 3 : -1) && result.values[2]==(success ? 4 : -1),
          "incorrect or partially published spectrum");
    p.first=0;
    check(!openmx_core_tridiagonal_range(&p,&ops,nullptr,0),"invalid first state");
    p.first=3;
    p.last=2;
    check(!openmx_core_tridiagonal_range(&p,&ops,nullptr,0),"inverted interval");
    p.n=p.last=INT_MAX;
    check(!openmx_core_tridiagonal_range(&p,&ops,nullptr,0),"LP64 overflow");
}
}

int main()
{
    exercise(select<Mode::normal>,OPENMX_DSTEVX,true);
    exercise(nullptr,OPENMX_DSTEQR,true);
    for (OpenMXDstevx* vx : {select<Mode::fail>,select<Mode::partial>,select<Mode::nan>,
                             select<Mode::unsorted>,select<Mode::bad_vector>})
        exercise(vx,OPENMX_DSTEVX,false);
    for (long budget : {0,1,2,3}) exercise(select<Mode::normal>,OPENMX_DSTEVX,false,budget);
    exercise(nullptr,OPENMX_DSTEVX,false);
    exercise(nullptr,8,false);
}
