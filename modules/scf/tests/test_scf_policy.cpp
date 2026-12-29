#include <openmx/scf/scf_policy.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {
void check(bool ok, const char* what)
{
    if (!ok) {
        std::cerr << what << '\n';
        std::exit(1);
    }
}
}

int main()
{
    check(openmx_scf_grid_sample(1e-12,1)==1, "inclusive threshold");
    check(openmx_scf_grid_sample(std::nextafter(1e-12,1.0),1)==0, "unrounded comparison");
    for (double r : {-1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
        check(openmx_scf_grid_sample(r,1)==-1, "invalid squared residual");
    check(openmx_scf_grid_sample(0,0)==-1, "retry veto");
    for (int mode=OPENMX_SCF_GRID_H;mode<=OPENMX_SCF_GRID_BOTH;++mode) {
        OpenMXScfGridHistory h{};
        check(!openmx_scf_grid_mask(&h,mode,1), "initial precision");
        int step=0;
        for (int vote : {1,0,1,-1,1}) {
            check(!openmx_scf_grid_advance(&h,mode,++step,vote), "interrupted streak");
        }
        check(!openmx_scf_grid_advance(&h,mode,step,1), "same iteration twice");
        check(!openmx_scf_grid_advance(&h,mode,++step,1), "after retry");
        step+=2;
        check(!openmx_scf_grid_advance(&h,mode,step,1), "missing iteration");
        ++step;
        check(openmx_scf_grid_advance(&h,mode,step,1)==step+1, "two accepted");
        check(!openmx_scf_grid_mask(&h,mode,step), "no retroactive switch");
        check(openmx_scf_grid_mask(&h,mode,++step)==mode, "independent integral mask");
        openmx_scf_grid_advance(&h,mode,step,-1);
        check(openmx_scf_grid_mask(&h,mode,step+1)==mode, "latched");
        check(!openmx_scf_grid_mask(&h,OPENMX_SCF_GRID_DEFAULT,step), "default precision");
        check(openmx_scf_grid_mask(&h,OPENMX_SCF_GRID_ALWAYS,1)==OPENMX_SCF_GRID_BOTH, "from start");
    }

    OpenMXScfBasisHistory h{}, other{};
    constexpr int k=4, n=1000, owner=3, spin=1;
    auto pick=[&](int policy, int step, double r2=1.0) {
        return openmx_scf_basis_select(&h,policy,1,owner,k,spin,n,step,r2);
    };
    openmx_scf_basis_record(&h,owner,k,spin,n,3,OPENMX_BASIS_TEST,1);
    openmx_scf_basis_record(&other,owner,k+1,spin,n,3,OPENMX_BASIS_TEST,0);
    check(pick(OPENMX_WARM_COLD,4)==OPENMX_BASIS_COLD, "W0");
    check(pick(OPENMX_WARM_CURRENT,4)==OPENMX_BASIS_TEST, "W1");
    check(pick(OPENMX_WARM_SELECT,4)==OPENMX_BASIS_SKIP, "W2 after rejection");
    for (double r : {1.e-8,0.,-1.,std::numeric_limits<double>::quiet_NaN()})
        check(pick(OPENMX_WARM_SELECT,4,r)==OPENMX_BASIS_TEST, "W2 missing/small residual");
    check(openmx_scf_basis_select(&other,2,1,owner,k+1,spin,n,4,1.)==OPENMX_BASIS_TEST, "independent slot");
    for (int field=0;field<6;++field) {
        check(openmx_scf_basis_select(&h,2,field!=0,owner+(field==1),k+(field==2),
              spin-(field==3),n+(field==4),4+(field==5),1.)==OPENMX_BASIS_COLD, "stale slot");
    }
    openmx_scf_basis_record(&h,owner,k,spin,n,4,OPENMX_BASIS_SKIP,1);
    check(pick(OPENMX_WARM_SELECT,5)==OPENMX_BASIS_TEST, "test again after one skip");
}
