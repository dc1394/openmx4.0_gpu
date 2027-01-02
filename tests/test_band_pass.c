/* Standalone contract tests. No MPI, CUDA or OpenMX globals. */
#include "openmx_band_pass.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>

static int check_mode(void)
{
    int trials=0;
    for (int req=-2;req<=4;req++)
    for (int staged=0;staged<=1;staged++)
    for (int step=1;step<=3;step++)
    for (int spins=0;spins<=3;spins++)
    for (int all=0;all<=2;all++)
    for (int owners=1;owners<=8;owners++)
    for (int limit=0;limit<=owners;limit++) {
        const int level=openmx_band_pass_mode(req,staged,step,spins,all,owners,limit);
        const int enabled=staged && step>1 && !spins && all==1 && owners==2 && limit==1 &&
                          (req==-1 || req==1 || req==2 || req==3);
        assert(level==(enabled ? req:0));
        unsigned int done=0;
        for (int i=0;i<owners;i++) {
            int owner=openmx_band_pass_owner(level,i);
            assert(owner==(enabled ? owners-1-i : i));
            assert(!(done&(1u<<owner)));
            done|=1u<<owner;
        }
        assert(done+1u==(1u<<owners));
        ++trials;
    }
    return trials;
}

static void check_state(void)
{
    int buffers[7]={0};
    const OpenMXBandPass held={buffers,123,7,0,1,1,0,6670,1554,
                               buffers+1,buffers+2,buffers+3,buffers+4,2.0e-6,1,1,1};
    for (int level=-1;level<=3;level++)
        assert(openmx_band_pass_level(level,&held,&held)==(level<0 ? 0 : level));
#define CHANGE(member,value,expect) do { \
    OpenMXBandPass trial=held; trial.member=(value); \
    assert(openmx_band_pass_level(3,&held,&trial)==(expect)); \
    assert(openmx_band_pass_level(3,&trial,&held)==(expect)); \
} while (0)
    CHANGE(cycle,NULL,0); CHANGE(cycle,buffers+5,0);
    CHANGE(generation,124,0); CHANGE(step,6,0); CHANGE(device,1,0);
    CHANGE(owner,0,0); CHANGE(k,0,0); CHANGE(spin,1,0);
    CHANGE(n,6669,0); CHANGE(maxn,1555,0); CHANGE(maxn,0,0);
    CHANGE(x,NULL,0); CHANGE(x,buffers+5,0); CHANGE(x_ready,0,0);
    CHANGE(basis_ready,0,1); CHANGE(q,NULL,1); CHANGE(q,buffers+5,1);
    CHANGE(lambda,NULL,1); CHANGE(lambda,buffers+6,1);
    CHANGE(delta_cold,1.0e-5,1); CHANGE(delta_cold,NAN,1); CHANGE(delta_cold,0.0,1);
    CHANGE(a_ready,0,2); CHANGE(a,NULL,2); CHANGE(a,buffers+6,2);
#undef CHANGE
    for (int mask=0;mask<8;mask++) {
        OpenMXBandPass live=held;
        live.x_ready=mask&1;
        live.basis_ready=mask&2;
        live.a_ready=mask&4;
        int valid=!(mask&1) ? 0 : !(mask&2) ? 1 : !(mask&4) ? 2 : 3;
        assert(openmx_band_pass_level(3,&held,&live)==valid);
    }
}

int main(void)
{
    int trials=check_mode();
    check_state();
    printf("PASS: %d schedules, 25 bidirectional invalidations, 8 readiness masks\n",trials);
    return 0;
}
