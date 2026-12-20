#include <openmx/scf/poles.h>
#include <openmx/scf/chemical.h>
#include <openmx/scf/mixing.h>
#include <openmx/scf/adaptive.h>
#include <math.h>
#include <string.h>

static int solve(int n, double *a, double *b, double *w, double *work, void *user)
{
  if (n != 2 || !work || !user || a[1] != -0.5 || a[2] != -0.5 || b[0] != 1 || b[3] != 3)
    return -1;
  ++*(int*)user;
  w[0] = -0.5/sqrt(3.0);
  w[1] = -w[0];
  a[0] = a[2] = 1/sqrt(2.0);
  a[1] = 1/sqrt(6.0);
  a[3] = -a[1];
  return 0;
}

int main(void)
{
  OpenMXAdaptiveScf adaptive={0};
  adaptive.requested=OPENMX_ADAPTIVE_MIXING;
  openmx_scf_adaptive_begin(&adaptive,OPENMX_SCF_MIX_DIIS_K,1,1.e-9);
  if (adaptive.mode!=OPENMX_ADAPTIVE_MIXING || openmx_scf_controls_oa(&adaptive)) return 10;
  for (int m=0; m<8; ++m) {
    if (openmx_scf_mixes_density_matrix(m)!=(m==0 || m==1 || m==2 || m==6)) return 6;
    if (openmx_scf_mixes_density_grid(m)!=(m==3 || m==4)) return 7;
    if (openmx_scf_uses_hamiltonian_history(m)!=(m==1 || m==5 || m==6)) return 8;
    if (openmx_scf_starts_with_hamiltonian(m)!=(m==1 || m==6)) return 9;
  }
  char error[80];
  int calls = 0;
  OpenMXScfPoles *owner = openmx_scf_poles_create(OPENMX_SCF_CLUSTER2,1,3,solve,&calls,error,sizeof(error));
  if (!owner || *error || calls != 1) return 1;
  OpenMXScfView view = openmx_scf_poles_view(owner);
  if (view.density.count != 2 || view.energy.count != 3) return 2;
  OpenMXScfPoint pt = openmx_scf_point(view.energy.data[0],-0.25,3,1);
  if (fabs(pt.weight.r+0.25) > 1e-14 || fabs(pt.weight.i-sqrt(12.0)/3) > 1e-14) return 3;
  if (openmx_scf_poles_create(OPENMX_SCF_FERMI,1,0,solve,NULL,error,sizeof(error)) ||
      !strstr(error,"info=-1") || openmx_scf_poles_view(owner).density.data != view.density.data) return 4;
  openmx_scf_poles_destroy(owner);
  openmx_scf_poles_destroy(NULL);
  if (openmx_scf_poles_view(NULL).density.count) return 5;
  OpenMXScfMuHistory history = {0};
  return fabs(openmx_scf_mu_next(&history,1,1,0.5,0.1) - 0.48) > 1e-15;
}
