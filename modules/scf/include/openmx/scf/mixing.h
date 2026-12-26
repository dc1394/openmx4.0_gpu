#ifndef OPENMX_SCF_MIXING_H
#define OPENMX_SCF_MIXING_H

/* Native scf.Mixing.Type values shared by input, allocation and SCF dispatch. */
typedef enum {
  OPENMX_SCF_MIX_SIMPLE = 0,
  OPENMX_SCF_MIX_DIIS = 1,
  OPENMX_SCF_MIX_GR_PULAY = 2,
  OPENMX_SCF_MIX_KERKER = 3,
  OPENMX_SCF_MIX_DIIS_K = 4,
  OPENMX_SCF_MIX_DIIS_H = 5,
  OPENMX_SCF_MIX_ADIIS = 6,
  OPENMX_SCF_MIX_DIIS_V = 7
} OpenMXScfMixingMethod;

/* Mixing_DM passes the native iteration unchanged through step six.
   With StartPulay=5 this gives 5,6,5,6 at absolute steps 5..8. */
static inline int openmx_scf_diisk_history(int iteration, int start)
{
  return iteration>6 ? iteration-(start-3) : iteration;
}

static inline int openmx_scf_mixes_density_matrix(int method)
{
  return method==OPENMX_SCF_MIX_SIMPLE || method==OPENMX_SCF_MIX_DIIS ||
         method==OPENMX_SCF_MIX_GR_PULAY || method==OPENMX_SCF_MIX_ADIIS;
}

static inline int openmx_scf_mixes_density_grid(int method)
{
  return method==OPENMX_SCF_MIX_KERKER || method==OPENMX_SCF_MIX_DIIS_K;
}

/* DIIS and ADIIS start by mixing the Hamiltonian for a few steps. */
static inline int openmx_scf_starts_with_hamiltonian(int method)
{
  return method==OPENMX_SCF_MIX_DIIS || method==OPENMX_SCF_MIX_ADIIS;
}

static inline int openmx_scf_uses_hamiltonian_history(int method)
{
  return method==OPENMX_SCF_MIX_DIIS_H || openmx_scf_starts_with_hamiltonian(method);
}

#endif
