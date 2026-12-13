#ifndef OPENMX_VNA_GPU_CONTEXT_H
#define OPENMX_VNA_GPU_CONTEXT_H
#include "openmx_core_hvna.h"
#include <stdio.h>

/* Local to one Set_ProExpn invocation. Layout owns the six metadata arrays.
   flat_host borrows the local direction-zero plane from the VNA matrices. */
typedef struct {
  int enabled, used_gpu, turn, turns, host_archive, num_proj, num_rvna;
  int halo_atoms;
  size_t device_bytes, flat_count, halo_count;
  const float *flat_host;
  float *flat_dev, *halo_dev, *halo_host;
  size_t *mck_off, *halo_off;
  int *mck_base, *halo_base, *l2p1;
  double *ene;
  OpenMXHvnaLayout *layout;
} SetProGpuContext;

static inline int SetPro_HVNA_LayoutCreate(SetProGpuContext *g,
    const OpenMXVnaPreparation *preparation, const OpenMXHvnaInput *input,
    char *error, size_t capacity)
{
  OpenMXHvnaBuffers views;
  g->layout = openmx_core_hvna_create(preparation,input,&views,error,capacity);
  if (!g->layout) return 0;
  if (views.local_elements!=g->flat_count || views.halo_elements!=g->halo_count) {
    snprintf(error,capacity,"Set_ProExpn_VNA: inconsistent projector archive size.");
    openmx_core_hvna_destroy(g->layout);
    g->layout=NULL;
    return 0;
  }
  g->halo_atoms = input->halo_atoms;
  g->mck_base = views.local_bases; g->mck_off = views.local_offsets;
  g->halo_base = views.halo_bases; g->halo_off = views.halo_offsets;
  g->l2p1 = views.lengths; g->ene = views.energies;
  return 1;
}

static inline int SetPro_HVNA_HaloSpan(const SetProGpuContext *g,int halo,size_t count,size_t *offset)
{
  if (halo<1 || halo>g->halo_atoms) return 0;
  const size_t start=g->halo_off[g->halo_base[halo]];
  const size_t end=halo==g->halo_atoms ? g->halo_count : g->halo_off[g->halo_base[halo+1]];
  *offset=start;
  return end-start==count;
}

/* Invocation-owned VNA batch state, borrowed until synchronous
   completion. Native begin/end routines retain their backend memory policy. */
typedef struct {
  int enabled;
  int chunk;           /* admitted pair batch, shared by sizing and execution */
  int num_proj;
  int num_rvna;
  int lfi_max;          /* max Lmax_Four_Int over species             */
  int l0max_all;        /* max Spe_MaxL_Basis                          */
  int l1max;            /* List_YOUSO[35]                              */
  int cmb_max;          /* max #(L0,Mul0) combos per species           */
  int blk_max;          /* cmb_max*num_rvna                            */
  int mn_max;           /* max tno*num_proj                            */

  int *sp_lfi;          /* [spe] Lmax_Four_Int                         */
  int *sp_ncmb;         /* [spe] #(L0,Mul0)                            */
  int *cmb_L0;          /* [spe*cmb_max+c] L0                          */
  int *cmb_num0;        /* [spe*cmb_max+c] row offset of the combo     */
  int *vna_L1;          /* [L] VNA_List                                */
  int *vna_num1;        /* [L] column offset                           */

  double *pro00;        /* [spe][cmb][GL_Mesh]                         */
  double *pro01;
  double *vnab;         /* [spe][num_rvna][GL_Mesh]                    */
  double *gnt;          /* Gaunt table                                 */
  double *c2r;          /* Real-harmonic conversion, packed per L                     */
  int *c2r_off;         /* [L] offset into c2r (complex index)         */

  /* Late device failure: when host_route is set, this rank's pairs from
     host_first on are left to the host SIMD assembly (zero = none). */
  int host_route, host_first, used_gpu;
} SetProGpu2Context;

/* VNA2/VNA3 pair batches. */
typedef struct {
  int enabled;
  int used_gpu;         /* invocation-local stage diagnostic */
  int chunk;            /* admitted pair batch, shared by sizing and execution */
  int l0max;            /* max Spe_MaxL_Basis                          */
  int lfi_max;          /* 2*l0max                                     */
  int cmb_max;
  int tno_max;
  int mn_max;           /* tno_max^2                                   */

  int *sp_lfi;          /* [spe] 2*Spe_MaxL_Basis                      */
  int *sp_ncmb;
  int *sp_tno;
  int *cmb_L0;          /* [spe*cmb_max+c]                             */
  int *cmb_num0;

  double *crude;        /* [spe][GL_Mesh]                              */
  double *prod;         /* [spe][c0][c1][LL][GL_Mesh] (c0<=c1 pairs)   */
  double *gnt2;         /* (-1)^|m| Gaunt(L0,M0,L1,M1,LL,-m), m=M1-M0  */
  double *c2r;
  int *c2r_off;

  /* Late device failure, as in SetProGpu2Context; once set, the remaining
     HVNA2/HVNA3 assembly of this invocation runs on the host SIMD path. */
  int host_route, host_first;
} SetProGpu3Context;

#endif
