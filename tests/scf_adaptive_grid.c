/* Test-only observer for paired band calculations. Copy the actual mixer
   input and weighted residual, after the AO and grid transformations.
   In the second calculation request one whole-step FP64 retry. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <openmx_core_mixing.h>
#include <openmx/scf/adaptive.h>
#include <openmx/scf/mixing.h>

/* Optional replay of just the input to the solve under test. This removes
   drift from previous steps, without substituting the output or residual.
   The SCF step and publication hooks both run on the main thread. */
static _Thread_local int replay;

void openmx_scf_adaptive_step(OpenMXAdaptiveScf *cycle, int step, int method,
                              double criterion, double beta)
{
  __typeof__(&openmx_scf_adaptive_step) next = dlsym(RTLD_NEXT, "openmx_scf_adaptive_step");
  if (!next) abort();
  next(cycle, step, method, criterion, beta);
  const char *solve = getenv("SCF_TEST_SOLVE");
  if (solve && step==atoi(solve) && getenv("SCF_TEST_FP64_PAIR"))
    cycle->force_fp64=1;
  replay = solve && getenv("SCF_TEST_REPLAY") && getenv("SCF_TEST_RETRY") &&
           step + (method == OPENMX_SCF_MIX_DIIS_K) == atoi(solve);
}

void openmx_scf_adaptive_spectrum(OpenMXAdaptiveScf *cycle, double derivative, double error,
                                  double tail, double mu)
{
  __typeof__(&openmx_scf_adaptive_spectrum) next=dlsym(RTLD_NEXT,"openmx_scf_adaptive_spectrum");
  if (!next) abort();
  next(cycle,derivative,error,tail,mu);
  const char *step=getenv("SCF_TEST_SOLVE"), *rank=getenv("OMPI_COMM_WORLD_RANK");
  if (step && rank && atoi(rank)==0 && cycle->step==atoi(step) && getenv("SCF_TEST_OPERATOR")) {
    FILE *fp=fopen("mu.txt","w");
    if (!fp || fprintf(fp,"%.17g\n",mu)<0 || fclose(fp)) abort();
  }
}

void openmx_core_shift_reciprocal_history(OpenMXReciprocalHistory *h, int rotate)
{
  __typeof__(&openmx_core_shift_reciprocal_history) next =
    dlsym(RTLD_NEXT, "openmx_core_shift_reciprocal_history");
  if (!next) abort();
  if (replay) {
    replay = 0;
    const char *rank = getenv("OMPI_COMM_WORLD_RANK");
    if (!rank) abort();
    char name[64];
    snprintf(name, sizeof(name), "../trial/grid-%d.bin", atoi(rank));
    FILE *fp = fopen(name, "rb");
    double header[4];
    const size_t n = h->real.points;
    const off_t skip = (off_t)n * 2 * sizeof(double);
    if (!fp || fread(header, sizeof(double), 4, fp) != 4 ||
        header[0] != h->real.spins || n != h->imag.points ||
        fseeko(fp, skip, SEEK_CUR)) abort();
    for (size_t s=0; s<h->real.spins; ++s) {
      if (fread(openmx_mix_row(&h->real, 0, s), sizeof(double), n, fp) != n ||
          fread(openmx_mix_row(&h->imag, 0, s), sizeof(double), n, fp) != n ||
          fseeko(fp, skip, SEEK_CUR)) abort();
    }
    if (fclose(fp)) abort();
  }
  next(h, rotate);
}

OpenMXScfInspection openmx_scf_inspect(OpenMXAdaptiveScf *cycle, const double sums[OPENMX_OA_SUMS])
{
  __typeof__(&openmx_scf_inspect) next = dlsym(RTLD_NEXT, "openmx_scf_inspect");
  if (!next) abort();
  OpenMXScfInspection post = next(cycle, sums);
  const char *step = getenv("SCF_TEST_SOLVE");
  if (step && cycle->step == atoi(step) && getenv("SCF_TEST_RETRY")) post.retry = 1;
  return post;
}

static void save(FILE *fp, const double *row, size_t count)
{
  if (fwrite(row, sizeof(double), count, fp) != count) abort();
}

void openmx_scf_response_sums(const OpenMXAdaptiveScf *cycle, const OpenMXScfResponseGrid *g,
                             size_t first, size_t end, double sums[OPENMX_RESPONSE_SUMS])
{
  __typeof__(&openmx_scf_response_sums) next = dlsym(RTLD_NEXT, "openmx_scf_response_sums");
  if (!next) abort();
  next(cycle, g, first, end, sums);
  /* Only one nonempty chunk starts at zero. All chunks read the same
     immutable arrays, which remain live through the OpenMP barrier. */
  const char *step = getenv("SCF_TEST_SOLVE");
  if (!step || first || !end || cycle->step - g->potential != atoi(step)) return;
  const char *rank = getenv("OMPI_COMM_WORLD_RANK");
  if (!rank) abort();
  char name[64];
  snprintf(name, sizeof(name), "grid-%d.bin", atoi(rank));
  FILE *fp = fopen(name, "wbx");
  if (!fp) abort();
  const double header[] = {g->channels, g->potential, g->grid_size, g->volume};
  save(fp, header, 4);
  save(fp, g->g2, g->points);
  save(fp, g->weight, g->points);
  for (int s=0; s<g->channels; ++s) {
    const OpenMXScfChannel *ch = &g->channel[s];
    save(fp, ch->x[0].real, g->points);
    save(fp, ch->x[0].imag, g->points);
    save(fp, ch->r[0].real, g->points);
    save(fp, ch->r[0].imag, g->points);
  }
  if (fclose(fp)) abort();
}
