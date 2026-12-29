/* LD_PRELOAD probe for a separate, untimed DIISK run. Observe the weighted
 * residual that was actually used by the solver. No extra MPI calls or
 * changes to the mixing history. One file per rank in a fresh directory. */
#define _GNU_SOURCE
#include "openmx_core_mixing.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int openmx_core_reciprocal_gram(const OpenMXReciprocalHistory *h, int iteration,
        int active, int fast, double *matrix, size_t slots,
        const OpenMXGramOperations *ops, char *error, size_t capacity)
{
    typedef int (*Gram)(const OpenMXReciprocalHistory *, int, int, int, double *,
                        size_t, const OpenMXGramOperations *, char *, size_t);
    Gram original=(Gram)dlsym(RTLD_NEXT,"openmx_core_reciprocal_gram");
    if (!original) {
        if (error && capacity) snprintf(error,capacity,"missing reciprocal Gram entry point");
        return 0;
    }
    int ok=original(h,iteration,active,fast,matrix,slots,ops,error,capacity);
    if (!ok || h->real.spins!=3) return ok;
    const char *rank=getenv("OMPI_COMM_WORLD_RANK");
    if (!rank) rank=getenv("PMI_RANK");
    char path[64];
    if (!rank || !*rank || strspn(rank,"0123456789")!=strlen(rank)) goto fail;
    int n=snprintf(path,sizeof path,"nc-residual.%s.csv",rank);
    if (n<0 || (size_t)n>=sizeof path) goto fail;

    /* The NC FFT stores both diagonal entries and one complex off-diagonal
     * entry. Split the first two orthogonally, keeping the original metric. */
    double charge=0., longitudinal=0., transverse=0.;
    const OpenMXReciprocalPlane *parts[]={&h->real,&h->imag};
    for (int part=0; part<2; ++part) {
        const OpenMXReciprocalPlane *p=parts[part];
        if (!p->points) continue;
        const double *up=openmx_mix_residual(p,1,0);
        const double *down=openmx_mix_residual(p,1,1);
        const double *cross=openmx_mix_residual(p,1,2);
        for (size_t j=0; j<p->points; ++j) {
            double c=up[j]+down[j], m=up[j]-down[j];
            charge+=0.5*c*c;
            longitudinal+=0.5*m*m;
            transverse+=cross[j]*cross[j];
        }
    }
    FILE *out=fopen(path,"a");
    if (!out) goto fail;
    int written=fprintf(out,"%d,%d,%zu,%.17g,%.17g,%.17g,%.17g\n",
                        iteration,active,h->real.points,charge,longitudinal,transverse,matrix[0]);
    if (fclose(out)==0 && written>0) return 1;
fail:
    if (error && capacity) snprintf(error,capacity,"could not record NC residual");
    return 0;
}
