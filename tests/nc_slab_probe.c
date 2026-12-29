/* Instrument the NC regression executable without changing the production
 * library. Preload on the application ranks only, in a fresh test directory.
 * Each record is the length, the production signature and one double array.
 * No hashing or arithmetic is added to OpenMX's convergence decision. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int openmx_scf_nc_signature(size_t n, const double *values, unsigned long long *out)
{
    typedef int (*signature)(size_t, const double *, unsigned long long *);
    signature original=(signature)dlsym(RTLD_NEXT,"openmx_scf_nc_signature");
    const char *rank=getenv("OMPI_COMM_WORLD_RANK");
    if (!rank) rank=getenv("PMI_RANK");
    if (!original || !original(n,values,out) || !rank || !rank[0] ||
        strspn(rank,"0123456789")!=strlen(rank)) return 0;
    char file[64];
    int length=snprintf(file,sizeof file,"nc-slab.%s.bin",rank);
    if (length<0 || (size_t)length>=sizeof file) return 0;
    FILE *stream=fopen(file,"ab");
    if (!stream) return 0;
    uint64_t header[2]={n,*out};
    int ok=fwrite(header,sizeof header[0],2,stream)==2 &&
           (!n || fwrite(values,sizeof *values,n,stream)==n);
    return fclose(stream)==0 && ok;
}
