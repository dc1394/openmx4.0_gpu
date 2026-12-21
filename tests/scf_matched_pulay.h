/* Hold the Pulay extrapolant, weights and width fixed in the operator
   comparison. Replace only the newest weighted residual inside rbar.
   Neither the stored DIIS history nor the trial files are overwritten. */
static void scf_test_pulay(const OpenMXAdaptiveScf *a, int rank,
    const OpenMXReciprocalPlane *re, const OpenMXReciprocalPlane *im,
    const OpenMXSolverRealTensor *rr, const OpenMXSolverRealTensor *ri,
    double c, double *width, int *precondition)
{
    const char *step=getenv("SCF_TEST_SOLVE");
    if (!getenv("SCF_TEST_OPERATOR") || !step || a->step!=atoi(step)) return;
    if (re->spins!=1 || re->points!=im->points) abort();
    const int read=getenv("SCF_TEST_REPLAY")!=NULL;
    char path[96];
    snprintf(path,sizeof(path),"%spulay-%d.bin",read ? "../trial/" : "",rank);
    FILE *f=fopen(path,read ? "rb" : "wbx");
    const size_t n=re->points;
    double header[]={n,c,*width,*precondition};
    double *old=malloc((n+1)*sizeof(double));
    if (!f || !old) abort();
    if (read) {
        if (fread(header,sizeof(header),1,f)!=1 || header[0]!=n) abort();
        *width=header[2];
        *precondition=(int)header[3];
    } else if (fwrite(header,sizeof(header),1,f)!=1) abort();
    for (int part=0;part<2;++part) {
        const OpenMXReciprocalPlane *plane=part ? im : re;
        double *xbar=openmx_mix_row(plane,0,0);
        double *rbar=openmx_solver_real_matrix_row(part ? ri : rr,0);
        const double *r=openmx_mix_residual(plane,1,0);
        if (read) {
            if (fread(xbar,sizeof(double),n,f)!=n || fread(rbar,sizeof(double),n,f)!=n ||
                fread(old,sizeof(double),n,f)!=n) abort();
            for (size_t j=0;j<n;++j) rbar[j]+=header[1]*(r[j]-old[j]);
        } else if (fwrite(xbar,sizeof(double),n,f)!=n || fwrite(rbar,sizeof(double),n,f)!=n ||
                   fwrite(r,sizeof(double),n,f)!=n) abort();
    }
    free(old);
    if (fclose(f)) abort();
}
