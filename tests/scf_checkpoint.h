#include "scf_checkpoint_io.h"
/* For the nonmagnetic Al108 GGA DIISK test, the next Hamiltonian takes
   its input from the real density and the Poisson grid. Re-run the prefix
   to initialize the same geometry, overlap factors, dispatch and scratch,
   then substitute all history-dependent inputs. This is not a restart
   format for general inputs or for continuing an interrupted production run. */
static void scf_checkpoint(int rank, OpenMXDFTGrid *grid, OpenMXBandColState *band,
    OpenMXAdaptiveScf *a, OpenMXMixingHistory *h, OpenMXScfPrecision *precision,
    double *energy, int *shift, int *controller, double norms[4])
{
    char name[80];
    snprintf(name,sizeof(name),"scf.state.%d",rank);
    FILE *marker=fopen("scf.capture","rb");
    const int read=marker==NULL;
    if (marker) fclose(marker);
    ScfSnapshot snap={fopen(name,read ? "rb" : "wbx"),read}, *s=&snap;
    if (!s->file) scf_checkpoint_fail(name);
    int size;
    MPI_Comm_size(mpi_comm_level1,&size);
    scf_same(s,OPENMX_TEST_SCF_CHECKPOINT);
    scf_same(s,size); scf_same(s,rank);
    scf_same(s,Ngrid1); scf_same(s,Ngrid2); scf_same(s,Ngrid3);
    scf_same(s,My_NumGridB_AB); scf_same(s,My_NumGridB_CB);
    scf_same(s,openmx_fp32_usage()); scf_same(s,precision->previous_usage);
    scf_same(s,h->settings.history_length);
    scf_same(s,a->requested);
    scf_same(s,sizeof(*a));
    const OpenMXScfExperiment settings=a->experiment;
    scf_transfer(s,a,sizeof(*a));
    a->experiment=settings;
    scf_transfer(s,h,sizeof(*h));
    scf_transfer(s,energy,sizeof(double));
    scf_transfer(s,shift,sizeof(int));
    scf_transfer(s,controller,sizeof(int));
    scf_transfer(s,norms,4*sizeof(double));
    scf_transfer(s,&E_Temp,sizeof(double));
    scf_transfer(s,&Beta,sizeof(double));
    scf_transfer(s,Density_Grid_B[0],My_NumGridB_AB*sizeof(double));
    scf_transfer(s,grid->potential_real,My_NumGridB_CB*sizeof(double));
    scf_transfer(s,grid->potential_imag,My_NumGridB_CB*sizeof(double));
    for (int j=0;j<2;++j) {
        OpenMXReciprocalPlane *p=j ? &grid->density.imag : &grid->density.real;
        scf_same(s,p->slots); scf_same(s,p->points); scf_same(s,p->spins);
        for (size_t k=0;k<p->slots;++k) {
            scf_transfer(s,openmx_mix_row(p,k,0),p->points*sizeof(double));
            scf_transfer(s,openmx_mix_residual(p,k,0),p->points*sizeof(double));
        }
    }
    scf_checkpoint_band(s,band);
    if ((read && fgetc(s->file)!=EOF) || fclose(s->file)) scf_checkpoint_fail("file length or close");
    if (!rank) printf("<scf_trace> checkpoint=%d read=%d band=%.17g norm=%.17g\n",
                      OPENMX_TEST_SCF_CHECKPOINT,read,*energy,h->norm[0]);
}
