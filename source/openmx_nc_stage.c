/* The only views allowed to cross a staged SCF boundary are owned copies.
   All validation decisions precede the corresponding collective operation. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "openmx_common.h"
#include "openmx_nc_stage.h"
#include "../modules/scf/include/openmx/scf/nc_prediction.h"
#include "mpi.h"

static int all_valid(const OpenMXNCGrid *grid, int valid)
{
  MPI_Allreduce(MPI_IN_PLACE,&valid,1,MPI_INT,MPI_MIN,grid->comm);
  return valid;
}

/* The spin test is diagnostic. It does not by itself authorize modifying
   a solver or publishing a projected density. Count each B point once. */
int OpenMX_NC_Report_First_Grid(const OpenMXNCGrid *grid)
{
  const int rank=grid->layout.rank;
  OpenMXNCIntegral local={0};
  int reversed=0;
  int ok=grid->layout.elements>=0 && openmx_scf_nc_integrate((size_t)grid->layout.elements,grid->input->grid_volume,
      grid->density[0],grid->density[1],grid->density[2],grid->density[3],&local);
  for (int a=1;a<=grid->layout.atoms;++a) {
    const double mz=(grid->input->up[a]-grid->input->down[a])*cos(grid->input->theta[a]);
    ok=ok && isfinite(mz);
    if (mz<0.) ++reversed;
  }
  if (!all_valid(grid,ok)) {
    if (rank==Host_ID) printf("<nc_axis> step=1 spin_gate=invalid\n");
    return OPENMX_NC_INVALID;
  }
  const double terms[3]={local.transverse,local.magnitude,local.z};
  double sum[3]={0};
  MPI_Allreduce(terms,sum,3,MPI_DOUBLE,MPI_SUM,grid->comm);
  MPI_Allreduce(MPI_IN_PLACE,&reversed,1,MPI_INT,MPI_MAX,grid->comm);
  const OpenMXNCIntegral whole={sum[0],sum[1],sum[2]};
  double eta;
  int reason=openmx_scf_nc_gate(&whole,1,reversed,&eta);
  MPI_Allreduce(MPI_IN_PLACE,&reason,1,MPI_INT,MPI_MAX,grid->comm);
  if (rank==Host_ID) {
    printf("<nc_axis> step=1 spin_gate=%s transverse=%.17g magnitude=%.17g z=%.17g "
           "eta=%.17g reversed=%d\n",openmx_scf_nc_reason(reason),sum[0],sum[1],sum[2],eta,reversed);
  }
  return reason;
}

/* MPI launchers can splice a rank's output into a partially flushed
   line of another rank. Emit these diagnostic records on one rank. */
void OpenMX_NC_Trace_Line(MPI_Comm comm, const char *line)
{
  enum { width=256 };
  int rank,ranks;
  MPI_Comm_rank(comm,&rank);
  MPI_Comm_size(comm,&ranks);
  char local[width]={0};
  char *batch=rank==Host_ID ? calloc((size_t)ranks,width) : NULL;
  int ok=(rank!=Host_ID || batch!=NULL) && line && strlen(line)<width;
  MPI_Allreduce(MPI_IN_PLACE,&ok,1,MPI_INT,MPI_MIN,comm);
  if (ok) {
    memcpy(local,line,strlen(line));
    MPI_Gather(local,width,MPI_CHAR,batch,width,MPI_CHAR,Host_ID,comm);
    if (rank==Host_ID) {
      for (int i=0;i<ranks;++i) puts(batch+(size_t)i*width);
      fflush(stdout);
    }
  }
  else if (rank==Host_ID) fprintf(stderr,"<nc_trace> lost rank record\n");
  free(batch);
}

/* Keep rank order visible: a global checksum could mask a slab swap. */
void OpenMX_NC_Trace_Slab(const OpenMXNCGrid *grid, int step)
{
  const int rank=grid->layout.rank;
  unsigned long long sum[4]={0};
  int valid=grid->layout.elements>=0;
  for (int s=0;s<4 && valid;++s)
    valid=openmx_scf_nc_signature((size_t)grid->layout.elements,grid->density[s],sum+s);
  char record[256];
  snprintf(record,sizeof record,
         "<nc_slab> step=%d owner=%d elements=%d valid=%d hash=%016llx,%016llx,%016llx,%016llx",
         step,rank,grid->layout.elements,valid,sum[0],sum[1],sum[2],sum[3]);
  OpenMX_NC_Trace_Line(grid->comm,record);
}

void OpenMX_NC_Checkpoint(const OpenMXNCGrid *grid, int write_ok, int iterations, double residual,
                         int converged, double moment)
{
  OpenMXNCStage *stage=grid->input->stage;
  const OpenMXNCLayout *layout=&grid->layout;
  stage->iterations=iterations;
  stage->residual=residual;
  stage->converged=all_valid(grid,converged!=0);
  stage->electrons=0.0;
  stage->moment=moment;
  /* The final Mulliken populations have already been broadcast to all ranks. */
  for (int atom=1;atom<=grid->layout.atoms;atom++)
    stage->electrons+=grid->input->up[atom]+grid->input->down[atom];
  int valid=stage->converged && isfinite(residual) && isfinite(stage->electrons) &&
            isfinite(stage->moment) && fabs(stage->electrons-grid->input->electrons)<=1e-5;
  if (stage->final) {
    valid=valid && stage->read;
  } else {
    valid=valid && stage->moment>0.0 && write_ok;
    if (valid) {
      stage->density=openmx_scf_nc_capture(layout,stage->converged,stage->plan.memory,
                                          grid->atomic,grid->density[0],grid->density[1]);
      valid=stage->density!=NULL && (stage->plan.memory || OpenMX_NC_Verify_File(grid,stage->density));
    }
    stage->saved=all_valid(grid,valid);
  }
  stage->failed=!all_valid(grid,valid);
  if (layout->rank==Host_ID) {
    printf("<nc_stage> phase=%s source=%s generation=%llu grid=%dx%dx%d ranks=%d "
           "iterations=%d converged=%d residual=%.17g electrons=%.17g target=%.17g "
           "moment=%.17g saved=%d read=%d status=%s\n",
           stage->final?"nc":"collinear",stage->plan.memory?"memory":"file",layout->generation,
           layout->grid[0],layout->grid[1],layout->grid[2],layout->ranks,iterations,stage->converged,residual,stage->electrons,
           grid->input->electrons,stage->moment,stage->saved,stage->read,
           !stage->failed?"ok":!stage->converged?"unconverged":"invalid");
    fflush(stdout);
  }
}

int OpenMX_NC_Restore(const OpenMXNCGrid *grid, OpenMXMemoryLog *log)
{
  OpenMXNCStage *stage=grid->input->stage;
  const OpenMXNCLayout *layout=&grid->layout;
  /* A rank that observed a different transfer mode must not enter the
     file reader while its peers are already exchanging memory slabs. */
  int memory=!!stage->plan.memory;
  MPI_Bcast(&memory,1,MPI_INT,Host_ID,grid->comm);
  int valid=stage->final && stage->saved && !stage->read && !stage->failed &&
            stage->converged && grid->input->restart_spin==1 &&
            stage->plan.generation==layout->generation && stage->plan.memory==memory;
  stage->read=0;
  if (valid && stage->plan.memory)
    valid=openmx_scf_nc_ready(stage->density,layout,grid->atomic,
                              grid->input->restart_theta,grid->input->restart_phi);
  else if (valid) valid=openmx_scf_nc_matches(stage->density,layout);

  if (all_valid(grid,valid)) {
    if (stage->plan.memory) {
      openmx_scf_nc_restore(stage->density,grid->atomic,grid->input->restart_theta,
                            grid->input->restart_phi,grid->density);
      Density_Grid_Copy_B2D(log,grid->density);
      stage->read=1;
    } else {
      stage->read=all_valid(grid,OpenMX_NC_Read_File(log,stage->density));
    }
  }
  stage->failed=!stage->read;
  if (layout->rank==Host_ID) {
    printf("<nc_stage> source=%s generation=%llu restored=%d B2D=%d\n",
           stage->plan.memory?"memory":"file",layout->generation,stage->read,stage->read);
    fflush(stdout);
  }
  return stage->read;
}

/* Called between the first real-space output and its FFT. Freeze a private
   copy of the unmodified first NC result before setting any transverse
   components to zero. Eligibility and all rejection paths are collective. */
int OpenMX_NC_Predict_Input(OpenMXNCProjection *p, OpenMXNCBandTrial *trial,
                            OpenMXReciprocalHistory *density, int gate)
{
  const OpenMXNCGrid *grid=p->grid;
  if (p->phase==OPENMX_NC_FIRST) {
    const int root=all_valid(grid,trial->root);
    const int overlap=all_valid(grid,trial->overlap_ok);
    if (!root || !overlap) gate=OPENMX_NC_UNSUPPORTED;
    if (!gate) {
      p->saved=openmx_scf_nc_backup((size_t)grid->layout.elements,grid->density);
      if (!all_valid(grid,p->saved!=NULL)) gate=OPENMX_NC_INVALID;
    }
    if (p->rank==Host_ID)
      printf("<nc_prediction> gate=%s root_dense=%d overlap_ok=%d\n",
             openmx_scf_nc_reason(gate),root,overlap);
    if (gate) {
      openmx_scf_nc_discard(p->saved);
      p->saved=NULL;
      p->phase=OPENMX_NC_DIRECT;
      trial->monitor=0;
      return 0;
    }
    p->switch_after_mix=1;
    /* Slot 1 holds the previous input. Remove its small angular jitter
       before Kerker mixing so that the collinear subspace is invariant. */
    memset(openmx_mix_row(&density->real,1,2),0,density->real.points*sizeof(double));
    memset(openmx_mix_row(&density->imag,1,2),0,density->imag.points*sizeof(double));
  }
  else if (p->phase==OPENMX_NC_PREDICTING) {
    char record[256];
    snprintf(record,sizeof record,"<nc_projected_k> step=%d owner=%d k=%d n=%d kept=%d "
             "up=%d down=%d mu=%.17g top=%.17g valid=%d",trial->step,p->rank,
             trial->kpoint,trial->dimension,trial->kept,trial->counts[0],trial->counts[1],
             trial->mu,trial->top,trial->solved);
    OpenMX_NC_Trace_Line(grid->comm,record);
    int valid=trial->root && trial->overlap_ok && trial->solved;
    if (!valid) p->reason=OPENMX_NC_STATE_COUNT;
    else {
      valid=isfinite(trial->top) && trial->top>=0. && trial->top<=1.;
      for (int s=0;s<4 && valid;++s)
        for (int i=0;i<grid->layout.elements;++i)
          if (!isfinite(grid->density[s][i])) { valid=0; break; }
      if (!valid) p->reason=OPENMX_NC_INVALID;
    }
    MPI_Allreduce(MPI_IN_PLACE,&p->reason,1,MPI_INT,MPI_MAX,grid->comm);
    if (!p->reason) {
      MPI_Allreduce(MPI_IN_PLACE,&trial->top,1,MPI_DOUBLE,MPI_MAX,grid->comm);
      if (trial->top>1.e-3) p->reason=OPENMX_NC_OCCUPIED_TAIL;
    }
    if (p->reason) return 1; /* Do not mix an unsafe predicted density. */
  }
  else return 0;
  for (int s=2;s<4;++s)
    for (int i=0;i<grid->layout.elements;++i) grid->density[s][i]=0.;
  return 0;
}

/* A normal return keeps the last mixed longitudinal density. A rejected
   solve instead restores the first physical NC density, including rho12. */
int OpenMX_NC_Predict_Output(OpenMXNCProjection *p, OpenMXNCBandTrial *trial,
                             int remaining,double norm2, OpenMXMemoryLog *log)
{
  const OpenMXNCGrid *grid=p->grid;
  if (p->phase!=OPENMX_NC_PREDICTING) return 0;
  int restore=p->reason!=0;
  if (!p->reason) {
    if (!all_valid(grid,isfinite(norm2) && norm2>=0.)) {
      p->reason=OPENMX_NC_INVALID;
      restore=1;
    }
    else {
      MPI_Allreduce(MPI_IN_PLACE,&norm2,1,MPI_DOUBLE,MPI_MAX,grid->comm);
      p->reason=openmx_scf_nc_advance(&p->progress,sqrt(norm2),trial->top,1,remaining);
      restore=p->reason==OPENMX_NC_INVALID;
    }
  }
  if (p->rank==Host_ID)
    printf("<nc_prediction> step=%d completed=%d R2=%.17g top=%.17g reason=%s restore=%d\n",
           trial->step,p->progress.steps,restore ? -1.0 : norm2,trial->top,
           openmx_scf_nc_reason(p->reason),restore);
  if (!p->reason) return 0;
  p->switch_after_mix=1;
  if (restore) {
    if (!all_valid(grid,openmx_scf_nc_rewind(p->saved,(size_t)grid->layout.elements,grid->density))) {
      if (p->rank==Host_ID) fprintf(stderr,"<nc_prediction> NC rewind failed\n");
      MPI_Abort(grid->comm,1);
      abort();
    }
    Density_Grid_Copy_B2D(log,grid->density);
  }
  return restore;
}

void OpenMX_NC_Switch(OpenMXNCProjection *p, OpenMXNCBandTrial *trial, OpenMXMixingHistory *mix,
                       OpenMXReciprocalHistory *density, int step)
{
  const OpenMXNCGrid *grid=p->grid;
  /* Keep only the next input in slot 1. The following FFT writes slot 0.
     The new local iteration number makes the Gram update start from scratch. */
  OpenMXReciprocalPlane *planes[2]={&density->real,&density->imag};
  for (int i=0;i<2;++i) {
    OpenMXReciprocalPlane *plane=planes[i];
    const size_t bytes=plane->points*sizeof(double);
    if (!bytes) continue;
    for (size_t s=0;s<plane->spins;++s) {
      for (size_t j=0;j<plane->slots;++j) {
        if (j!=1) memset(openmx_mix_row(plane,j,s),0,bytes);
        memset(openmx_mix_residual(plane,j,s),0,bytes);
      }
    }
  }
  *mix=p->initial;
  p->switch_after_mix=0;
  if (p->phase==OPENMX_NC_FIRST) {
    p->phase=OPENMX_NC_PREDICTING;
    p->begin=MPI_Wtime();
    trial->predict=1;
  }
  else {
    p->phase=OPENMX_NC_FULL;
    p->returned=step;
    trial->monitor=trial->predict=0;
    openmx_scf_nc_discard(p->saved);
    p->saved=NULL;
    double elapsed=MPI_Wtime()-p->begin;
    MPI_Allreduce(MPI_IN_PLACE,&elapsed,1,MPI_DOUBLE,MPI_MAX,grid->comm);
    if (p->rank==Host_ID)
      printf("<nc_prediction> return_after=%d reason=%s prediction_s=%.9f\n",
             step,openmx_scf_nc_reason(p->reason),elapsed);
  }
}
