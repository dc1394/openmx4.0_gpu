/* Exercise the real native mixer boundary with exactly one nonempty rank.
   The other ranks participate in every collective and can veto a fit. */
#include "openmx_adaptive_mixing.h"
#include <openmx/scf/mixing.h>
#include <stdlib.h>

#define CHECK(ok) do { if (!(ok)) { \
  fprintf(stderr,"rank %d, line %d: %s\n",rank,__LINE__,#ok); \
  MPI_Abort(MPI_COMM_WORLD,1); abort(); } } while (0)

static void sequence(int rank, int mode, int veto)
{
  const int k=OPENMX_SCF_MIX_DIIS_K;
  double cell[4][4]={{0},{0,3,0,0},{0,2.9,0.1,0},{0,0,0,3}};
  OpenMXAdaptiveScf a={0};
  a.requested=OPENMX_ADAPTIVE_MIXING;
  a.experiment.charge_screening=1;
  a.experiment.autopath.s1=0.01;
  a.experiment.autopath.s2=0.20;
  a.experiment.autopath.mode=mode;
  openmx_scf_adaptive_begin(&a,k,1,1.e-12);
  a.autopath.mode=mode;
  a.experiment.trace=1;
  CHECK(OpenMX_AutoPathNewGrid(&a,4,4,4,cell));
  OpenMX_AutoPathGridMinimum(&a,rank ? INFINITY:0.02,MPI_COMM_WORLD);
  CHECK(a.autopath.minimum_g2==0.02);
  CHECK(!OpenMX_AutoPathNewGrid(&a,4,4,4,cell));
  /* The native Kerker scale is not the shortest vector of this skew cell. */
  const double g2=0.02,weight=1,coeff[]={1,0};
  double x[]={1,1,0.9},r[]={0,0.2,0.1},zero[3]={0},inverse_data[9]={0};
  const size_t count=rank ? 0:1;
  OpenMXReciprocalHistory fft={{x,r,3,1,count,count,0},{zero,zero,3,1,count,count,0},NULL};
  OpenMXSolverRealTensor real={{1,count,0,0},r+1},imag={{1,count,0,0},zero};
  OpenMXSolverRealTensor inverse={{3,3,0,0},inverse_data};
  double b=0.1;
  for (int i=1;i<=10;++i) {
    openmx_scf_adaptive_step(&a,i,k,1.e-12,32);
    if (!(veto==1 && rank==1 && i==5))
      openmx_scf_adaptive_spectrum(&a,1,0,0,0);
    a.thermal=(OpenMXScfThermal){1,1,0,1,1,0,1};
    if (veto==2 && i==5 && rank==1) a.thermal.dt=2;
    if (veto==3 && i==5) a.electron_error=0.1;
    if (veto==4 && i==5) b=2;
    if (veto==5) a.experiment.autopath.s2=i==5 && rank==1 ? .999 : .20;
    if (veto==8 && i==5 && rank==1) a.derivative*=1.01;
    if (veto==9) a.experiment.charge_screening=!(i==1 && rank==1);
    b*=0.81;
    OpenMXSpinPulay widths={0};
    const double nominal=i%2 ? 0.6 : 0.7;
    const int absent=rank || !OpenMX_AutoPathNeedsGrid(&a.autopath) || (veto==6 && i==5);
    a.autopath.iteration=i+4;
    a.autopath.pulay_start=5;
    int history=openmx_scf_diisk_history(i+4,5);
    if (i<=4) CHECK(history==6-i%2);
    if (veto==7 && i==5 && rank==1) ++history;
    const double alpha=OpenMX_AdaptivePulay(&a,history,&fft,&real,&imag,absent ? NULL:&g2,rank ? NULL:&weight,
        64,9,cell,b,2,coeff,&inverse,1,nominal,&widths,0,16,9,9,MPI_COMM_WORLD);
    const int skip=(mode==OPENMX_AUTOPATH_ON && (i<=2 || (veto && i>=5))) ||
                   (mode==OPENMX_AUTOPATH_SHADOW && veto && i==(veto==9 ? 1 : 5));
    CHECK(a.autopath.reductions==!skip);
    CHECK((widths.screening_squared>0)==(!skip && a.experiment.charge_screening));
    CHECK(a.autopath.decisions==(mode ? i : 0));
    if (mode==OPENMX_AUTOPATH_ON && veto && i>5) CHECK(a.autopath.votes==5);
    if (skip) {
      CHECK(alpha==nominal && widths.magnetic_alpha==nominal);
      CHECK(!a.plan.solve && !a.previous_prediction);
    } else {
      CHECK(a.last_mix==i);
      if (mode==OPENMX_AUTOPATH_ON && i==3) CHECK(a.depth<=2);
    }
    double local[]={alpha,widths.screening_squared}, shared[2];
    MPI_Allreduce(local,shared,2,MPI_DOUBLE,MPI_MIN,MPI_COMM_WORLD);
    CHECK(local[0]==shared[0] && local[1]==shared[1]);
  }
  cell[2][1]=2.8;
  CHECK(OpenMX_AutoPathNewGrid(&a,4,4,4,cell));
  CHECK(OpenMX_AutoPathNewGrid(&a,4,8,4,cell));
  OpenMX_AutoPathGridMinimum(&a,INFINITY,MPI_COMM_WORLD);
  CHECK(a.autopath.minimum_g2==0);
}

/* The rule uses the true FFT minimum only once. A rank with no points
   receives the same decision without entering the response estimator. */
static void screening(int rank, int metal)
{
  const int k=OPENMX_SCF_MIX_DIIS_K;
  double cell[4][4]={{0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};
  OpenMXAdaptiveScf a={0};
  a.requested=OPENMX_ADAPTIVE_MIXING;
  a.experiment.charge_screening=1;
  a.experiment.autopath.width=OPENMX_WIDTH_NONE;
  a.experiment.screening.rule=1;
  a.experiment.screening.free_electron=1;
  openmx_scf_adaptive_begin(&a,k,1,1.e-10);
  a.autopath.enabled=1;
  a.autopath.pulay_start=5;
  OpenMXReciprocalHistory fft={0};
  fft.real.spins=1;
  fft.real.points=rank ? 0 : 1;
  const double g2=.02;
  for (int i=1;i<=8;++i) {
    openmx_scf_adaptive_step(&a,i,k,1.e-10,32);
    a.autopath.iteration=i;
    CHECK(openmx_scf_needs_spectrum(&a)==(i==5));
    if (i<5) continue;
    if (i==5) {
      CHECK(OpenMX_AutoPathNewGrid(&a,4,4,4,cell));
      OpenMX_AutoPathGridMinimum(&a,rank ? INFINITY:g2,MPI_COMM_WORLD);
      openmx_scf_adaptive_spectrum(&a,metal ? 24:0,0,0,0);
      a.screening.electrons=8;
    }
    OpenMXSpinPulay widths={0};
    const double alpha=OpenMX_AdaptivePulay(&a,i,&fft,NULL,NULL,rank ? NULL:&g2,NULL,
        64,1,cell,0.01,2,NULL,NULL,1,.7,&widths,0,16,1,1,MPI_COMM_WORLD);
    CHECK(alpha==.7 && widths.magnetic_alpha==.7);
    CHECK(a.screening.decided && a.screening.selected==metal && a.autopath.selected_step==5);
    CHECK((widths.screening_squared>0)==metal);
    CHECK(!a.autopath.reductions && !a.autopath.votes && a.autopath.grid_reductions==1);
  }
}

int main(int argc,char **argv)
{
  int rank,size;
  MPI_Init(&argc,&argv);
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  MPI_Comm_size(MPI_COMM_WORLD,&size);
  CHECK(size>=2);
  screening(rank,0);
  screening(rank,1);
  sequence(rank,OPENMX_AUTOPATH_OFF,0);
  for (int veto=0;veto<=8;++veto) {
    sequence(rank,OPENMX_AUTOPATH_ON,veto);
    /* Cases 3 and 4 invalidate all ranks identically. Shadow is allowed
       to preserve the fixed path for a unanimous decision. */
    if (veto!=3 && veto!=4) sequence(rank,OPENMX_AUTOPATH_SHADOW,veto);
  }
  sequence(rank,OPENMX_AUTOPATH_SHADOW,9);
  if (!rank) printf("PASS collective path decisions with %d empty FFT partitions\n",size-1);
  MPI_Finalize();
  return 0;
}
