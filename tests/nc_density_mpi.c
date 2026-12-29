/* Exercise the production c2n read, the in-memory handoff and B->D MPI
   redistribution. Run inside a dedicated writable working directory. */
#include "openmx_common.h"
#include "openmx_nc_stage.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define REQUIRE(expr) do { if (!(expr)) { \
  fprintf(stderr,"rank %d: NC test failed at %d: %s\n",rank,__LINE__,#expr); \
  MPI_Abort(MPI_COMM_WORLD,1); return 1; } } while (0)

int main(int argc,char **argv)
{
  MPI_Init(&argc,&argv);
  mpi_comm_level1=MPI_COMM_WORLD1=MPI_COMM_WORLD;
  int rank,ranks;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  MPI_Comm_size(MPI_COMM_WORLD,&ranks);
  REQUIRE(ranks>=1 && ranks<=8 && 8%ranks==0);
  char error[256],path[256],folder[120]={0};
  OpenMXCoreContext *core=openmx_core_create_host(error,sizeof(error));
  REQUIRE(core);
  OpenMXMemoryLog *log=openmx_core_memory_log(core);
  if (!rank) {
    snprintf(folder,sizeof(folder),"nc_mpi_%ld",(long)getpid());
    snprintf(path,sizeof(path),"%s_rst",folder);
    REQUIRE(!mkdir(path,0700));
    snprintf(path,sizeof(path),"%s_rst/%s.crst_check",folder,folder);
    FILE *marker=fopen(path,"w");
    REQUIRE(marker && fprintf(marker,"%d 8 8 8 1",ranks)>0);
    REQUIRE(!fclose(marker));
  }
  MPI_Bcast(folder,sizeof(folder),MPI_CHAR,0,MPI_COMM_WORLD);
  strcpy(filepath,"./");
  strcpy(filename,folder);
  strcpy(restart_filename,folder);
  strcpy(DFT_DATA_PATH,"data");
  const int n=512/ranks;
  Ngrid1=Ngrid2=Ngrid3=8;
  My_NumGridB_AB=My_NumGridD=n;
  atomnum=SpeciesNum=1;
  int which[2]={0,0};
  double site[4]={0,1,2,3}, *positions[2]={NULL,site};
  char *name[]={"Fe"},*pao[]={"Fe6.0S-s2p2d1"},*vps[]={"Fe_PBE19S"};
  WhatSpecies=which;
  Gxyz=positions;
  SpeName=name;
  SpeBasis=pao;
  SpeVPS=vps;
  for (int i=1;i<=3;i++) tv[i][i]=8.0;
  OpenMXNCLayout layout={13,rank,ranks,{8,8,8},n,1,1,tv,Grid_Origin,which,
                         positions,name,pao,vps,DFT_DATA_PATH};
  double storage[8][512],ref[8][512], *b[4], *d[4], atomic[512],delta[512];
  double *up=malloc(n*sizeof(double)),*down=malloc(n*sizeof(double));
  REQUIRE(up && down);
  for (int i=0;i<n;i++) {
    atomic[i]=0.08+0.0001*(i+n*rank);
    up[i]=0.2+0.001*(i+n*rank);
    down[i]=0.15-0.0002*(i+n*rank);
  }
  for (int s=0;s<2;s++) {
    for (int i=0;i<n;i++) delta[i]=(s?down:up)[i]-atomic[i];
    snprintf(path,sizeof(path),"%s_rst/%s.crst%d_%d_0",folder,folder,s,rank);
    FILE *out=fopen(path,"wb");
    REQUIRE(out && fwrite(delta,sizeof(double),n,out)==(size_t)n && !fclose(out));
  }
  OpenMXNCDensity *memory=openmx_scf_nc_capture(&layout,1,1,atomic,up,down);
  OpenMXNCDensity *disk=openmx_scf_nc_capture(&layout,1,0,atomic,up,down);
  REQUIRE(memory && disk && !openmx_scf_nc_capture(&layout,0,1,atomic,up,down));
  free(up);
  free(down);
  OpenMXNCInput *input=openmx_core_nc_input(core);
  REQUIRE(input);
  OpenMXNCGrid grid={MPI_COMM_WORLD,input,layout,b,atomic,filepath,filename};
  REQUIRE(OpenMX_NC_Verify_File(&grid,disk));
  REQUIRE(!openmx_scf_nc_ready(disk,&layout,atomic,0,0));
  ADensity_Grid_B=atomic;
  Density_Grid_B=b;
  Density_Grid_D=d;
  for (int i=0;i<4;i++) {
    b[i]=storage[i];
    d[i]=storage[i+4];
  }
  /* Every rank gets its predecessor's slab in reverse order. */
  int send=(rank+1)%ranks,recv=(rank+ranks-1)%ranks,sizes[8],starts[]={0,n};
  int send_index[512],recv_index[512],*is[8],*ir[8];
  for (int i=0;i<n;i++) { send_index[i]=i; recv_index[i]=n-1-i; }
  for (int r=0;r<ranks;r++) { sizes[r]=n; is[r]=send_index; ir[r]=recv_index; }
  NN_B2D_S=NN_B2D_R=1;
  ID_NN_B2D_S=&send;
  ID_NN_B2D_R=&recv;
  GP_B2D_S=GP_B2D_R=starts;
  Index_Snd_Grid_B2D=is;
  Index_Rcv_Grid_B2D=ir;
  Num_Snd_Grid_B2D=Num_Rcv_Grid_B2D=sizes;
  SpinP_switch=3;
  SpinP_switch_RestartFiles=Use_of_Collinear_Restart=1;
  const double angles[5][2]={{0,0},{90,0},{90,90},{180,0},{47,123}};
  double maximum=0.0;
  for (int j=0;j<5;j++) {
    Restart_Spin_Angle_Theta=angles[j][0];
    Restart_Spin_Angle_Phi=angles[j][1];
    OpenMXNCStage stage={0};
    input->stage=&stage;
    input->restart_theta=Restart_Spin_Angle_Theta;
    input->restart_phi=Restart_Spin_Angle_Phi;
    input->restart_spin=1;
    stage.plan.generation=13;
    stage.final=stage.saved=stage.converged=1;
    stage.density=disk;
    REQUIRE(OpenMX_NC_Restore(&grid,log));
    memcpy(ref,storage,sizeof(ref));
    memset(storage,0,sizeof(storage));
    stage.plan.memory=1;
    stage.density=memory;
    stage.read=0;
    REQUIRE(OpenMX_NC_Restore(&grid,log));
    for (int c=0;c<8;c++) for (int i=0;i<n;i++) {
      const double difference=fabs(storage[c][i]-ref[c][i]);
      REQUIRE(isfinite(difference));
      maximum=fmax(maximum,difference);
    }
    double from_previous[512];
    for (int c=0;c<4;c++) {
      MPI_Sendrecv(b[c],n,MPI_DOUBLE,send,144,from_previous,n,MPI_DOUBLE,recv,144,
                   MPI_COMM_WORLD,MPI_STATUS_IGNORE);
      for (int i=0;i<n;i++) REQUIRE(d[c][n-1-i]==from_previous[i]);
    }
  }
  MPI_Allreduce(MPI_IN_PLACE,&maximum,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  REQUIRE(maximum<1e-15);
  const int faults=ranks>1 ? 14 : 13;
  for (int kind=0;kind<faults;kind++) {
    OpenMXNCStage stage={0};
    grid.layout=layout;
    input->stage=&stage;
    input->restart_spin=1;
    stage.plan.generation=13;
    stage.plan.memory=1;
    stage.final=stage.saved=stage.converged=1;
    stage.density=memory;
    OpenMXNCLayout wrong=layout;
    OpenMXNCDensity *different=NULL;
    if (rank==ranks-1) {
      switch (kind) {
      case 0:
        wrong.rank=ranks==1?1:0;
        different=openmx_scf_nc_capture(&wrong,1,1,atomic,b[0],b[1]);
        stage.density=different;
        break;
      case 1: grid.layout.elements--; break;
      case 2: stage.plan.generation++; break;
      case 3: stage.converged=0; break;
      case 4: atomic[n-1]=NAN; break;
      case 5: site[1]+=1; break;
      case 6: tv[2][2]+=1; break;
      case 7: Grid_Origin[1]+=1; break;
      case 8: pao[0]="Fe7.0"; break;
      case 9: vps[0]="other"; break;
      case 10: stage.read=1; break;
      case 11: stage.final=0; break;
      case 12: input->restart_spin=0; break;
      case 13: stage.plan.memory=0; break;
      }
    }
    memset(storage,0x5a,sizeof(storage));
    memcpy(ref,storage,sizeof(ref));
    REQUIRE(!OpenMX_NC_Restore(&grid,log) && stage.failed && !stage.read);
    REQUIRE(!memcmp(ref,storage,sizeof(ref)));
    site[1]=1;
    tv[2][2]=8;
    Grid_Origin[1]=0;
    atomic[n-1]=0.08+0.0001*(n-1+n*rank);
    pao[0]="Fe6.0S-s2p2d1";
    vps[0]="Fe_PBE19S";
    openmx_scf_nc_free(different);
  }
  input->stage=NULL;
  grid.layout=layout;
  if (rank==ranks-1) {
    snprintf(path,sizeof(path),"%s_rst/%s.crst1_%d_0",folder,folder,rank);
    FILE *out=fopen(path,"r+b");
    double altered=42;
    REQUIRE(out && fwrite(&altered,sizeof(double),1,out)==1 && !fclose(out));
    REQUIRE(!OpenMX_NC_Verify_File(&grid,disk));
  }
  MPI_Barrier(MPI_COMM_WORLD);
  REQUIRE(!OpenMX_NC_Read_File(log,disk));
  for (int s=0;s<2;s++) {
    snprintf(path,sizeof(path),"%s_rst/%s.crst%d_%d_0",folder,folder,s,rank);
    REQUIRE(!unlink(path));
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (!rank) {
    snprintf(path,sizeof(path),"%s_rst/%s.crst_check",folder,folder);
    REQUIRE(!unlink(path));
    snprintf(path,sizeof(path),"%s_rst",folder);
    REQUIRE(!rmdir(path));
    printf("ranks=%d angles=5 rejected=%d max_abs=%.17g B2D=ok\n",ranks,faults+1,maximum);
  }
  openmx_scf_nc_free(disk);
  openmx_scf_nc_free(memory);
  openmx_core_destroy(core);
  MPI_Finalize();
  return 0;
}
