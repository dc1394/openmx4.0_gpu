/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

static void Set_Hamiltonian_Base_OpenACC(const OpenMXVnaMatrixViews *vna, int SCF_iter, double *****H0, double *****HNL, double *****H, const OpenMXElectronicViews *electronic);
static size_t Set_Hamiltonian_Base_OpenACC_DeviceBytes(int SCF_iter, int myid);
static size_t Set_Hamiltonian_MatrixElements_OpenACC_DeviceBytes(int Cnt_kind, int myid);
static void *Set_Hamiltonian_malloc(size_t bytes, const char *name, int myid);

int Set_Hamiltonian_Cuda_Density(int pair_count, int spin_count, int max_no, int max_nolg,
                                 const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
                                 const size_t *pair_h_offset, const size_t *pair_nolg_offset,
                                 const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset,
                                 const size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf,
                                 const float *orbs1buf, const float *dmf, const float *dml, double *tmpden,
                                 size_t output_count, int compact_orbs0);
int Set_Hamiltonian_Cuda_Density_FP64(int pair_count, int spin_count, int max_no, int max_nolg,
                                      const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
                                      const size_t *pair_h_offset, const size_t *pair_nolg_offset,
                                      const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset,
                                      const size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf,
                                      const float *orbs1buf, const double *dm, double *tmpden,
                                      size_t output_count, int compact_orbs0);
int Set_Hamiltonian_Cuda_Density_Range(int pair_count, int spin_count, int max_no, int max_nolg,
                                 const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
                                 const size_t *pair_h_offset, const size_t *pair_nolg_offset,
                                 const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset,
                                 const size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf,
                                 const float *orbs1buf, const float *dmf, const float *dml, double *tmpden,
                                 size_t output_count, int compact_orbs0, size_t output_first, size_t output_last);
int Set_Hamiltonian_Cuda_Density_FP64_Range(int pair_count, int spin_count, int max_no, int max_nolg,
                                      const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
                                      const size_t *pair_h_offset, const size_t *pair_nolg_offset,
                                      const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset,
                                      const size_t *pair_out_base, const int *nolg_Nc, const float *orbs0buf,
                                      const float *orbs1buf, const double *dm, double *tmpden,
                                      size_t output_count, int compact_orbs0, size_t output_first, size_t output_last);
int Set_Hamiltonian_Cuda_MatrixElements(int pair_count, int spin_count, size_t vpot_len,
                                        double grid_vol, int max_no, int max_output_count,
                                        const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
                                        const int *nolg_MN, const int *nolg_Nc,
                                        const size_t *pair_h_offset, const size_t *pair_nolg_offset,
                                        const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset,
                                        const Type_Orbs_Grid *orbs0buf, const Type_Orbs_Grid *orbs1buf,
                                        const double *vpotgrid, double *hbuf, int mode);
void *Set_Hamiltonian_Cuda_StreamCreate(size_t workspace_bytes, size_t vpot_count, const double *vpotgrid);
void Set_Hamiltonian_Cuda_StreamDestroy(void *stream);
int Set_Hamiltonian_Cuda_StreamRun(void *stream, int pair_count, int spin_count, size_t vpot_len,
                                   double grid_vol, int max_no, int max_output_count,
                                   size_t total_h, size_t total_nolg, size_t total_orbs0, size_t total_orbs1,
                                   const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
                                   const int *nolg_MN, const int *nolg_Nc,
                                   const size_t *pair_h_offset, const size_t *pair_nolg_offset,
                                   const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset,
                                   const Type_Orbs_Grid *orbs0buf, const Type_Orbs_Grid *orbs1buf, double *hbuf,
                                   int mode);

static int Set_Hamiltonian_OpenACC_Rank_Selected = 1;
static int Set_Hamiltonian_OpenACC_Work_Rank_Selected = 1;

void Set_Hamiltonian_Set_OpenACC_Rank_Selected(int selected)
{
    Set_Hamiltonian_OpenACC_Rank_Selected = selected ? 1 : 0;
}

int Set_Hamiltonian_OpenACC_Rank_Is_Selected(void)
{
    return Set_Hamiltonian_OpenACC_Rank_Selected;
}

void Set_Hamiltonian_Set_OpenACC_Work_Rank_Selected(int selected)
{
    Set_Hamiltonian_OpenACC_Work_Rank_Selected = selected ? 1 : 0;
}

int Set_Hamiltonian_OpenACC_Work_Rank_Is_Selected(void)
{
    return Set_Hamiltonian_OpenACC_Work_Rank_Selected;
}


/* Classes of SCF-invariant arrays that can live on the device, in
   descending order of typical size (= per-iteration transfer savings).
   Partial residency admits a subset in this priority order when the whole
   set does not fit beside the registered GPU-phase needs. */
enum {
    SETH_RES_ORBS1 = 0,
    SETH_RES_ORBS0 = 1,
    SETH_RES_NOLG = 2,
    SETH_RES_META = 3,
    SETH_RES_NCLASS = 4
};


typedef struct {
    SetHamiltonianMatrixElementsCache *cache;
    double *hbuf;
    double *vpotgrid;
    int cnt_kind;
    int myid;
    int max_no;
    int max_output_count;
    int cuda_kernel_supported;
    int quiet_profile;
    double pack_seconds;
    double device_seconds;
} SetHamiltonianMatrixElementsWork;

static int Set_Hamiltonian_ME_CacheMatches(const SetHamiltonianMatrixElementsCache *cache, int Cnt_kind);
static void Set_Hamiltonian_MatrixElements_ResidentClassBytes(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind, int myid,
                                                              size_t class_bytes[SETH_RES_NCLASS]);
static size_t Set_Hamiltonian_MatrixElements_TransientBytes(const SetHamiltonianMatrixElementsCache *cache,
                                                            int myid);
static SetHamiltonianMatrixElementsCache *Set_Hamiltonian_Ensure_OpenACC_MatrixElements_Cache(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind,
                                                                                              int myid,
                                                                                              int direct_mask);
static void Set_Hamiltonian_Prepare_OpenACC_MatrixElements(OpenMXHamiltonianGpuState *hamiltonian_state, SetHamiltonianMatrixElementsWork *work,
                                                            int Cnt_kind, int myid, const OpenMXElectronicViews *electronic);
static int Set_Hamiltonian_Run_OpenACC_MatrixElements(OpenMXHamiltonianGpuState *hamiltonian_state, SetHamiltonianMatrixElementsWork *work);
typedef struct {
    size_t points;
    double volume;
    int verbosity;
} SetHGridLayout;
static int SetH_IntegralOnce(OpenMXHamiltonianGpuState *, SetHamiltonianMatrixElementsWork *,
                             int, OpenMXGridCost *, int, SetHGridLayout);
static void Set_Hamiltonian_Finish_OpenACC_MatrixElements(SetHamiltonianMatrixElementsWork *work, const OpenMXElectronicViews *electronic);
