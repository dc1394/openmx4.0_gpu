#ifndef OPENMX_CORE_WANNIER_H
#define OPENMX_CORE_WANNIER_H

#include "openmx_core.h"
#include "../../modules/io/include/openmx/io/wannier.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Wannier.* settings of this calculation, zero until the input is read. The
   pointer stays valid for the lifetime of the context. */
OpenMXIoWannier *openmx_core_wannier_settings(OpenMXCoreContext *context);

/* Upper bounds of one projector line of <Wannier.Initial.Projectors: at most
   OPENMX_WANNIER_MAX_PROJECTORS functions (sp3deg has 6), angular momenta
   l = 0..3, rotation matrices of 2l+1 <= 7 real harmonics. */
#define OPENMX_WANNIER_MAX_PROJECTORS 15
#define OPENMX_WANNIER_ANGULAR 4
#define OPENMX_WANNIER_HARMONICS 7

/* kinds: projector lines; functions: Wannier.Func.Num; text_capacity: bytes of
   each name, terminator included. kinds may be zero (no initial guess). */
typedef struct { int kinds, functions, text_capacity; } OpenMXWannierShape;

/* Borrowed, writable projector tables of one calculation. Positions and
   directions keep OpenMX's one-based Cartesian index ([p][1..3]). Every value
   starts at zero except select, which starts at -1. Rows map onto contiguous
   storage; never free or rebind them. */
typedef struct {
  size_t kinds, functions, text_capacity;
  char **species_name;  /* [kinds][text_capacity] species of the projector line */
  char **name;          /* [kinds][text_capacity] orbital combination, e.g. sp3 */
  double **position;    /* [kinds][4] centre in Bohr */
  double **z_direction, **x_direction; /* [kinds][4] local axes as given */
  int *count;           /* [kinds] functions defined by the line */
  int *species;         /* [kinds] species index */
  int **count_l;        /* [kinds][4] 1 when angular momentum l takes part */
  int **select;         /* [kinds][MAX_PROJECTORS] orbital of the l shell per function */
  double ***hybridize;  /* [kinds][MAX_PROJECTORS][MAX_PROJECTORS] hybrid coefficients */
  double ****rotation;  /* [kinds][4][7][7] rotation of the real harmonics, l = 1..3 */
  double **guide;       /* [3][functions] centre of each function */
} OpenMXWannierProjectors;

/* Allocation requires an unfinished context without projector tables and is
   transactional. Get returns empty views when nothing is allocated. Views
   expire at release, finish or destroy. */
int openmx_core_wannier_projectors_allocate(OpenMXCoreContext *context,
    const OpenMXWannierShape *shape, OpenMXWannierProjectors *views,
    char *error, size_t error_capacity);
int openmx_core_wannier_projectors_get(OpenMXCoreContext *context,
    OpenMXWannierProjectors *views, char *error, size_t error_capacity);
void openmx_core_wannier_projectors_release(OpenMXCoreContext *context);

#ifdef __cplusplus
}
#endif
#endif
