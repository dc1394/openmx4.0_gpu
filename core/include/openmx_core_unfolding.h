#ifndef OPENMX_CORE_UNFOLDING_H
#define OPENMX_CORE_UNFOLDING_H
#include "openmx_core.h"
#include "../../modules/io/include/openmx/io/unfolding.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Band unfolding input of one calculation. The arrays borrow storage of the
   context; never free them. They stay valid until the next read or
   openmx_core_finish, which leave zero settings and NULL arrays when there
   is nothing to hold. */
typedef struct OpenMXUnfoldingInput {
  OpenMXIoUnfolding settings;
  const int *atom_map;                     /* [settings.atom_count] reference-cell atom of each atom */
  const OpenMXIoUnfoldingKPoint *kpoints;   /* [settings.kpoint_count] <Unfolding.kpoint */
  const OpenMXIoUnfoldingSegment *path;     /* [settings.path_count] <UnfoldBand.kpath */
} OpenMXUnfoldingInput;

/* Reads the Unfolding.* and UnfoldBand.* keywords of the open input (see
   openmx/io/unfolding.hpp) and replaces the input of the context. Returns
   the number of format errors, or -1 when reading must stop; on -1 `error`
   holds a message only if the context or the allocation failed. */
int openmx_core_unfolding_read(OpenMXCoreContext *context, OpenMXKeywordFiles *files,
    const OpenMXIoUnfoldingCell *cell, const OpenMXIoUnfoldingStreams *streams,
    char *error, size_t capacity);

/* The input of the context, zero before the first read. NULL for a NULL
   context. */
const OpenMXUnfoldingInput *openmx_core_unfolding(OpenMXCoreContext *context);

#ifdef __cplusplus
}
#endif
#endif
