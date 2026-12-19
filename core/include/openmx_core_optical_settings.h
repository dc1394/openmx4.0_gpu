#ifndef OPENMX_CORE_OPTICAL_SETTINGS_H
#define OPENMX_CORE_OPTICAL_SETTINGS_H

#include "openmx_core.h"
#include "../../modules/io/include/openmx/io/optical.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A successful read replaces this calculation's settings. The borrowed
   view stays valid until destruction and is zero before input and at finish. */
int openmx_core_optical_read(OpenMXCoreContext *context, OpenMXKeywordFiles *files,
    const int scf_grid[3], int spin_mode, char *error, size_t capacity);
const OpenMXIoOptical *openmx_core_optical_settings(const OpenMXCoreContext *context);

#ifdef __cplusplus
}
#endif
#endif
