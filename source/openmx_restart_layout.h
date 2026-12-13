#ifndef OPENMX_RESTART_LAYOUT_H
#define OPENMX_RESTART_LAYOUT_H
/* Read rank count, three grid dimensions and spin multiplicity flag. */
int openmx_restart_marker(const char *check,int data[5]);
/* Single writer, called after input validation. Returns 1 for a valid
   layout, 0 for a missing restart and -1 for a corrupt or failed remap. */
int openmx_restart_layout(const char *prefix,int ranks,int history,int *spin,int collinear);
#endif
