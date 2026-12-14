#ifndef OPENMX_IO_UNFOLDING_H
#define OPENMX_IO_UNFOLDING_H
#include "keyword_file.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef OPENMX_IO_BOHR_RADIUS_ANGSTROM
#define OPENMX_IO_BOHR_RADIUS_ANGSTROM 0.529177249
#endif
/* eV per Hartree, the value of eV2Hartree in OpenMX */
#define OPENMX_IO_HARTREE_EV 27.2113845

/* Capacity of a k-point label; longer labels are cut at 499 characters. */
enum { OPENMX_IO_UNFOLDING_LABEL_CAPACITY = 500 };

/* A k point of <Unfolding.kpoint: label and coordinates in units of the
   reciprocal vectors of the reference cell. */
typedef struct {
  char label[OPENMX_IO_UNFOLDING_LABEL_CAPACITY];
  double k[3];
} OpenMXIoUnfoldingKPoint;

/* A line of <UnfoldBand.kpath: start and end points with their labels. */
typedef struct {
  double k[2][3];
  char label[2][OPENMX_IO_UNFOLDING_LABEL_CAPACITY];
} OpenMXIoUnfoldingSegment;

/* Settings of the band unfolding (the Unfolding.* and UnfoldBand.*
   keywords). Lengths are in Bohr and energies in Hartree. Fields other than
   path_count and path_given stay zero when Unfolding.Electronic.Band is off. */
typedef struct {
  int enabled;                    /* Unfolding.Electronic.Band; cleared for solvers other than Cluster and Band */
  double reference_vectors[3][3]; /* Unfolding.ReferenceVectors, rows a, b, c; the unit cell when absent */
  int origin_given;               /* <Unfolding.Referenceorigin is present */
  double origin[3];               /* Unfolding.Referenceorigin; when absent a marker, and the unfolding finds the origin */
  double lower_bound;             /* Unfolding.LowerBound, relative to the chemical potential */
  double upper_bound;             /* Unfolding.UpperBound */
  int atom_count;                 /* entries of the atom map (Unfolding.Map) */
  int kpoint_count;               /* Unfolding.Nkpoint */
  int desired_kpoints;            /* Unfolding.desired_totalnkpt */
  int path_count;                 /* UnfoldBand.Nkpath, read even when the unfolding is off */
  int path_given;                 /* <UnfoldBand.kpath was read */
} OpenMXIoUnfolding;

/* What the keywords depend on. */
typedef struct {
  double cell[3][3];              /* unit-cell vectors a1, a2, a3 in Bohr */
  int angstrom;                   /* Atoms.UnitVectors.Unit is Ang, as are the reference vectors and origin */
  int atom_count;                 /* Atoms.Number, the length of Unfolding.Map */
  const char *unsupported_solver; /* name of the eigenvalue solver when it is neither Cluster nor Band, else NULL */
} OpenMXIoUnfoldingCell;

/* Where the reader writes. Any stream may be NULL. OpenMX sends messages to
   standard output on every rank, details on every rank and path_details on
   the host only, both of the latter when level.of.stdout is at least 2. */
typedef struct {
  FILE *messages;                 /* format errors and the note that disables the unfolding */
  FILE *details;                  /* the k points of <Unfolding.kpoint and the value of UnfoldBand.Nkpath */
  FILE *path_details;             /* the lines of <UnfoldBand.kpath */
} OpenMXIoUnfoldingStreams;

#ifdef __cplusplus
}
#endif
#endif
