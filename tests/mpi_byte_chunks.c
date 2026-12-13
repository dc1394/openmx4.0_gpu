/* Check the actual MPI count and pointer sequence without sending 4 GiB. */
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <sys/mman.h>
#include <mpi.h>

static unsigned char *base;
static size_t offset;
static int calls, fail_at;

static int capture(void *buffer, int count, MPI_Datatype type, int root, MPI_Comm comm)
{
    assert(buffer == base + offset && count >= 0);
    assert(type == MPI_BYTE && root == 3 && comm == MPI_COMM_WORLD);
    offset += (size_t)count;
    return ++calls == fail_at ? MPI_ERR_OTHER : MPI_SUCCESS;
}

#define MPI_Bcast capture
#include "openmx_mpi_bytes.h"

int main(void)
{
    const size_t max = (size_t)INT_MAX;
    const size_t large = 2 * max + 17;
    const size_t sizes[] = {0, max - 1, max, max + 1, (size_t)11586 * 11586 * 16, large};
    base = mmap(NULL, large, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(base != MAP_FAILED);
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        calls = 0;
        offset = 0;
        assert(OpenMX_BcastBytes(base, sizes[i], 3, MPI_COMM_WORLD) == MPI_SUCCESS);
        assert(offset == sizes[i]);
        assert(calls == (sizes[i] ? (int)((sizes[i] + max - 1) / max) : 1));
    }
    calls = 0;
    offset = 0;
    fail_at = 2;
    assert(OpenMX_BcastBytes(base, large, 3, MPI_COMM_WORLD) == MPI_ERR_OTHER);
    assert(calls == 2 && offset == 2 * max);
    assert(munmap(base, large) == 0);
    return 0;
}
