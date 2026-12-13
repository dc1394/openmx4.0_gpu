#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include "openmx_gpu_probe_lock.h"

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "line %d: %s\n", __LINE__, #test); exit(1); } } while (0)
static const char *directory;
const char *openmx_env_at(int id) { CHECK(id==OPENMX_ENV_GPU_LOCK_DIR); return directory; }
long openmx_env_long_at(int id,long fallback)
{
    (void)fallback;
    CHECK(id==OPENMX_ENV_GPU_LOCK_TIMEOUT_MS);
    return 5;
}

int main(void)
{
    char dir[]="/tmp/openmx-probe-XXXXXX", file[256], key[320];
    unsigned char uuid[16]={0};
    directory=".";
    CHECK(openmx_gpu_probe_lock_for(NULL)<0 && errno==EINVAL);
    directory=mkdtemp(dir);
    CHECK(directory);
    snprintf(file,sizeof(file),"%s/.openmx_gpu_probe.%lu",dir,(unsigned long)getuid());
    CHECK(!symlink("missing",file));
    CHECK(openmx_gpu_probe_lock_for(NULL)<0 && errno==ELOOP);
    CHECK(!unlink(file));
    int fd=openmx_gpu_probe_lock_for(NULL);
    CHECK(fd>=0 && (fcntl(fd,F_GETFD)&FD_CLOEXEC));
    CHECK(openmx_gpu_probe_lock_for(NULL)<0 && errno==ETIMEDOUT);
    int other=openmx_gpu_probe_lock_for(uuid);
    CHECK(other>=0);
    CHECK(!close(other) && !close(fd));
    snprintf(key,sizeof(key),"%s-%032d",file,0);
    CHECK(!unlink(key) && !link(file,key));
    CHECK(openmx_gpu_probe_lock_for(NULL)<0 && errno==EPERM);
    CHECK(!unlink(key));
    fd=openmx_gpu_probe_lock_for(NULL);
    CHECK(fd>=0 && !close(fd));
    CHECK(!unlink(file) && !rmdir(dir));
    return 0;
}
