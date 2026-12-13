#ifndef OPENMX_GPU_PROBE_LOCK_H
#define OPENMX_GPU_PROBE_LOCK_H

#include "openmx_env.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Serialize the initial memory check and context creation. This may run
   before peer topology is known. Closing the returned fd releases the lock. */
static inline int openmx_gpu_probe_lock_for(const unsigned char *uuid)
{
    const char *dir = openmx_env_at(OPENMX_ENV_GPU_LOCK_DIR);
    long timeout = openmx_env_long_at(OPENMX_ENV_GPU_LOCK_TIMEOUT_MS, 300000);
    struct timespec start, now;
    const struct timespec delay = {0, 10000000L};
    struct stat st;
    char path[PATH_MAX];
    if (timeout <= 0) timeout = 300000;
    if (!dir || !*dir) dir = "/tmp";
    int len = snprintf(path, sizeof(path), "%s/.openmx_gpu_probe.%lu", dir, (unsigned long)getuid());
    if (*dir != '/' || len < 0 || (size_t)len >= sizeof(path)) {
        errno = EINVAL;
        return -1;
    }
    if (uuid) {
        if ((size_t)len + 34 > sizeof(path)) { errno = ENAMETOOLONG; return -1; }
        path[len++] = '-';
        for (int i=0; i<16; ++i) snprintf(path+len+2*i, 3, "%02x", (unsigned)uuid[i]);
    }
    int fd = open(path, O_CREAT | O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (fstat(fd, &st) || clock_gettime(CLOCK_MONOTONIC, &start)) goto failed;
    if (!S_ISREG(st.st_mode) || st.st_uid != getuid() || st.st_nlink != 1) {
        errno = EPERM;
        goto failed;
    }
    for (;;) {
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) return fd;
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) break;
        if (clock_gettime(CLOCK_MONOTONIC, &now)) break;
        if (1000.0 * (now.tv_sec - start.tv_sec) + 1.e-6 * (now.tv_nsec - start.tv_nsec) >= timeout) {
            errno = ETIMEDOUT;
            break;
        }
        (void)nanosleep(&delay, NULL);
    }
failed:
    {
        int error = errno;
        (void)close(fd);
        errno = error;
    }
    return -1;
}
#endif
