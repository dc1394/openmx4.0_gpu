// SPDX-License-Identifier: GPL-3.0-or-later
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <sys/times.h>
#include "openmx_host_memory.h"
static clock_t ticks(FILETIME time) {
    ULARGE_INTEGER u;
    u.HighPart=time.dwHighDateTime; u.LowPart=time.dwLowDateTime;
    return (clock_t)(u.QuadPart / (10000000ULL / CLOCKS_PER_SEC));
}
clock_t openmx_windows_times(struct tms *out) {
    FILETIME created,exited,kernel,user;
    if (!GetProcessTimes(GetCurrentProcess(),&created,&exited,&kernel,&user)) return (clock_t)-1;
    out->tms_utime=ticks(user); out->tms_stime=ticks(kernel);
    out->tms_cutime=out->tms_cstime=0;
    return (clock_t)(GetTickCount64() * CLOCKS_PER_SEC / 1000);
}
unsigned long long openmx_host_mem_available(void) {
    MEMORYSTATUSEX s={.dwLength=sizeof(s)};
    return GlobalMemoryStatusEx(&s) ? (s.ullAvailPhys ? s.ullAvailPhys : 1) : 0;
}
unsigned long long openmx_host_mem_total(void) {
    MEMORYSTATUSEX s={.dwLength=sizeof(s)};
    return GlobalMemoryStatusEx(&s) ? s.ullTotalPhys : 0;
}
