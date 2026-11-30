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

#include <stdio.h>
/* The GUI runs the engine in a private directory with ASCII relative names.
   Mark the checkpoint ready only after all optimizer-history files are copied. */
void openmx_windows_save_boundary(const char *input, const char *system) {
    char pattern[1024], source[1600], target[1600];
    WIN32_FIND_DATAA file;
    if (!CreateDirectoryA("OpenMX-boundary",NULL) && GetLastError()!=ERROR_ALREADY_EXISTS) return;
    if (snprintf(pattern,sizeof(pattern),"%s_rst/%s.rst4gopt.*",system,system)>=(int)sizeof(pattern)) return;
    HANDLE files=FindFirstFileA(pattern,&file);
    if (files!=INVALID_HANDLE_VALUE) {
        BOOL ok=TRUE;
        do {
            if (file.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            snprintf(source,sizeof(source),"%s_rst/%s",system,file.cFileName);
            snprintf(target,sizeof(target),"OpenMX-boundary/%s",file.cFileName);
            if (!CopyFileA(source,target,FALSE)) { ok=FALSE; break; }
        } while (FindNextFileA(files,&file));
        if (ok && GetLastError()!=ERROR_NO_MORE_FILES) ok=FALSE;
        FindClose(files);
        if (!ok) return;
    } else if (GetLastError()!=ERROR_FILE_NOT_FOUND && GetLastError()!=ERROR_PATH_NOT_FOUND) return;
    CopyFileA(input,"OpenMX-boundary/state.dat",FALSE);
}
