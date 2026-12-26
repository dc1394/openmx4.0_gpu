/* Dedicated diagnostic build only. Every invocation rebuilds the Gram
   matrix at the same marked steps, even when reading just one snapshot. */
#pragma once
#include <stdlib.h>
#include <string.h>

static inline int scf_width_marked(int step)
{
    const char *s=getenv("SCF_TEST_WIDTH_STEPS");
    if (!s || step<=0) return 0;
    while (*s) {
        char *end;
        long n=strtol(s,&end,10);
        if (end==s || n<=0 || (*end && *end!=',')) abort();
        if (n==step) return 1;
        s=*end ? end+1 : end;
    }
    return 0;
}

static inline int scf_width_snapshot(int step)
{
    const char *split=getenv("SCF_TEST_WIDTH_READ");
    return scf_width_marked(step) && (!split || step==atoi(split));
}

/* Independent reference for one forced-nominal update at the very same
   saved state. Rejoin the ordinary controller after this step. */
static inline int scf_width_bypass(int step)
{
    return getenv("SCF_TEST_WIDTH_BYPASS") && getenv("SCF_TEST_WIDTH_READ") &&
           scf_width_snapshot(step);
}

static inline int scf_width_hold(int step)
{
    const char *split=getenv("SCF_TEST_WIDTH_READ"), *count=getenv("SCF_TEST_WIDTH_HOLD");
    if (!split || !count) return 0;
    const int first=atoi(split);
    return scf_width_marked(first) && first<=step && step-first<atoi(count);
}
