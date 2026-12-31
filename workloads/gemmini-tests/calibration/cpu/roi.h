#ifndef CALIB_CPU_ROI_H
#define CALIB_CPU_ROI_H

#include <stdint.h>

struct roi_ctx {
    void *x, *y, *out, *scratch;
    uint64_t length;
};

struct observation {
    uint64_t start, stop, value, flags;
};

/* Link one -DPROBE=<manifest id> outer driver with the common probes.o.
 * Each .text.roi.<id> is self contained. y: 64 virgin lines; scratch:
 * 64 KiB displacement stream. No stack or absolute addresses in the ROI. */
#define JOIN_(x, y) x##y
#define JOIN(x, y) JOIN_(x, y)
#define NAME_(x) #x
#define NAME(x) NAME_(x)

static inline void roi_barrier(void)
{
    __asm__ volatile ("" ::: "memory");
}

#endif
