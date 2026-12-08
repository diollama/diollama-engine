// Hart time slices for workloads/llama/fastforward.py, counted in executed guest blocks: a block hook
// stops the emulation when the running hart has spent its budget. Where harts interleave then depends
// on the guest alone, so a run writes the same checkpoints on any host (a host-time slice did not).
#include <cstdint>

extern "C" {

typedef int (*ffs_stop)(void *uc);

static ffs_stop stop_fn;
static uint64_t left;

void ffs_arm(ffs_stop stop, uint64_t blocks)
{
    stop_fn = stop;
    left = blocks;
}

void ffs_on_block(void *uc, uint64_t, uint32_t, void *)
{
    if (left && --left == 0)
        stop_fn(uc);
}
}
