/* Compile with -DPROBE=<id>, link with probes.o and --gc-sections.
 * No runtime selection, guest arguments or setup calls inside either ROI. */
#include <stdio.h>
#include "calibration/cpu/roi.h"

extern void PROBE(void *);
extern const uint64_t JOIN(PROBE, _check)[4];

static _Alignas(64) uint64_t hot[8];
static _Alignas(64) struct observation obs[2];
static _Alignas(65536) uint64_t virgin[512] = { [511] = 1 };
static _Alignas(65536) uint64_t scratch[8192];

static uint32_t rotate(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32 - n));
}

/* SHA-256 of the little-endian (value, fflags) pair(s), excluding
 * nondeterministic counters. Both fixed message lengths fit one block.
 * Keep libc/crypto dependencies out of the HTIF and semihost images. */
static void output_digest(char hex[65], unsigned count)
{
    static const uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    uint32_t h[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                      0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    uint32_t w[64] = {0};
    for (unsigned i = 0; i < count; ++i) {
        uint64_t pair[2] = { obs[i].value, obs[i].flags };
        for (unsigned j = 0; j < 4; ++j)
            w[4*i+j] = __builtin_bswap32(pair[j/2] >> (32*(j%2)));
    }
    w[4*count] = 0x80000000;
    w[15] = count * 128;
    for (unsigned i = 16; i < 64; ++i) {
        uint32_t x = w[i-15], y = w[i-2];
        w[i] = w[i-16] + (rotate(x,7) ^ rotate(x,18) ^ (x>>3))
             + w[i-7]  + (rotate(y,17) ^ rotate(y,19) ^ (y>>10));
    }
    uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], z=h[7];
    for (unsigned i = 0; i < 64; ++i) {
        uint32_t t = z + (rotate(e,6) ^ rotate(e,11) ^ rotate(e,25))
                   + ((e & f) ^ (~e & g)) + k[i] + w[i];
        uint32_t u = (rotate(a,2) ^ rotate(a,13) ^ rotate(a,22))
                   + ((a & b) ^ (a & c) ^ (b & c));
        z=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
    }
    uint32_t final[8] = {a,b,c,d,e,f,g,z};
    for (unsigned i = 0; i < 8; ++i) {
        h[i] += final[i];
        for (unsigned j = 0; j < 8; ++j)
            hex[8*i+j] = "0123456789abcdef"[(h[i] >> (28-4*j)) & 15];
    }
    hex[64] = 0;
}

int main(void)
{
    const uint64_t *check = JOIN(PROBE, _check);
    const char *id = NAME(PROBE);
    _Alignas(64) struct roi_ctx ctx = { hot, virgin, obs, scratch, 64 };
    hot[0] = (uint64_t)-128;
    hot[1] = (uintptr_t)hot;
    hot[3] = 3;
    hot[4] = 0x40800000;
    hot[5] = 0x4010000000000000;

    roi_barrier();
    PROBE(&ctx);
    roi_barrier();

    unsigned count = check[3] ? 1 : 2;
    unsigned long long cycles[2];
    for (unsigned i = 0; i < count; ++i) {
        if (obs[i].stop <= obs[i].start || obs[i].value != check[i] ||
            obs[i].flags != check[2])
            return 2;
        cycles[i] = obs[i].stop - obs[i].start;
    }
    unsigned long long result = cycles[0];
    if (count == 2) {
        if (cycles[1] <= cycles[0])
            return 2;
        result = cycles[1] - cycles[0];
        for (unsigned i = 0; i < 2; ++i)
            printf("RAW %s %u %llu %llu %llu\n", id, 64U << i,
                   (unsigned long long)obs[i].start,
                   (unsigned long long)obs[i].stop, cycles[i]);
    } else {
        printf("COUNTERS %s %llu %llu\n", id, (unsigned long long)obs[0].start,
               (unsigned long long)obs[0].stop);
    }
    char digest[65];
    output_digest(digest, count);
    printf("CALIB %s %llu\nCHECK %s %s\n", id, result, id, digest);
    return 0;
}
