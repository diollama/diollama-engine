#pragma once
#include <stdint.h>

// Shared by the guest compiler and the model. Rebuild both after layout changes.
#define DIO_SAT_SHIFT 63
#define DIO_SHIFT_NAME "SAT_SHIFT"
#define DIO_SHIFT_RESPONDS 0
#define DIO_SHIFT_FIELDS(F) \
    F(src,   1,  0, 32)     \
    F(dst,   2,  0, 32)     \
    F(rows,  2, 32, 16)     \
    F(shift, 2, 48,  6)

#if defined(__riscv)
#define DIO_SHIFT_STR_(x) #x
#define DIO_SHIFT_STR(x) DIO_SHIFT_STR_(x)
#define DIO_SHIFT_FIELD(name, reg, low, width) \
    " " #name ":" DIO_SHIFT_STR(reg) ":" DIO_SHIFT_STR(low) ":" DIO_SHIFT_STR(width)
__asm__(".pushsection .diollama.commands,\"\",@progbits\n"
        ".asciz \"" DIO_SHIFT_NAME " " DIO_SHIFT_STR(DIO_SAT_SHIFT) " "
        DIO_SHIFT_STR(DIO_SHIFT_RESPONDS) DIO_SHIFT_FIELDS(DIO_SHIFT_FIELD) "\"\n"
        ".popsection\n");
#undef DIO_SHIFT_FIELD
#undef DIO_SHIFT_STR
#undef DIO_SHIFT_STR_
#endif

struct dio_shift_words { uint64_t rs1, rs2; };

static inline int dio_encode_shift(struct dio_shift_words *out, uint64_t src, uint64_t dst,
                                   uint64_t rows, uint64_t shift)
{
    struct dio_shift_words words = {0, 0};
#define PACK(name, reg, low, width) \
    if ((name) >> (width)) return 0; \
    words.rs##reg |= (name) << (low);
    DIO_SHIFT_FIELDS(PACK)
#undef PACK
    if (!rows)
        return 0;
    *out = words;
    return 1;
}
