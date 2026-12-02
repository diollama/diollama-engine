/*
 * Bare-metal entry for gem5 --bare-metal, linked with -e _diollama_entry.
 * gem5 starts every hart at the ELF entry. Hart 0 continues into
 * picolibc's _start. The other harts park in WFI, unless the program
 * defines diollama_secondary(hartid): then they wait for hart 0 to call
 * diollama_release_secondaries() (diollama_mc.h) and run it on their own stack.
 * The mailbox and secondary stacks sit above the picolibc RAM region
 * (__ram + __ram_size in the Makefile), which crt0 never initializes,
 * so secondaries can wait while hart 0 copies .data and clears .bss.
 */
#define DIOLLAMA_MAILBOX     0x85000000
#define DIOLLAMA_STACK_BASE  0x85010000
#define DIOLLAMA_STACK_SHIFT 14

    .text
    .globl _diollama_entry
    .weak  diollama_secondary
_diollama_entry:
    csrr  t0, mhartid
    beqz  t0, 3f
    la    t1, diollama_secondary_ptr
    ld    t1, 0(t1)
    beqz  t1, 2f
    li    t2, DIOLLAMA_MAILBOX
1:  ld    t3, 0(t2)
    beqz  t3, 1b
    fence r, rw
    .option push
    .option norelax
    la    gp, __global_pointer$
    .option pop
    addi  t4, t0, 1
    slli  t4, t4, DIOLLAMA_STACK_SHIFT
    li    sp, DIOLLAMA_STACK_BASE
    add   sp, sp, t4
    mv    a0, t0
    jalr  t1
2:  wfi
    j     2b
3:  j     _start

    .section .rodata
    .align 3
diollama_secondary_ptr:
    .dword diollama_secondary
