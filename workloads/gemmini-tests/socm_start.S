/*
 * Bare-metal entry for gem5 --bare-metal, linked with -e _socm_entry.
 * gem5 starts every hart at the ELF entry. Hart 0 continues into
 * picolibc's _start. The other harts park in WFI, unless the program
 * defines socm_secondary(hartid): then they wait for hart 0 to call
 * socm_release_secondaries() (socm_mc.h) and run it on their own stack.
 * The mailbox and secondary stacks sit above the picolibc RAM region
 * (__ram + __ram_size in the Makefile), which crt0 never initializes,
 * so secondaries can wait while hart 0 copies .data and clears .bss.
 */
#define SOCM_MAILBOX     0x85000000
#define SOCM_STACK_BASE  0x85010000
#define SOCM_STACK_SHIFT 14

    .text
    .globl _socm_entry
    .weak  socm_secondary
_socm_entry:
    csrr  t0, mhartid
    beqz  t0, 3f
    la    t1, socm_secondary_ptr
    ld    t1, 0(t1)
    beqz  t1, 2f
    li    t2, SOCM_MAILBOX
1:  ld    t3, 0(t2)
    beqz  t3, 1b
    fence r, rw
    .option push
    .option norelax
    la    gp, __global_pointer$
    .option pop
    addi  t4, t0, 1
    slli  t4, t4, SOCM_STACK_SHIFT
    li    sp, SOCM_STACK_BASE
    add   sp, sp, t4
    mv    a0, t0
    jalr  t1
2:  wfi
    j     2b
3:  j     _start

    .section .rodata
    .align 3
socm_secondary_ptr:
    .dword socm_secondary
