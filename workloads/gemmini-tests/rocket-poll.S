/* Two-hart bare-metal progress regression, not a timing calibration row.
 * Hart 1 must observe a plain store despite polling throughout the refill.
 * Pass only when hart 1 exits through semihosting with status zero.
 */
    .option norvc
    .text
    .globl _start
_start:
    li      s0, 0x86000280
    csrr    a0, mhartid
    bnez    a0, poll
    li      t0, 64
delay:
    addi    t0, t0, -1
    bnez    t0, delay
    li      t0, 1
publish:
    sd      t0, 0(s0)
    fence
    ld      t1, 0(s0)
    bne     t0, t1, bad
    wfi
    j       bad
poll:
    ld      t0, 0(s0)
    beqz    t0, poll
    li      t1, 1
    bne     t0, t1, bad
    li      t0, 0
    j       finish
bad:
    li      t0, 1
finish:
    li      a1, 0x86000300
    li      t1, 0x20026
    sd      t1, 0(a1)
    sd      t0, 8(a1)
    fence
    li      a0, 0x20
    .balign 16
    slli    zero, zero, 31
    ebreak
    srai    zero, zero, 7
