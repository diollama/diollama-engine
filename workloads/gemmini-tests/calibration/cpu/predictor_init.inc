/* Version 2 only. Shared RV64 payload, independent of the outer runtime.
 * a4 is the link. ra is already saved by probe; t3-t6 are caller scratch.
 * Keep the section after the probe so its alignment cannot move the
 * original counter and body. Do not put any data traffic in this path.
 */
.pushsection .text.predictor_init,"ax",@progbits
.balign 16384
.Lpredictor_init:
    /* A direction error must change the next PC. The intervening NOP
     * also separates the next S1 lookup from the preceding S2 advance.
     * The first sweep drains history; in the second, q runs over 1024
     * even/odd half-pairs. Address bit 11 toggles the low index bit. */
    .rept 1024
    bne zero,zero,1f
    nop
1:
    .endr
    j .Ltargets
    .balign 16384

    /* The actual indirect target is beyond both sequential packets.
     * A miss therefore reaches MEM even if S2 discards the next packet. */
    .macro cold_target link=zero
    auipc t3,0
    jalr \link,16(t3)
    nop
    nop
    .endm
.Ltargets:
    /* At most 28 distinct old tags can interrupt this sequence. Even
     * with those interruptions, 928 sites leave a run of 32 fresh
     * replacements, covering every leaf of the 16+8+4 PLRU tree. */
    .rept 928
    cold_target
    .endr

    /* Normalize the root and the unequal 8+4 subtree. Fill sites 0..31
     * then revisit 2,3,1. The second visits of 3 and 1 use new targets.
     * Leave straight-line space at the predicted old targets. */
    lla t4,.Lsite2
    lla t5,.Lsite4
    cold_target
.Lsite1:
    jalr zero,0(t4)
    nop
    nop
.Lsite2:
    .rept 16
    nop
    .endr
    cold_target
    jalr zero,0(t5)
    nop
    nop
.Lsite4:
    .rept 16
    nop
    .endr
    .rept 27
    cold_target
    .endr
    lla t4,.Lpin
    lla t5,.Lsite1
    j .Lsite2
    nop
.Lpin:
    /* A fresh, unpredicted conditional selects response entry zero.
     * Pin its path before replacing all leaves in canonical order. */
    beq zero,zero,1f
    nop
1:
    .rept 16
    bne zero,zero,1f
    nop
1:
    .endr
    .rept 26
    cold_target
    .endr
    /* Saturate the six-entry ring with known links, oldest first. */
    .rept 6
    cold_target ra
    .endr
    li t3,0
    jalr zero,0(a4)
    .purgem cold_target
.popsection
