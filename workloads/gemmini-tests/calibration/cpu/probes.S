/* One section per manifest id. The two sizes execute distinct, straight
 * line copies. Training traverses the very same PCs, using scratch instead
 * of the virgin y stream. Branches back to setup are outside the counters.
 * a0=ctx, a1=hot, a2=stream, a3=observations, a4/a5=counters,
 * a6=trip count, a7=training. t2 is the architectural result.
 */
.option norelax
.option norvc

#ifdef ROCKET_PRED_INIT_V2
#include "predictor_init.inc"
.set .Linit_predictor, 0
#endif

.macro probe id, v64, v128, body, init="", finish="", flags=0, single=0, loop=0, align=64
    .section .rodata.check.\id,"a",@progbits
    .balign 8
    .global \id\()_check
\id\()_check:
    .quad \v64, \v128, \flags, \single
    .section .text.roi.\id,"ax",@progbits
    .balign \align
    .global \id
    .type \id,@function
\id:
    ld a1,0(a0)
    ld a3,16(a0)
    sd ra,56(a1)
    .irp n,64,128
    .if (\n == 64) || !\single
    li a7,2
.Lwarm\@_\n:
    ld a2,24(a0)
    bnez a7,1f
    ld a2,8(a0)
1:  li t0,3
    li t1,5
    li t2,0
#ifdef ROCKET_PRED_INIT_V2
    .if .Linit_predictor
    /* a4 is dead until rdcycle. Keep every original ROI offset. */
    jal a4, .Lpredictor_init
    .else
    li t3,0
    .endif
#else
    li t3,0
#endif
    li t4,0
    li t5,0
    li t6,0
    li a6,\n
    .set .Lcopies,\n
    fscsr zero
    \init
    fence
#ifdef ROCKET_PRED_INIT_V2
    .if .Linit_predictor
    /* Fetch the counter line from its first packet. Jumping directly to
     * its last word lets S2 install a hot body target during a replay of
     * the cold counter. Use the existing padding, not extra ROI bytes. */
    j .Lcounter_line\@_\n
    .else
    j 2f
    .endif
#else
    j 2f
#endif
    .balign 64
.Lcounter_line\@_\n:
    .rept 15
    nop
    .endr
2:  rdcycle a4
\id\()_begin_\n:
    .if \loop
    \body
    .else
    .rept \n - 32 * \single
    \body
    .endr
    .endif
\id\()_end_\n:
    rdcycle a5
    beqz a7,3f
    addi a7,a7,-1
    j .Lwarm\@_\n
3:  \finish
    frflags t6
    sd a4,0(a3)
    sd a5,8(a3)
    sd t2,16(a3)
    sd t6,24(a3)
    addi a3,a3,32
    .endif
    .endr
    ld ra,56(a1)
    ret
    .size \id,.-\id
.endm

probe empty,0,0,"",single=1
probe add_ind,8,8,"add t2,t0,t1"
probe add_dep,320,640,"add t2,t2,t1"
probe lw_add,-123,-123,"lw t3,0(a1); add t2,t3,t1"
probe lwu_add,4294967173,4294967173,"lwu t3,0(a1); add t2,t3,t1"
probe ld_add,-123,-123,"ld t3,0(a1); add t2,t3,t1"
probe lb_add,-123,-123,"lb t3,0(a1); add t2,t3,t1"
probe lbu_add,133,133,"lbu t3,0(a1); add t2,t3,t1"
probe lh_add,-123,-123,"lh t3,0(a1); add t2,t3,t1"
probe lhu_add,65413,65413,"lhu t3,0(a1); add t2,t3,t1"
probe ld_addr,0,0,"ld t2,8(t2)","mv t2,a1","sub t2,t2,a1"
probe lw_waw,8,8,"lw t2,0(a1); add t2,t0,t1"
probe csr_add,5,5,"frcsr t3; add t2,t3,t1"
probe jalr_add,4,4,"auipc t3,0; jalr t4,12(t3); unimp; sub t2,t4,t3; addi t2,t2,-4"

/* Gemmini custom3, xd/xs1/xs2, counter 0 set to LOAD_ACTIVE_CYCLE.
 * No DMA in flight; the result must be zero. */
.macro counter_init
    li t3,0x9008
    .insn r 0x7b,7,126,t4,t3,zero
    fence
.endm
probe rocc_add,5,5,".insn r 0x7b,7,126,t3,zero,zero; add t2,t3,t1","counter_init"
probe rocc_fence,5,5,".insn r 0x7b,7,126,t3,zero,zero; fence; add t2,t3,t1","counter_init"

/* Reusing a destination would measure a load WAW instead of hit bandwidth. */
.macro independent_loads
    .rept .Lcopies/4
    ld t3,0(a1)
    ld t4,0(a1)
    ld t5,0(a1)
    ld t2,0(a1)
    .endr
.endm
probe warm_ld,-128,-128,"independent_loads",loop=1
.macro check_stores
    .rept 32
    addi a2,a2,-64
    ld t3,0(a2)
    xor t3,t3,t1
    add t2,t2,t3
    .endr
.endm
probe dirty_sd,5,5,"sd t1,16(a1)","sd t0,16(a1)","ld t2,16(a1)"
probe cold_ld,-4096,0,"ld t3,0(a2); ld t4,0(a1); add t2,t2,t4; add t2,t2,t3; addi a2,a2,64",single=1
probe cold_sd,-4096,0,"sd t1,0(a2); ld t4,0(a1); add t2,t2,t4; addi a2,a2,64",single=1,finish="check_stores"
probe overlap0,5,5,"sd t1,16(a1); ld t2,16(a1)","sd t0,16(a1)"
probe overlap1,5,5,"sd t1,16(a1); add t3,t0,t1; ld t2,16(a1)","sd t0,16(a1)"
probe overlap2,5,5,"sd t1,16(a1); add t3,t0,t1; add t4,t0,t1; ld t2,16(a1)","sd t0,16(a1)"
probe disjoint0,3,3,"sd t1,16(a1); ld t2,24(a1)","sd t0,16(a1)"
probe disjoint1,3,3,"sd t1,16(a1); add t3,t0,t1; ld t2,24(a1)","sd t0,16(a1)"
probe disjoint2,3,3,"sd t1,16(a1); add t3,t0,t1; add t4,t0,t1; ld t2,24(a1)","sd t0,16(a1)"

.macro footprint words
    .rept \words
    addi t2,t2,1
    .endr
.endm
probe ic8,2048,0,"footprint 2048",single=1,loop=1
probe ic16,4096,0,"footprint 4096",single=1,loop=1
probe ic32,8192,0,"footprint 8192",single=1,loop=1

/* Execute at the last word of a line. Each target skips a line; the
 * first measured traversal uses new PCs, not the warmed target chain. */
.macro redirects
    beqz a7,4f
    j 6f
4:
    .rept 32
    .balign 64
    .rept 14
    nop
    .endr
    addi t2,t2,1
    j 5f
    .space 64
5:
    .endr
6:
.endm
probe redirect_refill,32,0,"redirects",single=1,loop=1
probe branch_refill,0,0,"ld t3,0(a2); beq t0,t0,4f; unimp; 4: add t2,t2,t3; addi a2,a2,64",single=1

.macro prime_l2
    mv t3,a2
    .rept 64
    ld t4,0(t3)
    addi t3,t3,64
    .endr
    ld t3,24(a0)
    li t5,1024
4:  ld t4,0(t3)
    addi t3,t3,64
    addi t5,t5,-1
    bnez t5,4b
.endm
probe l2_hit,0,0,"ld t3,0(a2); addi a2,a2,64; add t2,t2,t3","prime_l2",single=1
probe l2_miss,0,0,"ld t3,0(a2); addi a2,a2,64; add t2,t2,t3",single=1

/* Consume each full-width result before the next request. */
.macro md id, op, lhs, rhs, expected
    probe \id,\expected,\expected,"\op t3,t0,t1; add t2,t3,zero","li t0,\lhs; li t1,\rhs"
.endm
md mul0,mul,0,3,0
md mul255,mul,255,3,765
md mul256,mul,256,3,768
md mul48,mul,281474976710656,3,844424930131968
md mulneg,mul,-1,3,-3
md swap0,mul,3,0,0
md swap255,mul,3,255,765
md swap256,mul,3,256,768
md swap48,mul,3,281474976710656,844424930131968
md swapneg,mul,3,-1,-3
md mulh_hi,mulh,-3,5,-1
md mulhu_hi,mulhu,-3,5,4
md mulhsu_hi,mulhsu,-3,-1,-3
md mulw_full,mulw,-1,3,-3
md div_pos,div,1,1,1
md div_neg,div,-1,1,-1
md div_half,div,1,2,0
md div_two,div,2,1,2
md div_zero,div,1,0,-1
md divu_pos,divu,1,1,1
md divu_neg,divu,-1,1,-1
md divu_half,divu,1,2,0
md divu_two,divu,2,1,2
md divu_zero,divu,1,0,-1
probe shared_md,-2,-2,"mulh t3,t0,t1; divu t4,t0,t1; add t2,t3,t4","li t0,-1; li t1,1"
.macro overlap_wb
    mulh t3,t0,t1
    .rept 8
    addi t4,t4,1
    .endr
    add t2,t3,t4
    li t4,0
.endm
probe wb_overlap,7,7,"overlap_wb","li t0,-3"

/* Four and one are exactly representable. Division and square root
 * also check the sticky inexact flag. Rotate eight independent writers
 * so that the independent control does not simply measure WAW. */
.macro floats fmt
    li t3,4
    li t4,1
    fcvt.\fmt\().w ft0,t3
    fcvt.\fmt\().w ft1,t4
    fcvt.\fmt\().w ft2,t0
    fmv.\fmt ft3,ft0
.endm
.macro rotate op
    .rept .Lcopies/8
    .irp r,ft4,ft5,ft6,ft7,ft8,ft9,ft10,ft3
    \op \r,ft0,ft1
    .endr
    .endr
.endm
.macro mac_s r,x,y
    fmadd.s \r,\x,\y,ft1
.endm
.macro mac_d r,x,y
    fmadd.d \r,\x,\y,ft1
.endm
.macro fp fmt, mov, one, four, five, v68, v132, quotient, root
    probe fadd_\fmt\()_dep,\v68,\v132,"fadd.\fmt ft3,ft3,ft1","floats \fmt","\mov t2,ft3"
    probe fmul_\fmt\()_dep,\four,\four,"fmul.\fmt ft3,ft3,ft1","floats \fmt","\mov t2,ft3"
    probe fmadd_\fmt\()_dep,\v68,\v132,"fmadd.\fmt ft3,ft3,ft1,ft1","floats \fmt","\mov t2,ft3"
    probe fadd_\fmt\()_ind,\five,\five,"rotate fadd.\fmt","floats \fmt","\mov t2,ft3",loop=1
    probe fmul_\fmt\()_ind,\four,\four,"rotate fmul.\fmt","floats \fmt","\mov t2,ft3",loop=1
    probe fmadd_\fmt\()_ind,\five,\five,"rotate mac_\fmt","floats \fmt","\mov t2,ft3",loop=1
    probe to_\fmt,\four,\four,"fcvt.\fmt\().w ft3,t3; \mov t2,ft3","floats \fmt"
    probe from_\fmt,9,9,"fcvt.w.\fmt t3,ft0; add t2,t3,t1","floats \fmt"
    probe cmp_\fmt,6,6,"flt.\fmt t3,ft1,ft0; add t2,t3,t1","floats \fmt"
    probe min_\fmt,\one,\one,"fmin.\fmt ft3,ft0,ft1; \mov t2,ft3","floats \fmt"
    probe max_\fmt,\four,\four,"fmax.\fmt ft3,ft0,ft1; \mov t2,ft3","floats \fmt"
    probe div_\fmt,\quotient,\quotient,"fdiv.\fmt ft3,ft0,ft2; \mov t2,ft3","floats \fmt",flags=1
    probe sqrt_\fmt,\root,\root,"fsqrt.\fmt ft3,ft2; \mov t2,ft3","floats \fmt",flags=1
.endm
fp s,fmv.x.w,0x3f800000,0x40800000,0x40a00000,0x42880000,0x43040000,0x3faaaaab,0x3fddb3d7
fp d,fmv.x.d,0x3ff0000000000000,0x4010000000000000,0x4014000000000000,0x4051000000000000,0x4060800000000000,0x3ff5555555555555,0x3ffbb67ae8584caa
probe flw_use,0x40a00000,0x40a00000,"flw ft3,32(a1); fadd.s ft3,ft3,ft1","floats s","fmv.x.w t2,ft3"
probe fld_use,0x4014000000000000,0x4014000000000000,"fld ft3,40(a1); fadd.d ft3,ft3,ft1","floats d","fmv.x.d t2,ft3"
probe s_to_d,0x4010000000000000,0x4010000000000000,"fcvt.d.s ft3,ft0; fmv.x.d t2,ft3","floats s"
probe d_to_s,0x40800000,0x40800000,"fcvt.s.d ft3,ft0; fmv.x.w t2,ft3","floats d"
probe fp_md,4,4,"mulh t3,t0,t1; fadd.s ft3,ft0,ft1; fcvt.w.s t4,ft3; add t2,t3,t4","floats s; li t0,-3"

/* Last conditional is one of the sites, not a 29th capacity consumer. */
#ifdef ROCKET_PRED_INIT_V2
/* The remainder of the file contains exactly the pred and front rows. */
.set .Linit_predictor, 1
#endif
.macro targets sites
4:
    .rept \sites-1
    j 5f
    unimp
5:  addi t2,t2,1
    .endr
    addi a6,a6,-1
    bnez a6,4b
.endm
probe btb16,960,1920,"targets 16",loop=1
probe btb28,1728,3456,"targets 28",loop=1
probe btb32,1984,3968,"targets 32",loop=1
probe btb64,4032,8064,"targets 64",loop=1

/* Save links in caller-saved registers, not memory. Leave t2 available
 * for the leaf count. The final return lands directly on rdcycle. */
.macro nest first,rest:vararg
    .ifnb \first
    mv \first,ra
    jal ra,.Lchild\@
    mv ra,\first
    ret
.Lchild\@:
    nest \rest
    .else
    addi t2,t2,1
    ret
    .endif
.endm
.macro ras_tree links:vararg
    j 6f
8:  nest \links
6:
.endm
probe ras4,64,128,"jal ra,8b","ras_tree t0,t1,t3"
probe ras6,64,128,"jal ra,8b","ras_tree t0,t1,t3,t4,t5"
probe ras8,64,128,"jal ra,8b","ras_tree t0,t1,t3,t4,t5,t6,a2"
probe return_link,64,128,"jal ra,8b","ras_tree"

/* Packet addresses 0 and 513 modulo 2048 fold to the same BHT index.
 * The eight preceding directions overwrite the previous history. */
.macro history bit
    .rept 7
    bnez zero,7f
7:
    .endr
    bnez \bit,7f
    nop
7:
.endm
.macro alias
    j 4f
    .balign 8192
5:  beqz zero,6f
    unimp
6:  history zero
    j 8f
    .space 2052-48
8:  bnez zero,9f
9:  addi t2,t2,1
    addi a6,a6,-1
    beqz a6,6f
4:  history zero
    j 5b
6:
.endm
probe pc_alias,64,128,"alias",loop=1
probe history_alias,32,64,"4: xori t3,t3,1; history t3; beqz t3,5f; addi t2,t2,1; 5: addi a6,a6,-1; bnez a6,4b",loop=1
probe squash,32,64,"4: xori t3,t3,1; beqz t3,5f; bnez t3,6f; unimp; 6: addi t2,t2,1; 5: addi a6,a6,-1; bnez a6,4b",loop=1
probe taken,64,128,"4: beq t0,t0,5f; unimp; 5: addi t2,t2,1; addi a6,a6,-1; bnez a6,4b",loop=1
probe alternate,32,64,"4: xori t3,t3,1; beqz t3,5f; addi t2,t2,1; 5: addi a6,a6,-1; bnez a6,4b",loop=1
/* Before every trial, shift eight taken directions into Rocket's BHT.
 * On warm laps each test falls through (train 0) and re-seeds 0xff.
 * On the measured lap each takes the forward edge (0xff stays 0xff);
 * no seed instructions retire inside the ROI. Training NOT taken avoids
 * requiring 32 simultaneous targets in a 28-entry BTB. All code fits
 * one aligned 512-packet window; only the test PCs have q mod 4 = 0
 * among conditional branches, independent of the history hash. */
.macro seed_history
    .balign 16
    j 6f
.Lseed:
    .rept 8
    beq t0,t0,5f
    unimp
5:
    .endr
    jr t5
6:  jal t5,.Lseed
.endm
.macro reverse_site
    beqz a7,4f
    addi t2,t2,-1
    jal t5,.Lseed
4:  addi t2,t2,1
.endm
probe mispredict,32,0,"reverse_site","seed_history",single=1,align=2048
probe jump,64,128,"jal zero,4f; unimp; 4: addi t2,t2,1"
probe indirect,64,128,"auipc t3,0; jalr zero,12(t3); unimp; addi t2,t2,1"
probe fallthrough,64,128,"beq t0,t0,4f; 4: addi t2,t2,1"
probe aligned32,64,128,"nop; addi t2,t2,1"
.macro half pad
    .rept \pad
    nop
    .endr
    .option push
    .option rvc
    c.nop
    .option norvc
    addi t2,t2,1
    .option rvc
    c.nop
    .option pop
    .rept \pad
    nop
    .endr
.endm
probe straddle,64,128,"half 0"
probe line_half,64,128,"half 15"
