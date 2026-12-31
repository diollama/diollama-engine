/* Both training trips use the original scratch area. Only the last trip
 * selects new lines, outside every load segment and the runtime stack. */
.macro first_init
    seqz t0,a7
    slli t5,t0,17
    slli t6,t0,26
    add a2,a2,t6
    mv t4,a2
.endm

.macro first_stream store
    /* Keep the initial request behind the counter, without changing B. */
    andi t0,a4,0
    add a2,a2,t0
    .rept 8
        .rept 16
            .if \store
                sd t1,0(a2)
                fence rw,rw
                addi t1,t1,1
            .else
                ld t3,0(a2)
                or t2,t2,t3
                add a2,a2,t3
            .endif
            addi a2,a2,64
        .endr
        add a2,a2,t5
    .endr
    .if !\store
        fence rw,rw
    .endif
.endm

.macro first_check
    li t1,5
    .rept 8
        .rept 16
            ld t3,0(t4)
            xor t3,t3,t1
            or t2,t2,t3
            addi t4,t4,64
            addi t1,t1,1
        .endr
        add t4,t4,t5
    .endr
.endm

probe dram_first_ld,0,0,"first_stream 0","first_init",single=1,loop=1
probe dram_first_sd,0,0,"first_stream 1","first_init","first_check",single=1,loop=1
