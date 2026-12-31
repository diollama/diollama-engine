/* Partial link. The outer runtime only sees the entry and results. */
SECTIONS {
    .roi : ALIGN(65536) {
        *(.text.entry)
        *(.text.roi.*)
        *(.text .text.*)
        *(.rodata .rodata.* .srodata .srodata.*)
        *(.data .data.* .sdata .sdata.*)
        *(.bss .bss.* .sbss .sbss.* COMMON)
        . = ALIGN(64);
        . += 16384;
        roi_stack = .;
    }
    /DISCARD/ : { *(.comment .eh_frame* .debug* .note*) }
}
