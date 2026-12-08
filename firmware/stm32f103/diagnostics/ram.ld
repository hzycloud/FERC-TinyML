MEMORY { RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 12K }
ENTRY(ina226_diag_entry)
SECTIONS {
  .text : { KEEP(*(.entry)) *(.text*) *(.rodata*) } > RAM
  .data : { *(.data*) } > RAM
  .bss (NOLOAD) : { *(.bss*) *(COMMON) } > RAM
  /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) *(.comment) *(.note*) }
}
