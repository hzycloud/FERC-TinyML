ZIG ?= python -m ziglang
GEN ?= generated
BUILD ?= build
OBJ := $(BUILD)/obj

ARM_CFLAGS := -target thumb-freestanding-eabi -mcpu=cortex_m3 \
	-mfloat-abi=soft -ffreestanding -fno-builtin -Os \
	-fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables \
	-Wall -Wextra -Werror -ffunction-sections -fdata-sections \
	-Iinclude -I$(GEN)
ARM_OBJECTS := $(OBJ)/startup.o $(OBJ)/mcu_main.o \
	$(OBJ)/ferc_engine.o $(OBJ)/model_data.o

.PHONY: host arm clean

host:
	mkdir -p $(BUILD)
	$(ZIG) cc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -I$(GEN) \
		src/ferc_engine.c $(GEN)/model_data.c $(GEN)/golden_data.c tests/host_test.c \
		-o $(BUILD)/host_test.exe
	$(BUILD)/host_test.exe

arm: $(BUILD)/firmware.elf

$(OBJ):
	mkdir -p $(OBJ)

$(OBJ)/startup.o: src/startup.c | $(OBJ)
	$(ZIG) cc $(ARM_CFLAGS) -c $< -o $@

$(OBJ)/mcu_main.o: src/mcu_main.c | $(OBJ)
	$(ZIG) cc $(ARM_CFLAGS) -c $< -o $@

$(OBJ)/ferc_engine.o: src/ferc_engine.c | $(OBJ)
	$(ZIG) cc $(ARM_CFLAGS) -c $< -o $@

$(OBJ)/model_data.o: $(GEN)/model_data.c | $(OBJ)
	$(ZIG) cc $(ARM_CFLAGS) -c $< -o $@

$(BUILD)/firmware.elf: $(ARM_OBJECTS) linker.ld
	$(ZIG) ld.lld --Map=$(BUILD)/firmware.map -T linker.ld \
		--gc-sections -o $@ $(ARM_OBJECTS)
	$(ZIG) objcopy -O binary $@ $(BUILD)/firmware.bin

clean:
	rm -rf $(BUILD)
