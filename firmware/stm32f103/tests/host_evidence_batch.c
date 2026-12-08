#include "ferc_engine.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    uint32_t count = (uint32_t)strtoul(argv[3], 0, 10);
    FILE *input = fopen(argv[1], "rb");
    if (input == 0) return 2;
    FILE *output = fopen(argv[2], "wb");
    if (output == 0) {
        fclose(input);
        return 3;
    }
    uint8_t input_values[FERC_INPUT_VALUES];
    uint8_t evidence[FERC_EXITS][FERC_CLASSES];
    for (uint32_t row=0; row<count; ++row) {
        if (fread(input_values, 1, sizeof(input_values), input) !=
            sizeof(input_values)) {
            fclose(input);
            fclose(output);
            return 4;
        }
        ferc_forward_all(input_values, evidence);
        if (fwrite(evidence, 1, sizeof(evidence), output) !=
            sizeof(evidence)) {
            fclose(input);
            fclose(output);
            return 5;
        }
    }
    if (fgetc(input) != EOF) {
        fclose(input);
        fclose(output);
        return 6;
    }
    fclose(input);
    fclose(output);
    return 0;
}
