#include "ferc_policy.h"

#include <stdio.h>
#include <stdlib.h>

static const char *mode_name(uint8_t mode) {
    static const char *names[] = {"B0", "B1", "B2", "P", "full"};
    return mode < FERC_MODE_FULL + 1U ? names[mode] : "invalid";
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: host_policy_batch INPUT_Q OUTPUT_CSV COUNT\n");
        return 2;
    }
    long count = strtol(argv[3], NULL, 10);
    if (count < 0) return 2;
    const size_t input_bytes = (size_t)count * FERC_INPUT_VALUES;
    uint8_t *inputs = NULL;
    if (input_bytes) {
        inputs = (uint8_t *)malloc(input_bytes);
        if (!inputs) return 3;
    }
    FILE *input = fopen(argv[1], "rb");
    if (!input) return 4;
    if (input_bytes &&
        fread(inputs, 1, input_bytes, input) != input_bytes) {
        fclose(input);
        free(inputs);
        return 5;
    }
    fclose(input);

    FILE *output = fopen(argv[2], "w");
    if (!output) {
        free(inputs);
        return 6;
    }
    fputs(
        "row,mode,status,exit_index,prediction,accepted,score_calls,"
        "terminal_score_q15,backbone_macs\n",
        output
    );
    for (uint8_t mode=0; mode<=FERC_MODE_FULL; ++mode) {
        for (long row=0; row<count; ++row) {
            ferc_selected_result result;
            int status = ferc_policy_run_selected(
                &inputs[(size_t)row * FERC_INPUT_VALUES], mode, &result);
            fprintf(
                output,
                "%ld,%s,%d,%u,%u,%u,%u,%ld,%lu\n",
                row,
                mode_name(mode),
                status,
                (unsigned)result.decision.exit_index,
                (unsigned)result.decision.prediction,
                (unsigned)result.decision.accepted,
                (unsigned)result.decision.score_calls,
                (long)result.decision.terminal_score_q15,
                (unsigned long)result.decision.backbone_macs
            );
        }
    }
    fclose(output);
    free(inputs);
    return 0;
}
