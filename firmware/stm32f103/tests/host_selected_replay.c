/* Host-only bulk parity tool. Its timings are not MCU measurements. */
#include "ferc_policy.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    FILE *stream = fopen(argv[1], "rb");
    if (!stream) return 2;
    uint8_t input[FERC_INPUT_VALUES];
    unsigned row = 0;
    puts("row,mode,exit_index,prediction,accepted,score_calls,terminal_score_q15,backbone_macs");
    size_t length;
    while ((length = fread(input, 1, sizeof(input), stream)) != 0) {
        if (length != sizeof(input)) { fclose(stream); return 3; }
        ferc_policy_result trace;
        if (ferc_policy_run(input, &trace)) { fclose(stream); return 4; }
        const ferc_variant_result *variants[] = {
            &trace.B0, &trace.B1, &trace.B2, &trace.P
        };
        uint8_t final[FERC_CLASSES];
        if (ferc_forward_exit(input, 2, final)) { fclose(stream); return 5; }
        for (uint8_t mode=0; mode<5; ++mode) {
            ferc_selected_result selected;
            if (ferc_policy_run_selected(input, mode, &selected)) {
                fclose(stream); return 6;
            }
            const ferc_variant_result *v = &selected.decision;
            if (mode < 4) {
                const ferc_variant_result *e = variants[mode];
                if (v->exit_index != e->exit_index || v->prediction != e->prediction ||
                    v->accepted != e->accepted || v->score_calls != e->score_calls ||
                    v->terminal_score_q15 != e->terminal_score_q15 ||
                    v->backbone_macs != e->backbone_macs ||
                    memcmp(selected.evidence, trace.evidence[e->exit_index], FERC_CLASSES)) {
                    fprintf(stderr, "parity failed: row %u mode %u\n", row, mode);
                    fclose(stream); return 7;
                }
            } else if (memcmp(selected.evidence, final, FERC_CLASSES)) {
                fclose(stream); return 8;
            }
            printf("%u,%u,%u,%u,%u,%u,%d,%u\n", row, mode, v->exit_index,
                   v->prediction, v->accepted, v->score_calls,
                   v->terminal_score_q15, v->backbone_macs);
        }
        ++row;
    }
    if (ferror(stream)) { fclose(stream); return 9; }
    fclose(stream);
    return row == 0 ? 10 : 0;
}
