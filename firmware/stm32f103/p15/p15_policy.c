/* Additive diagnostic/deployment TU. Historical sources remain byte-identical. */
#include "p15.h"
#include "../src/ferc_engine.c"
#include "../src/ferc_policy.c"
static volatile int32_t p15_sink;
#define TIMED(slot, statement) do { uint32_t t=ferc_policy_cycles(); statement; \
    (slot)=ferc_policy_cycles()-t; } while (0)

void p15_profile_input(const uint8_t *input, const p15_parameters *p, p15_profile *out) {
    int32_t previous=0, base=0, logit=0;
    uint8_t prediction=0;
    for (uint8_t k=0;k<3;k++) {
        uint8_t *stage=k==0?stage0:(k==1?stage1:stage2);
        uint8_t *pool=k==0?pooled0:(k==1?pooled1:pooled2);
        const uint8_t *in=k==0?input:(k==1?stage0:stage1);
        const int8_t *w=k==0?ferc_stage0_weight:(k==1?ferc_stage1_weight:ferc_stage2_weight);
        const int32_t *bias=k==0?ferc_stage0_bias:(k==1?ferc_stage1_bias:ferc_stage2_bias);
        const int32_t *mult=k==0?ferc_stage0_multiplier:(k==1?ferc_stage1_multiplier:ferc_stage2_multiplier);
        uint8_t cin=k==0?FERC_INPUT_CHANNELS:(k==1?FERC_STAGE0_CHANNELS:FERC_STAGE1_CHANNELS);
        uint16_t width=k==0?FERC_INPUT_WIDTH:(k==1?FERC_STAGE0_WIDTH:FERC_STAGE1_WIDTH);
        uint8_t cout=k==0?FERC_STAGE0_CHANNELS:(k==1?FERC_STAGE1_CHANNELS:FERC_STAGE2_CHANNELS);
        uint16_t outwidth=k==0?FERC_STAGE0_WIDTH:(k==1?FERC_STAGE1_WIDTH:FERC_STAGE2_WIDTH);
        uint8_t *ev=out->trace.evidence[k];
        TIMED(out->cycles[k][0],conv5_stride2(in,cin,width,k==0?FERC_INPUT_ZERO_POINT:0,w,bias,mult,cout,0,stage));
        TIMED(out->cycles[k][1],average_pool(stage,cout,outwidth,pool));
        w=k==0?ferc_head0_weight:(k==1?ferc_head1_weight:ferc_head2_weight);
        bias=k==0?ferc_head0_bias:(k==1?ferc_head1_bias:ferc_head2_bias);
        mult=k==0?ferc_head0_multiplier:(k==1?ferc_head1_multiplier:ferc_head2_multiplier);
        TIMED(out->cycles[k][2],quantized_linear_relu(pool,cout,0,w,bias,mult,ferc_head_output_zero[k],ev));
        TIMED(out->cycles[k][3],base_decision(ev,k,&base,&prediction));
        TIMED(out->cycles[k][4],build_features(ev,k,previous,out->trace.features[k],&base,&prediction));
        out->trace.base[k]=base; out->trace.predictions[k]=prediction; previous=base;
        TIMED(out->cycles[k][5],p15_sink=correction_q15(k,out->trace.features[k],base,&logit));
        out->cycles[k][6]=0;
        if(k<2) TIMED(out->cycles[k][6],p15_sink=linear_q15(out->trace.features[k],p->weights[k],9,p->weights[k][9]));
        TIMED(out->cycles[k][7],out->trace.risk[k]=terminal_logit_q15(out->trace.features[k],k));
        TIMED(out->cycles[k][8],p15_sink=ferc_policy_accept_q15(0,out->trace.risk[k]));
    }
}

int p15_run_selected(const uint8_t *input, const p15_parameters *p, ferc_selected_result *result) {
    if(!input || !p || !result || p->conservative>1 || p->null_threshold>1) return -1;
    uint32_t start=ferc_policy_cycles();
    int32_t previous=0, base=0, features[9]; uint8_t prediction=0, calls=0;
    ferc_sequence_begin(input);
    for(uint8_t k=0;k<3;k++) {
        if(ferc_sequence_exit(k,result->evidence)) return -2;
        int32_t history=previous; uint8_t continuing=0;
        if(p->conservative) {
            base_decision(result->evidence,k,&base,&prediction);
            continuing=ferc_policy_continue_q15(0,k,base);
        }
        build_features(result->evidence,k,history,features,&base,&prediction);
        previous=base;
        if(k<2 && ferc_policy_can_continue_q15(k) && (!p->conservative || continuing)) {
            int32_t gain=linear_q15(features,p->weights[k],9,p->weights[k][9]);
            int64_t net=(int64_t)gain-p->penalty[k]; calls++;
            continuing=p->conservative ? net>=-(int64_t)p->margin : net>0;
        }
        if(continuing && k<2) continue;
        int32_t score=terminal_logit_q15(features,k);
        fill_variant(&result->decision,k,prediction,!p->null_threshold && score<=p->threshold,calls,score,0);
        result->decision.cycles=ferc_policy_cycles()-start;
        return 0;
    }
    return -3;
}
