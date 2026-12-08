#include "p15.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
uint32_t ferc_policy_cycles(void) { return 0; }
int main(int argc,char **argv) {
    if(argc<5) return 1;
    FILE *in=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");
    if(!in || !out) return 2;
    size_t count=(size_t)strtoul(argv[4],0,10);
    p15_parameters p[5]; memset(p,0,sizeof(p));
    if(argc>5) { FILE *params=fopen(argv[5],"rb"); if(!params || fread(p,sizeof(p),1,params)!=1) return 3; fclose(params); }
    uint8_t input[FERC_INPUT_VALUES];
    for(size_t i=0;i<count;i++) {
        if(fread(input,sizeof(input),1,in)!=1) return 4;
        if(!strcmp(argv[1],"trace")) {
            p15_profile r; memset(&r,0,sizeof(r)); p15_profile_input(input,&p[0],&r);
            if(fwrite(&r,sizeof(r),1,out)!=1) return 5;
        } else {
            for(uint8_t m=0;m<10;m++) {
                ferc_selected_result r; memset(&r,0,sizeof(r));
                int status=m<5?ferc_policy_run_selected(input,m,&r):p15_run_selected(input,&p[m-5],&r);
                if(status || fwrite(&r,sizeof(r),1,out)!=1) return 6;
            }
        }
    }
    fclose(in); fclose(out); return 0;
}
