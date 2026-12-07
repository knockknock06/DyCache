// Source-derived BF16 GEMMs with FP32 accumulation on a newly elaborated SoC.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
struct Op {
    int m,n,k,activation,transpose,layer,ordinal,map_start,rows,cols;
    uintptr_t a,b,c,expected,dst,refill_src,refill_dst,refill_bytes;
};
#include "focus_workload.h"
#define MAILBOX ((volatile uint64_t*)0x8f000000UL)
#define MAGIC 0x4459434143484531UL
static uint64_t sequence=0;
struct Result { unsigned long gemm,gather,activation,wait,exe,load,store; };
static struct Result results[NOPS];
static void flush_range(uintptr_t p,size_t n) {
    asm volatile("fence rw,rw" ::: "memory");
    for(uintptr_t a=p&~63UL;a<p+n;a+=64) *(volatile uint64_t*)0x02010200UL=a;
    asm volatile("fence rw,rw" ::: "memory");
}
static void marker(int index,int begin) {
    volatile uint64_t* d=MAILBOX+3840/8;
    d[0]=MAGIC;d[1]=++sequence;d[2]=index;d[3]=begin;
    flush_range((uintptr_t)d,64);
}
static void gather(const struct Op* op) {
    if(!op->rows)return;
    gemmini_config_ld(op->cols*sizeof(elem_t));gemmini_config_st(op->cols*sizeof(elem_t));
    for(int row=0;row<op->rows;row+=2) {
        int nr=op->rows-row<2 ? op->rows-row : 2;
        const elem_t* source=(const elem_t*)page_sources[op->map_start+row/2];
        elem_t* dest=(elem_t*)op->dst+row*op->cols;
        for(int col=0;col<op->cols;col+=32) {
            int nc=op->cols-col<32 ? op->cols-col : 32;
            gemmini_extended_mvin(source+col,0,nc,nr);
            for(int c=0;c<nc;c+=DIM)
                gemmini_extended_mvout(dest+col+c,c,nc-c<DIM ? nc-c : DIM,nr);
        }
    }
    gemmini_fence();
}

// Logical Focus budgets: input 64 KiB, weights 256 KiB, output 256 KiB.
// Each has two buffers. Physical shared-SP padding is never used to enlarge tiles.
static void bf16_matmul(size_t m,size_t n,size_t k,const elem_t* a,const elem_t* b,
 const void* d,void* c,size_t sa,size_t sb,size_t sd,size_t sc,
 scale_t as,scale_t bs,scale_acc_t ds,int act,acc_scale_t scale,acc_scale_t bert,
 bool repeating,bool ta,bool tb,bool full,bool low,uint8_t wa,enum tiled_matmul_type_t type) {
 size_t ti=(m+DIM-1)/DIM,tj=(n+DIM-1)/DIM,tk=(k+DIM-1)/DIM;
 if(ti>8)ti=8;
 if(tk>64/ti)tk=64/ti; // ti*tk*16*16*2 <= 32 KiB
 if(tj>256/tk)tj=256/tk; // tk*tj*16*16*2 <= 128 KiB
 if(tj>128/ti)tj=128/ti; // ti*tj*16*16*4 <= 128 KiB
 tiled_matmul(m,n,k,a,b,d,c,sa,sb,sd,sc,as,bs,ds,act,scale,bert,repeating,
              ti,tj,tk,ta,tb,full,low,wa,type);
}

int main(void) {
    printf("FOCUS_BOOT dim=%d ops=%d layers=%d restore=%d\n",DIM,NOPS,LAYERS,RESTORE_TOKENS);
    if(DIM!=16 || sizeof(elem_t)!=2 || sizeof(acc_t)!=4 || ELEM_T_EXP_BITS!=8 || ELEM_T_SIG_BITS!=8)return 1;
    gemmini_flush(0);
    counter_configure(0,EXE_ACTIVE_CYCLE);
    counter_configure(1,LOAD_ACTIVE_CYCLE);
    counter_configure(2,STORE_ACTIVE_CYCLE);
    unsigned long total=0,tail=0,layer_start=0;
    unsigned long layer_cycles[LAYERS];
    uint64_t pending_seq=0;
    int submitted=0;
    for(int i=0;i<NOPS;i++) {
        const struct Op* op=&ops[i];
        if(op->ordinal==0) {marker(op->layer,1);layer_start=read_cycles();}
        unsigned long start=read_cycles();
        if(op->refill_bytes) {
            // One aggregate refill per layer; previous layer is drained before
            // this slot is reused. Latency/bandwidth are explicit run inputs.
            pending_seq=++sequence;
            flush_range(op->refill_dst,op->refill_bytes);
            MAILBOX[0]=MAGIC;MAILBOX[1]=pending_seq;MAILBOX[2]=op->refill_src;
            MAILBOX[3]=op->refill_dst;MAILBOX[4]=op->refill_bytes;MAILBOX[5]=0;
            flush_range((uintptr_t)MAILBOX,64);submitted++;
        }
        gather(op);
        results[i].gather=read_cycles()-start;
        counter_reset();
        start=read_cycles();
        bf16_matmul(op->m,op->n,op->k,(elem_t*)op->a,(elem_t*)op->b,NULL,(acc_t*)op->c,
            op->k,op->transpose ? op->k : op->n,op->n,op->n,
            MVIN_SCALE_IDENTITY,MVIN_SCALE_IDENTITY,MVIN_SCALE_IDENTITY,
            NO_ACTIVATION,ACC_SCALE_IDENTITY,0,false,false,op->transpose,true,false,0,WS);
        gemmini_fence();
        results[i].gemm=read_cycles()-start;
        results[i].exe=counter_read(0);results[i].load=counter_read(1);results[i].store=counter_read(2);
        // The reference models activation as an overlapped vector-cycle bound.
        // This GEMM replay has no separate vector unit or surrogate activation.
        // Its absence is explicit in the report, not hidden in an RTL delay.
        if(i+1==NOPS || ops[i+1].layer!=op->layer) {
            start=read_cycles();
            if(pending_seq) {
                do {flush_range((uintptr_t)MAILBOX,64);} while(MAILBOX[5]!=pending_seq);
                pending_seq=0;
            }
            results[i].wait=read_cycles()-start;
            tail+=results[i].wait;
            layer_cycles[op->layer]=read_cycles()-layer_start;
            total+=layer_cycles[op->layer];
            marker(op->layer,0);
        }
    }
    unsigned long checks=0;
    for(int i=0;i<NOPS;i++) {
        const struct Op* op=&ops[i];
        const acc_t* actual=(const acc_t*)op->c;
        const acc_t* expected=(const acc_t*)op->expected;
        for(int j=0;j<op->m*op->n;j++) {
            checks++;
            if(actual[j]!=expected[j]) {
                union {float f;uint32_t u;} a={.f=actual[j]},e={.f=expected[j]};
                printf("FOCUS_FAIL op=%d element=%d actual=%x expected=%x\n",i,j,a.u,e.u);return 2;
            }
        }
        if(op->refill_bytes) {
            flush_range(op->refill_dst,op->refill_bytes);
            for(size_t j=0;j<op->refill_bytes;j++) {
                checks++;
                if(((uint8_t*)op->refill_src)[j]!=((uint8_t*)op->refill_dst)[j])return 3;
            }
        }
        struct Result* r=&results[i];
        printf("FOCUS_OP %d %lu %lu %lu %lu %lu %lu %lu\n",
            i,r->gemm,r->gather,r->activation,r->wait,r->exe,r->load,r->store);
    }
    for(int l=0;l<LAYERS;l++)printf("FOCUS_LAYER %d cycles=%lu\n",l,layer_cycles[l]);
    printf("FOCUS_PASS dim=%d ops=%d layers=%d cycles=%lu wait=%lu submitted=%d checks=%lu\n",
        DIM,NOPS,LAYERS,total,tail,submitted,checks);
    return 0;
}
