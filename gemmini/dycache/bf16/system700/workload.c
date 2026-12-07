// Full reference sweep: BF16/FP32 GEMMs, scatter DMA, dependent host input.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
struct Op {int m,n,k,transpose,layer,ordinal,map_start,rows,cols;uintptr_t a,b,c,expected,dst;};
struct Host {uintptr_t mode,source,dest,bytes,miss_source,miss_bytes;};
#include "all_workload.h"
#define MAGIC 0x4459434143484531UL
#define MAILBOX 0x8f000000UL
static uint64_t sequence;
struct Result {unsigned long gemm,gather,host,exe,load,store,gather_issue,gather_fence,gemm_issue,gemm_fence,host_launch,host_wait;};
static struct Result results[NOPS];
static void flush_range(uintptr_t p,size_t n) {
 asm volatile("fence rw,rw" ::: "memory");
 for(uintptr_t a=p&~63UL;a<p+n;a+=64)*(volatile uint64_t*)0x02010200UL=a;
 asm volatile("fence rw,rw" ::: "memory");
}
static void marker(int index,int begin) {
 volatile uint64_t* d=(volatile uint64_t*)(MAILBOX+3840);
 d[0]=MAGIC;d[1]=++sequence;d[2]=index;d[3]=begin;flush_range((uintptr_t)d,64);
}
static uint64_t send(uintptr_t source,uintptr_t dest,size_t bytes,int slot) {
 volatile uint64_t* d=(volatile uint64_t*)(MAILBOX+slot*64);uint64_t seq=++sequence;
 d[0]=MAGIC;d[1]=seq;d[2]=source;d[3]=dest;d[4]=bytes;d[5]=0;
 flush_range((uintptr_t)d,64);return seq;
}
static void wait_host(uint64_t seq,int slot) {
 volatile uint64_t* d=(volatile uint64_t*)(MAILBOX+slot*64);
 do {flush_range((uintptr_t)d,64);}while(d[5]!=seq);
}
static void gather(const struct Op* op,struct Result* r) {
 unsigned long issue_start=read_cycles();
 if(!op->rows)return;
 gemmini_config_ld(op->cols*sizeof(elem_t));gemmini_config_st(op->cols*sizeof(elem_t));
 for(int row=0;row<op->rows;row+=2) {
  int nr=op->rows-row<2?op->rows-row:2;
  const elem_t* src=(const elem_t*)page_sources[op->map_start+row/2];
  elem_t* dst=(elem_t*)op->dst+row*op->cols;
  for(int col=0;col<op->cols;col+=32) {
   int nc=op->cols-col<32?op->cols-col:32;
   gemmini_extended_mvin(src+col,0,nc,nr);
   for(int c=0;c<nc;c+=DIM)gemmini_extended_mvout(dst+col+c,c,nc-c<DIM?nc-c:DIM,nr);
  }
 }
 r->gather_issue=read_cycles()-issue_start;
 unsigned long fence_start=read_cycles();gemmini_fence();r->gather_fence=read_cycles()-fence_start;
}
static void multiply(const struct Op* op,struct Result* r) {
 unsigned long issue_start=read_cycles();
 size_t ti=(op->m+DIM-1)/DIM,tj=(op->n+DIM-1)/DIM,tk=(op->k+DIM-1)/DIM;
 if(ti>8)ti=8;if(tk>64/ti)tk=64/ti;
 if(tj>256/tk)tj=256/tk;if(tj>128/ti)tj=128/ti;
 tiled_matmul(op->m,op->n,op->k,(const elem_t*)op->a,(const elem_t*)op->b,NULL,(acc_t*)op->c,
  op->k,op->transpose?op->k:op->n,op->n,op->n,
  MVIN_SCALE_IDENTITY,MVIN_SCALE_IDENTITY,MVIN_SCALE_IDENTITY,
  NO_ACTIVATION,ACC_SCALE_IDENTITY,0,false,ti,tj,tk,false,op->transpose,true,false,0,WS);
 r->gemm_issue=read_cycles()-issue_start;
 unsigned long fence_start=read_cycles();gemmini_fence();r->gemm_fence=read_cycles()-fence_start;
}
int main(void) {
 if(DIM!=16||sizeof(elem_t)!=2||sizeof(acc_t)!=4||ELEM_T_EXP_BITS!=8||ELEM_T_SIG_BITS!=8)return 1;
 printf("ALL_BOOT dim=%d ops=%d layers=%d\n",DIM,NOPS,LAYERS);
 gemmini_flush(0);counter_configure(0,EXE_ACTIVE_CYCLE);counter_configure(1,LOAD_ACTIVE_CYCLE);counter_configure(2,STORE_ACTIVE_CYCLE);
 unsigned long total=0,layer_start=0,layer_cycles[LAYERS];uint64_t early=0;int attention_ready=0,submitted=0;
 for(int i=0;i<NOPS;i++) {
  const struct Op* op=&ops[i];const struct Host* h=&hosts[op->layer];unsigned long start;
  if(op->ordinal==0) {
   marker(op->layer,1);layer_start=read_cycles();attention_ready=0;
   if(h->mode==2&&h->bytes) {
    start=read_cycles();early=send(h->source,h->dest,h->bytes,0);submitted++;
    results[i].host+=read_cycles()-start;results[i].host_launch=results[i].host;
   }
  }
  if(op->ordinal==HOST_CONSUMER_ORDINAL&&!attention_ready) {
   start=read_cycles();
   if(h->mode==1&&h->bytes) {uint64_t seq=send(h->source,h->dest,h->bytes,0);submitted++;results[i].host_launch+=read_cycles()-start;
    unsigned long ws=read_cycles();wait_host(seq,0);results[i].host_wait+=read_cycles()-ws;}
   if(h->mode==2&&h->bytes) {
    unsigned long ws=read_cycles();wait_host(early,0);results[i].host_wait+=read_cycles()-ws;
    if(h->miss_bytes) {uint64_t seq=send(h->miss_source,h->dest,h->miss_bytes,1);submitted++;unsigned long ws=read_cycles();wait_host(seq,1);results[i].host_wait+=read_cycles()-ws;}
   }
   results[i].host+=read_cycles()-start;attention_ready=1;
  }
  start=read_cycles();gather(op,&results[i]);results[i].gather=read_cycles()-start;
  counter_reset();start=read_cycles();multiply(op,&results[i]);results[i].gemm=read_cycles()-start;
  results[i].exe=counter_read(0);results[i].load=counter_read(1);results[i].store=counter_read(2);
  if(i+1==NOPS||ops[i+1].layer!=op->layer) {
   layer_cycles[op->layer]=read_cycles()-layer_start;total+=layer_cycles[op->layer];marker(op->layer,0);
  }
 }
 unsigned long checks=0;
 for(int i=0;i<NOPS;i++) {
  const struct Op* op=&ops[i];const acc_t* a=(const acc_t*)op->c;const acc_t* e=(const acc_t*)op->expected;
  // Check every output. Integer blocks avoid an emulated FP comparison per element.
  // The rare mismatch path retains floating equality, including +0 == -0.
  const uint64_t* au=(const uint64_t*)a;const uint64_t* eu=(const uint64_t*)e;
  int count=op->m*op->n, pairs=count/2, j=0;
  for(;j+8<=pairs;j+=8) {
   uint64_t diff=(au[j]^eu[j])|(au[j+1]^eu[j+1])|(au[j+2]^eu[j+2])|(au[j+3]^eu[j+3])
                |(au[j+4]^eu[j+4])|(au[j+5]^eu[j+5])|(au[j+6]^eu[j+6])|(au[j+7]^eu[j+7]);
   if(diff)break;
  }
  for(int q=2*j;q<count;q++) {
   if(a[q]!=e[q]) {union {float f;uint32_t u;} av={.f=a[q]},ev={.f=e[q]};
    printf("ALL_FAIL op=%d element=%d actual=%x expected=%x\n",i,q,av.u,ev.u);return 2;}
  }
  checks+=count;
  const struct Result* r=&results[i];
  printf("ALL_OP %d %lu %lu %lu %lu %lu %lu\n",i,r->gemm,r->gather,r->host,r->exe,r->load,r->store);
  printf("SYSTEM_OP %d %lu %lu %lu %lu %lu %lu\n",i,r->gather_issue,r->gather_fence,r->gemm_issue,r->gemm_fence,r->host_launch,r->host_wait);
 }
 gemmini_fence();unsigned long start=read_cycles();
 for(int q=0;q<128;q++)asm volatile("" ::: "memory");
 unsigned long empty=read_cycles()-start;start=read_cycles();
 for(int q=0;q<128;q++)gemmini_config_ld(64);
 gemmini_fence();unsigned long commands=read_cycles()-start;start=read_cycles();
 for(int q=0;q<128;q++){gemmini_config_ld(64);gemmini_fence();}
 unsigned long serialized=read_cycles()-start;start=read_cycles();
 for(int q=0;q<128;q++)gemmini_fence();
 printf("SYSTEM_CPU iterations=128 empty=%lu commands=%lu serialized=%lu fences=%lu\n",empty,commands,serialized,read_cycles()-start);
 for(int l=0;l<LAYERS;l++)printf("ALL_LAYER %d %lu\n",l,layer_cycles[l]);
 printf("ALL_PASS dim=%d ops=%d cycles=%lu checks=%lu submitted=%d\n",DIM,NOPS,total,checks,submitted);
 return 0;
}
