// Quest min/max score and original RAFT top-k, generalized to model head counts.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <raft/matrix/detail/select_radix.cuh>
#include <flashinfer/vec_dtypes.cuh>
using namespace raft::matrix::detail::select::radix::impl;

__global__ void scores_kernel(const half* q,const int64_t* metadata,const bool* mask,
    half* scores,int stride,int pages,int qh,int kh) {
  int b=blockIdx.z,h=blockIdx.y,tx=threadIdx.x,p=blockIdx.x*8+threadIdx.z;
  bool valid=p<pages && mask[b*stride+p];
  flashinfer::vec_t<float,8> query,mx,mn;
  query.cast_load(q+(b*qh+h)*128+tx*8);float sum=0.f;
  if(valid) {
    const half* m=reinterpret_cast<const half*>(metadata[b]);
    int off=((p/16)*32+p%16)*(kh*128)+(h/(qh/kh))*128+tx*8;
    mx.cast_load(m+off);mn.cast_load(m+off+16*kh*128);
    #pragma unroll
    for(int j=0;j<8;++j)sum+=fmaxf(query[j]*mx[j],query[j]*mn[j]);
  }
  #pragma unroll
  for(int o=8;o>0;o/=2)sum+=__shfl_xor_sync(0xffffffff,sum,o);
  if(tx==0 && p<pages)scores[(b*qh+h)*pages+p]=valid?__float2half(sum):__float2half(-INFINITY);
}
extern "C" size_t generic_quest_workspace(int rows,int pages) {
  size_t n=size_t(calc_buf_len<half,int,unsigned>(pages))*2*(sizeof(half)+sizeof(int))*rows;return n?n:1;
}
extern "C" int generic_quest_select(const half* q,const int64_t* meta,const bool* mask,
    half* scores,half* values,int* indices,char* workspace,
    int batch,int pages,int stride,int k,int qh,int kh,cudaStream_t stream) {
  if(batch<1 || k<1 || pages<k || qh%kh)return int(cudaErrorInvalidValue);
  scores_kernel<<<dim3((pages+7)/8,qh,batch),dim3(16,1,8),0,stream>>>(q,meta,mask,scores,stride,pages,qh,kh);
  auto e=cudaGetLastError();if(e!=cudaSuccess)return int(e);
  radix_topk_one_block_kernel<half,int,8,512><<<batch*qh,512,0,stream>>>(scores,nullptr,pages,k,values,indices,false,workspace);
  return int(cudaGetLastError());
}
extern "C" int generic_copy_rows(uint64_t host,uint64_t gpu,uint64_t width,
    int rows,uint64_t dst_pitch,uint64_t src_pitch,cudaStream_t stream) {
  return int(cudaMemcpy2DAsync(reinterpret_cast<void*>(gpu),dst_pitch,
      reinterpret_cast<const void*>(host),src_pitch,width,rows,cudaMemcpyHostToDevice,stream));
}
