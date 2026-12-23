#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include "dot.h"
static void check_cuda(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static unsigned char *w;
static float *x,*y;
void start_device() {
    cudaDeviceProp info;
    check_cuda(cudaGetDeviceProperties(&info,0));
    check_cuda(cudaMalloc(&w,10<<20));
    check_cuda(cudaMalloc(&x,4096*sizeof(float)));
    check_cuda(cudaMalloc(&y,4096*sizeof(float)));
    fprintf(stderr,"CUDA %s bus=%d\n",info.name,info.pciBusID);
}
void multiply_device(unsigned type, const unsigned char* data,size_t n,const float* input,float* output,unsigned cols,unsigned rows) {
    check_cuda(cudaMemcpy(w,data,n,cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(x,input,cols*sizeof(float),cudaMemcpyHostToDevice));
    row_dot<<<(rows+63)/64,64>>>(w,x,y,cols,rows,type);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(output,y,rows*sizeof(float),cudaMemcpyDeviceToHost));
}
