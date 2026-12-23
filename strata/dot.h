// One lane per output row. Use scalar accumulation order for parity tests.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;
#define PTR const device uchar *
inline float half_value(PTR p) {return float(as_type<half>(ushort(p[0]+256u*p[1])));}
kernel void row_dot(PTR w [[buffer(0)]], const device float *x [[buffer(1)]],
                    device float *out [[buffer(2)]], constant uint *params [[buffer(3)]],
                    uint r [[thread_position_in_grid]]) {
    uint cols=params[0], rows=params[1], type=params[2];
#else
#include <cuda_fp16.h>
#define PTR const unsigned char *
__device__ inline float half_value(PTR p) {return __half2float(__ushort_as_half(p[0]+256u*p[1]));}
__global__ void row_dot(PTR w,const float *x,float *out,unsigned cols,unsigned rows,unsigned type) {
    unsigned r=blockIdx.x*blockDim.x+threadIdx.x;
#endif
    if(r>=rows) return;
    float v=0;
    if(type==12) {
        PTR p=w+r*(cols/256)*144;
        for(unsigned i=0;i<cols;i+=256,p+=144) {
            float d=half_value(p), m=half_value(p+2);
            PTR a=p+4;
            for(unsigned j=0;j<8;++j) {
                unsigned sc=j<4 ? (a[j]&63) : (a[j+4]&15)+((a[j-4]>>6)<<4);
                unsigned mn=j<4 ? (a[j+4]&63) : (a[j+4]>>4)+((a[j]>>6)<<4);
                for(unsigned k=0;k<32;++k) {
                    unsigned q=(p[16+32*(j/2)+k]>>(4*(j%2)))&15;
                    v+=((d*sc)*q-m*mn)*x[i+32*j+k];
                }
            }
        }
    } else if(type==8) {
        PTR p=w+r*(cols/32)*34;
        for(unsigned i=0;i<cols;i+=32,p+=34) {
            float d=half_value(p);
            for(unsigned j=0;j<32;++j) {
                int a=p[2+j];
                v+=(d*float(a>127?a-256:a))*x[i+j];
            }
        }
    } else {
        PTR p=w+r*cols*2;
        for(unsigned j=0;j<cols;++j) v+=half_value(p+2*j)*x[j];
    }
    out[r]=v;
}
#undef PTR
