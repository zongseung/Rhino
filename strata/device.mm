#import <Metal/Metal.h>
#include <stdexcept>
static id<MTLDevice> gpu;
static id<MTLComputePipelineState> pipeline;
static id<MTLCommandQueue> queue;
static id<MTLBuffer> w,x,y;
void start_device() {
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu) throw std::runtime_error("no visible Metal device");
        NSError *error=nil;
        NSString *source=[NSString stringWithContentsOfFile:@"dot.h" encoding:NSUTF8StringEncoding error:&error];
        if(!source) throw std::runtime_error("missing dot.h");
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        auto lib=[gpu newLibraryWithSource:source options:options error:&error];
        if(!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"row_dot"] error:&error];
        queue=[gpu newCommandQueue];
        w=[gpu newBufferWithLength:10<<20 options:MTLResourceStorageModeShared];
        x=[gpu newBufferWithLength:4096*sizeof(float) options:MTLResourceStorageModeShared];
        y=[gpu newBufferWithLength:4096*sizeof(float) options:MTLResourceStorageModeShared];
        if (!pipeline || !w || !x || !y || !queue) throw std::runtime_error("Metal initialization");
        fprintf(stderr,"Metal %s\n",gpu.name.UTF8String);
    }
}
void multiply_device(unsigned type,const unsigned char* data,size_t n,const float* input,float* output,unsigned cols,unsigned rows) {
    @autoreleasepool {
        memcpy(w.contents,data,n); memcpy(x.contents,input,cols*sizeof(float));
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) throw std::runtime_error("Metal encoder");
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:w offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        unsigned params[]={cols,rows,type};
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal matvec failed");
        memcpy(output,y.contents,rows*sizeof(float));
    }
}
