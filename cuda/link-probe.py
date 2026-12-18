"""Run once per CUDA_VISIBLE_DEVICES mask under WSL. No model access."""
import ctypes as c, os, statistics, subprocess, time, json
lib=c.CDLL(os.environ['CUDA_HOME']+'/lib64/libcudart.so')
def call(f,*args):
    rc=getattr(lib,f)(*args)
    if rc: raise RuntimeError(f,rc)
call('cudaSetDevice',0)
bus=c.create_string_buffer(64)
call('cudaDeviceGetPCIBusId',bus,64,0)
n=4718592
host,dev=c.c_void_p(),c.c_void_p()
call('cudaMallocHost',c.byref(host),n)
call('cudaMalloc',c.byref(dev),n)
c.memset(host,55,n)
def bench():
    t=time.perf_counter()
    for _ in range(64):
        call('cudaMemcpyAsync',dev,host,c.c_size_t(n),1,None)
    call('cudaDeviceSynchronize')
    return n*64/2**20/(time.perf_counter()-t)
bench()
proc=subprocess.Popen(['nvidia-smi','--query-gpu=pci.bus_id,pcie.link.gen.current,pcie.link.width.current','--format=csv,noheader','-lms','100'],stdout=subprocess.PIPE,text=True)
try:
    rates=[bench() for _ in range(7)]
finally:
    proc.terminate()
    rows=proc.communicate()[0].splitlines()
    call('cudaFree',dev)
    call('cudaFreeHost',host)
print(json.dumps(dict(mask=os.environ['CUDA_VISIBLE_DEVICES'],bus=bus.value.decode(),links=sorted(set(rows)),MiB_s=rates,median=statistics.median(rates))))
