// Standalone CUDA memory replay. No inference engine is linked.
#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include "ds4_gpu_mgpu.h"
#define Q4_ADAPTIVE
#define Q4_PAGE_TEST
#define ds4_gpu_tensor_free(x) abort()
#include "q4-pages.h"
