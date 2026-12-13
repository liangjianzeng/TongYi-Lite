#pragma once
// Delta D4 round 2: CPU-tier CUDA driver-API stub (strata-q4-lite CPU-only builds).
// src/core/vmm.cpp and src/core/expert_cache.cpp include <cuda.h> for the virtual-memory-management
// types (cuMem*); on these builds there is no driver library — the entry-point query in cuda_runtime.h
// hands back null pointers, so the VMM paths take their "not available" fallback.  The declarations
// here exist so decltype(&cuXxx) and the CU* types compile; the inline definitions keep any direct
// address-taken use linkable.
#include "cuda_runtime.h"

#ifndef CUDART_VERSION
#define CUDART_VERSION 12060   // the CPU tier impersonates CUDA 12.6 (vmm.cpp's >= 12050 branch)
#endif

#define CUDAAPI

typedef int CUresult;
enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_NOT_SUPPORTED = 999,
};

typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUcontext_st* CUcontext;
typedef struct CUmodule_st* CUmodule;
typedef struct CUfunction_st* CUfunction;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef struct CUmipapped_st* CUmipmappedArray;
typedef struct CUtexref_st* CUtexref;
typedef struct CUmemGenericAllocationHandle_st* CUmemGenericAllocationHandle;

enum CUdevice_attribute {
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 92,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_INTEGRATED = 13,
};

enum CUmemAllocationType {
    CU_MEM_ALLOCATION_TYPE_INVALID = 0x0,
    CU_MEM_ALLOCATION_TYPE_PINNED = 0x1,
};
enum CUmemLocationType {
    CU_MEM_LOCATION_TYPE_INVALID = 0x0,
    CU_MEM_LOCATION_TYPE_DEVICE = 0x1,
};
enum CUmemAllocationGranularity_flags {
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0x0,
    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 0x1,
};
enum CUmemAccess_flags {
    CU_MEM_ACCESS_FLAGS_PROT_NONE = 0x0,
    CU_MEM_ACCESS_FLAGS_PROT_READ = 0x1,
    CU_MEM_ACCESS_FLAGS_PROT_WRITE = 0x2,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 0x3,
};

struct CUmemLocation {
    CUmemLocationType type;
    int id;
};
struct CUmemAllocationProp {
    CUmemAllocationType type;
    CUmemLocation location;
    unsigned requestedHandleTypes;
    unsigned allocFlags;
    size_t win32HandleMetadata;
};
struct CUmemAccessDesc {
    CUmemLocation location;
    unsigned long long flags;
};

// The cuMem* virtual-memory API: declared + defined inline so address-taken uses link; the CPU tier
// never executes them (vmm.cpp / expert_cache.cpp resolve through the null entry points instead).
inline CUresult cuDeviceGetAttribute(int* v, CUdevice_attribute, CUdevice) { *v = 0; return CUDA_SUCCESS; }
inline CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) {
    *g = 2UL << 20;
    return CUDA_SUCCESS;
}
inline CUresult cuMemAddressReserve(CUdeviceptr* p, size_t, size_t, CUdeviceptr, unsigned long long) {
    *p = 0;
    return CUDA_SUCCESS;
}
inline CUresult cuMemAddressFree(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*, unsigned long long) {
    *h = nullptr;
    return CUDA_SUCCESS;
}
inline CUresult cuMemRelease(CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
inline CUresult cuMemMap(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) {
    return CUDA_SUCCESS;
}
inline CUresult cuMemUnmap(CUdeviceptr, size_t) { return CUDA_SUCCESS; }
inline CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_SUCCESS; }
