#pragma once
// S10 同名头家族 OpenCL 侧（WP2.2 骨架 §4 :202 批 0 前置；hip_compat/cuda_runtime.h:1-40 先例同构）。
// 仅 STRATA_BACKEND_OPENCL 档经 include-path 切换（CMakeLists.txt:356-359）见到本头；cuda/HIP/no_gpu 档走真 NVIDIA 头或 cpu_compat/hip_compat 面。
// 范围纪律 = ① 档编译面：host 签名级 cudaStream_t/cudaError_t 等价解析 + ① 档头内联调用面 stub 定义；
// ② 档语义重挂面（发射/设备查询/设备体）不在本头消费范围（WP2.2 语义重挂设计 §2 边界）。
#if !defined(STRATA_BACKEND_OPENCL)
#error "opencl_compat/cuda_runtime.h is only includable under STRATA_BACKEND_OPENCL"
#endif
#ifndef STRATA_CUDA_RUNTIME_FULL_DEFINED
#define STRATA_CUDA_RUNTIME_FULL_DEFINED
#include <cstddef>
#include <cstdlib>
#include <CL/cl.h>

// stream 等价 = OpenCL command queue 的不透明别名（① 档 host 签名面仅消费类型存在性）。
struct _strata_cl_stream;
using cudaStream_t = _strata_cl_stream*;
#define cudaStreamDefault ((cudaStream_t)nullptr)
#define cudaStreamNonBlocking ((cudaStream_t)nullptr)

// error 面：cuda 枚举值域 → int 等价（① 档 cu_ok 族签名级）。
#ifndef STRATA_CUDA_ERROR_SURFACE_DEFINED
#define STRATA_CUDA_ERROR_SURFACE_DEFINED
using cudaError_t = int;
enum {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 1,
    cudaErrorInvalidValue = 2,
    cudaErrorNotReady = 3,
    cudaErrorStreamCaptureUnsupported = 4,
};
#endif

// device query 面 stub（① 档头内联调用面；真 cl 绑定 = WP2.2 后续批次 link 面）。
struct cudaDeviceProp {
    int multiProcessorCount = 0;
    int sharedMemPerBlockOptin = 0;
    int clockRate = 0;
    size_t totalMem = 0;
    int integrated = 0;
};

inline cudaError_t strata_cl_stub_ok() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t) { return "strata-opencl-stub"; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t*) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
// 分配面（gap3 硬前置，lead 2026-12-12）：opencl 档 Adreno UMA 语义 = "设备内存"即 host RAM。
// cudaMalloc/cudaFree → host malloc/free；cl 侧经 USE_HOST_PTR 注册 cl_mem（strata_cl_dispatch.hpp cl_reg_host_buf）。
// cudaMemcpy/cudaMemcpyAsync 搬移语义 = ② 档语义重挂面（#34/#35），本头本轮只落分配面（载重 H2D 用法须对重挂设计核）。
inline cudaError_t cudaMalloc(void** p, size_t n) {
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, int) { return strata_cl_stub_ok(); }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return strata_cl_stub_ok(); }
inline cudaError_t cudaMemset(void*, int, size_t) { return strata_cl_stub_ok(); }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return strata_cl_stub_ok(); }
inline cudaError_t cudaDeviceGetAttribute(int*, int, int) { return strata_cl_stub_ok(); }
inline int cudaDriverGetVersion() { return 20000; }  // CL_TARGET_OPENCL_VERSION=200 地板同值面

// launch 面编译等价（ling32_kernels.hpp:30-36 launch_pdl cuda 变体消费面；真 cl launch = WP2.2 后续批次）。
struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3() {}
    dim3(unsigned x_, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct cudaLaunchAttributeProgrammaticStreamSerialization_tag { int programmaticStreamSerializationAllowed = 0; };
enum cudaLaunchAttributeID { cudaLaunchAttributeProgrammaticStreamSerialization = 1 };
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id = (cudaLaunchAttributeID)0;
    union {
        cudaLaunchAttributeProgrammaticStreamSerialization_tag programmaticStreamSerializationAllowed;
        char pad[8];
    } val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes = 0;
    cudaStream_t stream = nullptr;
    const cudaLaunchAttribute* attrs = nullptr;
    size_t numAttrs = 0;
};
template <typename K, typename... A>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, K k, A... a) {
    k(static_cast<A>(a)...);  // 编译面 = 类型/签名存在性；真 launch 绑定 = link 面批次
    return cudaSuccess;
}
// ② 档首壁面（ling32_kernels.hpp:52-90 device query/attr 族）：枚举 + 查询 stub。
// 真 cl 绑定 = WP2.2 语义重挂批次（link 面）；stub 值 = cpu_compat 枚举同构（跨面一致性注记）。
#ifndef STRATA_CUDA_DEVATTR_ENUM_DEFINED
#define STRATA_CUDA_DEVATTR_ENUM_DEFINED
enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrIntegrated = 13,
    cudaDevAttrClockRate = 13,
    cudaDevAttrMemoryClockRate = 36,
    cudaDevAttrGlobalMemoryBusWidth = 37,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};
#endif

// ② 档首壁回填（opencl 态 TU 无 cpu_compat 面 = 本头自给）：device query/attr/limit 族 stub。
inline cudaError_t cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 82,
    cudaFuncAttributePreferredSharedMemoryCarveout = 97,
};
enum cudaLimit {
    cudaLimitStackSize = 0,
    cudaLimitPersistingL2CacheSize = 26,
};
template <class F> inline cudaError_t cudaFuncSetAttribute(F, int, size_t) { return cudaSuccess; }
template <class F> inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F, int, size_t) { *n = 0; return cudaSuccess; }
template <class F> inline cudaError_t cudaOccupancyMaxPotentialBlockSize(int* mg, int* bs, F, int, int, size_t) { *mg = 0; *bs = 0; return cudaSuccess; }

// PDL/L2 面 stub（q4_bw.hpp:640-651 消费面；真 cl = WP2.2 语义重挂批次 link 面）。
enum cudaAccessProperty { cudaAccessPropertyNormal = 0, cudaAccessPropertyPersisting = 1 };
enum cudaStreamAttribute { cudaStreamAttributeAccessPolicyWindow = 1 };
struct cudaAccessPolicyWindow {
    void* base_ptr = nullptr;
    size_t num_bytes = 0;
    float hitRatio = 0.f;
    int hitProp = 0;
    int missProp = 0;
};
struct cudaStreamAttrValue { cudaAccessPolicyWindow accessPolicyWindow{}; };
inline cudaError_t cudaDeviceSetLimit(int, size_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttribute, const cudaStreamAttrValue*) { return cudaSuccess; }

// memcpy kind / meminfo 面 stub（q4_main.cpp:415/848 消费面）。
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    *free_b = 8UL << 30;
    *total_b = 12UL << 30;  // CPU-tier stub values; reporting only
    return cudaSuccess;
}
inline cudaError_t cudaHostAlloc(void** p, size_t, unsigned) { *p = nullptr; return cudaErrorMemoryAllocation; }
inline cudaError_t cudaFreeHost(void*) { return cudaSuccess; }

#endif  // STRATA_CUDA_RUNTIME_FULL_DEFINED
