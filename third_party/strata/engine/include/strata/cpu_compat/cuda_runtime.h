#pragma once
// Delta D4: CPU-tier CUDA API stub (strata-q4-lite on Android/NDK and host Q4LITE_NO_GPU builds).
// The cuda-coupled q4lite headers include <cuda_runtime.h>/<cuda_fp16.h>; with no CUDA/HIP toolchain
// present these stubs supply the compile-time surface plus inline no-op / RAM-backed implementations
// so CPU-only builds compile and link. GPU execution paths are simply not taken on these builds.
// hip_compat/cuda_runtime.h is HIP-only (it includes <hip/hip_runtime.h> unconditionally) and cannot serve here.
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>

#ifndef STRATA_CUDA_ERROR_SURFACE_DEFINED
#define STRATA_CUDA_ERROR_SURFACE_DEFINED
typedef int cudaError_t;
enum cudaErrorEnum {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotSupported = 8,
    cudaErrorNotReady = 60,
    cudaErrorUnknown = 999,
};
#endif

#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__

// vector types (CUDA builtin_vector_types surface used by q4/ling32 headers)
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
inline float2 make_float2(float a, float b) { float2 v{a, b}; return v; }
inline float3 make_float3(float a, float b, float c) { float3 v{a, b, c}; return v; }
inline float4 make_float4(float a, float b, float c, float d) { float4 v{a, b, c, d}; return v; }
inline uint2 make_uint2(unsigned a, unsigned b) { uint2 v{a, b}; return v; }
inline uint3 make_uint3(unsigned a, unsigned b, unsigned c) { uint3 v{a, b, c}; return v; }
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { uint4 v{a, b, c, d}; return v; }
inline int2 make_int2(int a, int b) { int2 v{a, b}; return v; }
inline int4 make_int4(int a, int b, int c, int d) { int4 v{a, b, c, d}; return v; }

// The rest of the CUDA builtin vector-type surface (kv_q8.cu uses char4/ushort4; the full set
// mirrors builtin_vector_types so no consumer of the closure hits a missing type).
struct char1 { signed char x; };
struct char2 { signed char x, y; };
struct char4 { signed char x, y, z, w; };
struct uchar1 { unsigned char x; };
struct uchar2 { unsigned char x, y; };
struct uchar4 { unsigned char x, y, z, w; };
struct short1 { short x; };
struct short2 { short x, y; };
struct short4 { short x, y, z, w; };
struct ushort1 { unsigned short x; };
struct ushort2 { unsigned short x, y; };
struct ushort4 { unsigned short x, y, z, w; };
struct long1 { long x; };
struct long2 { long x, y; };
struct long4 { long x, y, z, w; };
struct ulong1 { unsigned long x; };
struct ulong2 { unsigned long x, y; };
struct ulong4 { unsigned long x, y, z, w; };
struct longlong1 { long long x; };
struct longlong2 { long long x, y; };
struct longlong4 { long long x, y, z, w; };
struct ulonglong1 { unsigned long long x; };
struct ulonglong2 { unsigned long long x, y; };
struct ulonglong4 { unsigned long long x, y, z, w; };
struct double1 { double x; };
struct double2 { double x, y; };
struct double4 { double x, y, z, w; };
inline char1 make_char1(signed char a) { char1 v{a}; return v; }
inline char2 make_char2(signed char a, signed char b) { char2 v{a, b}; return v; }
inline char4 make_char4(signed char a, signed char b, signed char c, signed char d) { char4 v{a, b, c, d}; return v; }
inline uchar1 make_uchar1(unsigned char a) { uchar1 v{a}; return v; }
inline uchar2 make_uchar2(unsigned char a, unsigned char b) { uchar2 v{a, b}; return v; }
inline uchar4 make_uchar4(unsigned char a, unsigned char b, unsigned char c, unsigned char d) { uchar4 v{a, b, c, d}; return v; }
inline short1 make_short1(short a) { short1 v{a}; return v; }
inline short2 make_short2(short a, short b) { short2 v{a, b}; return v; }
inline short4 make_short4(short a, short b, short c, short d) { short4 v{a, b, c, d}; return v; }
inline ushort1 make_ushort1(unsigned short a) { ushort1 v{a}; return v; }
inline ushort2 make_ushort2(unsigned short a, unsigned short b) { ushort2 v{a, b}; return v; }
inline ushort4 make_ushort4(unsigned short a, unsigned short b, unsigned short c, unsigned short d) { ushort4 v{a, b, c, d}; return v; }
inline long1 make_long1(long a) { long1 v{a}; return v; }
inline long2 make_long2(long a, long b) { long2 v{a, b}; return v; }
inline long4 make_long4(long a, long b, long c, long d) { long4 v{a, b, c, d}; return v; }
inline ulong1 make_ulong1(unsigned long a) { ulong1 v{a}; return v; }
inline ulong2 make_ulong2(unsigned long a, unsigned long b) { ulong2 v{a, b}; return v; }
inline ulong4 make_ulong4(unsigned long a, unsigned long b, unsigned long c, unsigned long d) { ulong4 v{a, b, c, d}; return v; }
inline longlong1 make_longlong1(long long a) { longlong1 v{a}; return v; }
inline longlong2 make_longlong2(long long a, long long b) { longlong2 v{a, b}; return v; }
inline longlong4 make_longlong4(long long a, long long b, long long c, long long d) { longlong4 v{a, b, c, d}; return v; }
inline ulonglong1 make_ulonglong1(unsigned long long a) { ulonglong1 v{a}; return v; }
inline ulonglong2 make_ulonglong2(unsigned long long a, unsigned long long b) { ulonglong2 v{a, b}; return v; }
inline ulonglong4 make_ulonglong4(unsigned long long a, unsigned long long b, unsigned long long c, unsigned long long d) { ulonglong4 v{a, b, c, d}; return v; }
inline double1 make_double1(double a) { double1 v{a}; return v; }
inline double2 make_double2(double a, double b) { double2 v{a, b}; return v; }
inline double4 make_double4(double a, double b, double c, double d) { double4 v{a, b, c, d}; return v; }

enum cudaEventCreateFlags {
    cudaEventDefault = 0,
    cudaEventBlockingSync = 1,
    cudaEventDisableTiming = 2,
};
enum cudaStreamFlags {
    cudaStreamDefault = 0,
    cudaStreamNonBlocking = 1,
};
inline cudaError_t cudaHostGetDevicePointer(void** dp, void* hp, unsigned) { *dp = hp; return cudaSuccess; }
// CUDA min/max builtin overloads (math.h fmin/fmax already cover the float forms).
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
// LP64 aarch64 (both NDK bionic and host glibc): int64_t IS long, so min(int64_t&, long&) must have
// an exact-match overload or every such call is ambiguous among the conversions above.
inline long min(long a, long b) { return a < b ? a : b; }
inline long max(long a, long b) { return a > b ? a : b; }
inline unsigned long min(unsigned long a, unsigned long b) { return a < b ? a : b; }
inline unsigned long max(unsigned long a, unsigned long b) { return a > b ? a : b; }
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline double rsqrt(double x) { return 1.0 / sqrt(x); }
inline int __float2int_rn(float f) { return (int)rintf(f); }
inline int __float2int_rd(float f) { return (int)floorf(f); }
inline int __float2int_ru(float f) { return (int)ceilf(f); }
inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, sizeof(u)); return u; }
inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, sizeof(f)); return f; }

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {}
};
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    int multiProcessorCount;
    int sharedMemPerBlock;
    int maxThreadsPerBlock;
    int warpSize;
    int integrated;
    int major;
    int minor;
    const char* gcnArchName;
};
struct cudaFuncAttributes {
    int sharedSizeBytes;
    int maxThreadsPerBlock;
    int ptxVersion;
    int binaryVersion;
};

inline cudaError_t cudaGetDeviceCount(int* n) { *n = 0; return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    memset(p, 0, sizeof(*p));
    p->warpSize = 32;
    p->integrated = 1;
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** ptr, size_t n) {
    *ptr = calloc(1, n ? n : 1);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
template <class T> inline cudaError_t cudaMalloc(T** ptr, size_t n) {
    void* p = calloc(1, n ? n : 1);
    *ptr = static_cast<T*>(p);
    return p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** ptr, size_t n) { return cudaMalloc(ptr, n); }
template <class T> inline cudaError_t cudaMallocHost(T** ptr, size_t n) { return cudaMalloc(ptr, n); }
inline cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) { memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline char g_cpu_stream_buf[64];   // D4 fix: dereferenceable non-null stream dummy (0x1 segfaults on deref; nullptr rejected by QSA kernels)
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = (cudaStream_t)g_cpu_stream_buf; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = (cudaStream_t)g_cpu_stream_buf; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.f; return cudaSuccess; }
template <class F> inline cudaError_t cudaFuncSetAttribute(F, int, size_t) { return cudaSuccess; }
template <class F> inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F, int, size_t) { *n = 0; return cudaSuccess; }
template <class F> inline cudaError_t cudaLaunchKernel(F, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 0; return cudaSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 0; return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    *free_b = 8UL << 30;
    *total_b = 12UL << 30;  // CPU-tier stub values; reporting only
    return cudaSuccess;
}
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
    cudaDevAttrMaxSharedMemoryPerBlock = 97,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};
#endif
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 0; return cudaSuccess; }
enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 82,
    cudaFuncAttributePreferredSharedMemoryCarveout = 97,
};
enum cudaLimit {
    cudaLimitStackSize = 0,
    cudaLimitPersistingL2CacheSize = 26,
};
inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetLimit(size_t* v, cudaLimit) { *v = 0; return cudaSuccess; }
enum cudaLaunchAttributeID {
    cudaLaunchAttributeIgnore = 0,
    cudaLaunchAttributeAccessPolicyWindow = 1,
    cudaLaunchAttributeClusterDimension = 3,
    cudaLaunchAttributeCooperative = 4,
    cudaLaunchAttributeProgrammaticStreamSerialization = 6,
    cudaLaunchAttributeProgrammaticEvent = 7,
};
union cudaLaunchAttributeValue {
    int val;
    int programmaticStreamSerializationAllowed;
    struct {
        unsigned x;
        unsigned y;
        unsigned z;
    } clusterDim;
    struct {
        void* base_ptr;
        size_t num_bytes;
        float hitRatio;
        int hitProp;
        int missProp;
    } accessPolicyWindow;
};
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
};
enum cudaAccessProperty {
    cudaAccessPropertyNormal = 0,
    cudaAccessPropertyStreaming = 1,
    cudaAccessPropertyPersisting = 2,
};
union cudaStreamAttrValue {
    int val;
    struct {
        void* base_ptr;
        size_t num_bytes;
        float hitRatio;
        int hitProp;
        int missProp;
    } accessPolicyWindow;
};
enum cudaStreamAttrID {
    cudaStreamAttributeAccessPolicyWindow = 1,
    cudaStreamAttributeSyncPolicyWindow = 2,
};
inline cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) { return cudaSuccess; }
inline cudaError_t cudaStreamGetAttribute(cudaStream_t, cudaStreamAttrID, cudaStreamAttrValue*) { return cudaSuccess; }
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    int numAttrs;
    const cudaLaunchAttribute* attrs;
};
template <class F, class... A>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, F, A&&...) { return cudaSuccess; }
template <class F>
inline cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes* a, F) {
    a->sharedSizeBytes = 0;
    a->maxThreadsPerBlock = 0;
    a->ptxVersion = 0;
    a->binaryVersion = 0;
    return cudaSuccess;
}
inline cudaError_t cudaOccupancyMaxPotentialBlockSize(int* minGrid, int* blockSize, void*, size_t, size_t, int) {
    *minGrid = 0;
    *blockSize = 0;
    return cudaSuccess;
}
// cluster-residency probe (qsa_select.cu's capacity opt-in): zero clusters -> the caller falls back
// to the one-CTA kernels, the sensible CPU-tier behavior.
template <class F> inline cudaError_t cudaOccupancyMaxActiveClusters(int* n, F, const cudaLaunchConfig_t*) {
    *n = 0;
    return cudaSuccess;
}
// address of a device-symbol stub: __constant__/__device__ objects are plain statics here, so the
// "device address" is simply their host address (the RAM-backed cudaMem*/cudaMemcpy* stubs use it).
template <class T> inline cudaError_t cudaGetSymbolAddress(void** devPtr, const T& sym) {
    *devPtr = const_cast<void*>(static_cast<const void*>(&sym));
    return cudaSuccess;
}
inline int cudaPeekAtLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "cudaSuccess" : "cudaError(stub)"; }

// --- Delta D4 extension: device builtins + CUDA graph API for CPU-shim builds (q4_engine.cu) ---
#define __launch_bounds__(...)
struct CudaDim3Obj { unsigned x = 0, y = 0, z = 0; };          // threadIdx/blockIdx: single-lane emulation (one body invocation)
struct CudaDim3Ext { unsigned x = 32, y = 1, z = 1; };         // blockDim/gridDim: NON-ZERO (D4 fix 2026-12-12 02:5x: zero dims made grid-stride loops stride-0 = infinite spin; 32 = warp-serial stride)
inline CudaDim3Obj threadIdx{}, blockIdx{};
inline CudaDim3Ext blockDim{}, gridDim{};
// D4 gap #4 fix (2026-12-12 11:2x): launch-config operands may be plain ints or dim3 → overloaded
// dim accessors for the shim's lane-replay wrapper (plain-int configs: `(128).x` was a compile error).
// 2026-12-12 21:2x K90 SSD-tier first-run: a scalar config <<<g, b>>> means CUDA grid=(g,1,1), block=(b,1,1), so the
// y/z replays must be 1 - returning v for every dim made the fallback loop run g^3 * b^3 bodies (norm_rope at 16 rows:
// 6.9e10 invocations, the warm-up spun for tens of minutes on K90).  dim3 configs read their real .y/.z below.
#define STRATA_CDIM_INT_OVERLOAD(TYPE) \
    inline unsigned _cdim_x(TYPE v) { return (unsigned) v; } \
    inline unsigned _cdim_y(TYPE v) { (void) v; return 1u; } \
    inline unsigned _cdim_z(TYPE v) { (void) v; return 1u; }
STRATA_CDIM_INT_OVERLOAD(int)
STRATA_CDIM_INT_OVERLOAD(unsigned)
STRATA_CDIM_INT_OVERLOAD(long)
STRATA_CDIM_INT_OVERLOAD(unsigned long)
inline unsigned _cdim_x(const CudaDim3Obj& v) { return v.x; }
inline unsigned _cdim_y(const CudaDim3Obj& v) { return v.y; }
inline unsigned _cdim_z(const CudaDim3Obj& v) { return v.z; }
inline unsigned _cdim_x(const CudaDim3Ext& v) { return v.x; }
inline unsigned _cdim_y(const CudaDim3Ext& v) { return v.y; }
inline unsigned _cdim_z(const CudaDim3Ext& v) { return v.z; }
inline unsigned _cdim_x(const dim3& v) { return v.x; }
inline unsigned _cdim_y(const dim3& v) { return v.y; }
inline unsigned _cdim_z(const dim3& v) { return v.z; }
inline constexpr unsigned warpSize = 32;
inline void __syncthreads() {}
inline void __threadfence() {}
inline void __threadfence_block() {}
template <class T> inline T atomicAdd(T* p, T v) { T o = *p; *p = (T)(*p + v); return o; }
template <class T> inline T atomicMax(T* p, T v) { T o = *p; if (v > o) *p = v; return o; }
template <class T> inline T atomicMin(T* p, T v) { T o = *p; if (v < o) *p = v; return o; }
template <class T> inline T atomicExch(T* p, T v) { T o = *p; *p = v; return o; }
template <class T> inline T atomicCAS(T* p, T c, T v) { T o = *p; if (o == c) *p = v; return o; }
template <class T> inline T atomicAnd(T* p, T v) { T o = *p; *p = (T)(*p & v); return o; }
template <class T> inline T atomicOr(T* p, T v) { T o = *p; *p = (T)(*p | v); return o; }
template <class T> inline T atomicXor(T* p, T v) { T o = *p; *p = (T)(*p ^ v); return o; }
template <class T> inline T atomicSub(T* p, T v) { T o = *p; *p = (T)(*p - v); return o; }
// warp shuffles / ballot: CPU tier has no lanes — identity semantics keep host-orchestration code compiling.
template <class T> inline T __shfl_sync(unsigned, T v, int, int = 32) { return v; }
template <class T> inline T __shfl_xor_sync(unsigned, T v, int, int = 32) { return v; }
template <class T> inline T __shfl_up_sync(unsigned, T v, int, int = 32) { return v; }
template <class T> inline T __shfl_down_sync(unsigned, T v, unsigned, int = 32) { return v; }
inline unsigned __ballot_sync(unsigned, int pred) { return pred ? 0xFFFFFFFFu : 0u; }
// dp4a: signed-byte 4-way dot product with accumulate (real CUDA semantics; used on CPU decode paths).
inline int __dp4a(int a, int b, int c) {
    int s = c;
    for (int i = 0; i < 4; ++i) {
        const int ba = (int)(signed char)(unsigned char)((a >> (8 * i)) & 0xFF);
        const int bb = (int)(signed char)(unsigned char)((b >> (8 * i)) & 0xFF);
        s += ba * bb;
    }
    return s;
}
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s) {
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned sel = (s >> (4 * i)) & 0x7u;
        const unsigned src = (sel & 4u) ? ((b >> (8 * (sel & 3u))) & 0xFFu) : ((a >> (8 * (sel & 3u))) & 0xFFu);
        r |= src << (8 * i);
    }
    return r;
}
template <class T> inline T __ldg(const T* p) { return *p; }
inline float __expf(float x) { return expf(x); }
inline float __logf(float x) { return logf(x); }

enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
};
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
};
enum cudaGraphNodeType {
    cudaGraphNodeTypeKernel = 0,
    cudaGraphNodeTypeMemset = 2,
    cudaGraphNodeTypeGraph = 4,
    cudaGraphNodeTypeConditional = 8,
};
enum cudaGraphCondType {
    cudaGraphCondTypeIf = 0,
    cudaGraphCondTypeWhile = 1,
    cudaGraphCondTypeSwitch = 2,
};
enum cudaGraphCondAssign {
    cudaGraphCondAssignDefault = 0,
    cudaGraphCondAssignNull = 1,
};
typedef struct CUgraph_st* cudaGraph_t;
typedef struct CUgraphExec_st* cudaGraphExec_t;
typedef struct CUgraphNode_st* cudaGraphNode_t;
typedef struct CUgraphConditionalHandle_st* cudaGraphConditionalHandle;
struct cudaKernelNodeParams {
    void* func;
    dim3 gridDim;
    dim3 blockDim;
    size_t sharedMemBytes;
    void** kernelParams;
    void** extra;
};
struct cudaChildGraphNodeParams {
    cudaGraph_t graph;
};
// Conditional-node params (CUDA 12.4+ graph conditionals; q4_engine.cu's cond-loop graph path).
struct cudaGraphConditionalNodeParams {
    cudaGraphConditionalHandle handle;
    cudaGraphCondType type;
    size_t size;
    void** args;
    cudaGraph_t* phGraph_in;
    cudaGraph_t* phGraph_out;
};
// The real cudaGraphNodeParams carries the node type plus a union of the per-type param structs;
// q4_engine.cu writes cparams.type / cparams.conditional.{handle,type,size,phGraph_out}.
struct cudaGraphNodeParams {
    cudaGraphNodeType type;
    union {
        cudaKernelNodeParams kernel;
        cudaChildGraphNodeParams childGraph;
        cudaGraphConditionalNodeParams conditional;
    };
};
inline cudaError_t cudaGraphCreate(cudaGraph_t* g, unsigned) { *g = nullptr; return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
template <class... A> inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t, A&&...) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
inline cudaError_t cudaGraphAddNode(cudaGraphNode_t* node, cudaGraph_t, const cudaGraphNode_t*, size_t, const cudaGraphNodeParams*) { *node = nullptr; return cudaSuccess; }
// The call site (q4_engine.cu) passes the child graph directly, not a cudaChildGraphNodeParams*.
template <class... A> inline cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t* node, cudaGraph_t, A&&...) { *node = nullptr; return cudaSuccess; }

// CUDA 12.8 graph capture-info / edge-data surface (verify_kernels.cu's pdl_launch_ok probe;
// CUDART_VERSION 12060 here takes the _v3 branch).  No capture ever happens on the CPU tier:
// status None + zero deps makes the probe fall back to the ordinary launch path.
enum cudaGraphDependencyType {
    cudaGraphDependencyTypeDefault = 0,
    cudaGraphDependencyTypeProgrammatic = 1,
};
struct cudaGraphEdgeData {
    cudaGraphDependencyType type;
    unsigned from_port;
    unsigned to_port;
};
inline cudaError_t cudaStreamGetCaptureInfo(cudaStream_t, cudaStreamCaptureStatus* s, cudaGraph_t*, cudaGraphNode_t*, const cudaGraphNode_t**, const cudaGraphEdgeData**, size_t* n) {
    if (s) *s = cudaStreamCaptureStatusNone;
    if (n) *n = 0;
    return cudaSuccess;
}
inline cudaError_t cudaStreamGetCaptureInfo_v3(cudaStream_t, cudaStreamCaptureStatus* s, cudaGraph_t*, cudaGraphNode_t*, const cudaGraphNode_t**, const cudaGraphEdgeData**, size_t* n) {
    if (s) *s = cudaStreamCaptureStatusNone;
    if (n) *n = 0;
    return cudaSuccess;
}
inline cudaError_t cudaGraphNodeGetType(cudaGraphNode_t, cudaGraphNodeType* t) {
    if (t) *t = cudaGraphNodeTypeKernel;
    return cudaSuccess;
}
template <class A, class B> inline cudaError_t cudaGraphSetConditional(A, B) { return cudaSuccess; }
// Variadic: the call site uses the 4-arg form (handle, graph, flags, assign-mode); the stub is a
// no-op, so the exact CUDA-version signature split does not matter here.
template <class... A> inline cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* h, A&&...) { *h = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) { *g = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
// ============================================================================================================================
// Delta D4 round 2 (stub convergence 2026-12-12): CPU-tier arch marker, attribute / constant macros,
// the remaining device builtins, host-alloc + memcpyToSymbol + driver-entry-point runtime surface.
// ============================================================================================================================

// sm_64-equivalent CPU-tier marker.  Every "device asm" guard of the form (__CUDA_ARCH__ >= 700/750/800/890/900/1200)
// guards OUT (aarch64 clang/GCC have no 'l'/'f'/'+f' inline-asm constraints), while the "< 700 / < 800"
// register-copy and early-return guards guard IN.  cu_to_cpu_shim.py restores this same value after its
// q4_hc_bf16_prefill.cuh __CUDA_ARCH__ 0 wrap — keep the two in sync.
#ifndef __CUDA_ARCH__
#define __CUDA_ARCH__ 640
#endif

// Element count for the `extern __shared__ NAME[]` declarations cu_to_cpu_shim.py rewrites into
// `static NAME[Q4_CPU_SMEM_ELEMS]` per-function scratch (an extern declaration alone would be an
// undefined link symbol on the CPU tier).  2^18 elements covers every shared-memory plan of the
// closure (the largest is ~161 KB of unsigned char; the largest float plan is ~0.4 MB).
#define Q4_CPU_SMEM_ELEMS (1 << 18)

// GNU attribute form, NOT alignas(N): alignas is a standard attribute that clang/GCC reject in the
// middle of a decl-specifier-seq ("static alignas(16) float x[]" -> "attribute list cannot appear
// here" / "standard attributes in middle of decl-specifiers"), and it cannot apply to types at all.
// __attribute__((aligned(N))) is accepted in every position CUDA's __align__ appears (verified on
// NDK r28 clang and host GCC 13, variable decls, static locals and typedefs alike).
#define __align__(N) __attribute__((aligned(N)))
#define __noinline__
#define __constant__ static

#ifndef CUDART_VERSION
#define CUDART_VERSION 12060   // enables the CUDART_VERSION-gated host paths (nv8211.hpp, mega_launch_pdl, vmm.cpp)
#endif

inline void __trap() {}
inline void __syncwarp(unsigned = 0xFFFFFFFFu) {}
// generic-to-shared address conversion: on the CPU tier every address is already usable as-is
inline unsigned __cvta_generic_to_shared(const void* p) {
    return static_cast<unsigned>(reinterpret_cast<uintptr_t>(p));
}
inline void __nanosleep(unsigned) {}
inline void __threadfence_system() {}
inline unsigned __activemask() { return 0xFFFFFFFFu; }
// warp-wide reductions under identity semantics (the CPU tier has no lanes: every lane is this thread).
template <class T> inline T __any_sync(unsigned, T pred) { return pred; }
template <class T> inline T __all_sync(unsigned, T pred) { return pred; }
inline unsigned __match_any_sync(unsigned, int) { return 0xFFFFFFFFu; }
inline unsigned __match_any_sync(unsigned, unsigned v) { (void)v; return 0xFFFFFFFFu; }
inline unsigned __popc(unsigned x) { return (unsigned)__builtin_popcount(x); }
inline unsigned __clz(unsigned x) { return x ? (unsigned)__builtin_clz(x) : 32u; }

// SIMD video intrinsics (qsa_prompt_attn.cu's Q4 dequant nibble math): per-lane modular
// add/sub - CUDA's __vaddN/__vsubN do not propagate borrow between lanes.
inline unsigned __vadd2(unsigned a, unsigned b) {
    unsigned r = 0;
    for (int i = 0; i < 2; ++i) r |= (((a >> (i * 16)) + (b >> (i * 16))) & 0xFFFFu) << (i * 16);
    return r;
}
inline unsigned __vsub2(unsigned a, unsigned b) {
    unsigned r = 0;
    for (int i = 0; i < 2; ++i) r |= (((a >> (i * 16)) - (b >> (i * 16))) & 0xFFFFu) << (i * 16);
    return r;
}
inline unsigned __vadd4(unsigned a, unsigned b) {
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (((a >> (i * 8)) + (b >> (i * 8))) & 0xFFu) << (i * 8);
    return r;
}
inline unsigned __vsub4(unsigned a, unsigned b) {
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (((a >> (i * 8)) - (b >> (i * 8))) & 0xFFu) << (i * 8);
    return r;
}
// warp-wide reductions (verify_kernels.cu): the CPU tier has no warp; the predicate itself is the
// best single-thread stand-in (these kernels are launch-stripped and never executed here anyway).
inline bool __syncthreads_or(bool p) { return p; }
inline bool __syncthreads_and(bool p) { return p; }
// float/double -> int conversions with directed rounding modes (kv_q4.cu's __float2int_rz and
// siblings).  __float2int_rn/rd/ru already exist above; only the missing modes/types are added.
inline int __float2int_rz(float f) { return (int) truncf(f); }
inline unsigned __float2uint_rn(float f) { return (unsigned) nearbyintf(f); }
inline unsigned __float2uint_ru(float f) { return (unsigned) ceilf(f); }
inline unsigned __float2uint_rd(float f) { return (unsigned) floorf(f); }
inline unsigned __float2uint_rz(float f) { return (unsigned) truncf(f); }
inline int __double2int_rn(double f) { return (int) nearbyint(f); }
inline int __double2int_ru(double f) { return (int) ceil(f); }
inline int __double2int_rd(double f) { return (int) floor(f); }
inline int __double2int_rz(double f) { return (int) trunc(f); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline unsigned __brev(unsigned x) { return __builtin_bswap32(x); }
inline int __mul24(int a, int b) { return (int)((unsigned)a * (unsigned)b); }
inline unsigned __umul24(unsigned a, unsigned b) { return a * b; }

inline int __float_as_int(float f) { int i; memcpy(&i, &f, sizeof(i)); return i; }
inline float __int_as_float(int i) { float f; memcpy(&f, &i, sizeof(f)); return f; }
inline float __int2float_rn(int i) { return (float)i; }
inline float __int2float_rn(unsigned i) { return (float)i; }
inline double __int2float_rn(long long i) { return (double)i; }

// round-to-nearest float ops (plain arithmetic on the CPU tier; the _rn forms differ from the plain
// forms only in the rounding of fused expressions, which the CPU tier does not contract here)
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }

// rounding-mode float/double ops (qsa_select.cu's tf32 hi/lo accumulations): the CPU tier does not
// model directed rounding, so every mode is plain arithmetic - the same stance as the _rn forms.
inline float __fadd_ru(float a, float b) { return a + b; }
inline float __fadd_rd(float a, float b) { return a + b; }
inline float __fadd_rz(float a, float b) { return a + b; }
inline float __fsub_ru(float a, float b) { return a - b; }
inline float __fsub_rd(float a, float b) { return a - b; }
inline float __fsub_rz(float a, float b) { return a - b; }
inline float __fmul_ru(float a, float b) { return a * b; }
inline float __fmul_rd(float a, float b) { return a * b; }
inline float __fmul_rz(float a, float b) { return a * b; }
inline float __fdiv_ru(float a, float b) { return a / b; }
inline float __fdiv_rd(float a, float b) { return a / b; }
inline float __fdiv_rz(float a, float b) { return a / b; }
inline float __fmaf_ru(float a, float b, float c) { return fmaf(a, b, c); }
inline float __fmaf_rd(float a, float b, float c) { return fmaf(a, b, c); }
inline float __fmaf_rz(float a, float b, float c) { return fmaf(a, b, c); }
inline float __fsqrt_rn(float a) { return sqrtf(a); }
inline float __fsqrt_ru(float a) { return sqrtf(a); }
inline float __fsqrt_rd(float a) { return sqrtf(a); }
inline float __fsqrt_rz(float a) { return sqrtf(a); }
inline double __dadd_rn(double a, double b) { return a + b; }
inline double __dadd_ru(double a, double b) { return a + b; }
inline double __dadd_rd(double a, double b) { return a + b; }
inline double __dadd_rz(double a, double b) { return a + b; }
inline double __dsub_rn(double a, double b) { return a - b; }
inline double __dsub_ru(double a, double b) { return a - b; }
inline double __dsub_rd(double a, double b) { return a - b; }
inline double __dsub_rz(double a, double b) { return a - b; }
inline double __dmul_rn(double a, double b) { return a * b; }
inline double __dmul_ru(double a, double b) { return a * b; }
inline double __dmul_rd(double a, double b) { return a * b; }
inline double __dmul_rz(double a, double b) { return a * b; }
inline double __ddiv_rn(double a, double b) { return a / b; }
inline double __ddiv_ru(double a, double b) { return a / b; }
inline double __ddiv_rd(double a, double b) { return a / b; }
inline double __ddiv_rz(double a, double b) { return a / b; }
inline double __dfma_rn(double a, double b, double c) { return fma(a, b, c); }
inline double __dfma_ru(double a, double b, double c) { return fma(a, b, c); }
inline double __dfma_rd(double a, double b, double c) { return fma(a, b, c); }
inline double __dfma_rz(double a, double b, double c) { return fma(a, b, c); }
inline double __dsqrt_rn(double a) { return sqrt(a); }
inline double __dsqrt_ru(double a) { return sqrt(a); }
inline double __dsqrt_rd(double a) { return sqrt(a); }
inline double __dsqrt_rz(double a) { return sqrt(a); }
inline float __double2float_rn(double d) { return (float) d; }
inline float __double2float_ru(double d) { return (float) d; }
inline float __double2float_rd(double d) { return (float) d; }
inline float __double2float_rz(double d) { return (float) d; }

// funnel shifts over the 64-bit {hi, lo} pair; s == 0 is undefined in CUDA, defined here as the identity.
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned s) {
    return s ? ((lo >> s) | (hi << ((sizeof(unsigned) * 8u) - s))) : lo;
}
inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s) {
    return s ? ((lo << s) | (hi >> ((sizeof(unsigned) * 8u) - s))) : lo;
}
inline unsigned __funnelshift_lc(unsigned lo, unsigned hi, unsigned s) {
    return __funnelshift_l(lo, hi, s);   // the carry-out bit is not kept (CPU tier)
}

// cached global loads: plain reads on the CPU tier
template <class T> inline T __ldcg(const T* p) { return *p; }
template <class T> inline T __ldcs(const T* p) { return *p; }
template <class T> inline T __ldcv(const T* p) { return *p; }
template <class T> inline T __ldlu(const T* p) { return *p; }

// host-pinned allocation: cudaMalloc semantics (the CPU tier has no pageable/device split)
enum cudaHostAllocFlag {
    cudaHostAllocDefault = 0x00,
    cudaHostAllocPortable = 0x01,
    cudaHostAllocMapped = 0x02,
    cudaHostAllocWriteCombined = 0x04,
};
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { return cudaMalloc(p, n); }
template <class T> inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned) { return cudaMalloc(p, n); }

// constant-symbol write: a plain memcpy into the (static) __constant__ object of this TU
template <class T>
inline cudaError_t cudaMemcpyToSymbol(const T& sym, const void* src, size_t count, size_t = 0,
                                      cudaMemcpyKind = cudaMemcpyHostToDevice) {
    memcpy(const_cast<void*>(static_cast<const void*>(&sym)), src, count);
    return cudaSuccess;
}
template <class T>
inline cudaError_t cudaMemcpyFromSymbol(void* dst, const T& sym, size_t count, size_t = 0,
                                        cudaMemcpyKind = cudaMemcpyDeviceToHost) {
    memcpy(dst, static_cast<const void*>(&sym), count);
    return cudaSuccess;
}

// driver-entry-point query (CUDA 12.x virtual-memory API): the CPU tier has no driver library, so the
// query succeeds with a null entry point — vmm.cpp / expert_cache.cpp take their "no VMM" fallback path.
typedef enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointErrorInvalidSymbol = -1,
    cudaDriverEntryPointErrorNotSupported = -2,
    cudaDriverEntryPointSuccess = 0,
} cudaDriverEntryPointQueryResult;
enum cudaDriverEntryPointFlag { cudaEnableDefault = 1 };
inline cudaError_t cudaGetDriverEntryPoint(const char*, void** func, unsigned long long,
                                           cudaDriverEntryPointQueryResult* q) {
    *func = nullptr;
    *q = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}
inline cudaError_t cudaGetDriverEntryPointByVersion(const char*, void** func, int, unsigned long long,
                                                    cudaDriverEntryPointQueryResult* q) {
    *func = nullptr;
    *q = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}

#define STRATA_CUDA_RUNTIME_FULL_DEFINED
