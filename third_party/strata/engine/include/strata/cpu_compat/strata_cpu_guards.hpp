// strata_cpu_guards.hpp - CPU-tier stand-ins for the namespace members that upstream guards behind
// __CUDACC__ / __HIPCC__, plus the force-include anchor for every CPU-shim translation unit.
//
// Force-included FIRST in every strata-q4-lite TU on the CPU tier (see the _q4_no_gpu branch of
// src/q4lite/CMakeLists.txt).  Two jobs:
//
//  1. Include-order repair.  Several engine headers are included by .cu sources BEFORE
//     <cuda_runtime.h> (strata/kernels/dp4a.hpp, strata/kernels/pdl.hpp, strata/core/nv8211.hpp's
//     CUDART_VERSION gate, ...).  On the GPU tier nvcc predefines the device surface; here they
//     would fail to parse ("unknown type name '__device__'", discarded declarations, downstream
//     "not declared in this scope" cascades).  Pulling cpu_compat/cuda_runtime.h in first gives
//     every TU the __device__ / __forceinline__ / __nanosleep / CUDART_VERSION surface up front.
//
//  2. __CUDACC__-guarded namespace members.  q4_bw.hpp defines the Blackwell primitives inside
//     #if defined(__CUDACC__) && !defined(STRATA_USE_HIP) (q4_bw.hpp:524+), and mrope.hpp guards
//     mrope_pos / rope_tab_cs behind __CUDACC__ || __HIPCC__ - none of which ever opens on the CPU
//     tier, while the kernel bodies that call them still compile (launch stripping keeps bodies).
//     The definitions below mirror each original's non-device (#else) fallback semantics exactly.
//     They live in the same namespaces, and because the upstream definitions are guard-excluded
//     here, no redefinition can occur.
#pragma once

#include "cuda_runtime.h"

#include <utility>

// ---- strata::kernels: M-RoPE device helpers (mrope.hpp guards them out on the CPU tier).
// mrope.hpp is #pragma-once: including it here first makes the later include in q4_batch_bw.cu a
// no-op, so these are the only definitions of rope_tab_cs / mrope_pos on this tier.
#include <strata/kernels/mrope.hpp>

#if !defined(__CUDACC__) && !defined(__HIPCC__)
namespace strata::kernels {

__device__ __forceinline__ int mrope_pos(const int32_t* tab, int pos, int pair) {
    return tab ? __ldg(tab + (size_t) pos * 3 + pair % 3) : pos;
}

__device__ __forceinline__ bool rope_tab_cs(const RopeTab& t, int p, int pair, float& c, float& s) {
    if (t.cos == nullptr || p < 0 || p >= t.max_pos) return false;
    c = __ldg(t.cos + (size_t) p * 32 + pair);
    s = __ldg(t.sin + (size_t) p * 32 + pair);
    return true;
}

}  // namespace strata::kernels
#endif

// ---- strata::kernels: the PDL surface.  pdl.hpp wraps kPdlPrefetch / pdl_launch_ok / pdl_wait /
// pdl_trigger / launch_pdl in #if (defined(__CUDACC__) || defined(__HIPCC__)) (opened at pdl.hpp:34,
// closed just before the namespace end), so none of them exist on the CPU tier - while dflash2.cu's
// kernel bodies and host launchers still call them unconditionally.  Mirrors of the originals'
// non-device behavior: kPdlPrefetch takes the __CUDA_ARCH__ < 700 value (false, consistent with
// this tier's sm_64 marker); pdl_wait / pdl_trigger have empty bodies below sm_90 anyway;
// launch_pdl loses the <<<>>> and the PDL-attribute branch and becomes the direct kernel call -
// exactly the "ordinary launch" path the original falls back to when pdl_launch_ok is false.
#if !defined(__CUDACC__) && !defined(__HIPCC__)
namespace strata::kernels {

inline constexpr bool kPdlPrefetch = false;

// Declaration only: verify_kernels.cu (in the CPU closure since round 6) DEFINES pdl_launch_ok;
// an inline definition here would collide with it in that TU ("redefinition" under GCC).  Callers
// link against verify_kernels.o for the real (always-false-on-CPU) implementation; the declaration
// keeps TUs that call it without including verify_kernels.hpp compiling.
bool pdl_launch_ok(const void*, cudaStream_t);

__device__ __forceinline__ void pdl_wait() {}

__device__ __forceinline__ void pdl_trigger() {}

// agent-51 defect-4 (2026-12-13, §4.2-4): geometry-preserving replay.  The previous mirror dropped
// grid/block and invoked the kernel body ONCE with whatever stale blockIdx/threadIdx the globals held
// (they default to {0,0,0}, cuda_runtime.h:337) — a kernel that computes its row/lane from blockIdx/
// threadIdx (e.g. gemv_sk_kernel NT=1 via launch_gemv_nt, ling32_kernels.cu:85-88: row = blockIdx.x*4 +
// threadIdx.x>>5) then produced a single row's result and left the rest of `out` stale/zero.  This mirror
// now replays the full grid×block, exactly like the shim's lane-replay wrapper for <<<>>> launches
// (cu_to_cpu_shim.py): each body invocation gets the matching global blockIdx/threadIdx (and blockDim/
// gridDim, which kernels read for grid-stride strides and is_last checks).  Direct (non-macro) launch_pdl
// call sites are rewritten to <<<>>> by the shim pre-pass and never reach here; the consumers that do are
// macro-internal launch_pdl (qsa_decode_attn.cu STRATA_ATTN_* macros, dflash2.cu DF2_*_CASE macros —
// cu_to_cpu_shim.py skips macro bodies) and any unshimmed TU.
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args&&... args) {
    (void)smem; (void)stream;
    for (unsigned bi = 0; bi < grid.x; ++bi)
        for (unsigned bj = 0; bj < grid.y; ++bj)
            for (unsigned bk = 0; bk < grid.z; ++bk)
                for (unsigned ti = 0; ti < block.x; ++ti)
                    for (unsigned tj = 0; tj < block.y; ++tj)
                        for (unsigned tk = 0; tk < block.z; ++tk) {
                            blockIdx = CudaDim3Obj{bi, bj, bk};
                            threadIdx = CudaDim3Obj{ti, tj, tk};
                            gridDim = CudaDim3Ext{grid.x, grid.y, grid.z};
                            blockDim = CudaDim3Ext{block.x, block.y, block.z};
                            kernel(std::forward<Args>(args)...);
                        }
}

}  // namespace strata::kernels
#endif

// ---- strata::q4lite::bw: Blackwell device primitives (q4_bw.hpp guards them out on the CPU
// tier).  Bodies mirror the originals' __CUDA_ARCH__-excluded fallback paths.
namespace strata::q4lite::bw {

// Exact IEEE-754 int-to-float over [-2^22, +2^22] via the 0x4B400000 bias trick (q4_bw.hpp #else).
__host__ __device__ __forceinline__ float i32_to_f32_fast_0x4B400000(int32_t x) {
    const uint32_t biased = static_cast<uint32_t>(x + 0x4B400000);
    float f;
    std::memcpy(&f, &biased, sizeof(f));
    return f - 12582912.0f;
}

// Branchless 3-prmt.b32 codebook lookup of 4 4-bit indices against a 16-byte signed table.
// Same arithmetic as the CUDA original; __byte_perm is the stub's byte_perm.
__device__ __forceinline__ uint32_t prmt_lut16_s8x4(uint32_t idx_bytes_0_to_15, const uint32_t lut[4]) {
    const uint32_t sel_lo = ((idx_bytes_0_to_15 & 0x07u) << 0) |
                            (((idx_bytes_0_to_15 >> 8) & 0x07u) << 4) |
                            (((idx_bytes_0_to_15 >> 16) & 0x07u) << 8) |
                            (((idx_bytes_0_to_15 >> 24) & 0x07u) << 12);
    const uint32_t lo8 = __byte_perm(lut[0], lut[1], sel_lo);
    const uint32_t hi8 = __byte_perm(lut[2], lut[3], sel_lo);
    const uint32_t hi_flag = (idx_bytes_0_to_15 >> 3) & 0x01010101u;
    const uint32_t mux_sel = (0x00u + ((hi_flag & 0xFFu) ? 4u : 0u)) |
                             ((0x01u + (((hi_flag >> 8) & 0xFFu) ? 4u : 0u)) << 4) |
                             ((0x02u + (((hi_flag >> 16) & 0xFFu) ? 4u : 0u)) << 8) |
                             ((0x03u + (((hi_flag >> 24) & 0xFFu) ? 4u : 0u)) << 12);
    return __byte_perm(lo8, hi8, mux_sel);
}

// PDL pre-wait fence: no griddepcontrol on the CPU tier, so nothing to fence (original #else).
__device__ __forceinline__ uint32_t pdl_wait_fenced(uint32_t preloaded_weight_word) {
    (void)preloaded_weight_word;
    return 0;
}

__device__ __forceinline__ void pdl_launch_dependents() {}

// Streamed 16B load: the original's __CUDA_ARCH__ branch is __ldcs; on the CPU tier that is a
// plain read (the stub's __ldcs dereferences).
__device__ __forceinline__ uint4 ld_global_evict_first_v4(const void* ptr) {
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

// INT8 Tensor Core m16n8k32: the original's < sm_80 fallback is a copy of c into d.
__device__ __forceinline__ void sm120_mma_s8_m16n8k32(
    int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int32_t (&c)[4]) {
    (void)a; (void)b;
    for (int i = 0; i < 4; ++i) d[i] = c[i];
}

// Blackwell block-scaled NVFP4 m16n8k64: the original's non-120a fallback is a copy of c into d.
__device__ __forceinline__ void sm120a_mma_mxf4nvf4_m16n8k64(
    float (&d)[4], const uint32_t (&a_e2m1)[4], const uint32_t (&b_e2m1)[2], const float (&c)[4],
    uint32_t sfa_ue4m3x4, uint32_t sfb_ue4m3x4) {
    (void)a_e2m1; (void)b_e2m1; (void)sfa_ue4m3x4; (void)sfb_ue4m3x4;
    for (int i = 0; i < 4; ++i) d[i] = c[i];
}

}  // namespace strata::q4lite::bw