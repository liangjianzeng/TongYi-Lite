// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#if defined(STRATA_BACKEND_OPENCL)
// WP2.2 tier-1 conditioning (audit S13 :43): the opencl tier resolves this include through the
// opencl_compat same-name header surface (S4 include-path mechanism, hip_compat precedent
// q4_halo.hpp:18; include path = CMakeLists.txt:356-359). The S10 same-name header family is a
// batch-0 common prerequisite and is NOT landed yet: until it lands, an opencl-tier build fails
// at cuda-name resolution on this line (registered unconfirmed). All other tiers: guard false,
// byte-identical include line.
#include <cuda_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include <cstdint>

namespace strata::q4lite::gpu {

// out[t * out_stride + r] = sum_k W[r][k] * x[t * K + k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); N >= 1 tokens (chunked by 16 above 16), K % 256 == 0.
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// out[t * out_stride + r] = silu(Wg[r] . x[t]) * (Wu[r] . x[t]) over two packed S8_K matrices (shared-expert gate + up), N >= 1 tokens, K % 256 == 0.
void gemv2_swiglu_s8_split(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// the same over the file form of an S8_K matrix (262-byte superblocks), bit-identical to gemv_s8_split of the packed copy; N = 1..4, K % 256 == 0
void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
