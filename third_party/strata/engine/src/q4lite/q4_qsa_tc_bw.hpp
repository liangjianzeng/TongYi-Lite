#pragma once
// engine/src/q4lite/q4_qsa_tc_bw.hpp
//
// Strata Blackwell sm_120 GQA-16 Tensor-Core QSA Prompt Attention:
//   - Pairs 2 adjacent tokens x 8 GQA query heads = 16 real query rows (100% M=16 mma.sync utilization)
//   - Streams in-CTA two-pointer merge over sorted ascending sel_ids (~96% KV overlap -> ~2x less HBM traffic,
//     zero extra global scratch, zero auxiliary kernels)
//   - 16B cp.async.cg KV staging overlapped with Tensor-Core MMAs / online softmax (<= 44 KiB SMEM -> 2 CTAs/SM)
//   - Supports kKvFp16, kKvInt8, and kKvFp8 with fused FP32 sigmoid output gate directly to `out`
//   - HI_LO split-FP16 Q+P mode for STRATA_BW_Q4_EXACT=1, single-FP16 fast mode for FAST.

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>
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

namespace strata::q4lite::gpu {

// Returns true if executed on Blackwell (when `q_proj != nullptr`, writes gated FP32 output directly to `out`;
// when `q_proj == nullptr`, writes ungated attention to `attn_or_out`). Returns false to fall back to stock path.
bool bw_qsa_prompt_tc_gqa16(const float* q,
                            const strata::kernels::QsaAttnPools& pools,
                            int kv_fmt,
                            const int32_t* ids,
                            const int32_t* steps,
                            int64_t cap,
                            const strata::kernels::QsaShapes& shapes,
                            int n_q,
                            const float* q_proj,
                            float* attn_or_out,
                            bool exact_hilo,
                            cudaStream_t stream);

}  // namespace strata::q4lite::gpu
