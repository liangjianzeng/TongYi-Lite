#ifndef HTP_MATMUL_OPS_H
#define HTP_MATMUL_OPS_H

#include <stdint.h>
#include <stddef.h>
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- HMX Tile Constraints ---
#define HTP_MM_HMX_TILE_N_COLS 32
#define HTP_MM_HMX_TILE_N_ROWS 32
#define HTP_MM_HMX_TILE_SIZE   (32 * 32 * sizeof(__fp16)) // 2048 bytes
#define HTP_MM_HMX_TILE_N_ELMS 1024
#define HTP_MM_HMX_MIN_NROWS   4
// 补回丢失常量（HEAD matmul-ops.h:21-22 逐字；值锚 HEAD）。注：HEAD 同块的
// W8A8_KGROUP(2048u)/W8A8_KGROUP_TILES(64u) 在 worktree 移驻 hmx-mm-w8a8-kernels.h:19-20
// （KGROUP_TILES=64、KGROUP=TILES*32=2048，值同），故此处只补真正丢失的两条。
#define HTP_MM_HMX_WEIGHT_B_TILE_SIZE 1024
#define HTP_MM_HMX_BIAS_BANK_SIZE     256
#define HTP_MM_HMX_ROUTED_MAX_K (INT32_MAX / HTP_MM_HMX_TILE_SIZE)
// --- 补回 W8A8 KGROUP 常量（guarded 副本；HEAD matmul-ops.h:21-22 块）---
// worktree 驻所：hmx-mm-w8a8-kernels.h:19-20（同名同值：TILES=64、KGROUP=TILES*32=2048，
// 见该处 :8-18 推导注记）。Stage 2 补回的 htp_mm_hmx_vtcm_layout_build_core 引用
// HTP_MM_HMX_W8A8_KGROUP，而本头 include 图不覆盖该处 → guarded 附加；C 同文重复定义合法。
#ifndef HTP_MM_HMX_W8A8_KGROUP_TILES
#define HTP_MM_HMX_W8A8_KGROUP_TILES 64
#define HTP_MM_HMX_W8A8_KGROUP       (HTP_MM_HMX_W8A8_KGROUP_TILES * 32)
#endif

// MoE（MUL_MAT_ID）的保守 HVX-first 上界（token 数）。它只在会话的 HVX context 少于
// HTP_MOE_HVX_WINDOW_NHVX_PLATEAU 时作为回退；>= 该门槛的会话使用
// HTP_MOE_HVX_WINDOW_PLATEAU=32（见 htp-common.h 的 htp_moe_hvx_first_window）。
//
// 为什么和 dense matmul 的 HTP_MM_HMX_MIN_NROWS 分开：HMX 的 M tile 是硬性 32 行
// （HTP_MM_HMX_TILE_N_ROWS），而 `hmx_mm_op_matmul_id()` 对**每个专家**做
// `m_padded = align_up(该专家的行数, 32)`。MoE decode 里每个专家平均只分到
// **1.6 行**（实测：n=5 时每层 24.7 个不同专家、5 个 token），padding 到 32
// 就是 20 倍放大。HVX 按 K 维切线程、按行处理，没有这个浪费。
//
// 12 来自 #27 在 6 HVX context 上的测量（test-backend-ops perf，q3_K / n_mats=88 /
// n_used=8 / m=512 / k=2048，`exps/hmx-threshold-20261106/`）：
//   n<=4  : HMX 未准入（沿用 dense 的 HTP_MM_HMX_MIN_NROWS = 4），HVX 108~193 us
//   n=5   : HMX 1022 us vs HVX 263 us  → HMX 慢 3.9 倍
//   n=12  : HMX 2086 us vs HVX 476 us  → HMX 慢 4.4 倍
// 但 n>=13 并非「HVX 装不下」：同二进制 A/B（nubia v79, 6 HVX）实测 n=18 -76.1%、
// n=32 -67.4%、n=64 不变。真正装不下的是非广播 `down` @ n=64（tiled activation
// ≈9.4 MiB > 8 MB），由 solver 判 UNSUPPORTED 后回退 HMX。因此 6+ HVX context 的
// 会话把窗口放宽到 32；12 只保留给 context 更少的会话。
#define HTP_MM_MOE_HMX_MIN_NROWS 12

#define HTP_MM_WEIGHT_TILE_K_Q2_0             64
#define HTP_MM_WEIGHT_TILE_SIZE_Q2_0          HTP_TENSOR_TILE_SIZE_Q2_0
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0  640
#define HTP_MM_WEIGHT_TILE_K_IQ2_NL           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ2_NL        HTP_TENSOR_TILE_SIZE_IQ2_NL
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ2_NL 640
#define HTP_MM_WEIGHT_TILE_K_IQ3_NL               64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ3_NL            HTP_TENSOR_TILE_SIZE_IQ3_NL
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ3_NL    896
#define HTP_MM_WEIGHT_TILE_K_IQ2_NL_G16           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ2_NL_G16        HTP_TENSOR_TILE_SIZE_IQ2_NL_G16
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ2_NL_G16 640
#define HTP_MM_WEIGHT_TILE_K_IQ3_NL_G16           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ3_NL_G16        HTP_TENSOR_TILE_SIZE_IQ3_NL_G16
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ3_NL_G16 896
#define HTP_MM_WEIGHT_TILE_K_IQ5_NL_G16           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ5_NL_G16        HTP_TENSOR_TILE_SIZE_IQ5_NL_G16
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ5_NL_G16 1408

// --- Activation Tiled Block Sizes (including padding) ---
#define HTP_MM_ACT_BLOCK_K               128
#define HTP_MM_ACT_TILE_SIZE_Q8_0        1152
#define HTP_MM_ACT_TILE_SIZE_Q8_1        1280
#define HTP_MM_ACT_SB256_SIZE_Q8_1_S16   384
#define HTP_MM_ACT_B128_SIZE_Q8_COMPACT  256
#define HTP_MM_ACT_TILE_SIZE_F16         2048

// Compact scalar-broadcast Q8_1_S16 activation super-block (256 k-elements = 8 x 32-k tiles = 384 B).
// Used by Q2_K HVX kernels (vrmpy(Vub, Rb) + vdmpy(Vh, Rh)), cutting K=2048 activations from 80 KiB
// to 3 KiB/row so 7 speculative decode rows (21 KiB) stay 100% resident in the 32 KiB L1D cache.
// Half 0 writes q[0..127], sums[0..3], d_f32 + zero pad[92]; half 1 writes q[128..255], sums[4..7]
// (disjoint byte ranges for lock-free block-parallel quantization).
struct htp_q8_1_s16_sb256 {
    int8_t  q[256];    // [0..255]   8 x 32 contiguous int8 quants (both 128B halves HVX-aligned)
    int32_t sums[8];   // [256..287] 8 packed (sum_hi16 << 16 | (sum_lo16 & 0xFFFF)) half-sums
    float   d_f32;     // [288..291] exact float value of the FP16 super-block scale d_a
    uint8_t pad[92];   // [292..383] zero-padded to 384 B (3 x 128B HVX vectors)
};

// Compact scalar-broadcast Q8_0/Q8_1 activation block (128 k-elements = 4 x 32-k blocks = 256 B).
// Used by Q3_K, Q4_0, IQ4_NL, Q4_1/Q4_K, Q5_K, Q6_K, Q8_0, and IQ3_XXS HVX kernels with vrmpy(Vub, Rb), replacing 4608-5120 B
// replicated HVX vector blocks with 256 B (192 B active = 3 x 64B cache lines per 128-k block).
// Cuts K=2048 activations from 72-80 KiB/row to 4 KiB/row (3 KiB active/row; 6 spec-verify rows
// touch 18 KiB <= 32 KiB L1D) and eliminates 32-40 HVX activation vmem loads per 32-k tile.
// Each 128-k block is 256B-aligned and self-contained for lock-free block-parallel quantization.
struct htp_q8_compact_b128 {
    int8_t   q[128];       // [0..127]   4 x 32 contiguous int8 quants (128B HVX-aligned)
    uint32_t ds_f16[4];    // [128..143] 4 x packed ((s_f16 << 16) | d_f16) raw fp16 (exact v_act[8], v_act[9])
    int32_t  sum_lo16[4];  // [144..159] 4 x int32 sum of k[0..15]  (for Q6_K: -32 * sum_lo16)
    int32_t  sum_hi16[4];  // [160..175] 4 x int32 sum of k[16..31] (for Q6_K: -32 * sum_hi16)
    int32_t  sum_x8[4];    // [176..191] 4 x int32 (8 * (sum_lo16 + sum_hi16)) (for Q4_0: -8 * sum_q)
    uint8_t  pad[64];      // [192..255] zero-padded to 256 B (2 x 128B HVX vectors)
};

#define HTP_MM_MAX_PREFETCH 32

// --- Solver Cost Model Penalty Weights (HMX-specific) ---
#define HTP_MM_HMX_COST_W_DEQUANT 3 // cost penalty for quantized weight loading/dequantization
#define HTP_MM_HMX_COST_A_CONVERT 2 // cost penalty for activation loading/conversion

// --- DMA Activation Transfer Configuration ---
#define HTP_MM_DMA_ACT_ROWS_PER_STEP 2
#define HTP_MM_DMA_ACT_MULTIPLIER    (2 * HTP_MM_DMA_ACT_ROWS_PER_STEP)

// Opt-in variants selected through op_params[15] (ggml zeroes unused op_params for MUL_MAT / MUL_MAT_ID).
#define HTP_MM_VARIANT_NONE             0
#define HTP_MM_VARIANT_SWIGLU_MMID      1 // MUL_MAT_ID*: src0=down_exps, src1=gate, src2=ids, src3=up -> dst=down_exps @ swiglu(gate, up)
#define HTP_MM_VARIANT_SWIGLU_MM        2 // MUL_MAT:     src0=down_w, src1=gate, src2=up -> dst=down_w @ swiglu(gate, up)
#define HTP_MM_VARIANT_SIGMOID          3 // MUL_MAT:     src0=w, src1=act -> dst=sigmoid(w @ act)
#define HTP_MM_VARIANT_NX_SWIGLU        4 // MUL_MAT_NX:  src0=gate_w, src1=up_w, src2=act -> dst=swiglu(gate_w@act, up_w@act)
#define HTP_MM_VARIANT_FFN_SWIGLU       5 // MUL_MAT_NX:  src0=gate_w, src1=up_w, src2=down_w, src3=act -> dst=down_w @ swiglu(gate_w@act, up_w@act)
#define HTP_MM_VARIANT_FFN_SWIGLU_SGATE 6 // MUL_MAT_NX:  src0..3 + src4=gate_inp_w -> dst0=ffn, dst1=sigmoid(gate_inp_w@act)
#define HTP_MM_VARIANT_SLAB_NX_COLOCATED 7 // MUL_MAT_ID_SLAB_NX (K=2..8): src0=w0_a, src1=act, src2=ids, src3..3+K-2=peers_a; op_params[4..4+K-1]=int32 byte offset w_b[c]-w_a[c] within shared chunk buffer
#define HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED 8 // MUL_MAT_ID_SLAB_N (K=8): src0=w0, src1=gate, src2=ids, src3..9=w1..w7; op_params[4..5]=int64 byte offset (up-gate) within shared buffer (same shape/type/strides); op_params[6]=DSP-local VTCM-pin flag for up
#define HTP_MM_VARIANT_GELU             9 // MUL_MAT / MUL_MAT_ADD (HMX 2D): dst = gelu(w @ act [+ bias])

static inline void htp_mm_pack_i64_params(int32_t params[HTP_OP_MAX_PARAMS], uint32_t base_idx, int64_t val) {
    const uint64_t u = (uint64_t) val;
    params[base_idx + 0u] = (int32_t) (uint32_t) (u & 0xffffffffULL);
    params[base_idx + 1u] = (int32_t) (uint32_t) (u >> 32);
}

static inline int64_t htp_mm_unpack_i64_params(const int32_t params[HTP_OP_MAX_PARAMS], uint32_t base_idx) {
    const uint64_t lo = (uint64_t) (uint32_t) params[base_idx + 0u];
    const uint64_t hi = (uint64_t) (uint32_t) params[base_idx + 1u];
    return (int64_t) (lo | (hi << 32));
}

// Compute colocated 32-bit DSP VA `base + delta` with strict overflow/underflow/32-bit-VA bounds.
static inline bool htp_mm_apply_va32_delta(uint64_t base, int64_t delta, uint64_t * out_va) {
    if (base == 0u || (base >> 32) != 0u || !out_va) {
        return false;
    }
    uint64_t res = 0u;
    if (delta >= 0) {
        const uint64_t u = (uint64_t) delta;
        if (u > (uint64_t) UINT32_MAX - base) {
            return false;
        }
        res = base + u;
    } else {
        const uint64_t mag = (uint64_t) (-(delta + 1)) + 1u;
        if (base <= mag) {
            return false;
        }
        res = base - mag;
    }
    if (res == 0u || (res >> 32) != 0u) {
        return false;
    }
    *out_va = res;
    return true;
}

// --- 补回丢失的 fused-scale 枚举 + helpers + FLAG 枚举（HEAD matmul-ops.h:109-150 逐字）---
// 锚：HEAD 完整版；worktree 整块丢失。使用处（worktree 在位）：matmul-hmx-f16.c /
// matmul-hmx-w8a8.c / matmul-hvx.c（scale_mode_get、scale_is_per_channel、
// fused_scale_vtcm_bytes、fused_norm_vtcm_bytes）＋ host htp-kparams.cpp:721-724
// （HTP_MM_FUSED_SCALE_PER_*）＋ htp-repack.cpp:1473-1494。FLAG 三枚使用处：clean
// matmul-hmx-f16.c:1218/1936/2490、matmul-hmx-w8a8.c:1029/1555/2101、host
// htp-kparams.cpp:882-888。hex_round_up/hex_align_up 经 hex-common.h（本头 :9）可用。
// 纯附加（规则 4）。

enum htp_mm_fused_scale_mode {
    HTP_MM_FUSED_SCALE_PER_TENSOR         = 0,
    HTP_MM_FUSED_SCALE_PER_CHANNEL        = 1,
    HTP_MM_FUSED_SCALE_PER_EXPERT         = 2,
    HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT = 3,
};

static inline uint32_t htp_mm_scale_mode_get(uint16_t packed_mode, uint32_t w_idx) {
    return (packed_mode >> (2u * w_idx)) & 3u;
}

static inline bool htp_mm_scale_is_per_channel(uint32_t mode) {
    return mode == HTP_MM_FUSED_SCALE_PER_CHANNEL || mode == HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT;
}

static inline size_t htp_mm_fused_scale_vtcm_bytes(uint32_t ne01, uint32_t ne02, uint32_t smode, bool for_hmx) {
    switch (smode) {
        case HTP_MM_FUSED_SCALE_PER_TENSOR:
            return 128;
        case HTP_MM_FUSED_SCALE_PER_CHANNEL:
            return hex_round_up((size_t) ne01 * sizeof(float), 128);
        case HTP_MM_FUSED_SCALE_PER_EXPERT:
            return for_hmx ? 128 : hex_round_up((size_t) ne02 * sizeof(float), 128);
        case HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT:
            return for_hmx
                ? hex_round_up((size_t) ne01 * sizeof(float), 128)
                : hex_round_up((size_t) ne01 * (size_t) ne02 * sizeof(float), 128);
        default:
            return 0;
    }
}

static inline size_t htp_mm_fused_norm_vtcm_bytes(uint32_t k) {
    return hex_align_up((size_t) k * sizeof(float), 128);
}

enum htp_mm_flags {
    HTP_MM_FLAG_PIPELINE = (1u << 0), // Pipelined execution
    HTP_MM_FLAG_FWHT     = (1u << 1), // Online block-32 FWHT rotation along K
    HTP_MM_FLAG_GROUPED  = (1u << 2), // Grouped batched HMX-F16 layout
};

enum htp_mm_kernel_type {
    HTP_MM_KERNEL_UNSUPPORTED = 0,

    // HMX paths
    HTP_MM_KERNEL_HMX_2D,
    HTP_MM_KERNEL_HMX_BATCHED,
    HTP_MM_KERNEL_HMX_2D_HC_PRE,

    // HVX floating-point paths
    HTP_MM_KERNEL_HVX_F16_F16_VTCM,
    HTP_MM_KERNEL_HVX_F32_F32_VTCM,
    HTP_MM_KERNEL_HVX_BF16_F32_VTCM,

    // HVX quantized paths
    HTP_MM_KERNEL_HVX_QUANT_ROW,      // standard row-wise parallel quantization
    HTP_MM_KERNEL_HVX_QUANT_BLOCK,    // parallel block-wise quantization
    HTP_MM_KERNEL_HVX_2D_HC_PRE,      // fused HVX tiled MUL_MAT(hc_up) + DSV4_HC_PRE (M <= 4)

    // --- 补回 HEAD 枚举别名（HEAD matmul-ops.h:47-64 名；值形 2026-12-29 Stage 2 定案）---
    // 路由真相（全树 grep 核实）：host htp-kparams.cpp:942 对全部 HMX 只设基名
    // HMX_2D/HMX_BATCHED；matmul-ops.c（worktree 版）11 处 build() 字面量全基名；
    // matmul-hmx-w8a8.c 零 kernel 字面量（kernel_type 走 params）；仅 clean=HEAD 的
    // matmul-hmx-f16.c 用 HMX_F16_2D/HMX_F16_BATCHED（5 处）。
    // HEAD 枚举为分离值（F16_2D=1/F16_BATCHED=2/W8A8_2D=3/W8A8_BATCHED=4），HEAD core
    // 2D 闸门（HEAD :553）只按 kernel_type（无 wtype 闸）→ 若 F16/W8A8 别名折叠同值，
    // f16.c（量化权重＋F16 激活）会误入 W8A8 分支，且 wtype 闸救不了（f16.c 权重也是
    // 量化类型）。定案：F16 别名折叠基名（今天全部发送方走 F16 分支＝worktree 现状
    // 零回归）；W8A8 别名给全新显式值 10/11——今天零发送方→W8A8 分支休眠，host 路由
    // 恢复批（htp-kparams.cpp:942 按 w8a8 设 W8A8_*）落地即激活。is_hmx_f16/is_hmx_w8a8
    // 由此非退化。别名全显式值置尾：既有隐式值零位移（HMX_2D_HC_PRE=3、HVX_*=4-9）。
    HTP_MM_KERNEL_HMX_F16_2D      = HTP_MM_KERNEL_HMX_2D,
    HTP_MM_KERNEL_HMX_F16_BATCHED = HTP_MM_KERNEL_HMX_BATCHED,
    HTP_MM_KERNEL_HMX_W8A8_2D      = 10,
    HTP_MM_KERNEL_HMX_W8A8_BATCHED = 11,
};

// --- 补回丢失的 is_* helpers（HEAD matmul-ops.h:66-115 逐字）---
// 锚：HEAD 完整版；worktree 丢失。消费方：Stage 2 补回的 build_core（is_hmx_w8a8）；
// weight_type/min_k 当前零消费方，HEAD 逐字保留备用。htp_is_hmx_w8a8_weight_type 引用的
// HTP_TYPE_F8_E4M3/IQ2_XXS/NVFP4/Q5_0/Q5_1 已在 B2-a 补回，其余为老枚举成员。

static inline bool htp_mm_kernel_is_hmx_w8a8(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_W8A8_2D || kt == HTP_MM_KERNEL_HMX_W8A8_BATCHED;
}

static inline bool htp_mm_kernel_is_hmx_f16(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_2D || kt == HTP_MM_KERNEL_HMX_F16_BATCHED;
}

static inline bool htp_mm_kernel_is_hmx_2d(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_2D || kt == HTP_MM_KERNEL_HMX_W8A8_2D;
}

static inline bool htp_mm_kernel_is_hmx_batched(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_BATCHED || kt == HTP_MM_KERNEL_HMX_W8A8_BATCHED;
}

static inline bool htp_is_hmx_w8a8_weight_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0    || wtype == HTP_TYPE_Q8_0  ||
           wtype == HTP_TYPE_IQ4_NL  || wtype == HTP_TYPE_MXFP4 ||
           wtype == HTP_TYPE_Q5_0    || wtype == HTP_TYPE_Q1_0  ||
           wtype == HTP_TYPE_Q2_0    || wtype == HTP_TYPE_NVFP4 ||
           wtype == HTP_TYPE_Q3_K    || wtype == HTP_TYPE_Q6_K  ||
           wtype == HTP_TYPE_IQ2_XXS || wtype == HTP_TYPE_Q4_1  ||
           wtype == HTP_TYPE_Q4_K    || wtype == HTP_TYPE_Q5_1  ||
           wtype == HTP_TYPE_Q5_K    || wtype == HTP_TYPE_Q2_K  ||
           wtype == HTP_TYPE_F8_E4M3;
}

static inline uint32_t htp_hmx_w8a8_min_k(int wtype) {
    switch (wtype) {
        case HTP_TYPE_IQ2_XXS:
        case HTP_TYPE_Q2_K:
        case HTP_TYPE_Q3_K:
        case HTP_TYPE_Q4_K:
        case HTP_TYPE_Q5_K:
        case HTP_TYPE_Q6_K:
            return 256u;
        case HTP_TYPE_Q1_0:
            return 128u;
        default:
            return 64u;
    }
}

// Op-specific struct for precomputed matmul params
//
// [B3 merged layout — lead ruling 2026-12-29: packed-156, NOT append]
// Worktree members keep names+types verbatim (matmul-ops.c zero-touch); the 10
// HEAD members dropped by the worktree are restored verbatim from HEAD
// (head_matmul_ops.h.txt :153-193), tagged [B3-restore HEAD:NNN].
// Member order = HEAD-compatible: the HEAD-member subsequence is strictly
// monotonic in HEAD order, and bytes 0-39 (10 int32 words) lay out
// byte-identically to HEAD, so old blob logs stay directly comparable for the
// B4-3/E2E numeric gates (first divergence: byte 40).
// Layout: u8x10 @0-9 | scale_mode u16 @10-11 | i32x7 @12-39 | worktree-only
// u8x3 (pipeline/moe_hmx_serial/disable_vec_dot_32x4) @40-42 + pad @43 |
// u32x2 @44-51 | fastdiv x9 (8B each) @52-123 | slab u32x4 @124-139 |
// down i32x3 @140-151 | norm_eps f32 @152-155.
// sizeof=156 (align 4); blob = HTP_OP_MAX_KERN_PARAMS 48 x 4B = 192B,
// headroom 36B.
// Host-fill invariant (htp-kparams.cpp htp_kparams_solve_hmx_mm):
// flags bit0 (HTP_MM_FLAG_PIPELINE) ≡ pipeline — dual-written from ONE source
// value; one-side-only write = runtime mismatch.
struct htp_mm_kernel_params {
    // Kernel selection and mode variants
    uint8_t  kernel_type;        // enum htp_mm_kernel_type
    uint8_t  flags;              // [B3-restore HEAD:156] bitmask of enum htp_mm_flags; bit0 ≡ pipeline (dual-write invariant)
    uint8_t  glu_op;             // [B3-restore HEAD:157] HTP_OP_GLU_* for fused MUL_MAT_NX_GLU (0 if none)
    uint8_t  norm_w_idx;         // [B3-restore HEAD:158] Input index of norm weight in octx->src[] (0 if none)
    uint8_t  n_hmx;              // 1 = use HMX, 0 = use HVX

    uint8_t  n_hvx;              // Number of threads to spawn
    uint8_t  n_act_hvx;          // Number of threads for activation preparation
    uint8_t  n_prefetch;         // Prefetch lookahead buffers/rows in VTCM
    uint8_t  n_weights;          // Number of weights for fused NX

    uint8_t  scale_mask;         // [B3-restore HEAD:166] Bitmask of weights 0..n_weights-1 with fused scale
    uint16_t scale_mode;         // [B3-restore HEAD:167] Packed 2-bit mode per weight (enum htp_mm_fused_scale_mode)

    // Tiling and VTCM layout
    int32_t  m_chunk;            // Row chunk size (M chunk)
    int32_t  n_chunk;            // Col chunk size (N chunk)
    int32_t  tile_size;          // Weight tile size
    int32_t  aligned_tile_size;  // Aligned weight tile size (padded to 128)
    int32_t  act_row_size;       // Row size for activation scratchpad
    int32_t  vtcm_size;          // Total required scratchpad size in VTCM
    int32_t  vtcm_bias_size;     // bias scratchpad size in VTCM (fused only)

    // Worktree-only u8 trio, parked after the HEAD-identical 40-byte prefix so
    // bytes 0-39 keep HEAD's layout (see merged-layout note above).
    uint8_t  pipeline;           // 1 = pipelined execution, 0 = standard (≡ flags bit0, dual-write)
    uint8_t  moe_hmx_serial;     // 1 = opt-in legacy serial HMX skeleton for compact Q3_K routed matmul
    uint8_t  disable_vec_dot_32x4; // 1 = disable 4-row HVX tiled dot (GGML_HEXAGON_4ROW=0 or GGML_HEXAGON_Q2K_4ROW=0)

    uint32_t vtcm_scale_size;    // [B3-restore HEAD:177] Weight scale scratchpad size in VTCM (fused only)
    uint32_t hmx_n_groups;       // [B3-restore HEAD:178] Number of K superblocks for W8A8 HMX kernels (1 for FP16)

    // Precomputed division values
    struct fastdiv_values div_ne12_ne1;
    struct fastdiv_values div_ne1;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_n_act_hvx;
    struct fastdiv_values div_ne00_padded;
    struct fastdiv_values div_hmx_n_groups;  // [B3-restore HEAD:188]
    struct fastdiv_values div_n_k_tiles;     // [B3-restore HEAD:189]

    // Indirect slab/chunk addressing params (slab_n_slots == 0 for normal MUL_MAT_ID).
    uint32_t slab_n_slots;
    uint32_t slab_n_local0;    // weight 0 (src[0]) logical slot count; CHUNKS: HTP_CHUNK_ROUTES_FLAG_*
    uint32_t slab_n_local0_1;  // SLAB_NX local count; SLAB_N inactive-group mask
    uint32_t slab_n_weights;   // SLAB_N: merged weight count (N<=8)

    // Fused FFN_SWIGLU(_SGATE) down-projection parameters (zero wire-ABI impact; fits <=192B blob).
    int32_t  down_n_chunk;
    int32_t  down_tile_size;
    int32_t  down_aligned_tile_size;

    // Fused RMS_NORM_MUL -> HMX activation prep
    float    norm_eps;           // [B3-restore HEAD:192] RMSNorm epsilon
};

// Flags carried in htp_mm_kernel_params::slab_n_local0 for HTP_OP_MUL_MAT_ID_CHUNKS(_NX).
// Zero wire-ABI impact (slab_n_local0 was previously 0 for CHUNKS ops).
#define HTP_CHUNK_ROUTES_FLAG_WIDE (1u << 0) // allow M > 8 (wide prefill) and bank->ne[2] < slab_n_slots

// [B3] blob grown 32->48 int32 (HTP_OP_MAX_KERN_PARAMS); merged struct = 156B,
// assert ceiling follows the blob (192B), headroom 36B.
#if defined(__cplusplus)
static_assert(sizeof(struct htp_mm_kernel_params) <= 192, "htp_matmul_kernel_params is too large for kernel_params blob");
// [B4-3 restore HEAD:197] HEAD's second assert, verbatim message (B3 drop ruled an
// oversight; 三裁俱下 2026-12-29). Restores the scale_mask/scale_mode bit-budget guard
// so a future HTP_OP_MAX_OUTPUTS bump or struct growth fails the build, not passes
// silently. HTP_OP_MAX_OUTPUTS = 4 today (htp-ops.h:167) -> 4 <= 8 passes.
static_assert(HTP_OP_MAX_OUTPUTS <= 8, "HTP_OP_MAX_OUTPUTS exceeds scale_mask (8 bits) and scale_mode (8 x 2 bits)");
#else
_Static_assert(sizeof(struct htp_mm_kernel_params) <= 192, "htp_matmul_kernel_params is too large for kernel_params blob");
// [B4-3 restore HEAD:200] same guard, non-C++ branch (HEAD :195-201 structure).
_Static_assert(HTP_OP_MAX_OUTPUTS <= 8, "HTP_OP_MAX_OUTPUTS exceeds scale_mask (8 bits) and scale_mode (8 x 2 bits)");
#endif

struct mmid_row_mapping {
    uint32_t i1;
    uint32_t i2;
};

// Search for optimal (mc, nc) chunk sizes within VTCM budget.
static inline int htp_mm_hmx_compute_chunks(size_t   vtcm_total,
                              size_t   overhead,
                              size_t   per_n_cost,
                              size_t   per_m_cost,
                              size_t   per_mn_cost,
                              size_t   m,
                              size_t   n,
                              size_t   m_block_cost,
                              size_t   n_block_cost,
                              size_t * m_chunk_out,
                              size_t * n_chunk_out,
                              size_t * total_out) {
    if (m == 0 || n == 0) return -1;
    if (vtcm_total <= overhead) return -1;
    if (per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0) return -1;

    const size_t usable = vtcm_total - overhead;

    size_t best_cost = SIZE_MAX;
    size_t best_tail_waste = SIZE_MAX;
    size_t best_mn   = 0;
    size_t best_m = 0, best_n = 0;

    const size_t max_nc_budget = (usable / per_n_cost);
    const size_t n_max = hex_align_down(hex_smin((size_t)n, max_nc_budget), HTP_MM_HMX_TILE_N_COLS);
    for (size_t nc = n_max; nc >= HTP_MM_HMX_TILE_N_COLS; nc -= HTP_MM_HMX_TILE_N_COLS) {
        size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
        if (hex_mul_overflow(nc, per_n_cost, &n_fixed)) continue;
        if (n_fixed >= usable) goto next_nc;

        if (hex_mul_overflow(nc, per_mn_cost, &ncmn)) goto next_nc;
        if (hex_add_overflow(per_m_cost, ncmn, &mc_denom) || mc_denom == 0) goto next_nc;

        {
            size_t remain = usable - n_fixed;
            size_t mc = remain / mc_denom;
            mc = hex_align_down(mc, HTP_MM_HMX_TILE_N_ROWS);
            mc = hex_smin(mc, m);

            if (mc == 0) {
                goto next_nc;
            }

            size_t mblocks = ((size_t) m + mc - 1) / mc;
            size_t nblocks = ((size_t) n + nc - 1) / nc;
            size_t cost    = mblocks * m_block_cost + nblocks * n_block_cost;
            size_t rem     = n % nc;
            size_t tail_waste = (rem == 0) ? 0 : (nc - rem);
            size_t mn      = mc * nc;
            if (cost < best_cost ||
                (cost == best_cost && tail_waste < best_tail_waste) ||
                (cost == best_cost && tail_waste == best_tail_waste && mn > best_mn)) {
                best_cost       = cost;
                best_tail_waste = tail_waste;
                best_mn         = mn;
                best_m          = mc;
                best_n          = nc;
            }
        }

next_nc:
        if (nc == HTP_MM_HMX_TILE_N_COLS) break;  // avoid size_t underflow
    }

    if (best_m == 0 || best_n == 0) return -1;

    // Compute exact total (with overflow checks)
    size_t t0 = 0, t1 = 0, t2 = 0, mn = 0, total = 0;
    if (hex_mul_overflow(best_n, per_n_cost, &t0)) return -1;
    if (hex_mul_overflow(best_m, per_m_cost, &t1)) return -1;
    if (hex_mul_overflow(best_m, best_n, &mn))     return -1;
    if (hex_mul_overflow(mn, per_mn_cost, &t2))    return -1;
    if (hex_add_overflow(t0, t1, &total))          return -1;
    if (hex_add_overflow(total, t2, &total))       return -1;
    if (hex_add_overflow(total, overhead, &total)) return -1;

    *m_chunk_out = best_m;
    *n_chunk_out = best_n;
    *total_out   = total;
    return 0;
}

// weight types whose tiles carry a per-block offset (x = d * q + m): the activations need block sums (q8_1)
// (Q2_K: per-16 k sums, q8_1_s16)
static inline bool htp_mm_weight_has_offset(int weight_type) {
    return weight_type == HTP_TYPE_Q4_1 || weight_type == HTP_TYPE_Q4_K || weight_type == HTP_TYPE_Q5_K ||
           weight_type == HTP_TYPE_Q2_K || weight_type == HTP_TYPE_Q2_0 ||
           weight_type == HTP_TYPE_Q5_1; // 2026-12-29 Stage 2：HEAD :296 逐字补 Q5_1（B2-a 已补类型定义，此处接线）
}

// --- Activation/Row Size Helpers ---
static inline size_t htp_mm_q8_0_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_0;
}

static inline size_t htp_mm_q8_1_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_1;
}

// weight types that consume L1D-cached compact struct htp_q8_compact_b128 via scalar-broadcast vrmpy(Vub, Rb)
static inline bool htp_mm_weight_uses_compact_q8(int weight_type) {
    return weight_type == HTP_TYPE_Q3_K || weight_type == HTP_TYPE_Q4_0 ||
           weight_type == HTP_TYPE_IQ2_NL || weight_type == HTP_TYPE_IQ3_NL ||
           weight_type == HTP_TYPE_IQ2_NL_G16 || weight_type == HTP_TYPE_IQ3_NL_G16 ||
           weight_type == HTP_TYPE_IQ5_NL_G16 ||
           weight_type == HTP_TYPE_IQ4_NL ||
           weight_type == HTP_TYPE_Q4_1 || weight_type == HTP_TYPE_Q4_K ||
           weight_type == HTP_TYPE_Q5_K || weight_type == HTP_TYPE_Q6_K ||
           weight_type == HTP_TYPE_Q8_0 || weight_type == HTP_TYPE_IQ3_XXS;
}

static inline size_t htp_mm_q8_1_s16_compact_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, 256u);
    return (size_t) (ne_padded / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16;
}

static inline size_t htp_mm_q8_compact_b128_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    return (size_t) (ne_padded / HTP_MM_ACT_BLOCK_K) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT;
}

static inline size_t htp_mm_f16_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_F16;
}

static inline size_t htp_mm_tiled_act_row_size(int weight_type, uint32_t ne) {
    // 2026-12-29 Stage 2：HEAD :319 逐字补 F8_E4M3 → f16 分支（B2-a 已补类型定义，此处接线）
    if (weight_type == HTP_TYPE_F16 || weight_type == HTP_TYPE_F8_E4M3) {
        return htp_mm_f16_tiled_row_size(ne);
    }
    if (weight_type == HTP_TYPE_Q2_K) {
        return htp_mm_q8_1_s16_compact_row_size(ne);
    }
    if (htp_mm_weight_uses_compact_q8(weight_type)) {
        return htp_mm_q8_compact_b128_row_size(ne);
    }
    return htp_mm_weight_has_offset(weight_type) ? htp_mm_q8_1_tiled_row_size(ne) : htp_mm_q8_0_tiled_row_size(ne);
}

// --- B4-2：转 HEAD 2 参（HEAD matmul-ops.h:325-327 逐字）---
// 锚：clean matmul-hvx.c :1909/:2078/:2265/:2421 已按 2 参调用（4 错）；HEAD 体 = round_up
// * act_elem_size。worktree 内残留 1-arg 站点（swiglu_stage/hvx build/solve_vtcm/hc_pre）
// 一律 += sizeof(float)（HEAD 语义下 float 激活零行为变化）。
static inline size_t htp_mm_act_raw_row_size(uint32_t ne, size_t act_elem_size) {
    return hex_round_up(ne, HTP_MM_ACT_BLOCK_K) * act_elem_size;
}

// VTCM staging bytes required in Group C (overlapping Group B weight buffers)
// for fused SWIGLU + MUL_MAT_ID on the HVX path.
// - Row-parallel (act_nrows >= n_hvx): each active HVX thread double-buffers
//   (or single-buffers when it handles only 1 row) a (gate, up) row pair via its own DMA queue.
// - Block-parallel (act_nrows < n_hvx): stages all act_nrows of both gate and up so
//   SwiGLU finishes across full 256-elem super-blocks (Q2_K) before block-parallel quant.
static inline size_t htp_mm_hvx_swiglu_stage_bytes(uint32_t ne10, uint32_t act_nrows, uint32_t n_hvx) {
    if (act_nrows == 0 || n_hvx == 0) {
        return 0;
    }
    const size_t raw_row_size = htp_mm_act_raw_row_size(ne10, sizeof(float));
    if (act_nrows < n_hvx) {
        return hex_round_up((size_t) act_nrows * 2u * raw_row_size, 128);
    }
    const uint32_t n_quant_tasks = act_nrows < n_hvx ? act_nrows : n_hvx;
    const uint32_t nrows_per_hvx = (act_nrows + n_quant_tasks - 1u) / n_quant_tasks;
    const uint32_t slots_per_hvx = (nrows_per_hvx >= 2u) ? 2u : 1u;
    return hex_round_up((size_t) n_quant_tasks * slots_per_hvx * 2u * raw_row_size, 128);
}

static inline size_t htp_mm_round_up(size_t n, size_t m) {
    return ((n + m - 1) / m) * m;
}

static inline bool htp_mm_hmx_pipeline(uint32_t m) {
    return m > 32;
}

// --- 补回 HEAD get_2d_chunk_costs_ex + wrapper（HEAD matmul-ops.h:337-369 逐字）---
// 锚：worktree 版为 7 参 monolith（无 kernel_type/w8a8 分支），其体 ≡ HEAD _ex 非 w8a8 路径
// （逐行同构，已核）。HEAD _ex 增加 w8a8 分支（is_hmx_w8a8 → KGROUP 公式）＋ wrapper 以
// HMX_F16_2D 调 _ex（签名同 worktree monolith → 既有 7 参调用点零改动）。
static inline void htp_mm_hmx_get_2d_chunk_costs_ex(
    int kernel_type, int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
    const size_t row_stride = htp_tensor_get_row_size(wtype, k);
    const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);
    const size_t qweight_row_stride = is_quant ? (size_t)(n_weight_tiles * aligned_tile_size) / 32 : 0;

    if (htp_mm_kernel_is_hmx_w8a8(kernel_type)) {
        const size_t n_groups = (k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
        const size_t w_unpacked_per_n = (size_t) k * sizeof(uint8_t) + n_groups * 20;

        *size_per_n_out  = (pipeline ? 2 : 1) * ((is_quant ? qweight_row_stride : row_stride) + w_unpacked_per_n);
        *size_per_m_out  = (size_t) k * sizeof(uint8_t) + n_groups * sizeof(float);
        *size_per_mn_out = (pipeline ? 2 : 1) * n_groups * sizeof(uint16_t);
        return;
    }

    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = (pipeline ? 2 : 1) * (is_quant ? qweight_row_stride : row_stride) +
                      (pipeline ? 2 * vec_dot_size : vec_dot_size);
    *size_per_m_out = vec_dot_size;
    *size_per_mn_out = (pipeline ? 2 : 1) * sizeof(uint16_t);
}

static inline void htp_mm_hmx_get_2d_chunk_costs(
    int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    htp_mm_hmx_get_2d_chunk_costs_ex(HTP_MM_KERNEL_HMX_F16_2D, wtype, k, pipeline, aligned_tile_size,
                                     size_per_n_out, size_per_m_out, size_per_mn_out);
}

static inline void htp_mm_hmx_get_batched_chunk_costs(
    uint32_t k, uint32_t group_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = 3 * vec_dot_size;
    *size_per_m_out = group_size * vec_dot_size;
    *size_per_mn_out = sizeof(uint16_t);
}

// --- 补回 htp_mm_hmx_lut_bytes（HEAD matmul-ops.h:381-383 逐字）＋ get_2d_overhead 升 3 参（HEAD :385-388 逐字）---
// 锚：worktree 版 get_2d_overhead 为 2 参（无 wtype/lut），HEAD 为 3 参、region 数 8:4:6
// （worktree 7:4:5，差值 = lut/扩展 region）＋ IQ2_XXS lut 字节。HEAD 为真（clean .c 与
// Stage 2 补回的 solve_2d_params_core 按 3 参调用）。调用点同步：matmul-ops.h solve_2d_params、
// matmul-ops.c :7539/:8116。行为变化：overhead 增大（更保守）；ID 路径 region 数不变（4==4）。
static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    return (wtype == HTP_TYPE_IQ2_XXS) ? hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE) : 0;
}

static inline size_t htp_mm_hmx_get_2d_overhead(int wtype, bool pipeline, bool is_matmul_id) {
    size_t num_regions = pipeline ? 8 : (is_matmul_id ? 4 : 6);
    return num_regions * HTP_MM_HMX_TILE_SIZE + 256 + htp_mm_hmx_lut_bytes(wtype);
}

static inline size_t htp_mm_hmx_get_batched_overhead(void) {
    return 5 * HTP_MM_HMX_TILE_SIZE + 256;
}

struct htp_mm_hmx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_weight[2];     // [1] is only used when pipelined
    size_t off_act;
    size_t off_act_f32;       // fp32 activation conversion scratch
    size_t off_dst[2];        // [1] is only used when pipelined
    size_t off_scratch[2];    // dequantization scratch pads
    size_t off_scales;        // HMX scales (256 bytes)
    size_t off_bias;          // bias in VTCM

    // Cached sizes of regions for HMX kernel use
    size_t weight_area_bytes;
    size_t act_area_bytes;
    size_t act_f32_bytes;
    size_t output_area_bytes;
    size_t scratch_bytes[2];
    size_t act_head_stride;
    size_t bias_bytes;

    // --- 补回丢失成员（使用处 matmul-hmx-w8a8.c / matmul-hmx-f16.c 已提交，定义处丢失）---
    // 类型锚：本结构体现有成员全为 size_t（VTCM 字节偏移 / 区域尺寸）；使用处经
    // VTCM_LAYOUT_PTR(t, base, L.off_X) 以 uint8_t* base + 偏移取址，L.off_scale 参与
    // size_t 算术（matmul-hmx-w8a8.c:1613-1614），can_preissue_weight 作 bool 短路
    // （:709/:925/:2387）。数组维 [2] 由 off_res_in[0]/[1]、off_res_out[0]/[1]、
    // off_dst_up[0]/[1]、off_wt_scales_gate[0]/[1]、off_wt_scales_up[0]/[1] 反推。
    // 值的初始化在丢失的 htp_mm_hmx_vtcm_layout_build_ex/_glu（Stage 2 恢复），此处仅补声明，
    // 消除 "no member named" 成员访问错；skel 内部结构（host .cpp 不引用 htp_mm_hmx_vtcm_layout）。
    size_t off_res_in[2];          // 残差输入缓冲（[1] 仅 pipelined）
    size_t off_res_out[2];         // 残差输出缓冲（[1] 仅 pipelined）
    size_t off_dst_up[2];          // GLU up 分支输出（[1] 仅 pipelined）
    size_t off_wt_scales_gate[2];  // gate 分支权值 scale（[1] 仅 pipelined）
    size_t off_wt_scales_up[2];    // up 分支权值 scale（[1] 仅 pipelined）
    size_t off_act_scales;         // W8A8 per-group 激活 scale 区
    size_t off_scale;              // 融合 scale 区
    size_t off_norm;               // 融合 norm 权值区
    size_t off_lut;                // IQ2_XXS 查找表区
    size_t lut_bytes;              // 查找表字节数（>0 时 hvx 拷贝）
    size_t weight_bias_offset;     // 权值区内 bias 偏移
    size_t weight_scales_offset;   // scratch 区内权值 scale 偏移
    bool   can_preissue_weight;    // 允许预取第 0 块权值

    // --- 补回丢失的 size 成员（Stage 2 build_core 写入目标；HEAD matmul-ops.h core 体）---
    // 锚：HEAD core 对以下 7 枚逐一赋值（act_scales/wt_scales/res_in/res_out/weight_tiles/
    // scale/norm bytes）；worktree struct 只有对应 off_* 偏移无 size。纯附加。
    size_t act_scales_bytes;       // W8A8 per-group 激活 scale 区字节数
    size_t scale_bytes;            // 融合 scale 区字节数
    size_t norm_bytes;             // 融合 norm 权值区字节数
    size_t wt_scales_bytes;        // GLU 融合权值 scale 区字节数
    size_t res_in_bytes;           // 残差输入缓冲字节数
    size_t res_out_bytes;          // 残差输出缓冲字节数
    size_t weight_tiles_bytes;     // W8A8 权值 tile 区字节数

    size_t total_bytes;
};

struct htp_mm_hvx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_act;           // vtcm_act (activation)
    size_t off_src0;          // vtcm_src0 (weight/Wk)
    size_t off_bias;          // vtcm_bias (bias / fused add only)
    size_t off_dst;           // vtcm_dst (output scratch)
    size_t off_act_raw;       // vtcm_act_raw (raw activation DMA staging)

    // Cached sizes
    size_t src0_bytes;
    size_t act_bytes;
    size_t bias_bytes;
    size_t scale_bytes;           // 2026-12-29 Stage 2 补：HEAD hvx _ex 写 L->scale_bytes（HEAD :450/:874）；worktree 丢失
    size_t dst_bytes;
    size_t act_raw_bytes;

    // --- 补回丢失成员（使用处 matmul-internal.h:76-79 / matmul-hvx.c:1893/2046/2222/2399 已提交，定义处丢失）---
    // 类型锚：本结构体现有成员全为 size_t；使用处 VTCM_LAYOUT_PTR / base + off_lut 取址、
    // lut_bytes > 0 判断（matmul-internal.h:76-79）。注意：本结构被 host（htp-fusion.cpp /
    // htp-kparams.cpp 经 htp_mm_hvx_vtcm_layout_build）引用，但 host 只读现有成员，新增成员为
    // 附加、不影响 host 编译/语义；skel 侧由丢失的 htp_mm_hvx_vtcm_layout_build_ex 初始化（Stage 2）。
    size_t off_lut;                // IQ2_XXS 查找表区偏移
    size_t lut_bytes;              // 查找表字节数
    size_t off_scale;              // 融合 scale 区偏移

    size_t total_bytes;
};

// --- Stage 2：worktree 11 参 monolith → HEAD 链（HEAD matmul-ops.h:458-741 逐字）---
// 锚：HEAD build_core（16 参）＋ _ex_scaled/_ex/_glu/build（build 11 参签名与 worktree monolith
// 相同 → 内部消费方 :844/:852/:1034/:1036/ffn/hc_pre 零改动）。已核：HEAD core 在 build 默认
// （res_in/res_out=0、is_glu=false、scale/norm=0）下与 worktree monolith 逐行同构（BATCHED/2D
// 两分支的扩展 region 全 no-op）；唯一行为差 = IQ2_XXS 补回 lut region（core :665-666）＋
// 扩展成员零初始化（:477-501）——正是补回目的。KGROUP 常量经 :28-36 guarded 副本可见。
static inline void htp_mm_hmx_vtcm_layout_build_core(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    bool is_glu,
    size_t scale_size,
    size_t norm_size
) {
    size_t off = 0;
    L->lut_bytes             = 0;
    L->off_lut               = 0;
    L->off_scale             = 0;
    L->scale_bytes           = 0;
    L->off_norm              = 0;
    L->norm_bytes            = 0;
    L->off_act_scales        = 0;
    L->can_preissue_weight   = false;
    L->act_scales_bytes      = 0;
    L->off_dst_up[0]         = 0;
    L->off_dst_up[1]         = 0;
    L->off_wt_scales_gate[0] = 0;
    L->off_wt_scales_gate[1] = 0;
    L->off_wt_scales_up[0]   = 0;
    L->off_wt_scales_up[1]   = 0;
    L->wt_scales_bytes       = 0;
    L->off_res_in[0]         = 0;
    L->off_res_in[1]         = 0;
    L->off_res_out[0]        = 0;
    L->off_res_out[1]        = 0;
    L->res_in_bytes          = 0;
    L->res_out_bytes         = 0;
    L->weight_tiles_bytes    = 0;
    L->weight_bias_offset    = 0;
    L->weight_scales_offset  = 0;

    if (kernel_type == HTP_MM_KERNEL_HMX_F16_BATCHED) {
        const size_t vec_dot_size     = k * sizeof(uint16_t);
        const size_t act_head_stride   = mc * k;
        const size_t weight_area_size  = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t activation_area_size = hex_align_up(group_size * act_head_stride * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t output_area_size  = hex_align_up(group_size * mc * nc * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t scratch_area_size = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t res_out_size      = (res_out_elem_size > 0)
            ? hex_align_up(mc * hex_align_up(nc * res_out_elem_size, 128), HTP_MM_HMX_TILE_SIZE) : 0;
        const size_t min_f32_size = hex_align_up(act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), 128);

        // Group A: Permanent activation tiles and scales
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, activation_area_size);
        VTCM_LAYOUT_ALLOC(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE); // Padded to 2K for alignment and future persistent data
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[1], scratch_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_out[0], res_out_size, res_out_size > 0);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B, starting at off_group_a)
        const size_t max_f32_size = act_hvx * 64 * k * sizeof(float);
        const size_t act_f32_size = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
        size_t off_group_c = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);

        const size_t group_c_size = off_group_c - off_group_a;

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = activation_area_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->res_out_bytes     = res_out_size;
        L->scratch_bytes[0]  = scratch_area_size;
        L->scratch_bytes[1]  = scratch_area_size;
        L->act_head_stride   = act_head_stride;
        L->bias_bytes        = bias_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);
    } else {
        // HTP_MM_KERNEL_HMX_F16_2D / W8A8
        const bool is_w8a8 = htp_mm_kernel_is_hmx_w8a8(kernel_type);
        const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
        const size_t row_stride = htp_tensor_get_row_size(wtype, k);
        const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);

        const uint32_t dma_act_mult = is_w8a8 ? 8u : HTP_MM_DMA_ACT_MULTIPLIER;
        const size_t min_f32_size = hex_align_up((size_t) act_hvx * dma_act_mult * k * sizeof(float), 128);
        const size_t weight_area_size = is_quant
            ? hex_align_up((nc / 32) * n_weight_tiles * aligned_tile_size, HTP_MM_HMX_TILE_SIZE)
            : hex_align_up(nc * row_stride, HTP_MM_HMX_TILE_SIZE);

        size_t act_area_size    = 0;
        size_t act_scales_size  = 0;
        size_t output_area_size = 0;
        size_t scratch0_size    = 0;

        if (is_w8a8) {
            const size_t n_groups = (k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
            const size_t mc_pad   = hex_align_up(mc, 64);
            const size_t nc_pad   = hex_align_up(nc, 32);

            act_area_size    = hex_align_up(mc_pad * k * sizeof(uint8_t), HTP_MM_HMX_TILE_SIZE);
            act_scales_size  = hex_align_up(n_groups * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
            output_area_size = hex_align_up(n_groups * mc_pad * nc_pad * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);

            const size_t w_tiles_bytes  = hex_align_up(nc_pad * k * sizeof(uint8_t), 256);
            const size_t w_bias_bytes   = hex_align_up((nc_pad / 32) * n_groups * 512, 256);
            const size_t w_scales_bytes = hex_align_up(nc_pad * n_groups * sizeof(float), 256);

            L->weight_tiles_bytes   = w_tiles_bytes;
            L->weight_bias_offset   = w_tiles_bytes;
            L->weight_scales_offset = w_tiles_bytes + w_bias_bytes;
            L->wt_scales_bytes      = is_glu ? hex_align_up(w_scales_bytes, HTP_MM_HMX_TILE_SIZE) : 0;
            scratch0_size           = hex_align_up(w_tiles_bytes + w_bias_bytes + (is_glu ? 0 : w_scales_bytes), HTP_MM_HMX_TILE_SIZE);
        } else {
            const size_t vec_dot_size = k * sizeof(uint16_t);
            act_area_size    = hex_align_up(mc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
            output_area_size = hex_align_up(mc * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
            scratch0_size    = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        }

        const size_t scratch1_size = pipeline ? scratch0_size : 0;
        const size_t res_in_size   = (pipeline && res_in_elem_size > 0)
            ? hex_align_up(mc * hex_align_up(nc * res_in_elem_size, 128), HTP_MM_HMX_TILE_SIZE) : 0;
        const size_t res_out_size  = (res_out_elem_size > 0)
            ? hex_align_up(mc * hex_align_up(nc * res_out_elem_size, 128), HTP_MM_HMX_TILE_SIZE) : 0;

        // Group A: Scales and activation tiles (must not overlap with Group B or C)
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE, !is_w8a8);
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_act_scales, act_scales_size, act_scales_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_scale, hex_align_up(scale_size, HTP_MM_HMX_TILE_SIZE), scale_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_norm, hex_align_up(norm_size, HTP_MM_HMX_TILE_SIZE), norm_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, pipeline);
        const size_t off_after_weights = off_group_b;
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch0_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_scratch[1], scratch0_size, pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst_up[0], output_area_size, is_glu);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst_up[1], output_area_size, is_glu && pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_gate[0], L->wt_scales_bytes, is_glu);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_gate[1], L->wt_scales_bytes, is_glu && pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_up[0], L->wt_scales_bytes, is_glu);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_wt_scales_up[1], L->wt_scales_bytes, is_glu && pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_in[0], res_in_size, res_in_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_in[1], res_in_size, res_in_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_out[0], res_out_size, res_out_size > 0);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_res_out[1], res_out_size, pipeline && res_out_size > 0);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B).
        // Place after weight staging when space permits so chunk-0 weight DMA overlaps activation quant.
        const size_t max_f32_size  = act_hvx * 64 * k * sizeof(float);
        const size_t avail_after_w = off_group_b - off_after_weights;
        size_t act_f32_size;
        size_t group_c_size;
        if (is_w8a8 && avail_after_w >= min_f32_size) {
            act_f32_size           = hex_align_down(hex_smin(max_f32_size, avail_after_w), 128);
            L->off_act_f32         = off_after_weights;
            group_c_size           = group_b_size;
            L->can_preissue_weight = true;
        } else {
            act_f32_size           = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
            size_t off_group_c     = off_group_a;
            VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);
            group_c_size           = off_group_c - off_group_a;
        }

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = act_area_size;
        L->act_scales_bytes  = act_scales_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->res_in_bytes      = res_in_size;
        L->res_out_bytes     = res_out_size;
        L->scratch_bytes[0]  = scratch0_size;
        L->scratch_bytes[1]  = scratch1_size;
        L->act_head_stride   = 0;
        L->bias_bytes        = bias_size;
        L->scale_bytes       = scale_size;
        L->norm_bytes        = norm_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);

        L->lut_bytes = htp_mm_hmx_lut_bytes(wtype);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_lut, L->lut_bytes, L->lut_bytes > 0);
    }

    L->total_bytes = off;
}

static inline void htp_mm_hmx_vtcm_layout_build_ex_scaled(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t norm_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, scale_size, norm_size);
}

static inline void htp_mm_hmx_vtcm_layout_build_ex(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, 0, 0);
}

static inline void htp_mm_hmx_vtcm_layout_build_glu(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t res_out_elem_size,
    size_t scale_size,
    size_t norm_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, 0, 0, res_out_elem_size, true, scale_size, norm_size);
}

static inline void htp_mm_hmx_vtcm_layout_build(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size
) {
    htp_mm_hmx_vtcm_layout_build_ex(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, 0, 0);
}

// --- Stage 2：补回 HEAD htp_mm_hvx_vtcm_layout_build_ex（HEAD matmul-ops.h:743-879 逐字）---
// 锚：clean matmul-hvx.c :1866/:2020/:2202/:2379 以 _ex 名调用（worktree 丢失 → 4 错）。
// 与下方 worktree build（13 参、act_row_size、host htp-kparams.cpp:1461/1472 消费）并存：
// _ex 用 act_elem_size（raw_elem_size 推导）＋ scale_size；build 忽略 act_row_size（float 假设）。
// 一致性注记：QUANT_ROW＋float 激活下两者数值等价；fused_nx 分支 dst_sz 语义有分叉
// （build=0 vs _ex≥4KB*n_hvx）——skel .c 的 _ex 路径不走 fused_nx（host 融合特性），
// E2E numeric gate 兜底。写 L->scale_bytes 依赖本批次 struct 补成员。
static inline void htp_mm_hvx_vtcm_layout_build_ex(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    size_t scale_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    const size_t raw_elem_size = (act_elem_size == sizeof(__fp16)) ? sizeof(__fp16) : sizeof(float);
    const size_t hvx_dst_stage_bytes = 32u * 128u; // 4KB per HVX for DMA output staging
    size_t src0_sz    = 0;
    size_t act_sz     = 0;
    size_t bias_sz    = bias_row_size > 0 ? htp_mm_round_up(bias_row_size, 128) : 0;
    const size_t scale_sz = scale_size > 0 ? htp_mm_round_up(scale_size, 128) : 0;
    size_t dst_sz     = 0;
    size_t act_raw_sz = 0;
    const size_t lut_sz = (wtype == HTP_TYPE_IQ2_XXS) ? HTP_IQ2XXS_LUT_BYTES : 0;

    if (is_fused_nx) {
        uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        uint32_t n_k_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        uint32_t tile_row_size = n_k_tiles * aligned_tile_size;
        size_t weight_sz_per_hvx = hex_round_up(n_prefetch * tile_row_size, 128);

        size_t tiled_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
        size_t q_act_sz = hex_round_up(tiled_act_row_size * act_nrows, 128);
        size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);

        size_t dst_per_hvx = (act_nrows == 1)
                           ? hex_smax(htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128), hvx_dst_stage_bytes)
                           : hvx_dst_stage_bytes;

        src0_sz    = weight_sz_per_hvx * n_hvx; // shared single-weight prefetch buffer
        act_sz     = q_act_sz;                         // quantized activation buffer
        bias_sz    = 0;
        dst_sz     = dst_per_hvx * n_hvx;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else if (is_matmul_id) {
        const size_t act_row_size_tiled = htp_mm_tiled_act_row_size(wtype, ne10);
        const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        const uint32_t n_k_tiles         = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        const uint32_t tile_row_size     = n_k_tiles * aligned_tile_size;
        size_t src0_sz_per_hvx           = htp_mm_round_up(n_prefetch * tile_row_size, 256);

        act_sz = htp_mm_round_up(act_row_size_tiled * act_nrows, 256);

        size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);
        size_t dst_per_hvx  = (act_nrows == 1)
                            ? hex_smax(htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128), hvx_dst_stage_bytes)
                            : hvx_dst_stage_bytes;

        src0_sz    = src0_sz_per_hvx * n_hvx;
        dst_sz     = dst_per_hvx * n_hvx;
        bias_sz    = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else {
        const size_t src0_row_size_padded = htp_mm_round_up(src0_row_size, 128);

        switch (kernel_type) {
            case HTP_MM_KERNEL_HVX_F16_F16_VTCM: {
                size_t f16_act_row_size = htp_mm_round_up(ne10 * 2, 128);
                act_sz     = htp_mm_round_up(f16_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = ((act_nrows == 1) ? hex_smax(htp_mm_round_up(dst_row_size, 128), hvx_dst_stage_bytes) : hvx_dst_stage_bytes) * n_hvx;
                act_raw_sz = hex_round_up(hex_round_up(ne10 * raw_elem_size, 128) * act_nrows, 128);
                break;
            }
            case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            case HTP_MM_KERNEL_HVX_BF16_F32_VTCM: {
                size_t f32_act_row_size = htp_mm_round_up(ne10 * 4, 128);
                act_sz     = htp_mm_round_up(f32_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = ((act_nrows == 1) ? hex_smax(htp_mm_round_up(dst_row_size, 128), hvx_dst_stage_bytes) : hvx_dst_stage_bytes) * n_hvx;
                act_raw_sz = (raw_elem_size == sizeof(__fp16))
                           ? hex_round_up(hex_round_up(ne10 * sizeof(__fp16), 128) * act_nrows, 128)
                           : 0;
                break;
            }
            case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
            case HTP_MM_KERNEL_HVX_QUANT_ROW: {
                size_t q_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
                uint32_t n_weight_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
                uint32_t tile_row_size = n_weight_tiles * aligned_tile_size;
                size_t tiled_vtcm_size = htp_mm_round_up(n_prefetch * tile_row_size, 256);

                src0_sz = tiled_vtcm_size * n_hvx;
                act_sz  = htp_mm_round_up(q_act_row_size * act_nrows, 256);

                size_t dst_per_hvx = (act_nrows == 1)
                                   ? hex_smax(htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128), hvx_dst_stage_bytes)
                                   : hvx_dst_stage_bytes;
                dst_sz = dst_per_hvx * n_hvx;
                size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);
                act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
                break;
            }
            default:
                break;
        }
    }

    // Group A: Persistent buffers across chunk compute
    size_t off_group_a = 0;
    VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, bias_sz, bias_sz > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_scale, scale_sz, scale_sz > 0);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_lut, lut_sz, lut_sz > 0);

    // Group B: Compute-only buffers (starts at off_group_a)
    size_t off_group_b = off_group_a;
    VTCM_LAYOUT_ALLOC(off_group_b, off_src0, src0_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst, dst_sz, dst_sz > 0);
    const size_t group_b_size = off_group_b - off_group_a;

    // Group C: Raw activation staging buffer (overlaps Group B, starts at off_group_a)
    size_t off_group_c = off_group_a;
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_c, off_act_raw, act_raw_sz, act_raw_sz > 0);
    const size_t group_c_size = off_group_c - off_group_a;

    L->src0_bytes    = src0_sz;
    L->act_bytes     = act_sz;
    L->bias_bytes    = bias_sz;
    L->scale_bytes   = scale_sz;
    L->dst_bytes     = dst_sz;
    L->act_raw_bytes = act_raw_sz;
    L->lut_bytes     = lut_sz;
    L->total_bytes   = off_group_a + hex_smax(group_b_size, group_c_size);
}

static inline void htp_mm_hvx_vtcm_layout_build(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_row_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    (void)act_row_size;
    size_t src0_sz    = 0;
    size_t act_sz     = 0;
    size_t bias_sz    = bias_row_size > 0 ? htp_mm_round_up(bias_row_size, 128) : 0;
    size_t dst_sz     = 0;
    size_t act_raw_sz = 0;

    if (is_fused_nx) {
        uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        uint32_t n_k_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        uint32_t tile_row_size = n_k_tiles * aligned_tile_size;
        size_t weight_sz_per_hvx = hex_round_up(n_prefetch * tile_row_size, 128);

        size_t tiled_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
        size_t q_act_sz = hex_round_up(tiled_act_row_size * act_nrows, 128);
        size_t raw_row_size = htp_mm_act_raw_row_size(ne10, sizeof(float));

        src0_sz    = weight_sz_per_hvx * n_hvx; // shared single-weight prefetch buffer
        act_sz     = q_act_sz;                         // quantized activation buffer
        bias_sz    = 0;
        dst_sz     = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else if (is_matmul_id) {
        const size_t act_row_size_tiled = htp_mm_tiled_act_row_size(wtype, ne10);
        const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        const uint32_t n_k_tiles         = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        const uint32_t tile_row_size     = n_k_tiles * aligned_tile_size;
        size_t src0_sz_per_hvx           = htp_mm_round_up(n_prefetch * tile_row_size, 256);

        act_sz = htp_mm_round_up(act_row_size_tiled * act_nrows, 256);

        size_t raw_row_size = htp_mm_act_raw_row_size(ne10, sizeof(float));

        src0_sz    = src0_sz_per_hvx * n_hvx;
        dst_sz     = 0;
        bias_sz    = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else {
        const size_t src0_row_size_padded = htp_mm_round_up(src0_row_size, 128);
        const size_t dst_nrows = (act_nrows > 1) ? 0 : 1;

        switch (kernel_type) {
            case HTP_MM_KERNEL_HVX_F16_F16_VTCM: {
                size_t f16_act_row_size = htp_mm_round_up(ne10 * 2, 128);
                act_sz     = htp_mm_round_up(f16_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = dst_nrows > 0 ? htp_mm_round_up(dst_row_size, 128) * n_hvx : 0;
                act_raw_sz = hex_round_up(hex_round_up(ne10 * sizeof(float), 128) * act_nrows, 128);
                break;
            }
            case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            case HTP_MM_KERNEL_HVX_BF16_F32_VTCM: {
                size_t f32_act_row_size = htp_mm_round_up(ne10 * 4, 128);
                act_sz     = htp_mm_round_up(f32_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = dst_nrows > 0 ? htp_mm_round_up(dst_row_size, 128) * n_hvx : 0;
                act_raw_sz = 0;
                break;
            }
            case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
            case HTP_MM_KERNEL_HVX_QUANT_ROW: {
                size_t q_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
                uint32_t n_weight_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
                uint32_t tile_row_size = n_weight_tiles * aligned_tile_size;
                size_t tiled_vtcm_size = htp_mm_round_up(n_prefetch * tile_row_size, 256);

                src0_sz = tiled_vtcm_size * n_hvx;
                act_sz  = htp_mm_round_up(q_act_row_size * act_nrows, 256);

                size_t dst_slice_per_hvx = (dst_nrows > 0 && act_nrows == 1) ? htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128) : 0;
                dst_sz = dst_slice_per_hvx * n_hvx;
                size_t raw_row_size = htp_mm_act_raw_row_size(ne10, sizeof(float));
                act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
                break;
            }
            default:
                break;
        }
    }

    // Group A: Persistent buffers across chunk compute
    size_t off_group_a = 0;
    VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, bias_sz, bias_sz > 0);

    // Group B: Compute-only buffers (starts at off_group_a)
    size_t off_group_b = off_group_a;
    VTCM_LAYOUT_ALLOC(off_group_b, off_src0, src0_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst, dst_sz, dst_sz > 0);
    const size_t group_b_size = off_group_b - off_group_a;

    // Group C: Raw activation staging buffer (overlaps Group B, starts at off_group_a)
    size_t off_group_c = off_group_a;
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_c, off_act_raw, act_raw_sz, act_raw_sz > 0);
    const size_t group_c_size = off_group_c - off_group_a;

    L->src0_bytes    = src0_sz;
    L->act_bytes     = act_sz;
    L->bias_bytes    = bias_sz;
    L->dst_bytes     = dst_sz;
    L->act_raw_bytes = act_raw_sz;
    L->total_bytes   = off_group_a + hex_smax(group_b_size, group_c_size);
}

static inline bool htp_mm_hvx_solve_vtcm_params(
    int kernel_type,
    int wtype,
    uint32_t ne10,
    uint32_t act_nrows,
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_row_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    size_t vtcm_budget,
    struct htp_mm_hvx_vtcm_layout * L_out,
    uint32_t * m_chunk_out
) {
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(
        &L, kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
    );

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = act_nrows;
        return true;
    }

    const size_t fixed_bytes = L.src0_bytes + L.bias_bytes + L.dst_bytes;
    if (vtcm_budget <= fixed_bytes) {
        return false;
    }

    const size_t avail_act = vtcm_budget - fixed_bytes;
    size_t row_size = 0;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        row_size = htp_mm_tiled_act_row_size(wtype, ne10);
    } else if (kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM) {
        row_size = hex_round_up(ne10 * 2, 128);
    } else {
        row_size = hex_round_up(ne10 * 4, 128);
    }
    if (row_size == 0) {
        return false;
    }

    size_t eff_row_size = row_size;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        eff_row_size += htp_mm_act_raw_row_size(ne10, sizeof(float));
    }

    uint32_t m_chunk = (uint32_t) (avail_act / eff_row_size);
    if (m_chunk > 1) {
        m_chunk &= ~1U;
    }
    if (m_chunk > act_nrows) {
        m_chunk = act_nrows;
    }
    if (m_chunk < 1) {
        return false;
    }

    htp_mm_hvx_vtcm_layout_build(
        &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
        dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
    );

    while (m_chunk > 2 && L.total_bytes > vtcm_budget) {
        m_chunk -= 2;
        htp_mm_hvx_vtcm_layout_build(
            &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
            dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
        );
    }

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = m_chunk;
        return true;
    }

    return false;
}

// --- Stage 2：补回 HEAD get_2d_vtcm_size_core/_ex（HEAD matmul-ops.h:1017-1031 逐字）---
// 锚：Stage 2 补回的 solve_2d_params_core :1214/:1222 按 _core（14 参）调用。worktree 8 参
// get_2d_vtcm_size 保留（worktree solve_2d_params :1090 消费，body 经 build wrapper 仍正确）。
static inline size_t htp_mm_hmx_get_2d_vtcm_size_core(
    int kernel_type, int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size,
    size_t res_in_elem_size, size_t res_out_elem_size, bool is_glu, size_t scale_size, size_t norm_size
) {
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_core(&L, kernel_type, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
    return L.total_bytes;
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size_ex(
    int kernel_type, int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size,
    size_t res_in_elem_size, size_t res_out_elem_size
) {
    return htp_mm_hmx_get_2d_vtcm_size_core(kernel_type, wtype, k, mc, nc, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, 0, 0);
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size
) {
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, bias_size);
    return L.total_bytes;
}

static inline size_t htp_mm_hmx_get_batched_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, uint32_t group_size, bool pipeline, uint32_t act_hvx, size_t bias_size) {
    (void)pipeline;
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_BATCHED, wtype, k, mc, nc, group_size, false, act_hvx, 0, bias_size);
    return L.total_bytes;
}

static inline bool htp_mm_hmx_solve_batched_params(
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11,
    uint32_t group_size,
    int n_hvx,
    bool pipeline,
    size_t bias_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    size_t best_mblocks = SIZE_MAX;
    int best_act_hvx = 0;
    size_t best_m_chunk = 0;
    size_t best_n_chunk = 0;
    size_t best_vtcm_size = 0;

    int act_hvx = n_hvx;
    while (act_hvx >= 1) {
        size_t group_overhead = htp_mm_hmx_get_batched_overhead() + (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0);
        size_t group_size_per_n, group_size_per_m, group_size_per_mn;
        htp_mm_hmx_get_batched_chunk_costs(k, group_size, &group_size_per_n, &group_size_per_m, &group_size_per_mn);

        size_t m_chunk_candidate = 0;
        size_t n_chunk_candidate = 0;
        size_t vtcm_size_candidate = 0;

        if (htp_mm_hmx_compute_chunks(vtcm_budget, group_overhead, group_size_per_n, group_size_per_m, group_size_per_mn, hex_align_up(ne11, 32), ne01_padded,
                               (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) ne11 * HTP_MM_HMX_COST_A_CONVERT,
                                &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) == 0) {
            size_t exact_size = htp_mm_hmx_get_batched_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, group_size, pipeline, act_hvx, bias_size);
            if (exact_size <= vtcm_budget) {
                size_t mblocks = ((size_t) ne11 + m_chunk_candidate - 1) / m_chunk_candidate;
                if (mblocks < best_mblocks || (mblocks == best_mblocks && act_hvx > best_act_hvx)) {
                    best_mblocks = mblocks;
                    best_act_hvx = act_hvx;
                    best_m_chunk = m_chunk_candidate;
                    best_n_chunk = n_chunk_candidate;
                    best_vtcm_size = exact_size;
                }
            }
        }
        if (act_hvx == 1) {
            act_hvx = 0;
        } else {
            act_hvx /= 2;
        }
    }

    if (best_act_hvx > 0) {
        *m_chunk_out = best_m_chunk;
        *n_chunk_out = best_n_chunk;
        *vtcm_size_out = best_vtcm_size;
        *act_hvx_out = best_act_hvx;
        return true;
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params(
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    size_t best_mblocks = SIZE_MAX;
    int best_act_hvx = 0;
    size_t best_m_chunk = 0;
    size_t best_n_chunk = 0;
    size_t best_vtcm_size = 0;

    const int m_for_chunks = is_matmul_id ? hex_align_up(m_id_rows, 32) : ne11_padded;

    int act_hvx = n_hvx;
    while (act_hvx >= 1) {
        size_t simple_2d_overhead = htp_mm_hmx_get_2d_overhead(wtype, pipeline, is_matmul_id) + (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0);
        size_t simple_2d_size_per_n, simple_2d_size_per_m, simple_2d_size_per_mn;
        htp_mm_hmx_get_2d_chunk_costs(wtype, k, pipeline, aligned_tile_size, &simple_2d_size_per_n, &simple_2d_size_per_m, &simple_2d_size_per_mn);

        size_t m_chunk_candidate = 0;
        size_t n_chunk_candidate = 0;
        size_t vtcm_size_candidate = 0;

        if (htp_mm_hmx_compute_chunks(vtcm_budget, simple_2d_overhead, simple_2d_size_per_n, simple_2d_size_per_m, simple_2d_size_per_mn, m_for_chunks, ne01_padded,
                               (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) m_for_cost * HTP_MM_HMX_COST_A_CONVERT,
                               &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) == 0) {
            size_t exact_size = htp_mm_hmx_get_2d_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, pipeline, is_matmul_id ? 0 : act_hvx, aligned_tile_size, bias_size);
            if (exact_size <= vtcm_budget) {
                size_t mblocks = ((size_t) m_for_cost + m_chunk_candidate - 1) / m_chunk_candidate;
                if (mblocks < best_mblocks || (mblocks == best_mblocks && act_hvx > best_act_hvx)) {
                    best_mblocks = mblocks;
                    best_act_hvx = act_hvx;
                    best_m_chunk = m_chunk_candidate;
                    best_n_chunk = n_chunk_candidate;
                    best_vtcm_size = exact_size;
                }
            }
        }
        if (act_hvx == 1) {
            act_hvx = 0;
        } else {
            act_hvx /= 2;
        }
    }

    if (best_act_hvx > 0) {
        *m_chunk_out = best_m_chunk;
        *n_chunk_out = best_n_chunk;
        *vtcm_size_out = best_vtcm_size;
        *act_hvx_out = best_act_hvx;
        return true;
    }
    return false;
}

// --- Stage 2：补回 HEAD solve_2d_params 家族（HEAD matmul-ops.h:1112-1349 逐字）---
// 锚：clean matmul-hmx-f16.c:2693 / matmul-hmx-w8a8.c:2307 调 _ex_scaled（worktree 丢失）；
// host htp-kparams.cpp（HEAD 版 :856/:866）调 _glu/_ex_scaled。worktree 17 参基版 solve_2d_params
// 保留（host :910/:912/:918 消费）；HEAD 18 参基版（多 res_out_elem_size）同名冲突 → 跳过
// （HEAD 基版只是 _ex 薄 wrapper，无独立语义）。HEAD 11 参 compute_chunks / 14 参
// solve_batched_params / 9 参 get_batched_vtcm_size 同名冲突且消费方仅被跳过的 HEAD
// solve_batched → 一并跳过（worktree 10/13/8 参版保留）。
static inline bool htp_mm_hmx_solve_2d_params_core(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t norm_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    bool is_glu,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    const bool   is_w8a8    = htp_mm_kernel_is_hmx_w8a8(kernel_type);
    const size_t m_align    = is_w8a8 ? 64u : HTP_MM_HMX_TILE_N_ROWS;
    const size_t n_total    = hex_align_up((size_t) ne01_padded, HTP_MM_HMX_TILE_N_COLS);
    const size_t m_target   = is_matmul_id ? hex_align_up((size_t) m_id_rows, m_align)
                                           : hex_align_up((size_t) ne11_padded, m_align);
    const size_t m_rows     = (m_for_cost > 0) ? (size_t) m_for_cost : m_target;
    if (m_target == 0 || n_total == 0) {
        return false;
    }

    size_t per_n_approx = 0, per_m_approx = 0, per_mn_approx = 0;
    htp_mm_hmx_get_2d_chunk_costs_ex(kernel_type, wtype, k, pipeline, aligned_tile_size,
                                     &per_n_approx, &per_m_approx, &per_mn_approx);
    if (is_glu) {
        const size_t n_groups = (k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
        per_mn_approx += (pipeline ? 2u : 1u) * (is_w8a8 ? (n_groups * sizeof(uint16_t)) : sizeof(__fp16));
    }
    per_mn_approx += (pipeline ? 2u : 1u) * res_out_elem_size + (pipeline ? 2u * res_in_elem_size : 0u);
    const size_t base_overhead = htp_mm_hmx_get_2d_overhead(wtype, pipeline, is_matmul_id) +
                                 (is_w8a8 ? (HTP_MM_HMX_TILE_SIZE + (pipeline ? 2u : 1u) * 768u) : 0u) +
                                 ((is_glu && is_w8a8) ? ((pipeline ? 4u : 2u) * HTP_MM_HMX_TILE_SIZE) : 0u) +
                                 (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0u) +
                                 (scale_size > 0 ? hex_align_up(scale_size, HTP_MM_HMX_TILE_SIZE) : 0u) +
                                 (norm_size > 0 ? hex_align_up(norm_size, HTP_MM_HMX_TILE_SIZE) : 0u);
    if (vtcm_budget <= base_overhead || per_n_approx == 0 || per_m_approx == 0 || per_mn_approx == 0) {
        return false;
    }
    const size_t usable = vtcm_budget - base_overhead;

    const size_t min_par_nc = (size_t) (n_hvx > 0 ? n_hvx : 1) * HTP_MM_HMX_TILE_N_COLS;
    size_t nc_cap = n_total;
    if (pipeline) {
        if (n_total >= 4u * min_par_nc) {
            nc_cap = hex_align_down(n_total / 4u, HTP_MM_HMX_TILE_N_COLS);
        } else if (n_total >= 2u * min_par_nc) {
            nc_cap = hex_align_down(n_total / 2u, HTP_MM_HMX_TILE_N_COLS);
        }
        if (nc_cap > 512u && min_par_nc <= 512u) {
            nc_cap = 512u;
        }
    }
    const size_t nc_hi = hex_align_down(hex_smin(nc_cap, usable / per_n_approx), HTP_MM_HMX_TILE_N_COLS);
    if (nc_hi < HTP_MM_HMX_TILE_N_COLS) {
        return false;
    }
    // Avoid 1-tile (64B fp16) column chunks when >=2 tiles fit, preventing partial-cacheline RFO stores in O-PROC
    const size_t min_nc_pref = (n_total >= 2u * HTP_MM_HMX_TILE_N_COLS && nc_hi >= 2u * HTP_MM_HMX_TILE_N_COLS)
        ? (2u * HTP_MM_HMX_TILE_N_COLS)
        : HTP_MM_HMX_TILE_N_COLS;

    size_t best_mblocks   = SIZE_MAX;
    size_t best_ncost     = SIZE_MAX;
    int    best_act_hvx   = 0;
    size_t best_mc        = 0;
    size_t best_nc        = 0;
    size_t best_vtcm_size = 0;

    for (int act_hvx = n_hvx; act_hvx >= 1; act_hvx = (act_hvx == 1) ? 0 : (act_hvx / 2)) {
        const uint32_t layout_act_hvx = (uint32_t) act_hvx;

        for (size_t nc = nc_hi; nc >= HTP_MM_HMX_TILE_N_COLS; nc -= HTP_MM_HMX_TILE_N_COLS) {
            if (nc < min_nc_pref && best_act_hvx > 0) {
                break;
            }
            size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
            if (hex_mul_overflow(nc, per_n_approx, &n_fixed) || n_fixed >= usable) {
                if (nc == HTP_MM_HMX_TILE_N_COLS) break;
                continue;
            }
            if (hex_mul_overflow(nc, per_mn_approx, &ncmn) ||
                hex_add_overflow(per_m_approx, ncmn, &mc_denom) || mc_denom == 0) {
                if (nc == HTP_MM_HMX_TILE_N_COLS) break;
                continue;
            }

            size_t mc = hex_align_down((usable - n_fixed) / mc_denom, m_align);
            mc = hex_smin(mc, m_target);
            while (mc >= m_align) {
                size_t exact = htp_mm_hmx_get_2d_vtcm_size_core(
                    kernel_type, wtype, k, mc, nc, pipeline, layout_act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
                if (exact <= vtcm_budget) {
                    const size_t mblocks = (m_rows + mc - 1u) / mc;
                    size_t mc_tight = (mblocks > 1u)
                        ? hex_smin(mc, hex_align_up((m_rows + mblocks - 1u) / mblocks, m_align))
                        : mc;
                    if (mc_tight != mc) {
                        size_t exact_tight = htp_mm_hmx_get_2d_vtcm_size_core(
                            kernel_type, wtype, k, mc_tight, nc, pipeline, layout_act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
                        if (exact_tight <= vtcm_budget) {
                            mc    = mc_tight;
                            exact = exact_tight;
                        }
                    }

                    const size_t nblocks    = (n_total + nc - 1u) / nc;
                    const size_t col_tiles  = nc / HTP_MM_HMX_TILE_N_COLS;
                    const size_t hvx_cnt    = (n_hvx > 0) ? (size_t) n_hvx : 1u;
                    const size_t eff_nc     = (col_tiles >= hvx_cnt)
                        ? (((col_tiles + hvx_cnt - 1u) / hvx_cnt) * hvx_cnt * HTP_MM_HMX_TILE_N_COLS)
                        : nc;
                    const size_t pipe_tail  = pipeline ? ((nblocks == 1u) ? (2u * eff_nc) : eff_nc) : 0u;
                    const size_t ncost      = nblocks * eff_nc + pipe_tail + nblocks * HTP_MM_HMX_TILE_N_COLS;

                    const bool better =
                        (mblocks < best_mblocks) ||
                        (mblocks == best_mblocks && ncost < best_ncost) ||
                        (mblocks == best_mblocks && ncost == best_ncost && act_hvx > best_act_hvx) ||
                        (mblocks == best_mblocks && ncost == best_ncost && act_hvx == best_act_hvx && nc < best_nc);

                    if (better) {
                        best_mblocks   = mblocks;
                        best_ncost     = ncost;
                        best_act_hvx   = act_hvx;
                        best_mc        = mc;
                        best_nc        = nc;
                        best_vtcm_size = exact;
                    }
                    break;
                }
                mc -= m_align;
            }

            if ((best_mblocks == 1u && best_nc >= n_total) || nc == HTP_MM_HMX_TILE_N_COLS) break;
        }
        if (best_mblocks == 1u && (best_nc >= n_total || best_nc >= 128u)) break;
    }

    if (best_act_hvx > 0) {
        *m_chunk_out   = best_mc;
        *n_chunk_out   = best_nc;
        *act_hvx_out   = best_act_hvx;
        *vtcm_size_out = best_vtcm_size;
        return true;
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params_ex_scaled(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t norm_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, scale_size, norm_size, res_in_elem_size,
                                           res_out_elem_size, false, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params_ex(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, 0, 0, res_in_elem_size,
                                           res_out_elem_size, false, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params_glu(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    uint32_t aligned_tile_size,
    size_t res_out_elem_size,
    size_t scale_size,
    size_t norm_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, 0, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, false, aligned_tile_size, 0, scale_size, norm_size, 0,
                                           res_out_elem_size, true, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

// Shared VTCM layout for fused HMX Shared Expert / Dense FFN:
//   HTP_MM_VARIANT_FFN_SWIGLU       : down_w @ swiglu(gate_w @ cur, up_w @ cur)
//   HTP_MM_VARIANT_FFN_SWIGLU_SGATE : same + shared_gate = sigmoid(gate_inp_w @ cur)
// Single m_chunk pass (M <= 32): Phase 1 (gate+up) and Phase 2 (down) share [off_work .. total_bytes).
struct htp_mm_hmx_ffn_vtcm_layout {
    size_t off_scales;
    size_t off_act_down;
    size_t off_sgate_w;
    size_t off_sgate_act;
    size_t off_work;
    size_t sgate_w_bytes;
    size_t sgate_act_bytes;
    size_t act_down_bytes;
    struct htp_mm_hmx_vtcm_layout L_up;
    struct htp_mm_hmx_vtcm_layout L_dn;
    size_t total_bytes;
};

static inline void htp_mm_hmx_ffn_vtcm_layout_build(
        struct htp_mm_hmx_ffn_vtcm_layout * F,
        int wtype_up, uint32_t k_up, uint32_t n_ff, uint32_t n_chunk_up,
        bool pipeline_up, uint32_t act_hvx_up, uint32_t aligned_tile_size_up,
        int wtype_dn, uint32_t n_chunk_dn, bool pipeline_dn, uint32_t aligned_tile_size_dn,
        uint32_t m_rows, bool has_sgate) {
    memset(F, 0, sizeof(*F));
    const size_t m_chunk = HTP_MM_HMX_TILE_N_ROWS;
    size_t off = 0;

    F->off_scales = off;
    off += HTP_MM_HMX_TILE_SIZE; // 2 KiB

    F->act_down_bytes = hex_align_up(m_chunk * (size_t) n_ff * sizeof(uint16_t), 128);
    F->off_act_down   = off;
    off += F->act_down_bytes;

    if (has_sgate) {
        F->sgate_w_bytes   = hex_align_up((size_t) k_up * sizeof(float), 128);
        F->off_sgate_w     = off;
        off += F->sgate_w_bytes;

        F->sgate_act_bytes = hex_align_up((size_t) m_rows * (size_t) k_up * sizeof(float), 128);
        F->off_sgate_act   = off;
        off += F->sgate_act_bytes;
    }

    F->off_work = hex_align_up(off, HTP_MM_HMX_TILE_SIZE);

    htp_mm_hmx_vtcm_layout_build(&F->L_up, HTP_MM_KERNEL_HMX_2D, wtype_up, k_up, m_chunk, n_chunk_up,
                                 1, pipeline_up, act_hvx_up, aligned_tile_size_up, 0);
    htp_mm_hmx_vtcm_layout_build(&F->L_dn, HTP_MM_KERNEL_HMX_2D, wtype_dn, n_ff, m_chunk, n_chunk_dn,
                                 1, pipeline_dn, 0, aligned_tile_size_dn, 0);

    const size_t work_bytes = (F->L_up.total_bytes > F->L_dn.total_bytes) ? F->L_up.total_bytes : F->L_dn.total_bytes;
    F->total_bytes = F->off_work + work_bytes;
}

// Single-pass VTCM layout for fused HMX MUL_MAT(hc_up: [256, 8192]) + DSV4_HC_PRE (M <= 32).
// Double-buffers FP16 dequantized weights per chunk (chunk_cols in {2048, 1024}) so peak VTCM
// drops from ~5.5 MiB to 2.0-3.6 MiB (fits 4 MiB v73/v75/v79 VTCM across M=1..32).
// act_f32 (<= 32 KiB) and dst (<= 256 KiB) safely alias weights[0] (>= 512 KiB) in disjoint phases.
struct htp_mm_hc_pre_hmx_sp_layout {
    size_t off_scales;
    size_t off_weights;       // 2 * chunk_cols * 256 * sizeof(fp16)
    size_t off_act_f16;       // 32 * 256 * sizeof(fp16) = 16 KiB
    size_t off_out;           // 32 * 8192 * sizeof(fp16) = 512 KiB
    size_t off_raw[2];        // 2 * (chunk_cols/32) * n_weight_tiles * aligned_tile_size
    size_t off_hc_x;          // m * 4 * 2048 * sizeof(float)
    size_t chunk_w_elms;      // chunk_cols * 256
    size_t raw_buf_bytes;
    size_t hc_x_bytes;
    size_t total_bytes;
};

static inline void htp_mm_hc_pre_hmx_sp_layout_build(
        struct htp_mm_hc_pre_hmx_sp_layout * L,
        uint32_t m,
        uint32_t chunk_cols,
        uint32_t n_weight_tiles,
        uint32_t aligned_tile_size) {
    memset(L, 0, sizeof(*L));
    const size_t chunk_w_elms  = (size_t) chunk_cols * 256u;
    const size_t weights_bytes = 2u * chunk_w_elms * sizeof(uint16_t);
    const size_t act_f16_bytes = hex_round_up((size_t) HTP_MM_HMX_TILE_N_ROWS * 256u * sizeof(uint16_t), 128);
    const size_t out_bytes     = hex_round_up((size_t) HTP_MM_HMX_TILE_N_ROWS * 8192u * sizeof(uint16_t), 128);
    const size_t chunk_height  = (size_t) (chunk_cols / 32u) * (size_t) n_weight_tiles;
    const size_t raw_buf_bytes = hex_round_up(chunk_height * (size_t) aligned_tile_size, 128);
    const size_t hc_x_bytes    = hex_round_up((size_t) m * 4u * 2048u * sizeof(float), 128);

    size_t off = 0;
    L->off_scales  = off; off += hex_round_up(HTP_MM_HMX_TILE_SIZE, HTP_MM_HMX_TILE_SIZE);
    L->off_weights = off; off += hex_round_up(weights_bytes, HTP_MM_HMX_TILE_SIZE);
    L->off_act_f16 = off; off += hex_round_up(act_f16_bytes, HTP_MM_HMX_TILE_SIZE);
    L->off_out     = off; off += hex_round_up(out_bytes, HTP_MM_HMX_TILE_SIZE);
    L->off_raw[0]  = off; off += raw_buf_bytes;
    L->off_raw[1]  = off; off += raw_buf_bytes;
    L->off_hc_x    = off; off += hc_x_bytes;

    L->chunk_w_elms  = chunk_w_elms;
    L->raw_buf_bytes = raw_buf_bytes;
    L->hc_x_bytes    = hc_x_bytes;
    L->total_bytes   = off;
}

// VTCM layout for fused HVX MUL_MAT(hc_up: [256, 8192]) + DSV4_HC_PRE (M = 1..4).
struct htp_mm_hc_pre_hvx_layout {
    size_t off_act;           // quantized act [256, M]
    size_t off_src0;          // per-HVX weight tile ring (n_prefetch * tile_row_size)
    size_t off_hc_x;          // per-HVX double-buffered 4-stream hc_x block (2 * 4 * M * 128B)
    size_t off_dst;           // per-HVX double-buffered dst block (2 * M * 128B)
    size_t off_act_raw;       // raw F32 act staging (overlaps Group B)
    size_t src0_per_hvx;
    size_t hc_x_slot_bytes;
    size_t dst_slot_bytes;
    size_t total_bytes;
};

static inline void htp_mm_hc_pre_hvx_layout_build(
        struct htp_mm_hc_pre_hvx_layout * L,
        int wtype,
        uint32_t m,
        uint32_t n_hvx,
        uint32_t n_prefetch) {
    memset(L, 0, sizeof(*L));
    const size_t   q_act_row         = htp_mm_tiled_act_row_size(wtype, 256u);
    const size_t   act_bytes         = htp_mm_round_up(q_act_row * (size_t) m, 256u);
    const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
    const uint32_t tile_k            = htp_tensor_get_tile_k(wtype);
    const uint32_t n_weight_tiles    = (256u + tile_k - 1u) / tile_k;
    const size_t   tile_row_size     = (size_t) n_weight_tiles * (size_t) aligned_tile_size;
    const size_t   src0_per_hvx      = htp_mm_round_up((size_t) n_prefetch * tile_row_size, 256u);
    const size_t   src0_bytes        = src0_per_hvx * (size_t) n_hvx;
    const size_t   hc_x_slot_bytes   = hex_round_up((size_t) m * 4u * 128u, 128u);
    const size_t   hc_x_bytes        = 2u * hc_x_slot_bytes * (size_t) n_hvx;
    const size_t   dst_slot_bytes    = hex_round_up((size_t) m * 128u, 128u);
    const size_t   dst_bytes         = 2u * dst_slot_bytes * (size_t) n_hvx;
    const size_t   act_raw_bytes     = hex_round_up(htp_mm_act_raw_row_size(256u, sizeof(float)) * (size_t) m, 128u);

    size_t off_a = 0;
    L->off_act = off_a; off_a += act_bytes;

    size_t off_b = off_a;
    L->off_src0 = off_b; off_b += src0_bytes;
    L->off_hc_x = off_b; off_b += hc_x_bytes;
    L->off_dst  = off_b; off_b += dst_bytes;
    const size_t group_b = off_b - off_a;

    size_t off_c = off_a;
    L->off_act_raw = off_c; off_c += act_raw_bytes;
    const size_t group_c = off_c - off_a;

    L->src0_per_hvx    = src0_per_hvx;
    L->hc_x_slot_bytes = hc_x_slot_bytes;
    L->dst_slot_bytes  = dst_slot_bytes;
    L->total_bytes     = off_a + hex_smax(group_b, group_c);
}

#ifdef __cplusplus
}
#endif

#endif // HTP_MATMUL_OPS_H
