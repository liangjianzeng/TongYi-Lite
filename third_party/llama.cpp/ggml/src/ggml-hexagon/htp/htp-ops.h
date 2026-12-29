#ifndef HTP_OPS_H
#define HTP_OPS_H

#include <assert.h>

#include "htp-opbuf-stats.h"

// ggml-common.h must be included prio to this header

enum htp_status {
    HTP_STATUS_OK             = 1,
    HTP_STATUS_INTERNAL_ERR   = 2,
    HTP_STATUS_NO_SUPPORT     = 3,
    HTP_STATUS_INVAL_PARAMS   = 4,
    HTP_STATUS_VTCM_TOO_SMALL = 5,
    HTP_STATUS_MOE_MISS       = 6, // Recoverable MoE DSP slot-map miss; host loads & resumes
};

// First set of values must match the ggml_type.
// Duplicated here because we can't include full ggml.h in the htp build.
// We have some static_asserts in the cpp code to ensure things are in sync.
enum htp_data_type {
    HTP_TYPE_F32    = 0,
    HTP_TYPE_F16    = 1,
    HTP_TYPE_Q4_0   = 2,
    HTP_TYPE_Q4_1   = 3,
    // 补回丢失枚举（使用处已提交：hmx-mm-w8a8-kernels.h:688/:1531-1549 resolve switch、
    // matmul-hvx.c、matmul-internal.h:180/251）。值锚：ggml/include/ggml.h:225-262 的
    // GGML_TYPE_* + 本枚举头注释「First set of values must match the ggml_type」契约 +
    // ggml-hexagon.cpp:7551-7576 static_assert 同步模式。仅新增、不改既有值（线 ABI 不变）。
    // [已决 2026-12-29 lead B4 裁决] 原 F8_E4M3=43 与占位 IQ2_NL=43 撞号（ggml.h:263-266
    // landmine）——现按 ggml.h 真值插 F8_E4M3=43，IQ*_NL 占位 43..47 顺移 44..48（见下）。
    HTP_TYPE_Q5_0   = 6,
    HTP_TYPE_Q5_1   = 7,
    HTP_TYPE_Q8_0   = 8,
    HTP_TYPE_Q2_K   = 10,
    HTP_TYPE_Q3_K   = 11,
    HTP_TYPE_Q4_K   = 12,
    HTP_TYPE_Q5_K   = 13,
    HTP_TYPE_Q6_K   = 14,
    HTP_TYPE_IQ2_XXS = 16, // 锚 ggml.h:235 GGML_TYPE_IQ2_XXS = 16（use: matmul-internal.h:180/251）
    HTP_TYPE_IQ3_XXS = 18,
    HTP_TYPE_IQ4_NL = 20,
    HTP_TYPE_I16    = 25,
    HTP_TYPE_I32    = 26,
    HTP_TYPE_I64    = 27,
    HTP_TYPE_BF16   = 30,
    HTP_TYPE_MXFP4  = 39,
    HTP_TYPE_NVFP4  = 40, // 锚 ggml.h:259 GGML_TYPE_NVFP4 = 40（use: resolve switch / matmul-hvx.c）
    HTP_TYPE_Q1_0   = 41,
    HTP_TYPE_Q2_0   = 42,
    // 锚 ggml/include/ggml.h:262 GGML_TYPE_F8_E4M3=43 + :267-271 IQ*_NL=44..48（lead B4 裁决
    // 2026-12-29：htp-ops.h 循 ggml.h 真值，donor 43..47 顺移）。五型 IQ*_NL 系编译期占位
    // （ggml.h:263-266：本仓 GGML 文件从不携带、never hit the wire），顺移无线上 ABI 影响。
    HTP_TYPE_F8_E4M3 = 43,
    HTP_TYPE_IQ2_NL     = 44,
    HTP_TYPE_IQ3_NL     = 45,
    HTP_TYPE_IQ2_NL_G16 = 46,
    HTP_TYPE_IQ3_NL_G16 = 47,
    HTP_TYPE_IQ5_NL_G16 = 48,

    HTP_TYPE_INVALID
};

// Do not reorder first 4 (used as an index)
enum htp_op_code {
    HTP_OP_MUL = 0,
    HTP_OP_ADD = 1,
    HTP_OP_SUB = 2,
    HTP_OP_DIV = 3,
    HTP_OP_MUL_MAT,
    HTP_OP_MUL_MAT_ID,
    HTP_OP_MUL_MAT_NX,
    HTP_OP_MUL_MAT_ID_NX,
    HTP_OP_MUL_MAT_ADD,
    HTP_OP_RMS_NORM,
    HTP_OP_RMS_NORM_MUL,
    HTP_OP_RMS_NORM_MUL_ADD,
    HTP_OP_UNARY_SILU,
    HTP_OP_UNARY_GELU,
    HTP_OP_UNARY_SIGMOID,
    HTP_OP_UNARY_EXP,
    HTP_OP_UNARY_NEG,
    HTP_OP_UNARY_SOFTPLUS,
    HTP_OP_UNARY_TANH,
    HTP_OP_UNARY_ABS,
    HTP_OP_UNARY_LOG,
    HTP_OP_UNARY_RELU,
    HTP_OP_UNARY_STEP,
    HTP_OP_GLU_SWIGLU,
    HTP_OP_GLU_SWIGLU_OAI,
    HTP_OP_GLU_GEGLU,
    HTP_OP_GLU_GEGLU_QUICK,
    HTP_OP_SOFTMAX,
    HTP_OP_ADD_ID,
    HTP_OP_ROPE,
    HTP_OP_FLASH_ATTN_EXT,
    HTP_OP_SET_ROWS,
    HTP_OP_GET_ROWS,
    HTP_OP_SCALE,
    HTP_OP_CPY,
    HTP_OP_CPY_FENCE,
    HTP_OP_ARGSORT,
    HTP_OP_TOP_K,
    HTP_OP_SQR,
    HTP_OP_SQRT,
    HTP_OP_SUM,
    HTP_OP_SUM_ROWS,
    HTP_OP_SSM_CONV,
    HTP_OP_REPEAT,
    HTP_OP_CUMSUM,
    HTP_OP_FILL,
    HTP_OP_DIAG,
    HTP_OP_SOLVE_TRI,
    HTP_OP_L2_NORM,
    HTP_OP_GATED_DELTA_NET,
    HTP_OP_TRI,
    HTP_OP_PAD,
    HTP_OP_NORM,
    HTP_OP_CONCAT,
    HTP_OP_CLAMP,
    HTP_OP_LEAKY_RELU,
    HTP_OP_IM2COL,
    HTP_OP_CONV_2D,
    HTP_OP_CONV_2D_DW,
    HTP_OP_FENCE,
    HTP_OP_ALLREDUCE,
    HTP_OP_ALLREDUCE_ADD,
    HTP_OP_GLU_SWIGLU_CLAMP,
    HTP_OP_MDEV_GROUP,
    HTP_OP_ROLL,
    HTP_OP_ARGMAX,
    HTP_OP_UNARY_GELU_ERF,
    HTP_OP_GLU_GEGLU_ERF,
    HTP_OP_POOL_2D,
    HTP_OP_POOL_1D,
    HTP_OP_UNARY_GELU_QUICK,
    HTP_OP_IM2COL_3D,
    HTP_OP_HADAMARD,
    HTP_OP_GLU_REGLU,
    HTP_OP_GLU_SIGMOID,
    HTP_OP_UNARY_CEIL,
    HTP_OP_UNARY_SGN,
    HTP_OP_UPSCALE,
    HTP_OP_CONV_3D,
    HTP_OP_DSV4_HC_PRE,
    HTP_OP_DSV4_HC_POST,
    HTP_OP_TOP_K_MASK,
    HTP_OP_LIGHTNING_INDEXER,

    // M1: indirect slab addressing MUL_MAT_ID (appended after existing opcodes)
    HTP_OP_MUL_MAT_ID_SLAB,
    HTP_OP_MUL_MAT_ID_SLAB_NX,
    HTP_OP_MUL_MAT_ID_SLAB_N,
    HTP_OP_MUL_MAT_ID_REGISTRY,
    HTP_OP_MUL_MAT_ID_CHUNKS,
    HTP_OP_MUL_MAT_ID_CHUNKS_NX,

    // Stage-2: DSP-side MoE int16 resident slot-table lookup with miss bailout
    HTP_OP_MOE_MAP_SLOTS,

    HTP_OP_INVALID
};

#define HTP_OP_MAX_DIMS        4     // aka GGML_MAX_DIMS
#define HTP_OP_MAX_INPUTS      10    // aka GGML_MAX_SRCS
#define HTP_OP_MAX_OUTPUTS     4
#define HTP_OP_MAX_PARAMS      16    // aka GGML_MAX_OP_PARAMS
#define HTP_OP_MAX_KERN_PARAMS 48  // [B3] 32->48: merged htp_mm_kernel_params = 156B; blob 48x4B = 192B (headroom 36B)

#define HTP_OP_MAX_BUFS        256   // fits 40-layer chunk_paging (~120-200 bufs) in 1 opbatch
#define HTP_OP_MAX_TENSORS     65534 // must stay under 64K (uint16)

#define HTP_OP_MAX_NTHREADS    10
#define HTP_OP_MAX_NHVX        8

#define HTP_FENCE_TIMEOUT  (1000000000ULL)
#define HTP_FENCE_SLOT_SIZE 128

// Capability bits returned by htp_iface_capabilities(). They live in their own
// bit namespace, separate from the htp_tensor_flags values below: capabilities
// describe DSP features, tensor flags describe a tensor's memory layout. A value
// from one namespace must never be masked against, or compared to, a value from
// the other, they only happen to both be "a set of bits" in a uint32_t.
#define HTP_CAP_BIT_Q3K_COMPACT (1U << 0)

#define HTP_OP_MAX_VMEM_DEFAULT (3355443200u)

#define HTP_MMAP_MAX_VMEM  (2147483648u)

#define HTP_DDR_SPAD_SIZE  (512 * 1024)

enum htp_tensor_flags {
    HTP_TENSOR_WEIGHT   = (1U << 0), // Tensor buffer model weight data (not compute)
    HTP_TENSOR_TILED    = (1U << 1), // Tensor is in tiled format
    HTP_TENSOR_FENCE    = (1U << 2), // Tensor is synchronization fence (explicitly managed)
    HTP_TENSOR_FUSEABLE = (1U << 3), // Tensor can be fused (host-only)
    HTP_TENSOR_Q3K_COMPACT = (1U << 4),
};

enum htp_buf_flags {
    HTP_BUF_EXTENDED = (1U << 0),
    HTP_BUF_RESERVED = (1U << 1),   // registry tracking-slot reservation (fd=-2, size=1, not mapped)
    HTP_BUF_LEAKED   = (1U << 2),   // cleanup-only entry: unmap retry failed at map time; never reuse
};

// Tensor descriptor
struct htp_tensor {
    uint64_t data;                 // Buffer offset in the messages, and data pointer on the NPU
    uint32_t size;                 // Data size in bytes
    uint32_t flags;                // Buffer / tensor flags
    uint32_t type;                 // Data type
    uint16_t bi;                   // Buffer index
    uint16_t ti;                   // Tensor index
    uint32_t ne[HTP_OP_MAX_DIMS];  // Number of elements
    uint32_t nb[HTP_OP_MAX_DIMS];  // Stride in bytes (see ggml.h ggml_tensor)
};

// Buffer descriptor
struct htp_buf_desc {
    uint64_t base;     // base address
    uint64_t size;     // total size
    uint32_t flags;    // HTP_BUF_*
    uint32_t fd;       // file descriptor
    uint64_t fixed_va; // test-only (B fixed-VA): nonzero = must map to this DSP VA (extended)
};

// Probe acknowledgement in the otherwise unused high bit of profiler opcode.
// The low bits still identify the op. Set only after the DSP boundary executes.
#define HTP_PROF_Q4_BOUNDARY_APPLIED (1U << 31)
#define HTP_PROF_Q4_BOUNDARY_HMX (1U << 30)
#define HTP_PROF_Q4_BOUNDARY_CACHE (1U << 29)
#define HTP_PROF_Q4_BOUNDARY_RANGE (1U << 28)

enum htp_op_flags {
    HTP_OPFLAGS_STUB  = (1U << 0),
    HTP_OPFLAGS_Q4_DSP_BOUNDARY = (1U << 1), // default-off DFlash dependency probe
    HTP_OPFLAGS_Q4_SKIP_HMX = (1U << 2),
    HTP_OPFLAGS_Q4_SKIP_CACHE = (1U << 3),
    HTP_OPFLAGS_Q4_RANGE_CACHE = (1U << 4),
};

// Wire ABI version for host/skel pairing. Bump whenever *anything* about the
// host<->skel wire contract changes (IDL methods, opcodes, descriptors, etc.).
// Version 8: add HTP_TYPE_IQ2_NL_G16 (46), HTP_TYPE_IQ3_NL_G16 (47), HTP_TYPE_IQ5_NL_G16 (48).
// [L291 K90 CALIBRATED] 8 系 L245 换装期拍脑袋值（当时无 skel 可对账）。真机实证：
// 对家官方 skel（sha 19555c05）err=0x0 报 7，对家官方 host 反汇编 `cmp w4,#0x7`
// （8338c）＝vendored 配对 skel 的合同真值 7。NL_G16 三型系我方增量，对家 skel 无
// 对应实现＝该三型模型运行时单 op 拒（已知边界，现役测试模 lfm3-q4_0/15B-IQ3_XXS
// 均不触；自构 skel 工具链到位日回 8）。
// [B3 2026-12-29 落刀] abi 7->8：本树自构配对即 v8（可选5 准文）。8 承载：
// ① htp_mm_kernel_params 合并还原（packed-156；10 员 HEAD 逐字回植＋出处标，
// HEAD 兼容位、bytes 0-39 与 HEAD 布局逐字节同构）；② kernel_params blob
// 32->48 员（192B，headroom 36B）；③ host 侧同树镜像同一 matmul-ops.h（单一
// 真源，无独立 host 镜像定义）；④ flags bit0 ≡ pipeline 同源双写
// （htp-kparams.cpp 填充侧钉死，单侧写＝runtime 失配）。旧对家 skel（合同真值
// 7）遇 v8 host＝部署期配对约束：IDL 无 abi RPC、运行期不可探测（main.c 协商
// 闸休眠，引文见 round10 三件套）。
#define HTP_IFACE_ABI_VERSION 8

// stop() returns this when compute/queue teardown succeeded but one or more DSP
// mappings could not be unmapped; the context is kept for a close() retry.
#define HTP_ERR_UNMAP_UNCONFIRMED 0x8000DEAD /* project-private, not an AEE transport code */

// Op descriptor
struct htp_op_desc {
    uint32_t opcode;                    // GGML/HTP Op
    uint32_t flags;                     // Op flags
    int32_t  params[HTP_OP_MAX_PARAMS]; // Params for the op, e.g. epsilon of RMS norm
    int32_t  kernel_params[HTP_OP_MAX_KERN_PARAMS]; // generic blob for host-precomputed parameters
    uint16_t src[HTP_OP_MAX_INPUTS];    // Input tensors indices
    uint16_t dst[HTP_OP_MAX_OUTPUTS];   // Output tensor indices
    uint16_t pad[2];                    // padding to align to 64 bits
};

#ifdef __HVX_ARCH__
#if __HVX_ARCH__ <= 73
#define HTP_MAX_NTHREADS 6
#define HTP_MAX_NHVX     4
#elif __HVX_ARCH__ <= 75
#define HTP_MAX_NTHREADS 8
#define HTP_MAX_NHVX     6
#else
#define HTP_MAX_NTHREADS 10
#define HTP_MAX_NHVX     8
#endif

_Static_assert(HTP_MAX_NTHREADS <= HTP_OP_MAX_NTHREADS, "HTP_MAX_NTHREADS exceeds HTP_OP_MAX_NTHREADS");
_Static_assert(HTP_MAX_NHVX     <= HTP_OP_MAX_NHVX,     "HTP_MAX_NHVX exceeds HTP_OP_MAX_NHVX");
#endif

#define HTP_TRACE_MAX_EVENTS 256

enum htp_profiler_mode {
    HTP_PROF_DISABLED = 0,
    HTP_PROF_BASIC    = 1,
    HTP_PROF_PMU      = 2,
    HTP_PROF_TRACE    = 3,
};

// DCVS/HMX power profile requested for the session.
enum htp_power_mode {
    HTP_POWER_MODE_LOW_POWER_SAVER            = 0,
    HTP_POWER_MODE_POWER_SAVER                = 1,
    HTP_POWER_MODE_HIGH_POWER_SAVER           = 2,
    HTP_POWER_MODE_LOW_BALANCED               = 3,
    HTP_POWER_MODE_BALANCED                   = 4,
    HTP_POWER_MODE_HIGH_PERFORMANCE           = 5,
    HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE = 6,
    HTP_POWER_MODE_BURST                      = 7,

    HTP_POWER_MODE_COUNT
};

enum htp_trace_event_id {
    HTP_TRACE_EVT_DMA                 = 0,
    HTP_TRACE_EVT_L2FLUSH             = 1,
    HTP_TRACE_EVT_INIT                = 2,
    HTP_TRACE_EVT_BUFF                = 3,
    HTP_TRACE_EVT_FENCE               = 4,
    HTP_TRACE_EVT_DMA_WAIT            = 5,

    HTP_TRACE_EVT_HVX_COMP            = 20,
    HTP_TRACE_EVT_HVX_A_QUANT         = 21,
    HTP_TRACE_EVT_HVX_A_PREP          = 22,
    HTP_TRACE_EVT_HVX_W_DEQUANT       = 23,
    HTP_TRACE_EVT_HVX_W_PREP          = 24,
    HTP_TRACE_EVT_HVX_O_PROC          = 25,
    HTP_TRACE_EVT_HVX_FA_QK           = 26,
    HTP_TRACE_EVT_HVX_FA_SFM          = 27,
    HTP_TRACE_EVT_HVX_FA_Q_PREP       = 28,
    HTP_TRACE_EVT_HVX_FA_K_PREP       = 29,
    HTP_TRACE_EVT_HVX_FA_V_PREP       = 30,

    HTP_TRACE_EVT_HVX_GDN_PREP        = 31,
    HTP_TRACE_EVT_HVX_GDN_SOLVE       = 32,
    HTP_TRACE_EVT_HVX_GDN_V_PREP      = 33,
    HTP_TRACE_EVT_HVX_GDN_D_PREP      = 34,
    HTP_TRACE_EVT_HVX_GDN_OUT         = 35,
    HTP_TRACE_EVT_HVX_GDN_STATE       = 36,
    HTP_TRACE_EVT_HVX_GDN_REM         = 37,

    HTP_TRACE_EVT_HMX_COMP            = 40,
    HTP_TRACE_EVT_HMX_WAIT            = 41,
};

struct htp_trace_desc {
    uint32_t cycles;  // lower 32-bits of cycle counter
    uint16_t id;      // Event ID
    uint16_t info;    // bit 15: is_stop. bits 14-0: tile/chunk index or other metadata.
};

#define HTP_PROF_PMU_NCNT 8

// Profile descriptor
struct htp_prof_desc {
    uint32_t opcode;                 // GGML/HTP Op
    uint32_t usecs;                  // Number of usec
    uint32_t cycles_start;           // Start cycle counter
    uint32_t cycles_stop;            // Stop cycle counter
    uint32_t pmu[HTP_PROF_PMU_NCNT]; // PMU counters
};

struct htp_opbatch_req {
    uint64_t seq;            // Sequence number
    uint32_t n_bufs;         // Number of buffers
    uint32_t n_tensors;      // Number of tensors
    uint32_t n_ops;          // Number of ops
    uint32_t n_traces;       // Number of trace descriptors per thread
    uint32_t dma_pace_ap;    // AP-guided DMA pacing (cycles/KiB per HVX thread)
    uint32_t dma_pace_flags; // [1:0]=mode, [2]=single_flight, [23:8]=auto_thresh, [31:24]=auto_max/16
    // struct htp_buf_desc  bufs[];    -- dspqueue buf 0
    // struct htp_tensor    tensors[]; -- dspqueue buf 0
    // struct htp_op_desc   ops[];     -- dspqueue buf 0
};

struct htp_opbatch_rsp {
    uint64_t seq;            // Sequence number
    uint64_t cycles_start;   // Start cycle counter
    uint64_t cycles_stop;    // Stop cycle counter
    uint32_t status;         // HTP_STATUS_...
    uint32_t n_bufs;         // Number of buffers
    uint32_t n_tensors;      // Number of tensors
    uint32_t n_ops;          // Number of op profile descriptors
    uint32_t usecs;          // Number of usec
    uint32_t n_traces[HTP_OP_MAX_NTHREADS];
    // T-0304: P0 op-buffer counters (GGML_HEXAGON_OPBUFSTAT).  abi_magic lets
    // the host reject a skel built from different headers instead of silently
    // reading a shorter legacy response.  Host and skels must be rebuilt
    // together whenever this layout changes.
    uint32_t abi_magic;      // HTP_OPBATCH_ABI_MAGIC
    uint32_t miss_node_idx;  // HTP_STATUS_MOE_MISS: packed (batch_rel_op << 16) | (host_node_idx & 0xFFFF); 0 otherwise
    struct htp_opbuf_stats opbuf;
    struct htp_dma_stats   dma_stats;
    // struct htp_prof_desc profs[];  -- dspqueue buf 0
};

HTP_OPBUF_STATIC_ASSERT(sizeof(struct htp_opbuf_stats) == 72,  "htp_opbuf_stats ABI changed");
HTP_OPBUF_STATIC_ASSERT(sizeof(struct htp_dma_stats)   == 24,  "htp_dma_stats ABI changed");
HTP_OPBUF_STATIC_ASSERT(sizeof(struct htp_opbatch_req) == 32,  "htp_opbatch_req ABI changed");
HTP_OPBUF_STATIC_ASSERT(sizeof(struct htp_opbatch_rsp) == 192, "htp_opbatch_rsp ABI changed");

// Host-side ABI checks (T-0304).  A skel built before the counters were
// appended writes a shorter response; a skel built from a different header
// revision writes the right size but a different magic.  Both must be
// rejected loudly instead of being read as the current layout.
static inline int htp_opbatch_rsp_size_ok(uint32_t rsp_size, uint32_t n_dbufs) {
    return rsp_size == sizeof(struct htp_opbatch_rsp) && n_dbufs == 1;
}

static inline int htp_opbatch_rsp_magic_ok(uint32_t abi_magic) {
    return abi_magic == HTP_OPBATCH_ABI_MAGIC;
}

// Stage-2 HTP_STATUS_MOE_MISS packed response payload helpers:
// high 16 bits = batch-local op index, low 16 bits = host node index.
static inline uint32_t htp_moe_pack_miss_idx(uint32_t rel_op, uint32_t node_idx) {
    return ((rel_op & 0xFFFFu) << 16) | (node_idx & 0xFFFFu);
}

static inline uint32_t htp_moe_unpack_miss_rel_op(uint32_t packed) {
    return (packed >> 16) & 0xFFFFu;
}

static inline uint32_t htp_moe_unpack_miss_node_idx(uint32_t packed) {
    return packed & 0xFFFFu;
}

#endif /* HTP_OPS_H */
