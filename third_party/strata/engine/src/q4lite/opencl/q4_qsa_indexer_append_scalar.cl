// ============================================================================
// q4_qsa_indexer_append_scalar.cl — a2-attn-kv 批（2026-12-13）：QSA indexer 键 append 族四核
// 的标量转写（raw keys → 4-cell 块均值 → RMSNorm → partial RoPE → pooled/dead/tail/block_pos）。
// ============================================================================
// 转写来源（CUDA 原核，src/kernels/cuda/native_qsa_indexer.cu）：
//   [1] append        = append_body<TAB> :56-166（模板体；host 面 append<TAB> :302-308
//       <<<1, THREADS=256>>>，TAB 实例 = rt.cos != nullptr 时 <true>——两实例同发射名 "append"
//       （模板剥除；shim 树 2 发射点，build/android-opencl/cpu_shim/native_qsa_indexer.cu.cpp
//       实锤）。实参序（**20 件**，shim 实锤）= (raw, pos_dev(int32*), pos_stride(int),
//       n_steps(int), pos_base(int), gamma, epsilon(float), tail, dead, pooled, block_pos,
//       max_cells(int), theta_scale(float), freq_scale, corr_low, corr_high, ext_factor,
//       mscale, mtab(int32*), rt(RopeTab 按值 24B))。pos_dev = relative_pos_device、
//       raw_step = raw + step_idx*D、pos = pos_dev[step_idx*pos_stride]。
//   [2] append_first  = :196-224 <<<1, 256>>>。实参序（**13 件**，shim 实锤）= (raw, gamma,
//       epsilon, dead, pooled, theta_scale, freq_scale, corr_low, corr_high, ext_factor,
//       mscale, mtab, rt)。pooled_value(zero_pos=true) 面：p_used=0、theta=0。
//   [3] append_blocks = :226-262 <<<hi-first+1, 256>>>。实参序（**20 件**，shim 实锤）=
//       (raw, n(int64), p0(int64), pos_base(int), gamma, epsilon, tail, dead, pooled, block_pos,
//       first_block(int64), last_block(int64), theta_scale, freq_scale, corr_low, corr_high,
//       ext_factor, mscale, mtab, rt)。b = first_block + blockIdx.x。
//   [4] append_tail   = :375-380 <<<R-1=3, D=128>>>。实参序（**4 件**，shim 实锤）=
//       (raw, n(int64), p0(int64), tail)。
//   几何常量：D=128, R=4, ROT=64, THREADS=256（:34 编译期 static_assert 于 core/geometry）。
//   辅助面镜像：mrope_pos（mrope.hpp:51 tab?tab[pos*3+pair%3]:pos）、rope_tab_cs（mrope.hpp:56
//     p<0||p>=max_pos 回落解析）、yarn::ramp/scaled_angle（rope_yarn_math.hpp:57-81）、
//     f16 往返 = __half2float(__float2half_rn(x)) = f32_from_f16(f16_from_f32(x))
//     （f16_bits.hpp:37/:76 逐位镜像；与 q4_to_f16_scalar.cl 的 fp16_ieee 族**不同**面）。
// 坏核根因（replay）：四核均 __shared__（values/partials）+ warp_sum __shfl_xor_sync（:40-45）
//   + __syncthreads——replay 下 identity shfl → RMS 分母坏 → 归一化坏 → 前向坏。注册是本族上
//   GPU 的唯一正路。miss 面（lead 清单）：append_tail 730 / append_blocks 210 / append_first 30
//   / append 7。
// 几何映射（注册后 shim 1D 折叠）：
//   [1][2] <<<1,256>>> → global=256、local=256 单 workgroup → d = get_local_id(0)；
//   [3] <<<nblocks,256>>> → global=nblocks*256、local=256 → b = first_block+get_group_id(0)、
//       d = get_local_id(0)；
//   [4] <<<3,128>>> → global=384、local=128 → s = get_group_id(0) ∈ [0,3)、d = get_local_id(0)。
// warp_sum 重构（norm_scale :187-196）：原核两级 warp xor 树（32 lane → partials[8] → 8 lane
//   再树）→ 本核 __local red[256]（warp 独占 32 槽）+ barrier + lane0 串行 32 加写 partials[8]
//   + barrier + 全员串行 8 加（step_norm 先例：串行 vs xor 树 ~1e-7 相对差，oracle 容差面）。
//   **barrier 一致性**（坏核教训 #4）：norm 段在 `pos==0||slot==3`（append，pos/slot 全 item
//   同值）/无条件（first/blocks）内 → 分支 uniform → 全 items 同数到达 barrier；append 循环尾
//   `n_steps>1 → barrier`（:163）uniform（n_steps 同值）。
// 竞写面取证（坏核教训 #1）：tail/values 均**列分片**（work-item d 独占 tail[*][d]/values[d]
//   列）——同 item 程序序自见；跨 item 只有 values 的 rope 对读（values[pair]/values[pair+32]，
//   跨 item）→ 该处 barrier（原核 :133 同位）。pooled[b*128+d]/dead[d] 写 = (b,d) 唯一；
//   append_blocks 末块 spare 写 pooled[(b+1)*128+d] = dead[d]：b+1 不在本 launch 块程 →
//   无重叠（:255-259 同构）。block_pos 写 = d==0 单 item。跨步序：append 循环尾 barrier 保
//   步间 tail 读写序（slot==3 步读前步 tail；pos==0 步 sum 全取 incoming 不读 tail，:79-82）。
// TAB 模板面：rt.cos != null 运行时检查镜像模板选择（rope_tab_cs p 越界回落解析同 :60-61）→
//   单 .cl 服务 <true>/<false> 两实例（同发射名 "append"/"append_first"/"append_blocks"）。
// 数值语义镜像注记：
//   - mean = __fmaf_rn(0.25f, sum, 0)（:88/:211/:240 同）；sum 左结合 __fadd_rn 链（:80-82/
//     :209-210/:238-239 同；append 的 sum 首项 = pos==0 ? incoming : tail[d]，:80）；
//   - scale = rsqrtf(sq_total/128 + eps)（:195/:212/:241；rsqrtf 近似面 = OpenCL rsqrt，
//     oracle 1/sqrtf 容差面，GDN 先例）；
//   - rope：theta_extrap = p_used * powf(theta_scale, pair)（:179/:277 面同）；
//     p_used = zero_pos/pos==0 ? 0 : mrope_pos(mtab, rope_pos, pair)；
//     y = d<32 ? a*c - z*s : a*s + z*c（a = values[pair]、z = values[pair+32]，:182-183 同）；
//   - append_tail cell 式 = last - ((last%4) - s + 4) % 4（:378 同，last = p0+n-1 ≥ 0 面）；
//   - int64 实参（n/p0/first_block/last_block）→ .cl long（LP64 8B，host int64_t 同宽）。
// 可移植性：OpenCL C 1.2 核心（barrier/__local/as_uint/as_float/pow/log——无扩展、无 subgroup）。
// ============================================================================

#define A2_D 128
#define A2_R 4
#define A2_ROT 64

// ---- f16 往返（f16_bits.hpp:37 f16_from_f32 + :76 f32_from_f16 逐位镜像；同 kv 件注）----
static inline ushort q4_a2_f16_from_f32(float f) {
    const uint x = as_uint(f);
    const uint sign = (x >> 16) & 0x8000u;
    const uint rawexp = (x >> 23) & 0xFFu;
    const int exp = (int) rawexp - 127 + 15;
    uint man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (ushort) (sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 31) return (ushort) (sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (ushort) sign;
        man |= 0x800000u;
        const uint sh = (uint) (14 - exp);
        uint h = (man >> sh) & 0x3FFu;
        const uint rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (ushort) (sign | h);
    }
    uint h = (uint) (sign | ((uint) exp << 10) | (man >> 13));
    const uint rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (ushort) h;
}

static inline float q4_a2_f16_bits_to_f32(ushort h) {
    const uint sign = (uint) (h & 0x8000u) << 16;
    const int he = (int) ((h >> 10) & 0x1Fu);
    const uint hm = h & 0x3FFu;
    uint fu;
    if (he == 0) {
        if (hm == 0u) {
            fu = sign;
        } else {
            int L = 0;
            uint t = hm;
            while (t >>= 1) ++L;
            fu = sign | ((uint) (127 + L - 24) << 23) | ((hm & ((1u << L) - 1u)) << (24 - L));
        }
    } else if (he == 0x1F) {
        fu = sign | 0x7F800000u | (hm << 13);
    } else {
        fu = sign | ((uint) (he - 15 + 127) << 23) | (hm << 13);
    }
    return as_float(fu);
}

static inline float q4_a2_f16_roundtrip(float x) {
    return q4_a2_f16_bits_to_f32(q4_a2_f16_from_f32(x));
}

// ---- rope 面（mrope.hpp:51 / rope_yarn_math.hpp:57-81 镜像）----
typedef struct { global const float* cos; global const float* sin; int max_pos; } q4_a2_RopeTab;

static inline int q4_a2_mrope_pos(global const int* tab, int pos, int pair) {
    return tab ? tab[(size_t) pos * 3 + pair % 3] : pos;
}

static inline float q4_a2_yarn_ramp(float low, float high, int pair) {
    const float span = high - low;
    const float denom = span > 0.001f ? span : 0.001f;
    const float y = ((float) pair - low) / denom;
    const float c = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
    return 1.0f - c;
}

static inline void q4_a2_scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high,
                                      float ext_factor, float mscale_in, int pair, float* cos_out,
                                      float* sin_out) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mag = mscale_in;
    if (ext_factor != 0.0f) {
        const float mix = q4_a2_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
        mag = mag * (1.0f + 0.1f * log(1.0f / freq_scale));
    }
    *cos_out = cos(theta) * mag;
    *sin_out = sin(theta) * mag;
}

// pooled_value（:168-186 共用面）：values[d] 出，d<64 对旋转（表/解析双路）。
static inline float q4_a2_pooled_value(const local float* values, int d, int rope_pos, int zero_pos,
                                       float theta_scale, float freq_scale, float corr_low, float corr_high,
                                       float ext_factor, float mscale, global const int* mtab,
                                       q4_a2_RopeTab rt) {
    float y = values[d];
    if (d < A2_ROT) {
        const int pair = d % (A2_ROT / 2);
        const int p_used = zero_pos ? 0 : q4_a2_mrope_pos(mtab, rope_pos, pair);
        float c, s;
        if (rt.cos != NULL && p_used >= 0 && p_used < rt.max_pos) {   // rope_tab_cs 面（:56-61）
            c = rt.cos[(size_t) p_used * 32 + pair];
            s = rt.sin[(size_t) p_used * 32 + pair];
        } else {
            const float theta_extrap = (float) p_used * pow(theta_scale, (float) pair);
            q4_a2_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, &c, &s);
        }
        const float a = values[pair], z = values[pair + A2_ROT / 2];
        y = d < (A2_ROT / 2) ? a * c - z * s : a * s + z * c;
    }
    return y;
}

// norm_scale（:187-196 重构）：128 维 RMS（256 items，d≥128 零贡献）；red/partials 由核
// 最外声明传入。barrier 一致性见文件头注。
static inline float q4_a2_norm_scale(float mean, int d, float epsilon, local float* red,
                                     local float* partials) {
    const float sq = (d < A2_D) ? mean * mean : 0.0f;
    red[d] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if ((d & 31) == 0) {
        float wsum = 0.0f;
        const int wbase = (d >> 5) * 32;
        for (int j = 0; j < 32; ++j) wsum += red[wbase + j];
        partials[d >> 5] = wsum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += partials[w];
    return rsqrt(total / (float) A2_D + epsilon);
}

// ---- [1] append（append_body :56-166；n_steps 循环 + 尾 barrier）----
kernel void k_append_scalar(global const float* raw, global const int* pos_dev, int pos_stride, int n_steps,
                            int pos_base, global const float* gamma, float epsilon, global float* tail,
                            global float* dead, global float* pooled, global int* block_pos, int max_cells,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, global const int* mtab, q4_a2_RopeTab rt) {
    const int d = (int) get_local_id(0);            // <<<1,256>>>：单 workgroup
    __local float values[A2_D];
    __local float red[256];
    __local float partials[8];
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (size_t) step_idx * A2_D;
            const int slot = pos % A2_R;
            float incoming = 0.0f;
            if (d < A2_D) {
                incoming = q4_a2_f16_roundtrip(raw_step[d]);
                if (slot < A2_R - 1) tail[(size_t) slot * A2_D + d] = incoming;
            }
            if (pos == 0 || slot == A2_R - 1) {
                float mean = 0.0f;
                if (d < A2_D) {
                    float sum = pos == 0 ? incoming : tail[d];
                    for (int j = 1; j < A2_R; ++j)
                        sum = sum + ((pos == 0 || j == A2_R - 1) ? incoming : tail[(size_t) j * A2_D + d]);
                    mean = fma(0.25f, sum, 0.0f);
                }
                const float scale = q4_a2_norm_scale(mean, d, epsilon, red, partials);
                if (d < A2_D) values[d] = scale * mean * gamma[d];
                barrier(CLK_LOCAL_MEM_FENCE);       // :133（values 跨 item 对读前）
                if (d < A2_D) {
                    const int b = pos / A2_R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + A2_R * b;
                    const float y = q4_a2_pooled_value(values, d, rope_pos, pos == 0 ? 1 : 0, theta_scale,
                                                       freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
                    pooled[(size_t) b * A2_D + d] = y;
                    if (pos == 0) dead[d] = y;
                    else pooled[(size_t) (b + 1) * A2_D + d] = dead[d];
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
                }
            }
        }
        if (n_steps > 1) barrier(CLK_LOCAL_MEM_FENCE);   // :163（uniform；步间 tail 序面）
    }
}

// ---- [2] append_first（:196-224；cell 0 spare 面：pooled[0] + dead）----
kernel void k_append_first_scalar(global const float* raw, global const float* gamma, float epsilon,
                                  global float* dead, global float* pooled, float theta_scale,
                                  float freq_scale, float corr_low, float corr_high, float ext_factor,
                                  float mscale, global const int* mtab, q4_a2_RopeTab rt) {
    const int d = (int) get_local_id(0);            // <<<1,256>>>：单 workgroup
    __local float values[A2_D];
    __local float red[256];
    __local float partials[8];
    float mean = 0.0f;
    if (d < A2_D) {
        const float incoming = q4_a2_f16_roundtrip(raw[d]);
        float sum = incoming;
        for (int j = 1; j < A2_R; ++j) sum = sum + incoming;
        mean = fma(0.25f, sum, 0.0f);
    }
    const float scale = q4_a2_norm_scale(mean, d, epsilon, red, partials);
    if (d < A2_D) values[d] = scale * mean * gamma[d];
    barrier(CLK_LOCAL_MEM_FENCE);                   // :213
    if (d >= A2_D) return;
    const float y = q4_a2_pooled_value(values, d, 0, 1, theta_scale, freq_scale, corr_low, corr_high,
                                       ext_factor, mscale, mtab, rt);
    pooled[d] = y;
    dead[d] = y;
}

// ---- [3] append_blocks（:226-262；完成块批 + 末块 spare/block_pos）----
kernel void k_append_blocks_scalar(global const float* raw, long n, long p0, int pos_base,
                                   global const float* gamma, float epsilon, global const float* tail,
                                   global const float* dead, global float* pooled, global int* block_pos,
                                   long first_block, long last_block, float theta_scale, float freq_scale,
                                   float corr_low, float corr_high, float ext_factor, float mscale,
                                   global const int* mtab, q4_a2_RopeTab rt) {
    const long b = first_block + (long) get_group_id(0);
    const int d = (int) get_local_id(0);
    __local float values[A2_D];
    __local float red[256];
    __local float partials[8];
    float mean = 0.0f;
    if (d < A2_D) {
        float sum = 0.0f;
        for (int j = 0; j < A2_R; ++j) {
            const long cell = b * A2_R + j;
            const float v = cell >= p0 ? q4_a2_f16_roundtrip(raw[(cell - p0) * A2_D + d])
                                       : tail[(size_t) j * A2_D + d];
            sum = (j == 0) ? v : sum + v;
        }
        mean = fma(0.25f, sum, 0.0f);
    }
    const float scale = q4_a2_norm_scale(mean, d, epsilon, red, partials);
    if (d < A2_D) values[d] = scale * mean * gamma[d];
    barrier(CLK_LOCAL_MEM_FENCE);                   // :243
    if (d >= A2_D) return;
    const int rope_pos = pos_base + A2_R * (int) b;
    pooled[(size_t) b * A2_D + d] = q4_a2_pooled_value(values, d, rope_pos, 0, theta_scale, freq_scale,
                                                       corr_low, corr_high, ext_factor, mscale, mtab, rt);
    if (b == last_block) {
        pooled[(size_t) (b + 1) * A2_D + d] = dead[d];
        if (d == 0) *block_pos = rope_pos;
    }
}

// ---- [4] append_tail（:375-380；批后尾：slot s = 末 3 cell 中 cell%4==s 者，若有）----
kernel void k_append_tail_scalar(global const float* raw, long n, long p0, global float* tail) {
    const int s = (int) get_group_id(0);            // <<<3,128>>>：s ∈ [0,3)
    const int d = (int) get_local_id(0);            // ∈ [0,128)
    if (d >= A2_D) return;
    const long last = p0 + n - 1;
    const long cell = last - ((last % A2_R) - s + A2_R) % A2_R;
    if (cell < p0) return;
    tail[(size_t) s * A2_D + d] = q4_a2_f16_roundtrip(raw[(cell - p0) * A2_D + d]);
}