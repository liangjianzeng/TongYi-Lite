// ============================================================================
// q4_kv_append_scalar.cl — a2-attn-kv 批（2026-12-13）：KV append 族三核的标量转写。
// ============================================================================
// 转写来源（CUDA 原核）：
//   [1] kv_append_batch_kernel  = src/q4lite/q4_attn.cu:121-133（fp16 KV append of N cells
//       at pos0..；launch q4_attn.cu:767 <<<grid=(N*kv_width()+255)/256, 256>>>，非 paged 路；
//       paged 变体 kv_append_batch_paged_kernel 不在本批）。
//       实参序（shim 广播序，build/android-opencl/cpu_shim/q4_attn.cu.cpp 实锤）=
//       (kp, vp, k, v, N, pos0, nkv, hd)。
//   [2] kv_append_win_kernel    = src/q4lite/q4_attn.cu:989-1001（窗口路：cell 位置取
//       steps[t*kStepCount + kStepPos]；launch q4_attn.cu:1080/1404 <<<grid=(n*kv_width()+255)/256,
//       256>>>）。实参序 = (kp, vp, k, v, n, nkv, hd, steps)。
//   [3] kv_append_kernel        = src/kernels/cuda/qsa.cu:122-143（单 token step 路：位置取
//       step[kStepPos]；page 表间接；KV streaming 时同写 host 副本。launch qsa.cu:627
//       <<<grid_for(nkv*hd, 128), 128>>>，grid_for = (n+127)/128，n = nkv*hd 常量）。
//       实参序 = (k_pool, v_pool, table, step, kcur, vcur, kv_heads, head_dim, page_size, host)；
//       host = KvHostPools{uint16_t* k_pool; uint16_t* v_pool}（按值结构体，16B；
//       include/strata/kernels/kv_stream.hpp:32）。q4lite decode 路 host 恒 null
//       （q4_attn.cu:973 kv_append_step 8 实参 → host 默认 {}）。
// 坏核根因（replay）：三核均纯元素级（无 shared/shfl/syncthreads/atomic）——replay 数值正确，
//   注册收益 = GPU 腿性能（734/730/1 miss 的 CPU 发射税）。f16 转换 = K::f16_from_f32
//   （include/strata/kernels/f16_bits.hpp:37 RN-even，inf/NaN/溢出/下溢分支逐位镜像）。
// 几何映射（注册后 shim 1D 折叠）：三 launch 均 1D（grid × 256 或 × 128）→ global = gx*lbx、
//   local = lbx；核内 i = blockIdx.x*B + threadIdx.x = get_global_id(0)（元素级 1:1，越界 no-op）。
// 数值语义镜像注记：
//   - f16_from_f32 逐位镜像 f16_bits.hpp（含 rawexp==0xFF → sign|0x7C00|(man?0x200:0) 的
//     NaN 静默化面、exp>=31 → inf 饱和面、exp<-10 → ±0 下溢面；与 q4_to_f16_scalar.cl 的
//     fp16_ieee 族**不同**——彼件镜像 prefill to_f16，本批镜像 q4lite KV 路实用的 f16_bits.hpp）；
//   - 池布局 [page][kv_head][4][hd]（page_size=4 硬编码于 row 公式，与原核同）；
//   - kv_append_kernel 的 host 副本支（host.k_pool != null）：q4lite decode 恒死面；
//     结构体内裸指针 = 引擎 host 指针直引（UMA 面），rb/写同步面只覆盖顶层指针参 →
//     若未来 KV streaming 路启用（host 非 null），其写者回读需 lead 另裁（注记在案）。
// 可移植性：OpenCL C 1.2 核心（as_uint/位运算/long——无扩展、无 subgroup）。
// ============================================================================

// f16_bits.hpp:37 f16_from_f32 的逐位镜像（RN-even；见文件头注 [f16]）。
static inline ushort q4_a2_f16_from_f32(float f) {
    const uint x = as_uint(f);
    const uint sign = (x >> 16) & 0x8000u;
    const uint rawexp = (x >> 23) & 0xFFu;
    const int exp = (int) rawexp - 127 + 15;
    uint man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (ushort) (sign | 0x7C00u | (man ? 0x200u : 0u));   // inf / NaN 静默化
    if (exp >= 31) return (ushort) (sign | 0x7C00u);                               // 有限溢出 → inf
    if (exp <= 0) {
        if (exp < -10) return (ushort) sign;                                       // 下溢 → ±0
        man |= 0x800000u;                                                          // 恢复隐含 1
        const uint sh = (uint) (14 - exp);                                         // sh ∈ [14, 24]
        uint h = (man >> sh) & 0x3FFu;
        const uint rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (ushort) (sign | h);
    }
    uint h = (uint) (sign | ((uint) exp << 10) | (man >> 13));
    const uint rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                        // 进位可 bump 指数
    return (ushort) h;
}

// [1] kv_append_batch_kernel（q4_attn.cu:121）：N cell 顺序写 pos0..（identity page 面）。
// 实参序与 launch 同构：(kp, vp, k, v, N, pos0, nkv, hd)。
kernel void k_kv_append_batch_scalar(global ushort* kp, global ushort* vp, global const float* k,
                                     global const float* v, int N, int pos0, int nkv, int hd) {
    const size_t i = (size_t) get_global_id(0);
    const size_t total = (size_t) N * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, d = r % hd;
    const size_t cell = (size_t) pos0 + t;
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    kp[row * hd + d] = q4_a2_f16_from_f32(k[i]);
    vp[row * hd + d] = q4_a2_f16_from_f32(v[i]);
}

// [2] kv_append_win_kernel（q4_attn.cu:989）：窗口路，cell = steps[t*kStepCount + kStepPos]。
// 实参序与 launch 同构：(kp, vp, k, v, n, nkv, hd, steps)。kStepCount=4、kStepPos=0（qsa.hpp:161-165）。
kernel void k_kv_append_win_scalar(global ushort* kp, global ushort* vp, global const float* k,
                                   global const float* v, int n, int nkv, int hd,
                                   global const int* steps) {
    const size_t i = (size_t) get_global_id(0);
    const size_t total = (size_t) n * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, dd = r % hd;
    const size_t cell = (size_t) steps[t * 4 + 0];
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    kp[row * hd + dd] = q4_a2_f16_from_f32(k[i]);
    vp[row * hd + dd] = q4_a2_f16_from_f32(v[i]);
}

// [3] kv_append_kernel（qsa.cu:122）：单 token step 路 + page 表间接 + KV streaming host 副本。
// 实参序与 launch 同构：(k_pool, v_pool, table, step, kcur, vcur, kv_heads, head_dim, page_size, host)。
typedef struct { global ushort* k_pool; global ushort* v_pool; } q4_a2_KvHostPools;

kernel void k_kv_append_scalar(global ushort* k_pool, global ushort* v_pool, global const int* table,
                               global const int* step, global const float* kcur, global const float* vcur,
                               int kv_heads, int head_dim, int page_size, q4_a2_KvHostPools host) {
    const long pos = (long) step[0];                       // kStepPos（qsa.cu:125 __ldg(step+kStepPos)）
    const int i = (int) get_global_id(0);
    if (i >= kv_heads * head_dim) return;
    const int h = i / head_dim, d = i - h * head_dim;
    const long page = (long) table[pos / page_size];
    if (page >= 0) {
        const long row = (page * kv_heads + h) * page_size + (pos % page_size);
        k_pool[row * head_dim + d] = q4_a2_f16_from_f32(kcur[i]);
        v_pool[row * head_dim + d] = q4_a2_f16_from_f32(vcur[i]);
    }
    if (host.k_pool != NULL) {                             // KV streaming host 副本（q4lite decode 恒 null）
        const long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        host.k_pool[row * head_dim + d] = q4_a2_f16_from_f32(kcur[i]);
        host.v_pool[row * head_dim + d] = q4_a2_f16_from_f32(vcur[i]);
    }
}