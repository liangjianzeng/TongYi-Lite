// q4_gemv_sk_scalar.cl — gemv_sk_kernel<CODE,NT,Q8=false> 标量变体（单矩阵 S_K GEMV），**code-aware**（(a-i) 根因修复，2026-12-13）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/ling32/ling32_kernels.cu:57-83（gemv_sk_kernel<CODE,NT,Q8>：row=blockIdx.x*4+warp、
//                row_dot<CODE,NT,Q8>、shfl_xor 蝶形归约、out[(t0+t)*out_stride+row]、*o=accumulate?*o+acc:acc）
//   发射点      = src/ling32/ling32_kernels.cu:85-98（launch_gemv_nt/launch_gemv_code：grid=dim3((rows+3)/4,(N+NT-1)/NT)、
//                block=128；NT 按 N 选 1/4/8/16——模板参，本核运行参 N 循环取代）
//   row_dot     = src/ling32/ling32_dev.cuh:110-146（row_dot<CODE,NT,false>：float act 路径、act 列=sb*256+idx0、q=byte-kHalf）
//   load_w8<6>  = src/ling32/ling32_dev.cuh:99-103（S6_K 6-bit 权：4-bit 低平面 + 2-bit 高平面）
//   sk_sb_bytes = src/ling32/ling32_dev.cuh:59（code==6 → 198，code==8 → 262）；Sk<6>::kHalf = :64（31.5f）
//   host 入口   = src/ling32/ling32_kernels.cu:568-582（gemv_sk switch(code) → launch_gemv_code<code>）；q4_model.hpp:136 gemv_dense fallback 消费
// (a-i) code-aware（lead 裁断，2026-12-13 根因修复）：Qwen4-35B-A3B-Compact 的 gdn.qkv/z 运行时为 **S6_K（code=6）**
//   （dump 实证 meta code=6 sb_bytes=198 wqkv_bytes=12976128=8192·8·198），而本核原只转写 CODE=8（262B/8-bit 码）。
//   shim 剥模板参（strata_cl_dispatch.hpp:403/507「launch 名 gemv_sk_kernel、8 实参无 code」）→ CL dispatch 对 code 全盲
//   → code-6 数据（198B/6-bit）走 code-8 .cl（262B/8-bit）→ 偏移错 + 位宽错 → garbage → NaN（gemv_dense :136 prefill fallback）。
//   修复：核签名尾 +`int code`（运行实参；ling32_kernels.cu 三发射点尾 +CODE 透传；shim variadic cl_set_arg 自动设 cl_int、
//   标量无 writeback/readback、rb_mask 1<<5 不变 → dispatch 零改动），本核按 code 分支：S6_K(6)→198B 超块 + 6-bit 解码；
//   S8_K(8)→262B 超块 + 8-bit 解码（原路逐位不变，零回归）。code 为 uniform 分支（同发射内无分歧）。
//   注：code∈{2,3,4,5}（S2/3/4/5_K）本核不解（else 按 8-bit）——与原核同限（原亦仅 CODE=8）；本模型 gemv_sk 矩阵非此些码。
// 格式（两码 superblock 头部同构，仅 payload 编码不同）：
//   W = rows × nsb(=K>>8) 个 superblock：[0..1] fp16 D（小端 ushort）、[2..5] 4 组字节 u[g]（g=0..3 组尺度）；
//     S8_K(262B)：[6..261] 256 int8 码（1 字节/权，sign-ext）。
//     S6_K(198B)：[6..133] 4-bit 低平面（128B，权 w 低 4 位 = pl[w>>1] 之 nibble(w&1)）+ [134..197] 2-bit 高平面
//               （64B，权 w 高 2 位 = pl[128+(w>>2)] 之 field(w&3)），pl=sbp+6；val6=lo4|(hi2<<4)（0..63）、q=val6-31.5（kHalf 居中）。
//   eff = Dh * (u[g]/255.0f)；float act（Q8=false）：s = Σ_j q_j * act[t][sb*256+g*64+j]，acc += eff*s。
//   [正确索引] act 列索引必须含 superblock 偏移 sb*256（源真相 row_dot ling32_dev.cuh:131 = sb*256 + idx0，idx0=g*64+j；两码同）。
// 语义（与 warp 原核数学等价；FP 序异 ~1e-6 内）：
//   acc[t] = Σ_sb eff(sb,g) * Σ_{g=0..3,j=0..63} q(W码[sb,g,j]) * act[t][sb*256+g*64+j]   （row_dot<CODE,false>）
//   out[t*out_stride+row] = accumulate ? out[t*out_stride+row] + acc[t] : acc[t]
//   本变体 1 work-item 1 输出行、串行 dot、免 warp/syncthreads；get_global_id(0) 当行号、row>=rows 即 return no-op。
// 可移植性：OpenCL C 1.2 核心（fp16 D 位操作+ldexp、整数位运算取 nibble/field，皆核心函数；无 cl_khr_fp16/扩展依赖）。
// ============================================================================

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。镜像 CUDA __half2float(__ushort_as_half(u))。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);            // ±0
        const float f = ldexp((float)m, -24);             // 次正规：m * 2^-24（float 内精确）
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));   // inf / nan
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));              // 正规：指数域 +112（-15+127）
}

// uchar 字节 → int8 值（float），显式符号扩展（规避 char 有义性歧义）。S8_K（code=8）权解码。
static inline float q4_u8_s8_f(uchar b) {
    const int v = (int)b;
    return (float)(v < 128 ? v : v - 256);
}

// S6_K（code=6）6-bit 权解码：4-bit 低平面 + 2-bit 高平面 → val6（0..63）→ q = val6 - 31.5（kHalf 居中，-31.5..+31.5）。
// 镜像 CUDA load_w8<6>（ling32_dev.cuh:99-103）+ row_dot q=byte-kHalf（:139，Sk<6>::kHalf=31.5 :64）。
// lead 逐位核验 + Python 500 组随机 + agent-51 host oracle（round-trip bad=0 / 手算 GEMV err=0）三方 PASS。
//   sbp = 198B superblock 基址；w = superblock 内权索引（0..255，= g*64+j）。
static inline float q4_s6_weight_f(const global uchar* sbp, int w) {
    const uint lo4 = (uint)(sbp[6 + (w >> 1)] >> ((w & 1) * 4)) & 0xFu;        // 4-bit 低平面 pl[w>>1] nibble(w&1)
    const uint hi2 = (uint)(sbp[134 + (w >> 2)] >> ((w & 3) * 2)) & 0x3u;      // 2-bit 高平面 pl[128+(w>>2)] field(w&3)
    const uint val6 = lo4 | (hi2 << 4);                                        // 0..63
    return (float)val6 - 31.5f;
}

kernel void k_gemv_sk_scalar(global const uchar* W, int rows, int K,
                             global const float* act, int N,
                             global float* out, int out_stride, int accumulate, int code) {
    const int row = get_global_id(0);
    if (row >= rows) return;
    const int nsb = K >> 8;
    const uint sbB = (code == 6) ? 198u : 262u;                                // (a-i) S6_K 198B / S8_K 262B superblock
    const global uchar* wr = W + (size_t)row * (size_t)nsb * sbB;
    for (int t = 0; t < N; ++t) {
        const global float* xt = act + (size_t)t * (size_t)K;
        float acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const global uchar* sbp = wr + (size_t)sb * sbB;
            const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D（头部两码同构）
            const float Dh = q4_f16_to_f32(du);
            const int xbase = sb * 256;                                            // act 列 superblock 偏移（row_dot:131）
            for (int g = 0; g < 4; ++g) {
                const float eff = Dh * ((float)sbp[2 + g] / 255.0f);               // 组尺度 u[g]（头部两码同构）
                float gd = 0.0f;
                if (code == 6) {                                                   // S6_K：6-bit 解码（4-bit 低 + 2-bit 高平面）
                    for (int j = 0; j < 64; ++j) {
                        const int w = g * 64 + j;
                        gd += q4_s6_weight_f(sbp, w) * xt[xbase + w];
                    }
                } else {                                                           // S8_K：8-bit 解码（原路逐位不变）
                    const int cbase = 6 + g * 64;
                    for (int j = 0; j < 64; ++j) gd += q4_u8_s8_f(sbp[cbase + j]) * xt[xbase + g * 64 + j];
                }
                acc += eff * gd;
            }
        }
        const size_t oidx = (size_t)t * (size_t)out_stride + (size_t)row;
        out[oidx] = accumulate ? out[oidx] + acc : acc;
    }
}