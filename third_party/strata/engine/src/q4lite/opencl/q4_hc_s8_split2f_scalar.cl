// q4_hc_s8_split2f_scalar.cl — agent-51 次级缺陷 ③（2026-12-13，§4.2-3）：decode 融合 hc 读第二核（file-form
// S8_K 双矩阵 GEMV：down(rot)→t + inject(rot)→raw）的可移植标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_hc.cu:398-424（k_s8_split2f，file-form uint8_t* 双矩阵版；解码 helper ld_s8f
//                 q4_hc.cu:382-396 与本核逐字同构）
//   发射点      = src/q4lite/q4_hc.cu:944（hc_read_fused_f：<<<rank + (w_inj?hc:0), 128>>>，N=1 decode 路）
//   同构参照    = q4_s8f_scalar.cl（同一 262B superblock 解码 + 串行 dot 模板；fp16 D 解码 helper 同源复制）
//   本批给核尾加 int rows_b（= grid.x - rows_a，inject 矩阵行数）：shim 1D 折叠后 .cl 腿拿不到 grid 几何，
//   无 rows_b 则 gid ≥ rows_a+rows_b 的多余 work-item 会写越界 out_b。CUDA 体不变（blockIdx.x >= rows_a 判源）。
// 数据格式（file-form S8_K，262 字节 superblock，同 q4_s8f_scalar.cl 头注）：
//   每行 = nsb(=K>>8) 个 superblock；[0..1] fp16 D（小端 ushort）、[2..5] 组尺度字节 u[g]（g=0..3）、
//   [6..261] 256 个 int8 码（组 g 的码在 [6+g*64 .. +63]）；eff = Dh * (u[g]/255.0f)。
// 语义（NT=1 单 token；与原核数学等价）：
//   out[row] = Σ_sb Σ_g eff(sb,g) * Σ_{j=0..63} (float)int8(code) * x[sb*256 + g*64 + j]
//   原核 = 每 lane 8 码点积 × eff、32-lane 蝶形 + 跨 warp part[4] 定序归约；本变体 = 每 (sb,g) 64 码串行
//   点积再乘 eff、串行累加（FP 序异 ~1e-6 内，同 k_s8f_scalar.cl 先例）。
//   行源判定：row < rows_a → 矩阵 A（w_down，输出 out_a=t）；否则矩阵 B（w_inj，输出 out_b=raw）；
//   w_inj=null 时发射点送 wb=wa、rows_b=0 → 全行归 A（与原核一致）。
// 几何（shim 1D 折叠）：launch grid=rows_a+rows_b、block=128 → global[0]=(rows_a+rows_b)*128 ≥ 总行数；
//   get_global_id(0) 当行号、row ≥ rows_a+rows_b 即 no-op，每行恰一 work-item（同 k_s8f_split 模板）。
// 可移植性：OpenCL C 1.2 核心——fp16 D 解码用 as_float/位操作 + ldexp（同 q4_s8f_scalar.cl）；int8 符号扩展
//   显式 v<128 判定。host NVIDIA（GB10 ICD）与 K90/K40 Adreno 同编同跑。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。
// 镜像 CUDA __half2float(__ushort_as_half(u))（q4_s8f_scalar.cl 同源）。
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

// uchar 字节 → int8 值（float），显式符号扩展（规避 char 有义性歧义）。
static inline float q4_u8_s8_f(uchar b) {
    const int v = (int)b;
    return (float)(v < 128 ? v : v - 256);
}

kernel void k_hc_s8_split2f_scalar(global const uchar* wa, int rows_a, global const uchar* wb, int K,
                                   global const float* x, global float* out_a, global float* out_b, int rows_b) {
    const int row = (int)get_global_id(0);
    const int total = rows_a + rows_b;
    if (row >= total) return;
    const bool isb = row >= rows_a;
    const int r = isb ? row - rows_a : row;
    const int nsb = K >> 8;
    const global uchar* wr = (isb ? wb : wa) + (size_t)r * (size_t)nsb * 262u;
    float acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const global uchar* sbp = wr + (size_t)sb * 262u;
        const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D
        const float Dh = q4_f16_to_f32(du);
        const int xbase = sb * 256;
        for (int g = 0; g < 4; ++g) {
            const float eff = Dh * ((float)sbp[2 + g] / 255.0f);
            const global uchar* cp = sbp + 6 + g * 64;
            float s = 0.0f;
            for (int j = 0; j < 64; ++j) s += q4_u8_s8_f(cp[j]) * x[xbase + g * 64 + j];
            acc += eff * s;
        }
    }
    (isb ? out_b : out_a)[r] = acc;
}