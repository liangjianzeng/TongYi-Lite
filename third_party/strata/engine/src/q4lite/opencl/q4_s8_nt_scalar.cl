// q4_s8_nt_scalar.cl — gap #2 备份面：k_s8_nt（宽窗 S8_K GEMV，q4_gemv.cu:186）的可移植标量变体。
// ============================================================================
// 状态注记（lead 裁断 2026-12-13）：备份面——现设备配置 packing 闸败（三核零 launch，gap #2 MOOT）；
//   本件备「配置翻案」转写。注册（索引 20-21 预案）延后到 build 29 落地、lead 协调后合入主树。
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_gemv.cu:186-263（k_s8_nt<WPR,NT,RB,FILE>，warp/shfl 版：
//     RB 行/warp 共享激活加载；逐 (row,token) 算术与 k_s8_split 完全一致——同奇偶超块分配、
//     同每 lane 序列、同蝶形与合并序，:185 注）
//   发射点      = src/q4lite/q4_gemv.cu:377-383（launch<NT>，NT>4 支，qp+ep 路：
//     nsb≥16 → <4,NT,kRB,false><<<(rows+kRB-1)/kRB,128>>>；nsb≥4 → <2,...><<<(rows+2kRB-1)/(2kRB),128>>>；
//     else → <1,...><<<(rows+4kRB-1)/(4kRB),128>>>；kRB = NT>=9 ? 4 : 2）
//     + launch_f<NT>（q4_gemv.cu:363-369，file-form 路 NT>4：k_s8_nt<...,true>，W=uint8_t*、ep=nullptr）
//   同名冲突面   = launch（packed，FILE=false）与 launch_f（file form，FILE=true）发射同名 "k_s8_nt"，
//     FILE 是模板参不进 launch 实参 → 本核以 **ep==nullptr 运行时判 file form**（lead 裁断面②）。
// 数据格式：
//   packed（ep!=0）：qv = int8 rows*K（行内 sb*256+g*64+c）；ep = float rows*(K>>6)（每 64 码一组）。
//   file form（ep==0）：qv = 262B superblock 流，行 = nsb 个：
//     [0..1] fp16 D（小端）、[2..5] 组字节 u[g]、[6..261] 256 int8 码；
//     eff = Dh * (u[g]/255.0f)（ling32 repack_s8 表达式，与 k_s8f_split file form 同式，
//     q4_s8f_scalar.cl 先例双源印证）。
// 语义（与 warp 原核数学等价）：
//   out[t*out_stride + row] = Σ_sb Σ_g eff(row,sb,g) * Σ_{c=0..63} (float)int8(code) * x[t*K + sb*256 + g*64 + c]
//   求和序 = sb → t → g → 64 码（q4_s8f_scalar.cl 同范式；与原核蝶形序数学同值、FP 序异 ~1e-6 内）。
//   nv ∈ 5..16（launch NT>4 支；nv==NT；gemv_s8f/gemv_s8_split 的 switch 按 nb 精确发射）→ acc[16]。
// 几何：WPR×RB 各组合折叠后 global = gx*128 ≥ rows 恒真（kRB≤4 → 64/kRB ≥ 16 ≥ 1；
//   32/kRB ≥ 8；128/kRB ≥ 32）→ 单注册名覆盖全部模板几何：get_global_id(0) 当行号、
//   row≥rows 即 return no-op，每行恰一活跃 work-item。
// 可移植性：OpenCL C 1.2 核心。fp16 D 解码 = as_float/位操作 + ldexp（q4_s8f_scalar.cl 同函数
//   q4_f16_to_f32，零/次正规/正规/inf/nan 全分支）；int8 显式 v<128 符号扩展。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。
// 镜像 CUDA __half2float(__ushort_as_half(u))：零/次正规/正规/inf/nan 全分支。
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

kernel void k_s8_nt_scalar(global const uchar* qv, global const float* ep,
                           int rows, int K,
                           global const float* x, global float* out,
                           int out_stride, int nv) {
    const int row = get_global_id(0);
    if (row >= rows) return;                       // 折叠面：每行恰一活跃 work-item（文件头几何注）
    const int nsb = K >> 8;
    const int file_form = (ep == 0);               // launch_f 面 ep=nullptr（文件头同名冲突注）
    float acc[16];                                 // nv ≤ 16（launch NT>4 支），16 为满裕量
    for (int t = 0; t < nv; ++t) acc[t] = 0.0f;
    if (!file_form) {
        const global uchar* qr = qv + (size_t)row * (size_t)K;
        const global float* er = ep + (size_t)row * (size_t)(K >> 6);
        for (int sb = 0; sb < nsb; ++sb) {
            const int xbase = sb * 256;
            for (int t = 0; t < nv; ++t) {
                const global float* xt = x + (size_t)t * (size_t)K + xbase;
                for (int g = 0; g < 4; ++g) {
                    const float eff = er[sb * 4 + g];
                    float gd = 0.0f;
                    const int cbase = xbase + g * 64;
                    for (int j = 0; j < 64; ++j)
                        gd += q4_u8_s8_f(qr[cbase + j]) * xt[g * 64 + j];
                    acc[t] += eff * gd;
                }
            }
        }
    } else {
        const global uchar* wr = qv + (size_t)row * (size_t)nsb * 262u;
        for (int sb = 0; sb < nsb; ++sb) {
            const global uchar* sbp = wr + (size_t)sb * 262u;
            const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D
            const float Dh = q4_f16_to_f32(du);
            const int xbase = sb * 256;
            for (int t = 0; t < nv; ++t) {
                const global float* xt = x + (size_t)t * (size_t)K + xbase;
                for (int g = 0; g < 4; ++g) {
                    const float eff = Dh * ((float)sbp[2 + g] / 255.0f);
                    float gd = 0.0f;
                    const int cbase = 6 + g * 64;
                    for (int j = 0; j < 64; ++j)
                        gd += q4_u8_s8_f(sbp[cbase + j]) * xt[g * 64 + j];
                    acc[t] += eff * gd;
                }
            }
        }
    }
    for (int t = 0; t < nv; ++t) out[(size_t)t * (size_t)out_stride + row] = acc[t];
}