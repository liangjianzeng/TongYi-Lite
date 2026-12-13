// q4_s8_split_scalar.cl — gap #2 备份面：k_s8_split（packed S8_K GEMV，q4_gemv.cu:125）的可移植标量变体。
// ============================================================================
// 状态注记（lead 裁断 2026-12-13）：备份面——现设备配置 packing 闸败（freeb 1.73 GiB < need 1.44
//   + keep_free 0.625，ssd_run23.log 实证 packed 0.00 GiB）→ 三核零 launch → gap #2 MOOT；
//   本件为「配置翻案（--vram-reserve ≤ ~400 MiB + STRATA_Q4_PACK_S8=1 或更大内存面）」备转写。
//   注册（索引 20-21 预案）延后到 build 29 落地、lead 协调后合入主树（勿动 build/android-opencl）。
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_gemv.cu:125-183（k_s8_split<WPR,UNR,NT>，warp/shfl 版：
//     32-lane 各读 8 码（idx0 = g*64+(lane&7)*8）× eff=er[sb*4+g]、蝶形 shfl_xor 16..1、
//     WPR>1 时 __shared__ part_sum[4][NT] 跨 warp 固定序合并）
//   发射点      = src/q4lite/q4_gemv.cu:385-389（launch<NT≤4>，qp+ep 路：
//     nsb≥16 → k_s8_split<4,8,NT><<<rows,128>>>；nsb≥4 → <2,8,NT><<<(rows+1)/2,128>>>；
//     else → <1,4,NT><<<(rows+3)/4,128>>>）
//   host 入口   = gemv_s8_split（q4_gemv.cu:497，token 块 16 → launch<NT>）；qp+ep 矩阵 =
//     build_packed_s8（q4_model.cu:388-430）产物：q = int8 rows*K、ep = float rows*(K/64)
//     （repack_s8 组尺度，每 64 码一组）
// 数据格式（packed S8_K）：
//   q[row*K + sb*256 + g*64 + c] = int8 码（c=0..63）；ep[row*(K>>6) + sb*4 + g] = 组尺度 float。
// 语义（与 warp 原核数学等价；原核 32-lane 蝶形 + 跨 warp part_sum ≈ 本核串行全量 dot）：
//   out[t*out_stride + row] = Σ_sb Σ_g eff(row,sb,g) * Σ_{c=0..63} (float)int8(q) * x[t*K + sb*256 + g*64 + c]
//   求和序 = sb → t → g → 64 码（与 q4_s8f_scalar.cl 先例同范式；与原核「每 lane 8 码点积 × eff、
//   蝶形跨 lane」数学同值、FP 序异 ~1e-6 内）。
// 几何：三组发射变体（rows / (rows+1)/2 / (rows+3)/4 × 128）折叠后 global = gx*128 ≥ rows 恒真
//   （(rows+1)/2*128 = 64(rows+1) ≥ rows；(rows+3)/4*128 = 32(rows+3) ≥ rows）→ 单注册名覆盖
//   3 组模板几何：get_global_id(0) 当行号、row≥rows 即 return no-op，每行恰一活跃 work-item。
//   nv ≤ 4（launch<NT≤4> 支；nv==NT）→ acc[8] 裕量。
// 可移植性：OpenCL C 1.2 核心（无扩展依赖）。int8 符号扩展用显式 v<128 判定（uchar 读入，
//   规避 char 有义性歧义；q4_s8f_scalar.cl 同范式）。Adreno 面注记：`long long` 源码级拒收
//   （tier-3 探针实证）——本核全 int/float 面，无涉。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

// uchar 字节 → int8 值（float），显式符号扩展（规避 char 有义性歧义）。
static inline float q4_u8_s8_f(uchar b) {
    const int v = (int)b;
    return (float)(v < 128 ? v : v - 256);
}

kernel void k_s8_split_scalar(global const uchar* q, global const float* ep,
                              int rows, int K,
                              global const float* x, global float* out,
                              int out_stride, int nv) {
    const int row = get_global_id(0);
    if (row >= rows) return;                       // 折叠面：每行恰一活跃 work-item（文件头几何注）
    const int nsb = K >> 8;
    const global uchar* qr = q + (size_t)row * (size_t)K;
    const global float* er = ep + (size_t)row * (size_t)(K >> 6);
    float acc[8];                                   // nv ≤ 4（launch<NT≤4>），8 为裕量
    for (int t = 0; t < nv; ++t) acc[t] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const int xbase = sb * 256;
        for (int t = 0; t < nv; ++t) {
            const global float* xt = x + (size_t)t * (size_t)K + xbase;
            for (int g = 0; g < 4; ++g) {
                const float eff = er[sb * 4 + g];                        // :146
                float gd = 0.0f;
                const int cbase = xbase + g * 64;                        // 行内码偏移 = sb*256 + g*64
                for (int j = 0; j < 64; ++j)
                    gd += q4_u8_s8_f(qr[cbase + j]) * xt[g * 64 + j];
                acc[t] += eff * gd;                                      // :157
            }
        }
    }
    for (int t = 0; t < nv; ++t) out[(size_t)t * (size_t)out_stride + row] = acc[t];
}