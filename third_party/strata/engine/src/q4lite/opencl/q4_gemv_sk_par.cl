// q4_gemv_sk_par.cl — gemv_sk_kernel work-group 并行变体（2026-12-14 lead 施工令「主要矛盾」波：标量转写丢 warp 并行的根因修复）。
// ============================================================================
// 病根（agent 排名实证·bmask GEN8 timeline）：gemv_sk_kernel 全 run 35.64s/842 发（mean 42.3ms·max
//   609ms）＝全 run 核阻塞 35.6/63.6s＝31% 墙钟；decode 段 0.87s/tok（414 发×16.9ms）。q4_gemv_sk_scalar.cl
//   把 CUDA 原核（ling32_kernels.cu:57-83：grid=dim3((rows+3)/4,(N+NT-1)/NT) block=128、row=blockIdx.x*4+warp、
//   warp 内 shfl_xor 蝶形归约）转写成「1 work-item 1 输出行、串行 dot、免 warp/syncthreads」（scalar 注 :30 自认）
//   → 每线程串行 2048 列点积＋逐权重位解码（S6_K 每权 2 次位取）＋线程间行距 1584B 非合并跨步（warp 32 线程
//   打 32 条相距 1584B 的流）→ 实测有效带宽 ~0.3GB/s（底 ~15GB/s）。GPU 并行度被转写丢弃。
// 本变体（复用原核几何·零宿主改动）：host launch grid=dim3((rows+3)/4,(N+NT-1)/NT) block=128 经 shim 1D 折叠
//   （strata_cl_dispatch.hpp:615-629）→ global[0]=(rows+3)/4*128、local[0]=128 → get_group_id(0)=组号、
//   get_local_id(0)=lane 0..127；row_local=lane/32（0..3·镜像原核 warp=lane/32）、row=组号*4+row_local
//   （镜像原核 row=blockIdx.x*4+warp）。y 维（token 块）折叠掉 → 组内 t=0..N-1 串行循环（标量版同构·scalar :73）。
//   行内 32 lane 各领 (sb,g) 对：pr=pair, pair+32, …（K=2048 → nsb=8 → nsb*4=32 对=32 lane 恰好整除·每 lane
//   1 对；K>8192 → stride 覆盖）。lane 内 j=0..63 串行＝标量内层次序（scalar :85-91 逐位同序）；
//   sh[row_local][pr]=eff*gd（标量 :93 acc+=eff*gd 之同乘积·分解为存＋归约）；lane0（pair==0）按 pr 升序
//   串行 acc+=sh[pr]＝标量外层 (sb 主 g 次) 累加序（scalar :76-94 之 pr=sb*4+g 升序）→ **输出与标量版逐位
//   bit 同值**（零 token 漂移：每值 FP 运算序逐项一致·仅线程映射不同）。
//   访存改善：同组 4 行=6.3KB 局部块（S6_K 198B×8sb×4 行·L1 驻留·t 循环权重复用·act 行 broadcast）vs
//   标量版 32 条跨步行流；同 warp 32 lane 读同组 4 行的 (sb,g) 对 → 合并度大增。
// 契约：K ≤ 16384（nsb*4 ≤ 256 → sh[4][256]=4KB 有界；实际模型 D=2048 → nsb=8 → 32 对）；code ∈ {6,8}
//   （S6_K 198B/S8_K 262B·同 scalar :12-19·(a-i) code-aware 修复镜像）；row>=rows 组空转但**必须参与 barrier**
//   （无早退·标量版 :69 早退在 barrier 面不成立）。
// bit 同值前提：构建**不得**开启重结合类 fast-math（-cl-unsafe-math-optimizations/-cl-fast-relaxed-math 会
//   允许编译器重排 FP 加序 → 破坏逐位一致；构建选项面已核 dispatch clBuildProgram）。
// 参数面（9 参·镜像 scalar :65-67 签名·shim 按 launch 序直传·含 (a-i) 尾参 code）：
//   (W, rows, K, act, N, out, out_stride, accumulate, code)
// 可移植性：OpenCL C 1.2 核心（barrier/ldexp/位运算皆核心；__local 4KB/work-group；无子组/扩展依赖）。
// 复核状态：agent-57 第二批送审（bit 同值论证＋几何契约＋barrier 安全）——2026-12-14 待回。
// ============================================================================

// ---- 解码助手 = q4_gemv_sk_scalar.cl :35-63 逐字复制（bit 同值前提：同实现同常数）----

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
//   sbp = 198B superblock 基址；w = superblock 内权索引（0..255，= g*64+j）。
static inline float q4_s6_weight_f(const global uchar* sbp, int w) {
    const uint lo4 = (uint)(sbp[6 + (w >> 1)] >> ((w & 1) * 4)) & 0xFu;        // 4-bit 低平面 pl[w>>1] nibble(w&1)
    const uint hi2 = (uint)(sbp[134 + (w >> 2)] >> ((w & 3) * 2)) & 0x3u;      // 2-bit 高平面 pl[128+(w>>2)] field(w&3)
    const uint val6 = lo4 | (hi2 << 4);                                        // 0..63
    return (float)val6 - 31.5f;
}

// ---- 并行核 ----

kernel void k_gemv_sk_scalar(global const uchar* W, int rows, int K,
                             global const float* act, int N,
                             global float* out, int out_stride, int accumulate, int code) {
    const int wg        = get_group_id(0);          // 组号 ∈ [0, (rows+3)/4)（shim 折叠 global[0]=(rows+3)/4*128）
    const int lane      = get_local_id(0);          // 0..127（host block=128）
    const int row_local = lane >> 5;                // 0..3（镜像原核 warp=lane/32）
    const int pair      = lane & 31;                // 0..31（(sb,g) 对槽位）
    const int row       = wg * 4 + row_local;       // 镜像原核 row=blockIdx.x*4+warp
    const bool active   = row < rows;               // 越界行：空转但参与 barrier（无早退）

    const int nsb = K >> 8;                          // superblock 数（scalar :70 同）
    const uint sbB = (code == 6) ? 198u : 262u;      // S6_K 198B / S8_K 262B（scalar :71 同·(a-i) code-aware）
    const global uchar* wr = active ? (W + (size_t)row * (size_t)nsb * sbB) : W;   // 越界行不解引用（基址占位）

    __local float sh[4][256];                        // 4 行 × nsb*4 对（K≤16384 契约 → ≤256）= 4KB/组

    for (int t = 0; t < N; ++t) {                    // y 维（token 块）折叠 → 组内 token 串行（标量 :73 同构）
        const global float* xt = act + (size_t)t * (size_t)K;
        if (active) {
            // lane 领 (sb,g) 对（pr stride）：pr=pair, pair+32, …；pr 升序=标量外层 (sb 主 g 次) 访问序
            for (int pr = pair; pr < nsb * 4; pr += 32) {
                const int sb = pr >> 2;              // sb = pr/4（主序）
                const int g  = pr & 3;               // g  = pr%4（次序）
                const global uchar* sbp = wr + (size_t)sb * sbB;
                const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D（scalar :78 同）
                const float Dh = q4_f16_to_f32(du);
                const float eff = Dh * ((float)sbp[2 + g] / 255.0f);                  // 组尺度（scalar :82 同式）
                const int xbase = sb * 256;                                            // act 列 sb 偏移（scalar :80 同）
                float gd = 0.0f;
                if (code == 6) {                                                        // S6_K：6-bit 解码
                    for (int j = 0; j < 64; ++j) {
                        const int w = g * 64 + j;
                        gd += q4_s6_weight_f(sbp, w) * xt[xbase + w];                  // scalar :87 同序
                    }
                } else {                                                               // S8_K：8-bit 解码
                    const int cbase = 6 + g * 64;                                      // scalar :90 同
                    for (int j = 0; j < 64; ++j) gd += q4_u8_s8_f(sbp[cbase + j]) * xt[xbase + g * 64 + j];   // scalar :91 同序
                }
                sh[row_local][pr] = eff * gd;                                          // scalar :93 之同乘积（存＋归约分解·bit 同值）
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);                    // 全组 128 lane 同步（active 守卫不跳 barrier·无分歧）
        if (pair == 0 && active) {
            // 行 lane0 串行归约 = 标量外层累加序（pr=sb*4+g 升序）→ bit 同值
            float acc = 0.0f;
            for (int pr = 0; pr < nsb * 4; ++pr) acc += sh[row_local][pr];
            const size_t oidx = (size_t)t * (size_t)out_stride + (size_t)row;
            out[oidx] = accumulate ? out[oidx] + acc : acc;                            // scalar :96-97 同
        }
        barrier(CLK_LOCAL_MEM_FENCE);                    // 下一 t 覆写 sh 前同步
    }
}