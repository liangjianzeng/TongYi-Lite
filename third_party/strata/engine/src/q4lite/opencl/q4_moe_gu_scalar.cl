// q4_moe_gu_scalar.cl — WP2.3 F1 codec 族：MoE routed-expert gate/up GEMV（expert_gu / k_gemv<DN=false,Q8=false>）的标量转写。
// ============================================================================
// 转写来源（CUDA/CPU 原核，逐字镜像）：
//   kernel 体   = src/q4lite/q4_moe.cu:328-358（k_gemv<DN=false>：p=blockIdx.y(pair)、e=layer_base+idx[p]、
//                slab=slab_ptrs[e] 或 sec4+desc[e].off、wbase=slab+2I（跳过 fp16 S_xd[I]）、
//                a_off=p/top_k、row_dot 逐 superblock、lane0 写 out[p*rows+row]）
//   CPU oracle  = src/q4lite/q4_moe_cpu.cpp:228-240（expert_gu：rows=2I、逐行 dot_row(gu_code,row,D,x_rot,e8p)）
//                 + :90-135（sb_decode_raw：逐权重解码 q[256]+eff[4]，码 1/3/4/7/8 分支）
//                 + :147-165（dot_row：32 lane×8 权重 fma(q-half, x) + eff[l>>3] 累加 + 蝶形归约）
//   格式        = src/q4lite/q4_codec.hpp（superblock：fp16 D @0..1 + 4×u8 sub-scale u[0..3] @2..5 +
//                 code payload @6..；sb_bytes 码1=58/码3=102/码4=134/码7=70/码8=262；sk_half 码3=3.5/码4=7.5；
//                 e8p = build_e8p_codebook uint8_t[2048]，tab[idx*8+j] 幅值 0/2/3/4）
// 寻址（scout-pairtab 权威设计 /tmp/agent_pair_tab_design.md §2/§4）：
//   pair_tab = 32 B/项、stride 8×uint32，host 每 decode step 每层重建一次、gu/act/dn 三核共用：
//     w[0] = arena(bits0-7：0=pool/sec4_ 1=pinned h_sec4_ 2=SSD ring 0xFF=null) | chunk(bits8-15 恒0) | valid(bit16)
//     w[1] = off_lo   w[2] = off_hi   w[3] = gu_code(bits0-7)|dn_code(bits8-15)   w[4] = dn_off   w[5..7] = 0
//   表取代 idx/desc/sec4-offset 三消费面——kernel 实参无 idx/desc/layer_base/sec4/d.off。
//   64 位纪律：源码不出现 long long/uint64_t 类型名（Adreno tier-3 源码级拒收 long long 判例）；
//   off 合成用核心类型 size_t：(size_t)lo | ((size_t)hi << 32)；K90 实际配置 off_hi 大概率恒 0（退化恒等）。
// 数据格式（superblock 流，与 q4_gemv_sk_scalar.cl / q4_s8_nt_scalar.cl 同构）：
//   W = rows × nsb(=K>>8) 个 sb_bytes(code) superblock：[0..1] fp16 D（小端 ushort）、[2..5] 4 组 u[g]、[6..] payload。
//   eff(g) = D * div255(u[g])；acc[row] = Σ_sb Σ_g eff(g) * Σ_{j=0..63} (q − sk_half) * arow[sb*256+g*64+j]。
// 语义（与 CPU oracle dot_row 数学等价；原核 32-lane 蝶形 ≈ 本核串行全量 dot，FP 序异 ~1e-6 内，T2 容差）：
//   1 work-item 1 输出行、串行序 sb→g→64、免 warp/syncthreads。get_global_id(0) 当行号、row>=rows no-op。
//   pair 维 = 运行参循环（p=0..P-1，补偿 1D 折叠丢 grid.y）。a_off = p/top_k（gu 形，q4_moe.cu:338）。
// 可移植性：OpenCL C 1.2 核心（fp16 D 位操作+ldexp、as_float/fma 内建；无 cl_khr_fp16/扩展依赖）。
//   码 1 S1.5 base-3 逐权重抽取（32-bit 友好——镜像 CPU sb_decode_raw:95-101，非 CUDA uint64 trit 窗）。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数。镜像 q4_gemv_sk_scalar.cl:29。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);            // ±0
        const float f = ldexp((float)m, -24);             // 次正规：m * 2^-24
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));   // inf / nan
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));              // 正规：指数域 +112
}

// div255(u)：正确舍入 u/255.0f（镜像 q4_moe.cu:82-88 / q4_div255_scalar.cl:40-44）。u ∈ [0,255]。
static inline float q4_div255(uchar b) {
    const float uf = as_float((uint)(int)b | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fma(-q, 255.0f, uf);
    return fma(r, rcp, q);
}

// sb_bytes(code)：镜像 q4_codec.hpp:32-34。
static inline int q4_sb_bytes(int code) {
    return code == 1 ? 58 : code == 3 ? 102 : code == 4 ? 134 : code == 7 ? 70 : code == 8 ? 262 : 0;
}

// sk_half(code)：镜像 q4_codec.hpp:37（本核只出现 3/4）。
static inline float q4_sk_half(int code) {
    return code == 3 ? 3.5f : code == 4 ? 7.5f : 0.0f;
}

// q4_q_decode(code, pl, i, e8p)：逐权重解码（i = superblock 内权重序号 0..255），镜像 q4_moe_cpu.cpp:90-135。
//   pl = payload 指针（blk+6）。返回整数 q（未减 sk_half——减 half 在调用侧，镜像 dot_row:158）。
//   码 1 S1.5：base-3 逐权重抽取（32-bit 友好）。码 3 S3_K：2-bit 平面 + 1-bit 高平面。
//   码 4 S4_K：4-bit nibble。码 7 S2_E8P：codebook LUT（e8p = uint8_t[2048]）带符号。
static inline int q4_q_decode(int code, global const uchar* pl, int i, global const uchar* e8p) {
    if (code == 1) {
        int b = pl[i / 5];
        for (int k = i % 5; k > 0; --k) b /= 3;
        return (b % 3) - 1;
    }
    if (code == 3) {
        return ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
    }
    if (code == 4) {
        return (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
    }
    if (code == 7) {
        const int l = i >> 3, j = i & 7;
        const int idx = pl[2 * l], sg = pl[2 * l + 1];
        const int m = e8p[idx * 8 + j];
        return ((sg >> j) & 1) ? -m : m;
    }
    return 0;
}

// q4_pair_slab：从 pair_tab 表项解析 slab 基址（scout-pairtab §4）。NULL = null/invalid → 调用侧 continue。
static inline global const uchar* q4_pair_slab(global const uint* ent,
                                               global const uchar* pool,
                                               global const uchar* hostblk,
                                               global const uchar* ring) {
    const uint w0 = ent[0];
    const uint arena = w0 & 0xFFu;
    if (arena == 0xFFu || ((w0 >> 16) & 1u) == 0u) return NULL;   // null/invalid → 跳过（镜像 q4_moe.cu:336）
    const size_t off = (size_t)ent[1] | ((size_t)ent[2] << 32);   // size_t 合成；off_hi=0 时退化恒等
    const global uchar* base = (arena == 0u) ? pool : (arena == 1u) ? hostblk : ring;
    return base + off;
}

// MoE routed-expert gate/up GEMV（DN=false）。1 work-item = 1 输出行；pair 维运行参循环。
//   pool/hostblk/ring = 三 arena（expert 权重体 base，cl_reg_host_buf 注册）；pair_tab = 32 B/pair；
//   x = 激活 [N, D]（I.xr，a_off=p/top_k）；gu = 输出 [P, 2I]；e8p = code-7 codebook（uint8_t[2048]）；
//   top_k = 路由 top-k（a_off=p/top_k 用）。
kernel void k_moe_gu_scalar(global const uchar* pool,
                            global const uchar* hostblk,
                            global const uchar* ring,
                            global const uint* pair_tab,
                            global const float* x,
                            global float* gu,
                            global const uchar* e8p,
                            int P, int rows, int K, int I, int top_k) {
    const int row = get_global_id(0);
    if (row >= rows) return;                       // 折叠面：每行恰一活跃 work-item
    const int nsb = K >> 8;
    for (int p = 0; p < P; ++p) {
        const global uint* ent = pair_tab + (size_t)p * 8u;
        const global uchar* slab = q4_pair_slab(ent, pool, hostblk, ring);
        if (slab == NULL) continue;                // tiering null 语义
        const int code = (int)(ent[3] & 0xFFu);    // gu_code
        const global uchar* wbase = slab + 2 * I;  // 跳过 slab 头 fp16 S_xd[I]（= 2I 字节）
        const global float* arow = x + (size_t)(p / top_k) * K;   // a_off = p/top_k（gu 形）
        const int sbb = q4_sb_bytes(code);
        const float qhalf = q4_sk_half(code);      // OpenCL `half` 是保留类型名，变量改名 qhalf
        float acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const global uchar* blk = wbase + ((size_t)row * nsb + (size_t)sb) * (size_t)sbb;
            const float D = q4_f16_to_f32((ushort)(blk[0] | ((ushort)blk[1] << 8)));
            const global uchar* pl = blk + 6;
            const int xbase = sb * 256;
            for (int g = 0; g < 4; ++g) {
                const float eff = D * q4_div255(blk[2 + g]);
                float s = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    const int i = g * 64 + j;
                    const float q = (float)q4_q_decode(code, pl, i, e8p) - qhalf;
                    s = fma(q, arow[xbase + i], s);
                }
                acc = fma(eff, s, acc);
            }
        }
        gu[(size_t)p * (size_t)rows + (size_t)row] = acc;   // out[p*rows+row]（k_gemv:355 单写者语义）
    }
}