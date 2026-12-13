// q4_moe_dn_scalar.cl — WP2.3 F1 codec 族：MoE routed-expert down GEMV（expert_dn / k_gemv<DN=true,Q8=false>）的标量转写。
// ============================================================================
// 转写来源（CUDA/CPU 原核，逐字镜像）：
//   kernel 体   = src/q4lite/q4_moe.cu:328-358（k_gemv<DN=true>：p=blockIdx.y、slab=slab_ptrs[e]、
//                code=d.dn_code、a_off=p（DN 形）、wbase=slab+d.dn_off、row_dot 逐 superblock、lane0 写 out[p*rows+row]）
//   CPU oracle  = src/q4lite/q4_moe_cpu.cpp:250-262（expert_dn：rows=D、逐行 dot_row(dn_code,row,I,act,e8p)）
//                 + :90-135（sb_decode_raw）+ :147-165（dot_row）
//   格式        = src/q4lite/q4_codec.hpp（同 gu 核；dn 核 code ∈ {1,3,4,7}，sk_half 码3=3.5/码4=7.5）
// 与 gu 核（q4_moe_gu_scalar.cl）同构，三处差异（scout-pairtab §4 注记）：
//   1. code = (ent[3] >> 8) & 0xFF（dn_code，非 gu_code）
//   2. wbase = slab + (int)ent[4]（dn_off，非 2I）
//   3. arow = act + p*K（DN 形 a_off = p，非 p/top_k）；rows=D=2048、K=I=512 → nsb=2
// 寻址（scout-pairtab 权威设计）：pair_tab 32B/项 stride-8×uint32；q4_pair_slab 解析三 arena；
//   64-bit offset lo/hi + size_t 合成（零 long long/uint64_t 类型名）。
// 语义（与 CPU oracle dot_row 数学等价；串行序 sb→g→64、FP 序异 ~1e-6 内 T2 容差）：
//   1 work-item 1 输出行、get_global_id(0) 当行号、row>=rows no-op、pair 维运行参循环。
// 可移植性：OpenCL C 1.2 核心。helper 暂与 gu 核复制（后续抽公共头 q4_moe_cl_common.cl）。
// ============================================================================

// fp16（ushort 位型）→ fp32。镜像 q4_gemv_sk_scalar.cl:29。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);
        const float f = ldexp((float)m, -24);
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));
}

// div255(u)：正确舍入 u/255.0f（镜像 q4_moe.cu:82-88）。u ∈ [0,255]。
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

// sk_half(code)：镜像 q4_codec.hpp:37。
static inline float q4_sk_half(int code) {
    return code == 3 ? 3.5f : code == 4 ? 7.5f : 0.0f;
}

// q4_q_decode(code, pl, i, e8p)：逐权重解码，镜像 q4_moe_cpu.cpp:90-135。返回整数 q（未减 sk_half）。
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

// q4_pair_slab：从 pair_tab 表项解析 slab 基址。NULL = null/invalid → continue。
static inline global const uchar* q4_pair_slab(global const uint* ent,
                                               global const uchar* pool,
                                               global const uchar* hostblk,
                                               global const uchar* ring) {
    const uint w0 = ent[0];
    const uint arena = w0 & 0xFFu;
    if (arena == 0xFFu || ((w0 >> 16) & 1u) == 0u) return NULL;
    const size_t off = (size_t)ent[1] | ((size_t)ent[2] << 32);
    const global uchar* base = (arena == 0u) ? pool : (arena == 1u) ? hostblk : ring;
    return base + off;
}

// MoE routed-expert down GEMV（DN=true）。1 work-item = 1 输出行；pair 维运行参循环。
//   act = 激活 [P, I]（act 核输出，a_off=p）；ye = 输出 [P, D]；e8p = code-7 codebook（uint8_t[2048]）。
kernel void k_moe_dn_scalar(global const uchar* pool,
                            global const uchar* hostblk,
                            global const uchar* ring,
                            global const uint* pair_tab,
                            global const float* act,
                            global float* ye,
                            global const uchar* e8p,
                            int P, int rows, int K) {
    const int row = get_global_id(0);
    if (row >= rows) return;
    const int nsb = K >> 8;                        // dn：K=I=512 → nsb=2
    for (int p = 0; p < P; ++p) {
        const global uint* ent = pair_tab + (size_t)p * 8u;
        const global uchar* slab = q4_pair_slab(ent, pool, hostblk, ring);
        if (slab == NULL) continue;
        const int code = (int)((ent[3] >> 8) & 0xFFu);    // dn_code（差异 1）
        const global uchar* wbase = slab + (int)ent[4];   // dn_off（差异 2）
        const global float* arow = act + (size_t)p * K;   // a_off = p（差异 3，DN 形）
        const int sbb = q4_sb_bytes(code);
        const float qhalf = q4_sk_half(code);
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
        ye[(size_t)p * (size_t)rows + (size_t)row] = acc;
    }
}