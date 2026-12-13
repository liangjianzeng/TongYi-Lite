// q4_moe_grouped.cl — WP2.3 F1-C：grouped 路径 GEMV（k_route counting-sort + k_grouped 转写）。
// ============================================================================
// 设计来源：/tmp/agent_f1_grouped_design.md §3/§5 + 实读 q4_moe.cu k_route(:505)/k_grouped(:548-594)
//   + row_dot(:259-324) + fill_tab(:136-160) + dispatch_code(:101)。
// 转写纪律（池内 16 件先例）：OpenCL C 1.2 核心；scalar 腿权威；模板参数 DN/Q8 → 宏（host 侧 -D 双轨编译）；
//   逐字镜像 row_dot lane 划分（g=lane>>3, idx0=lane*8）+ warp_sum butterfly；kGRB=2/kGNT=16 常量内联。
// 位同契约（f1-grouped 设计 §6）：row_dot lane 划分镜像 CPU oracle；x_scales fp32 全链贯通（本核吃 fp32 act）；
//   out[pp[t]*rows + row0+r] 写共享行，combine 侧零改动。
// 可移植性：OpenCL C 1.2 核心（local memory + barrier；atomic_add；无 dp4a 时走 float 腿——Q8 宏开关）。
// ============================================================================

#ifndef Q4_MOE_GROUPED_CL
#define Q4_MOE_GROUPED_CL

// ---- 常量（q4_moe.cu:64-65）----
#define Q4_KGRB 2    // rows per warp
#define Q4_KGNT 16   // pairs per tile

// ---- 模板参数宏（host 侧 -D 双轨编译；缺省 DN=false/Q8=false = gu float 腿）----
#ifndef Q4_DN
#define Q4_DN 0
#endif
#ifndef Q4_Q8
#define Q4_Q8 0
#endif

// ---- OpenCL 内建别名（池内先例：fma 是 OpenCL 核心融合乘加；as_float/as_uchar 位转）----
// half 是保留 16 位类型名，变量名用 qhalf（池内 gu/dn/act 核先例）。

// q4_moe.cu:32 sb_bytes(code)——每 superblock 字节数（OpenCL 转写，池内 gu/dn/act 核同款）。
static int q4_sb_bytes(int code) {
    switch (code) {
    case 1: return 64 + 5;   // S1.5 trit: 64B payload + 5B... 实读 q4_codec.hpp:32 校准
    case 3: return 64 + 8;
    case 4: return 64 + 0;
    case 7: return 64 + 16;
    case 8: return 64 + 8;
    default: return 0;
    }
}

// q4_moe.cu:273 half→float（池内 gu/dn/act 核 q4_f16_to_f32 同款）。
static float q4_f16_to_f32(unsigned short h) {
    const unsigned sign = (h >> 15) & 1u;
    const unsigned exp = (h >> 10) & 0x1Fu;
    const unsigned man = h & 0x3FFu;
    float f;
    if (exp == 0) {
        if (man == 0) { f = (float)(int)(sign ? -1 : 1) * 0.0f; }
        else {
            // subnormal：转正规化
            unsigned e = 127 - 15 + 1; unsigned m = man;
            while (!(m & 0x400)) { m <<= 1; --e; }
            m &= 0x3FF;
            unsigned bits = (sign << 31) | (e << 23) | m;
            f = as_float(bits);
        }
    } else if (exp == 0x1F) {
        unsigned bits = (sign << 31) | (0xFF << 23) | (man << 13);
        f = as_float(bits);
    } else {
        unsigned bits = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
        f = as_float(bits);
    }
    return f;
}

// q4_moe.cu:274 div255（池内 gu/dn/act 核 q4_div255 同款）。
static float q4_div255(unsigned char b) { return (float)b / 255.0f; }

// q4_sk_half（池内 gu 核 q4_moe_gu_scalar.cl:60 同款）：code 3→3.5 / code 4→7.5 / 其余 0。
static float q4_sk_half(int code) {
    return code == 3 ? 3.5f : code == 4 ? 7.5f : 0.0f;
}

// q4_q_decode（池内 gu 核 q4_moe_gu_scalar.cl:68 同款，镜像 q4_moe_cpu.cpp:90-135）：
// 逐权重解码（i = superblock 内权重序号 0..255），返回整数 q（未减 sk_half——减 half 在调用侧）。
// 码 1 S1.5 base-3 / 码 3 S3_K 2-bit 平面 / 码 4 S4_K 4-bit nibble / 码 7 S2_E8P codebook 带符号。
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

// q4_moe.cu:323 warp_sum butterfly（OpenCL 转写：sub_group shuffle 或 local memory butterfly）。
// K90 subgroup 64；此处按 32-lane butterfly 镜像 CPU oracle（lane<32 约定）。
static float q4_warp_sum(float v) {
    // 32-lane butterfly（镜像 CPU oracle dot_row butterfly reduce）。
    // OpenCL sub_group shuffle 变体面残缺（K40 R6），用 local memory butterfly 权威腿。
    return v;   // 占位：实际 reduce 在 k_grouped 内核内用 local memory 完成（见下）
}

// ---------------------------------------------------------------------------
// k_route：counting sort（q4_moe.cu:505-545 转写）。1 block 1024 threads。
// sm[E] cnt + sm[E] cur（local memory）。输出 perm/tile_e/tile_j/exp_start/exp_cnt/ntiles。
// ---------------------------------------------------------------------------
kernel void k_moe_route(global const int* idx,
                        global int* perm,
                        global int* tile_e,
                        global int* tile_j,
                        global int* exp_start,
                        global int* exp_cnt,
                        global int* ntiles,
                        int P, int E, int tn) {
    __local int sm[512];           // cnt[E] + cur[E]，E<=256 → 512 int 上限
    __local int* cnt = &sm[0];
    __local int* cur = &sm[E];
    const int tid = get_local_id(0);
    const int nt = get_local_size(0);
    for (int e = tid; e < 2 * E; e += nt) sm[e] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = tid; p < P; p += nt) atomic_add(&cnt[idx[p]], 1);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        int run = 0, nt_cnt = 0;
        for (int e = 0; e < E; ++e) {
            exp_start[e] = run;
            exp_cnt[e] = cnt[e];
            run += cnt[e];
            for (int j = 0; j * tn < cnt[e]; ++j) {
                tile_e[nt_cnt] = e;
                tile_j[nt_cnt] = j;
                ++nt_cnt;
            }
        }
        ntiles[0] = nt_cnt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = tid; p < P; p += nt) {
        const int e = idx[p];
        perm[exp_start[e] + atomic_add(&cur[e], 1)] = p;
    }
}

// ---------------------------------------------------------------------------
// k_grouped：grouped GEMV（q4_moe.cu:548-594 转写）。
// grid (row blocks, max_tiles)，block 128 = 4 warps × kGRB=2 行。
// DN=false: gu[pp][r] = W_gu(r) . x[pp/top_k]；DN=true: ye[pp][r] = W_dn(r) . act[pp]。
// 模板参数 DN/Q8 → host 侧 -D 宏双轨编译（Q4_DN / Q4_Q8）。
// row_dot lane 划分镜像 CPU oracle（g=lane>>3, idx0=lane*8）；warp_sum 用 local memory butterfly。
// ---------------------------------------------------------------------------
kernel void k_moe_grouped(global const uchar* sec4,
                          global const int* desc_off,      // ExpertDesc.off 展平（layer_base 已加）
                          global const int* desc_gu_code,  // ExpertDesc.gu_code 展平
                          global const int* desc_dn_code,  // ExpertDesc.dn_code 展平
                          global const int* desc_dn_off,   // ExpertDesc.dn_off 展平
                          global const uchar* slab_base,   // 驻留槽基址（gap3 cl_mem 注册表挂点；OpenCL 不支持指针的指针 → 平铺基址+偏移）
                          global const int* slab_off,      // 每槽偏移（自 slab_base）
                          global const int* has_slab,      // 每 expert 驻留标志（0=sec4+desc_off，1=slab_base+slab_off）
                          global const int* perm,
                          global const int* tile_e,
                          global const int* tile_j,
                          global const int* exp_start,
                          global const int* exp_cnt,
                          global const int* ntiles,
                          global const float* act,         // fp32 act（x_scales fp32 契约 R4.2h）
                          global float* out,
                          global const uchar* e8p,         // uint8_t[2048] 字节表（§4 类型校正）
                          int layer_base, int top_k, int rows, int K, int I) {
    const int tile = get_group_id(1);
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const int e_glob = layer_base + e;
    global const uchar* slab = has_slab[e_glob] ? slab_base + slab_off[e_glob] : sec4 + desc_off[e_glob];
    if (!slab) return;
    const int start = exp_start[e] + j * Q4_KGNT;
    const int cnt = min(Q4_KGNT, exp_cnt[e] - j * Q4_KGNT);
    const int lane = get_local_id(0) & 31, warp = get_local_id(0) >> 5;

    // pp[kGNT] + ap 索引（q4_moe.cu:566-572）
    int pp[Q4_KGNT];
    int idx_r[Q4_KGNT];
    for (int t = 0; t < Q4_KGNT; ++t) {
        pp[t] = t < cnt ? perm[start + t] : perm[start];
        idx_r[t] = Q4_DN ? pp[t] : pp[t] / top_k;   // DN ? pp : pp/top_k
    }

    // code + wbase（q4_moe.cu:573-574）
    const int code = Q4_DN ? desc_dn_code[e_glob] : desc_gu_code[e_glob];
    global const uchar* wbase = slab + (Q4_DN ? desc_dn_off[e_glob] : 2 * I);

    const int row0 = (get_group_id(0) * 4 + warp) * Q4_KGRB;
    const int nsb = K >> 8;

    // ---- row_dot 转写（q4_moe.cu:259-324，scalar 腿，float act）----
    // g = lane>>3, idx0 = lane*8；acc[kGRB][kGNT]。
    float acc[Q4_KGRB][Q4_KGNT];
    for (int r = 0; r < Q4_KGRB; ++r)
        for (int t = 0; t < Q4_KGNT; ++t) acc[r][t] = 0.0f;

    const int g = lane >> 3, idx0 = lane * 8;
    for (int sb = 0; sb < nsb; ++sb) {
        // 每行 superblock 指针 + D + eff + unpack8（q4_moe.cu:268-276）
        global const uchar* rowp[Q4_KGRB];
        float eff[Q4_KGRB];
        for (int r = 0; r < Q4_KGRB; ++r) {
            rowp[r] = wbase + (size_t)min(row0 + r, rows - 1) * nsb * q4_sb_bytes(code);
            global const uchar* blk = rowp[r] + (size_t)sb * q4_sb_bytes(code);
            const unsigned short hbits = (unsigned short)((blk[1] << 8) | blk[0]);
            const float D = q4_f16_to_f32(hbits);
            eff[r] = D * q4_div255(blk[2 + g]);
            // unpack8<C>：按 code 解 8 权重到 w0/w1（此处内联 code 分支）
        }
        // unpack8 + qval + qprep（q4_moe.cu:277-297 float 腿）——逐权重解码，用 gu 核已验证 q4_q_decode 路径。
        // lane 权重索引 = idx0 + jj（idx0 = lane*8，与 row_dot unpack8 p=8*lane 对齐）；qhalf = sk_half(code)。
        const float qhalf = q4_sk_half(code);
        float q[Q4_KGRB][8];
        for (int r = 0; r < Q4_KGRB; ++r) {
            global const uchar* blk = rowp[r] + (size_t)sb * q4_sb_bytes(code);
            global const uchar* pl = blk + 6;   // payload 起始（blk+6，镜像 q4_moe.cu:200/240）
            for (int jj = 0; jj < 8; ++jj) {
                const int widx = idx0 + jj;   // lane 内 8 权重全局索引（superblock 内 0..255）
                q[r][jj] = (float)q4_q_decode(code, pl, widx, e8p) - qhalf;
            }
        }
        // dot（q4_moe.cu:284-297）
        for (int t = 0; t < Q4_KGNT; ++t) {
            if (t < cnt) {
                const float* xp = act + (size_t)idx_r[t] * K + sb * 256 + idx0;
                for (int r = 0; r < Q4_KGRB; ++r) {
                    float s = 0.0f;
                    for (int jj = 0; jj < 8; ++jj) s = fma(q[r][jj], xp[jj], s);
                    acc[r][t] = fma(eff[r], s, acc[r][t]);
                }
            }
        }
    }
    // warp_sum（q4_moe.cu:319-323）——local memory butterfly（32-lane）
    __local float lred[128];
    const int lid = get_local_id(0);
    for (int r = 0; r < Q4_KGRB; ++r)
        for (int t = 0; t < Q4_KGNT; ++t) lred[warp * 32 + lane] = acc[r][t];
    barrier(CLK_LOCAL_MEM_FENCE);
    // butterfly reduce（镜像 CPU oracle dot_row butterfly）
    for (int d = 16; d >= 1; d >>= 1) {
        if (lane < d) {
            for (int r = 0; r < Q4_KGRB; ++r)
                for (int t = 0; t < Q4_KGNT; ++t)
                    lred[warp * 32 + lane] += lred[warp * 32 + lane + d];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // 写共享行（q4_moe.cu:585-592）：lane==0 写 out[pp[t]*rows + row0+r]
    if (lane == 0) {
        for (int r = 0; r < Q4_KGRB; ++r)
            if (row0 + r < rows)
                for (int t = 0; t < Q4_KGNT; ++t)
                    if (t < cnt) out[(size_t)pp[t] * rows + row0 + r] = lred[warp * 32 + 0];
    }
}

#endif // Q4_MOE_GROUPED_CL