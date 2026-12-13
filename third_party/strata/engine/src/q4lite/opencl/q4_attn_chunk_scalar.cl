// ============================================================================
// q4_attn_chunk_scalar.cl — attn_chunk_kernel 的标量转写（Strata→Adreno 移植批，2026-12-14）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/kernels/cuda/qsa_decode_attn.cu attn_chunk_body :188-353
//     （模板 <KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>；本件只转写 fp16 默认路 =
//     <0, false, false, false> = attn_chunk_kernel<0>，lead 派单口径「子集跑默认路」）。
//   发射点 = qsa_decode_attn.cu:1199-1208 经宏 STRATA_ATTN_CHUNK_SEL(M, pre)（:1062-1068）；
//     launch_chunks_batch :1123-1210：grid=(n_chunks, n_head_kv, n_q)、block=THREADS=256、
//     n_chunks=ceil(cap/64)、scale=1/sqrtf(256)=0.0625、scratch_stride=qsa_decode_attn_scratch_floats
//     (:1433-1436) = chunks*n_head*(HD+2)+64（每 query 一段）。
//   实参序（shim 广播序，build/android-opencl/cpu_shim/qsa_decode_attn.cu.cpp:1192-1196 实锤）=
//     (q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
//      n_chunks, cap(int), stride(long long)) 13 件。本件把 pools 结构体展平为 fp16 路实需的
//     3 个指针（k_pool/v_pool/page_table；QsaAttnPools 其余 6 指针 = int8/q4 路，未转写），
//     并尾加 2 件运行时几何 n_head/n_q（1D 折叠丢失维，见下「几何映射」；lead 经 shim 实参
//     remap 供给，q4_moe 三核先例 cu_to_cpu_shim.py:335-353）。
//   几何：HD=256（:32）、CHUNK=64（:36）、G = n_head/n_head_kv（:33 编译期几何；运行期 =
//     n_head/n_kv_heads——q4_lite 16/2=8【android-opencl 实配，STRATA_GEOMETRY=q4_lite】、
//     flash_next/q4_deep 24/2=12、q4_big/q4_mid 32/2=16；static_assert G%4==0&&G<=16）。
//   step 布局：kStepCount=4、kStepWidth=3（qsa.hpp:161-165）→ n_ids = steps[z*4+3]。
//   池布局：fp16 [page][n_kv_heads][page_size][HD]（qsa.hpp:63-76）；row 公式 =
//     (page_table[cell/page_size]*n_kv_heads + kvh)*page_size + cell%page_size（:230-233）；
//     page<0 = KV streaming 未驻留块 → cell 掩码（score -FLT_MAX、权重 0，:231-232）。
//   scratch 布局（每 query z 一段，基址 z*scratch_stride）：
//     part_acc [slot*G+h][HD]、part_m/part_l [slot*G+h]，slot = kvh*n_chunks + chunk（:212）；
//     part_m = scratch + n_chunks*n_head*HD、part_l = part_m + n_chunks*n_head（:1130-1132）。
// 坏核根因（replay）：warp_sum/warp_max（:40-49）经 cpu_compat identity __shfl_xor_sync →
//   warp_sum 退化为 32×本 lane 值、warp_max 退化为 lane 值 → score/m/l 全垃圾（子集 0/72 分
//   主因候选）。本件零 shuffle/零 warp 原语：score = 单 work-item 串行 256 维 dot；
//   max/sum = 单 work-item 串行 64 cell；replay 面不再参与。
// 几何映射（注册后 shim 1D 折叠，strata_cl_dispatch.hpp:313-327）：launch grid=(n_chunks,
//   n_kv, n_q) → 折叠只留 gx=n_chunks → global[0]=n_chunks*256、local[0]=256 → **n_chunks 个
//   workgroup**；blockIdx.y(kvh)/blockIdx.z(query) 丢失 → 核内 for z∈[0,n_q) × for kvh∈
//   [0,n_kv_heads) 串行恢复（每 workgroup 全量扫 kvh×z；n_q/n_head 经尾参加速参数回来）。
//   r.bx 须 = 0（用 launch block 256；核内步长一律 get_local_size(0)，任意 local 尺寸合法，
//   workgroup 数 = global/local = n_chunks 恒成立）。
// 工作分解（一 work-item 一输出元素，杜绝 RMW 竞争）：
//   P1 sq/srow 装载（strided）→ P2 score：(h,c) 对 strided，每对一 work-item 串行 dot →
//   P3 per-head max/exp/sum（h<G，每 head 一 work-item 串行 64 cell）→ P4 value：(h,d)
//   输出元素 strided，每元素一 work-item 串行 Σ_c p·V。相位间 barrier(CLK_LOCAL_MEM_FENCE)；
//   循环界（n_here/n_ids/G）对 workgroup 全体一致 → barrier 无分歧。
//   空 chunk（n_here<=0）：照原核 :213-216 只写 part_m=-FLT_MAX/part_l=0（part_acc 不写），
//   然后进入下一 (kvh,z)——全 workgroup 同分支，barrier 计数一致。
// 数值语义注记：
//   - score dot：原核 = 每 lane 8 维部分和 + warp_sum 蝶形（:298-309）；本件 = 单 work-item
//     d=0..255 串行加。数学同值、fp32 舍入序不同 → ~ULP 级差（host oracle 容差面对，非位精确）。
//   - exp：原核 __expf 快近似；本件 exp()（与 q4_attn_merge_v2_scalar.cl 同注记；GDN .cl 先例）。
//   - value 累加序 = c 升序 fma（:349 同序）→ 给定相同概率位时与 host 参考近位精确。
//   - f16 解码 = f16_bits.hpp:64 f32_from_f16 逐位镜像（含 subnormal 正规化——flush-to-zero
//     会造 2^-24 → 0 的 100% 相对错，该文件头注明训；ac_f32_from_f16）。
//   - m 含掩码 -FLT_MAX 条目（warp_max 全 64 lane 面，:315-316）；全掩码 chunk → m=-FLT_MAX、
//     l=0、part_acc=0（value 环全 continue，:330）——与 merge 核 skip 面（m==-FLT_MAX → w=0）衔接。
// 未转写面（如实报告）：
//   - KV_MODE 1/2/3（int8/q8/q4 池）：load8 族（:53-112）未镜像；这些发射维持 no_reg → replay。
//     注意 replay 对它们同样坏（identity shfl）——若模型实跑 int8 KV，本件需扩展运行时
//     kv_mode 参数 + 对应 load8 转写（扩展点：P2/P4 的池读取处）。
//   - LANE_CELL/QUERY_SWIZZLE/REDUCE12 变体：gfx906/Turing 专用（:220/:1140-1190），Adreno 不适用。
//   - attn_chunk_q8_v3_kernel / pre75 变体 / slots/rows 批窗核：另案。
// local 预算：sq[16*256]f32=16KB + sp[16*64]f32=4KB + srow[64]long=0.5KB = 20.5KB 静态上限
//   （G≤16；G=8 实跑只用 10.5KB 但按声明分配）。设备 CL_DEVICE_LOCAL_MEM_SIZE/每 WG 上限
//   < 20.5KB → launch_fail → 自动落 replay（零退化）；K90 (Adreno 830) 实测面待 lead 核。
//   省 local 备选（未采）：弃 sq 缓存、score 相直读 global q（tile 8-16KB 恒 L2 热）→ local
//   降至 4.5KB；UMA 面带宽换稳，lead 按设备实测定夺。
// 可移植性：OpenCL C 1.2 核心（barrier/fma/fmax/exp/min/as_float/位运算/long——无扩展、
//   无 subgroup、无 half 内建）。int64 一律 long（LP64）。
// ============================================================================

#define AC_HD 256          // head_dim（qsa_decode_attn.cu:32）
#define AC_CHUNK 64        // cells per block（:36）
#define AC_GMAX 16         // G 上限（static_assert :34；local 数组按此静态定尺）
#define AC_FLT_MAX 3.402823466e+38f
#define AC_STEP_COUNT 4    // qsa.hpp:165 kStepCount
#define AC_STEP_WIDTH 3    // qsa.hpp:164 kStepWidth

// f16_bits.hpp:64 f32_from_f16 的逐位镜像（精确解码，无舍入；subnormal 正规化不 flush，头注）。
static inline float ac_f32_from_f16(ushort h) {
    const uint sign = (uint) (h & 0x8000u) << 16;
    const uint ex = (uint) ((h >> 10) & 0x1Fu);
    const uint man = (uint) (h & 0x3FFu);
    uint out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((uint) (ex - 15 + 127) << 23) | (man << 13);
    }
    return as_float(out);
}

// attn_chunk_kernel<0>（fp16 池）标量转写。实参序 = launch 序展平 + 尾加 (n_head, n_q)：
//   (q, k_pool, v_pool, page_table, ids, steps, n_kv_heads, page_size, scale,
//    part_acc, part_m, part_l, n_chunks, cap, scratch_stride, n_head, n_q)
// 几何：workgroup = chunk（1D 折叠面，头注）；kvh/z 核内循环恢复。
kernel void k_attn_chunk_scalar(global const float* q,
                                global const ushort* k_pool,
                                global const ushort* v_pool,
                                global const int* page_table,
                                global const int* ids,
                                global const int* steps,
                                int n_kv_heads,
                                int page_size,
                                float scale,
                                global float* part_acc,
                                global float* part_m,
                                global float* part_l,
                                int n_chunks,
                                int cap,
                                long scratch_stride,
                                int n_head,
                                long n_q) {
    __local float sq[AC_GMAX * AC_HD];     // 本 KV head 的 G 个 query 头 tile（原核 __shared__ sq，:204）
    __local float sp[AC_GMAX * AC_CHUNK];  // score → 概率（原核 __shared__ sp，:205）
    __local long srow[AC_CHUNK];           // 每 cell 池行（原核 __shared__ srow，:206）

    const int chunk = (int) get_group_id(0);       // = blockIdx.x（1D 折叠组号）
    const int c0 = chunk * AC_CHUNK;               // :210
    const int ls = (int) get_local_size(0);
    const int lid = (int) get_local_id(0);
    const int G = n_head / n_kv_heads;             // :33（运行期几何）

    for (long z = 0; z < n_q; ++z) {
        const int n_ids = steps[z * AC_STEP_COUNT + AC_STEP_WIDTH];   // :207（y 维丢失 → z 循环）
        const int n_here = min(AC_CHUNK, n_ids - c0);                 // :211
        // 每 query 基址偏移（原核 :198-203 的 blockIdx.z 偏移，z 循环等价）
        global const float* qz = q + (size_t) z * ((size_t) n_kv_heads * (size_t) G) * AC_HD;
        global const int* idsz = ids + (size_t) z * (size_t) cap;
        global float* accz = part_acc + (size_t) z * (size_t) scratch_stride;
        global float* mz = part_m + (size_t) z * (size_t) scratch_stride;
        global float* lz = part_l + (size_t) z * (size_t) scratch_stride;

        for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
            const long slot = (long) kvh * (long) n_chunks + (long) chunk;   // :212
            if (n_here <= 0) {
                // 空 chunk（:213-216）：只写 m/l，part_acc 不写；全 workgroup 同分支
                for (int h = lid; h < G; h += ls) {
                    mz[slot * G + h] = -AC_FLT_MAX;
                    lz[slot * G + h] = 0.0f;
                }
                continue;
            }
            // P1：sq tile + srow（原核 :221-236；QUERY_SWIZZLE=false → sd=d 恒等）
            for (int i = lid; i < G * AC_HD; i += ls) {
                const int h = i / AC_HD;
                const int d = i % AC_HD;
                sq[i] = qz[((size_t) kvh * (size_t) G + (size_t) h) * AC_HD + d];   // :224
            }
            if (lid < AC_CHUNK) {
                long r = -1;
                if (lid < n_here) {
                    const int cell = idsz[c0 + lid];                                // :229
                    const long page = (long) page_table[cell / page_size];          // :230
                    // page<0 = 未驻留块 → 掩码（:231-233）
                    if (page >= 0) r = (page * (long) n_kv_heads + (long) kvh) * (long) page_size
                                       + (long) (cell % page_size);
                }
                srow[lid] = r;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            // P2：score（原核 :274-311 warp 路；一 work-item 一 (h,c) 对，串行 256 维 dot）
            for (int hc = lid; hc < G * AC_CHUNK; hc += ls) {
                const int h = hc / AC_CHUNK;
                const int c = hc % AC_CHUNK;
                if (c >= n_here || srow[c] < 0) {
                    sp[h * AC_CHUNK + c] = -AC_FLT_MAX;                             // :275-277
                    continue;
                }
                const long row = srow[c];
                global const ushort* kr = k_pool + row * AC_HD;                     // :54（f16 路）
                float s = 0.0f;
                for (int d = 0; d < AC_HD; ++d) s += ac_f32_from_f16(kr[d]) * sq[h * AC_HD + d];
                sp[h * AC_CHUNK + c] = s * scale;                                   // :308
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            // P3：per-head max / exp / sum（原核 :314-323；一 work-item 一 head，串行 64 cell）
            for (int h = lid; h < G; h += ls) {
                float m = -AC_FLT_MAX;
                for (int c = 0; c < AC_CHUNK; ++c) m = fmax(m, sp[h * AC_CHUNK + c]);   // :315-316 全 64
                float l = 0.0f;
                for (int c = 0; c < AC_CHUNK; ++c) {
                    // 掩码/越界 cell 权重 0（:317-318）；sp 原位 score → 概率（:319-320）
                    float p = 0.0f;
                    if (c < n_here && srow[c] >= 0) p = exp(sp[h * AC_CHUNK + c] - m);
                    sp[h * AC_CHUNK + c] = p;
                    l += p;
                }
                mz[slot * G + h] = m;                                               // :322
                lz[slot * G + h] = l;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            // P4：value（原核 :326-352；一 work-item 一 (h,d) 输出元素，串行 Σ_c p·V）
            for (int hd = lid; hd < G * AC_HD; hd += ls) {
                const int h = hd / AC_HD;
                const int d = hd % AC_HD;
                float acc = 0.0f;
                for (int c = 0; c < n_here; ++c) {
                    if (srow[c] < 0) continue;                                      // :330（P3 已置权 0，双保险同原核）
                    const float v = ac_f32_from_f16(v_pool[srow[c] * AC_HD + d]);   // :333（f16 路）
                    acc = fma(sp[h * AC_CHUNK + c], v, acc);                        // :349
                }
                accz[(slot * G + h) * AC_HD + d] = acc;                             // :352
            }
            barrier(CLK_LOCAL_MEM_FENCE);   // 下一 (kvh,z) 迭代 P1 重写 sq/srow/sp 前的同步
        }
    }
}