R"(#pragma OPENCL EXTENSION cl_khr_fp16 : enable
)"
R"(
)"
R"(#ifdef cl_intel_subgroups
)"
R"(#pragma OPENCL EXTENSION cl_intel_subgroups : enable
)"
R"(#else
)"
R"(#pragma OPENCL EXTENSION cl_khr_subgroups : enable
)"
R"(#endif
)"
R"(
)"
R"(#ifdef cl_intel_required_subgroup_size
)"
R"(#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
)"
R"(#define INTEL_GPU 1
)"
R"(#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
)"
R"(#elif defined(cl_qcom_reqd_sub_group_size)
)"
R"(#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
)"
R"(#define ADRENO_GPU 1
)"
R"(#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
)"
R"(#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
)"
R"(#endif
)"
R"(
)"
R"(#define QK_PTQ1_0 128
)"
R"(
)"
R"(// Ternary block, 28 bytes / 128 values. qs holds 5 trits per byte for the
)"
R"(// first 120 values, qh holds 4 trits per byte for the last 8, both in the
)"
R"(// staged order of dequantize_row_ptq1_0.
)"
R"(typedef struct {
)"
R"(    uchar qs[24];
)"
R"(    uchar qh[2];
)"
R"(    half  d;
)"
R"(} block_ptq1_0;
)"
R"(
)"
R"(#ifdef INTEL_GPU
)"
R"(#define N_R0_PTQ1_0 4 // number of rows each subgroup works on
)"
R"(#define N_SG_PTQ1_0 2 // number of subgroups in a work group
)"
R"(#define N_SIMDWIDTH 16 // subgroup size
)"
R"(#elif defined (ADRENO_GPU)
)"
R"(#define N_R0_PTQ1_0 4
)"
R"(#define N_SG_PTQ1_0 2
)"
R"(#define N_SIMDWIDTH 64
)"
R"(#endif
)"
R"(
)"
R"(// values decoded per lane: one block spans exactly one subgroup
)"
R"(#define N_V_PTQ1_0 (QK_PTQ1_0/N_SIMDWIDTH)
)"
R"(
)"
R"(// trit at element slot v (0..127) mapped back from the staged storage:
)"
R"(// qs bytes 0..15 carry v < 80 as n*16+m, qs bytes 16..23 carry 80 <= v < 120
)"
R"(// as n*8+m, qh carries the trailing 8 as n*2+h.
)"
R"(// pow3 is selected by ternary, not a __constant array: the Adreno compiler
)"
R"(// misindexed the 5th element (81), zeroing every n=4 slot to -1 on device.
)"
R"(inline float block_ptq1_0_value(global block_ptq1_0 * qb, int v) {
)"
R"(    uint t;
)"
R"(    if (v < 80) {
)"
R"(        const uint b = qb->qs[v & 15];
)"
R"(        const uint n = v >> 4;
)"
R"(        t = (b * ((n == 4) ? 81u : (n == 3) ? 27u : (n == 2) ? 9u : (n == 1) ? 3u : 1u)) & 0xFFU;
)"
R"(    } else if (v < 120) {
)"
R"(        const uint b = qb->qs[16 + ((v - 80) & 7)];
)"
R"(        const uint n = (v - 80) >> 3;
)"
R"(        t = (b * ((n == 4) ? 81u : (n == 3) ? 27u : (n == 2) ? 9u : (n == 1) ? 3u : 1u)) & 0xFFU;
)"
R"(    } else {
)"
R"(        const uint b = qb->qh[(v - 120) & 1];
)"
R"(        const uint n = (v - 120) >> 1;
)"
R"(        t = (b * ((n == 3) ? 27u : (n == 2) ? 9u : (n == 1) ? 3u : 1u)) & 0xFFU;
)"
R"(    }
)"
R"(    return (float) ((t * 3U) >> 8) - 1.0f;
)"
R"(}
)"
R"(
)"
R"(#ifdef INTEL_GPU
)"
R"(REQD_SUBGROUP_SIZE_16
)"
R"(#elif defined (ADRENO_GPU)
)"
R"(REQD_SUBGROUP_SIZE_64
)"
R"(#endif
)"
R"(kernel void kernel_mul_mv_ptq1_0_f32(
)"
R"(    global char * src0,
)"
R"(    ulong         offset0,
)"
R"(    global char * src1,
)"
R"(    ulong         offset1,
)"
R"(    global char * dst,
)"
R"(    ulong         offsetd,
)"
R"(    int           ne00,
)"
R"(    int           ne01,
)"
R"(    ulong         nb01,
)"
R"(    ulong         nb02,
)"
R"(    ulong         nb03,
)"
R"(    int           ne12,
)"
R"(    ulong         nb11,
)"
R"(    ulong         nb12,
)"
R"(    ulong         nb13,
)"
R"(    int           ne0,
)"
R"(    int           ne1,
)"
R"(    int           r2,
)"
R"(    int           r3
)"
R"() {
)"
R"(    src0 = (global char*)((global char*)src0 + offset0);
)"
R"(    src1 = (global char*)((global char*)src1 + offset1);
)"
R"(    dst  = (global char*)((global char*)dst  + offsetd);
)"
R"(
)"
R"(    // ne00 is a multiple of QK_PTQ1_0 (host checked)
)"
R"(    int nb = ne00/QK_PTQ1_0;
)"
R"(
)"
R"(    int r0 = get_group_id(0);
)"
R"(    int r1 = get_group_id(1);
)"
R"(    int im = get_group_id(2);
)"
R"(
)"
R"(    int first_row = (r0*N_SG_PTQ1_0 + get_sub_group_id()) * N_R0_PTQ1_0;
)"
R"(
)"
R"(    uint i12 = im%ne12;
)"
R"(    uint i13 = im/ne12;
)"
R"(
)"
R"(    ulong offset_src1 = r1*nb11 + i12*nb12 + i13*nb13;
)"
R"(    global float * y  = (global float *) (src1 + offset_src1);
)"
R"(
)"
R"(    // pointers to src0 rows
)"
R"(    // Row reads are NOT write-guarded below, so clamp tail rows (grid covers
)"
R"(    // ceil(ne01/4)) to the last valid row: reading past the final tensor of
)"
R"(    // the weights buffer can fault the GPU SMMU and reboot the device.
)"
R"(    global block_ptq1_0 * ax[N_R0_PTQ1_0];
)"
R"(    for (int row = 0; row < N_R0_PTQ1_0; ++row) {
)"
R"(        const int row_idx = min(first_row + row, ne01 - 1);
)"
R"(        ulong offset_src0 = (ulong)row_idx*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03;
)"
R"(        ax[row] = (global block_ptq1_0 *) ((global char *) src0 + offset_src0);
)"
R"(    }
)"
R"(
)"
R"(    const short li = get_sub_group_local_id();
)"
R"(    const int   v0 = li*N_V_PTQ1_0;
)"
R"(
)"
R"(    float sumf[N_R0_PTQ1_0] = { 0.f };
)"
R"(
)"
R"(    // [tongyi 2026-11-08] v2 重写：per-lane 恒量外提 + 对齐 ushort 读 + 寄存器解包。
)"
R"(    //  -1 在 float 域（无符号 -1U 下溢 = 2^32-1，740/830 双机 2^33 级乱值定罪）。
)"
R"(    //  pow3 外提为标量 select（830 __constant 数组第 5 项误编档案 2026-09-27 勿回退）。
)"
R"(    //  740 驱动对动态索引字节读+select 链误编（旧内核 740 单 trit 错，本版向量读绕开）。
)"
R"(    //  每个 lane 的 (byte_off, p3) 在全部 K 块上恒定。
)"
R"(    uint byte_off; uint p3;
)"
R"(    if (v0 < 80) {
)"
R"(        byte_off = (uint)(v0 & 15);
)"
R"(        const uint n = (uint)v0 >> 4;
)"
R"(        p3 = (n == 4) ? 81u : (n == 3) ? 27u : (n == 2) ? 9u : (n == 1) ? 3u : 1u;
)"
R"(    } else if (v0 < 120) {
)"
R"(        byte_off = 16u + (uint)((v0 - 80) & 7);
)"
R"(        const uint n = (uint)(v0 - 80) >> 3;
)"
R"(        p3 = (n == 4) ? 81u : (n == 3) ? 27u : (n == 2) ? 9u : (n == 1) ? 3u : 1u;
)"
R"(    } else {
)"
R"(        byte_off = 24u;
)"
R"(        const uint n = (uint)(v0 - 120) >> 1;
)"
R"(        p3 = (n == 3) ? 27u : (n == 2) ? 9u : (n == 1) ? 3u : 1u;
)"
R"(    }
)"
R"(    global const uchar * lane_base[N_R0_PTQ1_0];
)"
R"(    for (int row = 0; row < N_R0_PTQ1_0; ++row) {
)"
R"(        lane_base[row] = (global const uchar *)(ax[row]) + byte_off;
)"
R"(    }
)"
R"(
)"
R"(    const int nb2 = nb & ~1;
)"
R"(    int ib = 0;
)"
R"(    for (; ib < nb2; ib += 2) {
)"
R"(        float yl0[N_V_PTQ1_0], yl1[N_V_PTQ1_0];
)"
R"(        {
)"
R"(            global float * yb0 = y + (ulong)ib*QK_PTQ1_0 + v0;
)"
R"(            global float * yb1 = yb0 + QK_PTQ1_0;
)"
R"(            for (int v = 0; v < N_V_PTQ1_0; ++v) { yl0[v] = yb0[v]; yl1[v] = yb1[v]; }
)"
R"(        }
)"
R"(        for (short row = 0; row < N_R0_PTQ1_0; ++row) {
)"
R"(            global const uchar * lb = lane_base[row] + (ulong)ib*28;
)"
R"(            global block_ptq1_0 * qb0 = ax[row] + ib;
)"
R"(            global block_ptq1_0 * qb1 = qb0 + 1;
)"
R"(            // 对齐 ushort：A 字节 = 低、B 字节 = 高（byte_off 恒偶，块基址 28B 步进）
)"
R"(            const ushort uv0 = *(global const ushort *)lb;
)"
R"(            const ushort uv1 = *(global const ushort *)(lb + 28);
)"
R"(            const float acc0 = ((float)((((uv0 & 0xFFU) * p3) & 0xFFU) * 3U >> 8) - 1.0f) * yl0[0]
)"
R"(                             + ((float)((((uv0 >> 8)   * p3) & 0xFFU) * 3U >> 8) - 1.0f) * yl0[1];
)"
R"(            const float acc1 = ((float)((((uv1 & 0xFFU) * p3) & 0xFFU) * 3U >> 8) - 1.0f) * yl1[0]
)"
R"(                             + ((float)((((uv1 >> 8)   * p3) & 0xFFU) * 3U >> 8) - 1.0f) * yl1[1];
)"
R"(            sumf[row] += (float)qb0->d * acc0 + (float)qb1->d * acc1;
)"
R"(        }
)"
R"(    }
)"
R"(    for (; ib < nb; ++ib) {
)"
R"(        global float * yb = y + (ulong)ib*QK_PTQ1_0 + v0;
)"
R"(        float yl[N_V_PTQ1_0];
)"
R"(        for (int v = 0; v < N_V_PTQ1_0; ++v) yl[v] = yb[v];
)"
R"(        for (short row = 0; row < N_R0_PTQ1_0; ++row) {
)"
R"(            global const uchar * lb = lane_base[row] + (ulong)ib*28;
)"
R"(            global block_ptq1_0 * qb = ax[row] + ib;
)"
R"(            const ushort uv = *(global const ushort *)lb;
)"
R"(            const float acc = ((float)((((uv & 0xFFU) * p3) & 0xFFU) * 3U >> 8) - 1.0f) * yl[0]
)"
R"(                            + ((float)((((uv >> 8)   * p3) & 0xFFU) * 3U >> 8) - 1.0f) * yl[1];
)"
R"(            sumf[row] += (float)qb->d * acc;
)"
R"(        }
)"
R"(    }
)"
R"(
)"
R"(    global float * dst_f32 = (global float *) dst + (ulong)im*ne0*ne1 + (ulong)r1*ne0;
)"
R"(
)"
R"(    for (int row = 0; row < N_R0_PTQ1_0; ++row) {
)"
R"(        float tot = sub_group_reduce_add(sumf[row]);
)"
R"(
)"
R"(        if (get_sub_group_local_id() == 0 && first_row + row < ne01) {
)"
R"(            dst_f32[first_row + row] = tot;
)"
R"(        }
)"
R"(    }
)"
R"(}
)"
