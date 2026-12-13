// q4_embed_s8k_scalar.cl — embed_s8k_kernel（S8_K 词表 embedding 查表解码）的标量转写。a3-route-gemv 批 2026-12-13。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体 = src/ling32/ling32_kernels.cu:194-204（embed_s8k_kernel：nsb = D>>8；
//              row = W + ids[blockIdx.x]*nsb*262；for i = threadIdx.x; i < D; i += blockDim.x：
//              blk = row + (i>>8)*262；Dh = __half2float(__ushort_as_half(blk[0]|(blk[1]<<8)))；
//              eff = Dh * (blk[2+((i&255)>>6)] / 255.0f)；
//              x[blockIdx.x*D + i] = (float)(int8_t)blk[6+(i&255)] * eff）
//   发射点   = src/ling32/ling32_kernels.cu:601（embed_s8k：<<<N, 256>>>，1D grid = token 数）
//   S8_K 格式 = 262B superblock：[0..1] fp16 D（小端）、[2..5] 4 组字节尺度 u[g]、[6..261] 256 int8 码
//              （q4_gemv_sk_scalar.cl 头注同构；g = (i&255)>>6）
// 几何映射：launch <<< N, 256 >>>（1D）→ dispatch 折叠 global[0] = N*256、local[0] = 256 →
//   work-group 数 = N = token 数：token = get_group_id(0)（= blockIdx.x）、lane = get_local_id(0)
//   （= threadIdx.x）；stride 循环 i = lane; i < D; i += get_local_size(0) 逐字镜像（D 非 256 倍数安全）。
//   r.bx = 0（用 launch block=256）。N 不入参（group 数即 token 维；shim 1D 折叠保留 grid.x=N）。
// fp16 解码：q4_f16_to_f32 位操作版（q4_gemv_sk_scalar.cl 同款，host+Adreno 双验先例）——
//   __half2float(__ushort_as_half(u)) 的位精确镜像（正规/次正规/inf/NaN 全分支）。
// int8 符号扩展：(int)b; v<128?v:v-256（q4_gemv_sk_scalar.cl q4_u8_s8_f 同款，规避 char 有义性）。
// 语义：算术同序（eff = Dh*(u/255.0f)；x = q*eff）→ 预期位精确（parity 报 max|diff|）。
// rb_mask 建议：1<<3（x = 输出参：回读 + 写同步跳；W/ids 只读灌入——ids 的写者 = 上游采样核）。
// 可移植性：OpenCL C 1.2 核心（ldexp/as_float 皆核心；无 cl_khr_fp16 依赖）。
// ============================================================================

// fp16（ushort 位型）→ fp32，位操作 + ldexp（q4_gemv_sk_scalar.cl 同款镜像）。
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

kernel void k_embed_s8k_scalar(global const uchar* W, int D, global const int* ids, global float* x) {
    const int tok = get_group_id(0);        // = blockIdx.x = token
    const int lane = get_local_id(0);       // = threadIdx.x
    const int lsz = get_local_size(0);      // = blockDim.x = 256
    const int nsb = D >> 8;
    global const uchar* row = W + (size_t)ids[tok] * (size_t)nsb * 262u;
    for (int i = lane; i < D; i += lsz) {
        global const uchar* blk = row + (size_t)(i >> 8) * 262u;
        const ushort du = (ushort)((ushort)blk[0] | ((ushort)blk[1] << 8));   // 小端 fp16 D
        const float Dh = q4_f16_to_f32(du);
        const float eff = Dh * ((float)blk[2 + ((i & 255) >> 6)] / 255.0f);
        const int v = (int)blk[6 + (i & 255)];
        x[(size_t)tok * (size_t)D + i] = (float)(v < 128 ? v : v - 256) * eff;
    }
}