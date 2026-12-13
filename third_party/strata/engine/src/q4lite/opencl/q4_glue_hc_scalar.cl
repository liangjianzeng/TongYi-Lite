// q4_glue_hc_scalar.cl — a1-hc 批（2026-12-13，lead 派单）：q4_glue.cu HC 族五核的标量 .cl 转写
// （hc_norm / hc_down_act / hc_mix / hc_inject / hc_repeat）。未注册 → no_reg 全 replay：
// hc_inject miss 5840（最高）/ hc_mix 324 / hc_down_act 324 / hc_norm 324 / hc_repeat 73。
// ============================================================================
// 转写来源（CUDA 原核，逐字镜像，src/q4lite/q4_glue.cu）：
//   hc_norm_kernel      :46-55   发射 :256  <<<dim3(N, hc), 256>>>
//   hc_down_act_kernel  :57-60   发射 :257-260 <<<((total+255)/256), 256>>>，total=N*rank，inv_hc=1/hc
//   hc_mix_kernel       :62-71   发射 :261  <<<dim3((D+255)/256, N), 256>>>
//   hc_inject_kernel    :73-81   发射 :262  <<<dim3((D+255)/256, N), 256>>>
//   hc_repeat_kernel    :83-88   发射 :263  <<<dim3((D+255)/256, N), 256>>>
//   sigmoidf_ = q4_glue.cu:30（1/(1+expf(-x))）→ OpenCL exp（float 入 float 出）。
//   siluf_    = q4_glue.cu:31（x/(1+expf(-x))）→ 同上。
//   发射名 = shim 提取的核标识符（build/android-opencl/cpu_shim/q4_glue.cu.cpp:257-271 实锤）：
//   "hc_norm_kernel" / "hc_down_act_kernel" / "hc_mix_kernel" / "hc_inject_kernel" / "hc_repeat_kernel"。
// 几何映射（shim 1D 折叠，strata_cl_dispatch.hpp:313-327：global[0]=gx*block、local[0]=block、
//   gy/gz 不参与；dim3 launch 经 cl_gx 三槽全取 .x）：
//   1. hc_norm：dim3(N, hc) → gx=N 送达、grid.y=hc 丢失但 hc 是实参 → 无需 ABI 改动。
//      折叠 global = N*256、local = 256 → 恰 N 个 workgroup，每 workgroup = 一 token（t = get_group_id(0)）。
//      核内结构镜像原核 block_sum：每 (t,c) 组 = 跨步部分和（d=lid..D 步长 256，同原核 256 线程跨步块）
//      + __local red[256] 归约（每 item 串行升序全量读 red → 全 item 同序同值 r；原核 = warp shfl 蝶形
//      + 8 warp 定序和，数学同值、FP 序异 ~1e-6 内，同 q4_hc_norm_rot_scalar.cl / k_s8f_scalar.cl 先例）
//      + 跨步写 hn = h*r*(1+w)。**前置 = launch block 恒 256**（q4_glue.cu:256 源码钉死 + 注册 r.bx=0；
//      red[256] 按 lid 索引，block≠256 越界）。每 c 迭代 2 个 barrier（前 = red 全写后读；后 = 全读后
//      允许下一 c 重写 red[lid]）；控制流 uniform（全 256 item 同迭代 c，无分歧到达 barrier，lesson-4 面）。
//   2. hc_down_act：1D grid ((total+255)/256)×256 → gx=(total+255)/256 送达、total 是实参 → 无 ABI 改动。
//      元素级 i = get_global_id(0)、i ≥ total 即 no-op（global ≥ total，多余 item 无害）。RMW t[i]：
//      每元素恰 1 item → 无跨 item 竞争（lesson-1 面）。
//   3/4/5. hc_mix / hc_inject / hc_repeat：dim3((D+255)/256, N) → gx=(D+255)/256 送达、**grid.y=N 丢失**
//      → ABI 尾加 int N（q4_glue.cu 各 2 行：核签名尾 + launch 实参尾；核体 blockIdx.y 零回归面，
//      照 moe_merge_inject_n_kernel / k_argmax_par 先例，strata_cl_dispatch.hpp:445-450 注记）。
//      折叠 global = ((D+255)/256)*256 ≥ D、local = 256；列维 d = get_global_id(0)、d ≥ D 即 no-op；
//      token 维 t = 0..N-1 串行循环（同 q4_moe_merge_scalar.cl 模板）。每列恰 1 活跃 work-item。
//      hc_inject RMW h：元素 (t,c,d) 恰被拥有 d 的那 1 个 item 写 → 无跨 item 竞争。
//      hc_repeat 纯广播写（全量覆盖，非 RMW）。
// 实参序（ABI 改后 launch 实参序 = 本文件签名序，shim 按 launch 序直传）：
//   k_hc_norm_scalar     (h, w, hc, D, eps, hn)          —— 无 ABI 改动
//   k_hc_down_act_scalar (t, total, inv_hc)              —— 无 ABI 改动
//   k_hc_mix_scalar      (u, hn, hc, D, x, N)            —— N = ABI 尾参（index 5）
//   k_hc_inject_scalar   (h, y, raw, hc, D, N)           —— N = ABI 尾参（index 5）
//   k_hc_repeat_scalar   (x, hc, D, h, N)                —— N = ABI 尾参（index 4）
// RMW/输出参注记（rb_mask 面，strata_cl_dispatch.hpp:228-262/:496-553 先例）：
//   置位 bit = 输出/RMW 参 → 回读 + F1 写同步跳 host→dev 写。前提 = launch 前 cl_mem == host
//   （层内读/写同缓冲的 CL 注册核先行经写同步/回读面汇流；host 侧 replay 写者亦经写同步面汇流——
//   与 moe_merge_kernel（rb_mask=1<<6）/ moe_merge_inject（1<<8）/ hc 族 index 26-30 先例同一假设类）。
//   若真机出现 RMW 缓冲陈旧态 → 回退 rb_mask=0（全参写同步，恒正确，既有默认面）。
// 数值注记：
//   1. float 面单精度；expf → exp（OpenCL 核心，float 入 float 出）。
//   2. 64 位偏移一律 size_t（Adreno tier-3 拒 long long/uint64_t 类型名）。
//   3. 求和序：hc_mix = c 升序串行（与原核同序）；hc_inject/hc_repeat = t 外层、c 内层升序（与原核同序，
//      t 维原核为跨 block 独立、本核串行等价）；hc_norm 归约序异 ~1e-6 内（头注几何 1）。
// 可移植性：OpenCL C 1.2 核心面（exp/rsqrt/barrier/__local；无 fp16/subgroup 扩展依赖）。
//   host NVIDIA（GB10 ICD）与 K90/K40 Adreno 同编同跑。
// ============================================================================

kernel void k_hc_norm_scalar(global const float* h, global const float* w, int hc, int D, float eps,
                             global float* hn) {
    __local float red[256];   // 外层作用域（lesson-2）；尺寸 256 = launch block 钉死面（头注几何 1）
    const int t = (int)get_group_id(0);          // 每 workgroup = 一 token（global=N*256、local=256 → N 组）
    const int lid = (int)get_local_id(0);
    const int lsize = (int)get_local_size(0);
    for (int c = 0; c < hc; ++c) {
        const size_t base = ((size_t)t * (size_t)hc + (size_t)c) * (size_t)D;   // 原核 (blockIdx.x*hc+blockIdx.y)*D
        const size_t wb = (size_t)c * (size_t)D;                                 // 原核 blockIdx.y*D
        // 组 RMS 部分和：跨步 d = lid..D-1 步长 lsize（原核 256 线程跨步块同构）
        float ss = 0.0f;
        for (int d = lid; d < D; d += lsize) { const float v = h[base + d]; ss += v * v; }
        red[lid] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);   // red 全写后读
        float s = 0.0f;                 // 每 item 串行升序全量读 → 全 item 同序同值（原核 = shfl 蝶形 + 定序 warp 和，序异 ~1e-6 内）
        for (int i = 0; i < 256; ++i) s += red[i];
        barrier(CLK_LOCAL_MEM_FENCE);   // 全 item 读完 red 才允许下一 c 迭代重写 red[lid]（lesson-1 RMW 面）
        const float r = rsqrt(s / (float)D + eps);
        for (int d = lid; d < D; d += lsize) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
    }
}

kernel void k_hc_down_act_scalar(global float* t, int total, float inv_hc) {
    const size_t i = get_global_id(0);   // 每元素恰 1 活跃 work-item（i ≥ total 即 no-op；global ≥ total）
    if ((int)i >= total) return;
    const float v = t[i] * inv_hc;
    t[i] = v / (1.0f + exp(-v));         // siluf_（RMW：1 item/元素，无跨 item 竞争）
}

kernel void k_hc_mix_scalar(global const float* u, global const float* hn, int hc, int D,
                            global float* x, int N) {
    if (N <= 0) return;
    const size_t d = get_global_id(0);   // 每输出列恰 1 活跃 work-item（d ≥ D 即 no-op）
    if ((int)d >= D) return;
    for (int t = 0; t < N; ++t) {        // token 维串行（gridDim.y 经 ABI 尾参 N 还原，头注几何 3）
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {   // c 升序串行（与原核同序）
            const size_t at = ((size_t)t * (size_t)hc + (size_t)c) * (size_t)D + d;
            s += (1.0f / (1.0f + exp(-u[at]))) * hn[at];
        }
        x[(size_t)t * (size_t)D + d] = s / (float)hc;
    }
}

kernel void k_hc_inject_scalar(global float* h, global const float* y, global const float* raw,
                               int hc, int D, int N) {
    if (N <= 0) return;
    const size_t d = get_global_id(0);   // 每列恰 1 活跃 work-item（d ≥ D 即 no-op）
    if ((int)d >= D) return;
    for (int t = 0; t < N; ++t) {        // token 维串行（ABI 尾参 N）
        const float yv = y[(size_t)t * (size_t)D + d];
        const global float* rawt = raw + (size_t)t * (size_t)hc;
        float* ht = h + (size_t)t * (size_t)hc * (size_t)D;
        for (int c = 0; c < hc; ++c) {   // c 升序（与原核同序）；RMW：元素 (t,c,d) 恰 1 item 写 → 无竞争
            const float wgt = 2.0f * (1.0f / (1.0f + exp(-(rawt[c] / (float)hc))));
            ht[(size_t)c * (size_t)D + d] += yv * wgt;
        }
    }
}

kernel void k_hc_repeat_scalar(global const float* x, int hc, int D, global float* h, int N) {
    if (N <= 0) return;
    const size_t d = get_global_id(0);   // 每列恰 1 活跃 work-item（d ≥ D 即 no-op）
    if ((int)d >= D) return;
    for (int t = 0; t < N; ++t) {        // token 维串行（ABI 尾参 N）
        const float v = x[(size_t)t * (size_t)D + d];
        float* ht = h + (size_t)t * (size_t)hc * (size_t)D;
        for (int c = 0; c < hc; ++c)     // 广播全量覆盖（非 RMW；与原核同序）
            ht[(size_t)c * (size_t)D + d] = v;
    }
}