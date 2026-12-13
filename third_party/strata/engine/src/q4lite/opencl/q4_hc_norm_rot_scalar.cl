// q4_hc_norm_rot_scalar.cl — agent-51 次级缺陷 ③（2026-12-13，§4.2-3）：decode 融合 hc 读第一核的可移植标量变体。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/q4lite/q4_hc.cu:33-64（k_hc_norm_rot，grid (hc,N) × block 256，warp/shfl + __shared__ tile 版）
//   发射点      = src/q4lite/q4_hc.cu:884/:942/:1726/:1956/:2287/:2335（dim3(hc, N) × 256；本批给核尾加 int ntok
//                 把 grid.y 的 token 数带进 launch 实参——shim 1D 广播 cl_gx(dim3(hc,N)) 只送 .x=hc，gy=N 在
//                 CL 腿不可恢复，故 ntok 是 .cl 腿唯一的 token 维来源）
//   语义        = 每组（group = token×hc 分支）：hn = RMSNorm(h)·(1+w)（组内 D=2048 全量），
//                 rot = FWHT-128(hn 的每个 128 切片)·kNorm128（每 128 块独立蝶形，同 q4_fwht128_scalar.cl）。
//   FWHT 参照   = q4_fwht128_scalar.cl（逐字镜像 CPU oracle q4_moe_cpu.cpp:213-226；kNorm128=0.08838834764831845f）
//                 ≡ dk::fwht128_warp（ling32_dev.cuh:38-55：stage 1,2 lane 内 + 4..64 跨 lane + 末乘 kNorm128
//                 的完整 FWHT-128）。
// 语义等价说明：
//   原核 RMS 归约 = 线程跨步部分和 → warp shfl 蝶形 → 8 warp 部分和定序相加；本变体 = D 长串行求和。
//   数学同值、FP 求和序异（~1e-6 内，同 k_s8f_scalar.cl 先例）。rsqrt：OpenCL rsqrt vs CUDA rsqrtf 皆近似指令。
//   hn 回读做 FWHT 输入 = 原核 tile[] 同值（float 直存直读无精度损失）。
// 几何（shim 1D 折叠）：launch grid=hc、block=256 → global[0]=hc*256、local[0]=256。总组数 = hc*ntok；
//   ntok ≤ 256 时 global 恰覆盖、每 work-item 一组；ntok > 256（prefill 大块）时按 get_global_size(0) 跨步
//   多轮，全覆盖无空洞。gid ≥ hc*ntok 的多余 work-item no-op。
// 可移植性：OpenCL C 1.2 核心（无扩展依赖）——host NVIDIA（GB10 ICD）与 K90/K40 Adreno 同编同跑。
// 纪律：CL 类型单源 = OpenCL-Headers <CL/cl.h>；本文件是纯 kernel 源，不含 host 面。
// ============================================================================

kernel void k_hc_norm_rot_scalar(global const float* h, global const float* w, int hc, int D, float eps,
                                 global float* hn, global float* rot, int ntok) {
    const int total = hc * ntok;
    const int stride = (int)get_global_size(0);
    for (int g = (int)get_global_id(0); g < total; g += stride) {
        const size_t base = (size_t)g * (size_t)D;          // 原核 base = (blockIdx.y*hc + blockIdx.x)*D ≡ g*D
        const size_t wb = (size_t)(g % hc) * (size_t)D;     // 原核 wb = blockIdx.x*D
        // 组 RMS：ss = Σ v²（串行全量；原核 = 跨步部分和 + shfl 蝶形 + 定序 warp 和，数学同值）
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) { const float v = h[base + d]; ss += v * v; }
        const float r = rsqrt(ss / (float)D + eps);
        for (int d = 0; d < D; ++d) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
        // 每 128 切片一个 FWHT-128（原核 tile 路径；蝶形序逐字同 q4_fwht128_scalar.cl / CPU oracle）
        const float kNorm = 0.08838834764831845f;   // kNorm128, q4_codec.hpp:40
        for (int sl = 0; sl < D / 128; ++sl) {
            const size_t sb = base + (size_t)sl * 128;
            float v[128];
            for (int i = 0; i < 128; ++i) v[i] = hn[sb + i];
            for (int hh = 1; hh < 128; hh <<= 1) {
                for (int i = 0; i < 128; i += 2 * hh) {
                    for (int j = i; j < i + hh; ++j) {
                        const float a = v[j];
                        const float c = v[j + hh];
                        v[j] = a + c;
                        v[j + hh] = a - c;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) rot[sb + i] = v[i] * kNorm;
        }
    }
}