// q4_norm_rope_scalar.cl — norm_rope_kernel（native_rope.cu）的可移植标量变体（1 work-item 1 行）。
// ============================================================================
// 转写来源（CUDA 原核）：
//   kernel 体   = src/kernels/cuda/native_rope.cu:70-130（template <bool TAB> norm_rope_kernel；
//     发射 native_qsa_rms_norm_rope :240/:244 <<<rows, 256>>>，发射名 "norm_rope_kernel"）。
//   助手        = mrope_pos（include/strata/kernels/mrope.hpp:51：tab ? tab[pos*3+pair%3] : pos）、
//     rope_tab_cs（mrope.hpp:56）、yarn::scaled_angle/ramp（include/strata/kernels/rope_yarn_math.hpp:60-82）。
// 坏核根因（replay）：2 处 warp shfl xor 树（:90-91 行内 partial、:96-98 跨 warp sums）+
//   shared sums[32] + syncthreads（:88/:94）；identity shfl 下 mean(x^2) 只剩 lane0/warp0 值
//   → RMS scale 坏 → 全行坏（×42 no_reg）。
// 语义：RMS 归一（scale = rsqrt(mean(x^2)+eps)）+ rotary（前 n_rot/2 对旋转，其余直通）：
//   a = (scale*x[pair])*gamma[pair]、b = (scale*x[pair+half])*gamma[pair+half]；
//   out[pair] = fma(a, c, -(b*s))、out[pair+half] = fma(a, s, b*c)（:122/:127 非 HIP 面）。
//   角度：TAB 面（rt.cos != 0 且 0 ≤ p < rt.max_pos）取表 cos/sin[p*32+pair]；否则
//   theta_extrap = p * pow(theta_scale, pair)，yarn scaled_angle（:62-63/:112-114）。
//   模板 <true>/<false> 的运行时等价 = rt.cos 是否非空（host 仅在 rope_table_for 非空时发
//   <true>，native_rope.cu:215/:239）→ 本核运行时判 rt.cos != 0，两实例化同核覆盖。
// 几何映射：launch <<<rows, 256>>> → dispatch global = rows*256、local = 256。行号无参数面
//   （原核靠 grid 恰好 = rows）→ 本核 row = gid >> 8、(gid & 255) != 0 即 no-op：每行恰 1
//   活跃 work-item，行内串行全列（n_cols ≤ 256）。**注册须 bx=0**（用 launch block=256；
//   r.bx 改值会破坏 >>8 映射）。
// 原地安全：调用面存在 x==out（verify.cpp:2682 data,data）——本核 sum 先全读，pair 循环
//   逐对先读后写同一下标、直通段逐列先读后写，无跨下标后读 → 原地逐行序安全。
// 数值注记：native_rope.cu 在 Q4_MIXER_FASTMATH 名单（device 面 powf/cosf/sinf 为 fast 近似），
//   replay/oracle 面为精确 libm；本核 pow/cos/sin/log 为 ICD 精确面，与 oracle 同面（差 ~1e-7）。
// 名称冲突注记：dflash2.cu:167 亦有发射名 "norm_rope_kernel"（9 参 vs 本核 16 参）→ 该发射
//   clSetKernelArg 越界 → dispatch false → 落 replay（零回归；见回报）。
// 可移植性：OpenCL C 1.2 核心（结构体 kernel 参数 = 按值 24B，与 CUDA RopeTab{ptr,ptr,int}
//   自然布局同构；shim cl_set_arg 按 sizeof(RopeTab) 字节拷贝面）。
// ============================================================================

typedef struct {
    global const float* cos;
    global const float* sin;
    int max_pos;
} k_rope_tab_ocl;

kernel void k_norm_rope_scalar(global const float* x, int in_stride,
                               global const float* gamma, global float* out,
                               int n_cols, int n_rot, float epsilon, float theta_scale,
                               float freq_scale, float corr_low, float corr_high,
                               float ext_factor, float mscale,
                               global const int* positions, global const int* mtab,
                               k_rope_tab_ocl rt) {
    const size_t gid = get_global_id(0);
    const size_t row = gid >> 8;                     // launch block = 256（文件头注）
    if ((gid & 255u) != 0u) return;                  // 每行恰 1 活跃 work-item

    const float* in_row = x + row * (size_t)in_stride;
    float* out_row = out + row * (size_t)n_cols;

    // RMS：sum = Σ x^2（原核 :81-98 为 per-thread partial + 2 级 warp 树；本核串行，差 ~1e-7）
    float sum = 0.0f;
    for (int col = 0; col < n_cols; ++col) {
        const float xv = in_row[col];
        sum += xv * xv;
    }
    const float mean = sum / (float)n_cols;          // :99
    const float scale = rsqrt(mean + epsilon);       // :100（rsqrtf）

    const int half_rot = n_rot / 2;
    for (int pair = 0; pair < half_rot; ++pair) {
        const float a = (scale * in_row[pair]) * gamma[pair];                       // :105
        const float b = (scale * in_row[pair + half_rot]) * gamma[pair + half_rot]; // :106
        // mrope_pos（mrope.hpp:51）
        int p = positions[row];
        if (mtab != 0) p = mtab[(size_t)positions[row] * 3 + pair % 3];
        float c, s;
        int used = 0;
        if (rt.cos != 0 && p >= 0 && p < rt.max_pos) {   // rope_tab_cs（mrope.hpp:56-60）
            c = rt.cos[(size_t)p * 32 + pair];
            s = rt.sin[(size_t)p * 32 + pair];
            used = 1;
        }
        if (!used) {                                       // :112-114 计算面
            // 角度 = p * theta_scale^pair。原核 = float powf（:113）。原用 double pow 单次舍入到 float
            // 去 ICD-pow vs libm-powf ulp 分歧（clacc 探针 2026-12-13），但 Adreno embedded profile 缺/限
            // FP64 → double pow 编译失败（prog_fail 主根因）。改 float 核心名面：theta_scale^pair =
            // exp2(pair*log2(theta_scale))——核心表无 f 后缀内建（exp2f/log2f 在 ICD implicit-decl 失败，
            // cl_probe_fsfx.cpp 实证 status=-2）；数学等价差 ~1e-4 rad。host 表路（rt.cos）oracle 精确面。
            const float theta_extrap = (float)p * exp2((float)pair * log2(theta_scale));
            // yarn::scaled_angle（rope_yarn_math.hpp:70-82）
            const float theta_interp = freq_scale * theta_extrap;
            float theta = theta_interp;
            float mag = mscale;
            if (ext_factor != 0.0f) {
                const float span = corr_high - corr_low;
                const float denom = span > 0.001f ? span : 0.001f;                 // ramp :60-66
                float yy = ((float)pair - corr_low) / denom;
                yy = yy < 0.0f ? 0.0f : (yy > 1.0f ? 1.0f : yy);
                const float mix = (1.0f - yy) * ext_factor;
                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                mag = mag * (1.0f + 0.1f * log(1.0f / freq_scale));
            }
            c = cos(theta) * mag;                          // :80（cosf）
            s = sin(theta) * mag;                          // :81（sinf）
        }
        const float bs = b * s;                            // :116
        const float bc = b * c;                            // :117
        out_row[pair] = mad(a, c, -bs);                    // :122 fmaf(a, c, -bs)
        out_row[pair + half_rot] = mad(a, s, bc);          // :127 fmaf(a, s, bc)
    }
    for (int col = n_rot; col < n_cols; ++col) {           // :101-102 直通段
        out_row[col] = (scale * in_row[col]) * gamma[col];
    }
}