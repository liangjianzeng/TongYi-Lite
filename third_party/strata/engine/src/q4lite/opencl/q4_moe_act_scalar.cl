// q4_moe_act_scalar.cl — WP2.3 F1 codec 族：MoE routed-expert 激活（expert_act / k_act）的标量转写。
// ============================================================================
// 转写来源（CUDA/CPU 原核，逐字镜像）：
//   kernel 体   = src/q4lite/q4_moe.cu:361-378（k_act：p=blockIdx.x、sxd=(half*)slab、g=gu+p*2I、
//                v[i]=q4_swiglu(g[e],g[I+e],lim,post_silu)/__half2float(sxd[e])、dk::fwht128_warp、Q8/float store）
//   CPU oracle  = src/q4lite/q4_moe_cpu.cpp:242-248（expert_act：act[i]=swiglu(gu[i],gu[I+i],lim,post_silu)/half_to_float(S_xd[i])、fwht128）
//                 + :213-226（fwht128：128 点蝶形 + kNorm128 缩放）
//   助手        = src/q4lite/q4_codec.hpp:44-74（q4_expf Cephes ~1ulp / q4_silu / q4_swiglu 含 lim/post_silu 分支）
//   格式        = slab 头 fp16[I] = S_xd（gu/dn 核 wbase 跳过它）；kNorm128 = 0.08838834764831845f
// 几何（scout-pairtab §4 注记）：1 work-item = (p, 128-块)，global = P*(I/128)；p=id/(I/128)、b=id%(I/128)。
//   每 work-item 串行处理一个 128-块：swiglu/S_xd（128 点）→ FWHT-128 蝶形（串行，镜像 fwht128:217-223）→ kNorm128 缩放 store。
// 语义保真：
//   1. swiglu(g,u,lim,post_silu)：lim>0 选 Ling 钳制形（post_silu ? min(silu(g),lim) : silu(min(g,lim))）× max(-lim,min(u,lim))；
//      lim<=0 = silu(g)*u。逐字镜像 q4_codec.hpp:68-74。fminf/fmaxf → OpenCL 核心 fmin/fmax。
//   2. q4_expf：Cephes 系数 + floor + 位型 scale；CUDA union{u;f} → OpenCL as_float。逐字镜像 :44-65。
//      floorf → OpenCL 核心 floor。
//   3. /S_xd[e]：除零面 = id=0 退化链已知点（sxd=0→inf/NaN，q4_moe.cu:373）；镜像 CPU oracle 原样保留。
//   4. FWHT-128：128 点蝶形（h=1..64、i+=2h、j=i..i+h、v[j]=a+c/v[j+h]=a-c）+ kNorm128。逐字镜像 fwht128:217-224。
// 可移植性：OpenCL C 1.2 核心（floor/fmin/fmax/as_float/fma 内建；fp16 S_xd 位操作读）。
//   private 数组 v[128]（per-work-item 私有内存）。helper 暂与 gu/dn 核复制（后续抽公共头）。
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

// q4_expf：Cephes expf（~1 ulp），镜像 q4_codec.hpp:44-65。CUDA union → OpenCL as_float；floorf → floor。
static inline float q4_expf(float x) {
    if (!(x == x)) return x;                                        // NaN 透传
    if (x > 88.7228f) return as_float(0x7F800000u);                 // +inf（位型 0x7F800000）
    if (x < -87.3365f) return 0.0f;
    const float z = fma(x, 1.44269504088896341f, 0.5f);
    float n = floor(z);
    float r = fma(-n, 0.693359375f, x);
    r = fma(-n, -2.12194440e-4f, r);
    float y = 1.9875691500E-4f;
    y = fma(y, r, 1.3981999507E-3f);
    y = fma(y, r, 8.3334519073E-3f);
    y = fma(y, r, 4.1665795894E-2f);
    y = fma(y, r, 1.6666665459E-1f);
    y = fma(y, r, 5.0000001201E-1f);
    const float rr = r * r;
    y = fma(y, rr, r);
    y = y + 1.0f;
    const int ni = (int)n;
    return y * as_float(((uint)(ni + 127)) << 23);                  // 位型 scale 2^n
}

// q4_silu：镜像 q4_codec.hpp:66。
static inline float q4_silu(float x) { return x / (1.0f + q4_expf(-x)); }

// q4_swiglu：镜像 q4_codec.hpp:68-74（lim>0 选 Ling 钳制形）。fminf/fmaxf → fmin/fmax。
static inline float q4_swiglu(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? fmin(q4_silu(g), lim) : q4_silu(fmin(g, lim));
        return gg * fmax(-lim, fmin(u, lim));
    }
    return q4_silu(g) * u;
}

// q4_pair_slab：从 pair_tab 表项解析 slab 基址。NULL = null/invalid → 调用侧 return。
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

// MoE routed-expert 激活（k_act）。1 work-item = (p, 128-块)；global = P*(I/128)。
//   gu = [P, 2I]（gate/up GEMV 输出）；act = [P, I]（输出）；lim/post_silu = swiglu 钳制参数；
//   P = pair 数；I = expert 中间维（512）。S_xd = slab 头 fp16[I]（pair_tab 解析）。
kernel void k_moe_act_scalar(global const uchar* pool,
                             global const uchar* hostblk,
                             global const uchar* ring,
                             global const uint* pair_tab,
                             global const float* gu,
                             global float* act,
                             float lim, int post_silu,
                             int P, int I) {
    const int nblk = I >> 7;                        // I/128
    const int id = get_global_id(0);
    const int p = id / nblk;
    const int b = id % nblk;
    if (p >= P) return;
    const global uint* ent = pair_tab + (size_t)p * 8u;
    const global uchar* slab = q4_pair_slab(ent, pool, hostblk, ring);
    if (slab == NULL) return;                       // tiering null 语义
    const global ushort* sxd = (const global ushort*)slab;   // slab 头 fp16[I] = S_xd
    const global float* g = gu + (size_t)p * 2 * I;
    float v[128];
    for (int i = 0; i < 128; ++i) {
        const int e = b * 128 + i;
        // swiglu(g[e], g[I+e]) / S_xd[e]（除零面 = id=0 退化链已知点，镜像 oracle 原样保留）
        v[i] = q4_swiglu(g[e], g[I + e], lim, post_silu) / q4_f16_to_f32(sxd[e]);
    }
    // FWHT-128 蝶形（镜像 q4_moe_cpu.cpp:217-223）
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], c = v[j + h];
                v[j] = a + c;
                v[j + h] = a - c;
            }
    // kNorm128 缩放 + store（镜像 fwht128:224）
    for (int i = 0; i < 128; ++i)
        act[(size_t)p * I + b * 128 + i] = v[i] * 0.08838834764831845f;
}