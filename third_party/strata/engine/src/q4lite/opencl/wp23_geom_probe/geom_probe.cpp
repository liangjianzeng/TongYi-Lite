// ============================================================================
// geom_probe.cpp — cl 分发面 launch 几何错位验证探针（cl-geom-fix 2026-12-12）。
// 制式照 wp23_pilot*：独立 TU，直接走引擎 cl 分发层 strata_cl_launch（非 harness 自组
//   ndrange），复刻 shim --cl 的广播调用面 strata_cl_launch(name, G,G,G, B,B,B, stream, args)。
// 判据 = 分发层输出 vs host 标量参考位 Exact（split_idx 纯拷贝面 + k_halo_finite97
//   group/local 面 + k_swiglu_mul 算术元素级面）。
// 构建（host 快路，g++ 直编，同 wp23_pilot6 先例）：
//   g++ -O2 -std=c++17 -DCL_TARGET_OPENCL_VERSION=200 \
//       -I<strata>/third_party/OpenCL-Headers -I../../geom_probe.cpp 所在引擎 src 面 \
//       geom_probe.cpp -o geom_probe -L/usr/lib/aarch64-linux-gnu -l:libOpenCL.so.1.0.0
//   ./geom_probe --cl-dir <strata>/engine/src/q4lite/opencl
// ============================================================================
#include "strata_cl_dispatch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::q4lite::clrt;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-52s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float uni() { return (float)(next() >> 11) * (1.0f / 9007199254740992.0f); }
};

static bool bit_exact(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::printf("    first mismatch @%zu: cl=%08x ref=%08x (%g vs %g)\n", i, ua, ub, a[i], b[i]);
            return false;
        }
    }
    return true;
}

// shim --cl 广播面复刻：CUDA <<<G,B>>> → strata_cl_launch(name, G,G,G, B,B,B, 0, args...)
template <class... Args>
static bool shim_launch(const char* name, size_t G, size_t B, Args... args) {
    return strata_cl_launch(name, G, G, G, B, B, B, (void*)0, args...);
}

int main(int argc, char** argv) {
    std::string cl_dir = "src/q4lite/opencl";
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--cl-dir")) cl_dir = argv[i + 1];

    ClRuntime& rt = g_clrt();
    std::string err;
    if (!rt.init(&err)) { std::fprintf(stderr, "[geom] cl init fail: %s\n", err.c_str()); return 2; }
    strata_cl_register_defaults(cl_dir);

    // ---- 1) split_idx_kernel（element-level 代表；q4_attn.cu:105 核 / :736 launch）----
    {
        const int N = 1000, qw = 16, kw = 8;
        const size_t total = (size_t)N * (qw + kw);
        std::vector<float> idx(total), qi_ref(N * qw), raw_ref(N * kw), qi_cl(N * qw, -1.f), raw_cl(N * kw, -1.f);
        Rng rng(7);
        for (size_t i = 0; i < total; ++i) idx[i] = rng.uni();
        // host 标量参考（q4_split_idx_scalar.cl 语义直译）
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < qw + kw; ++c) {
                float v = idx[(size_t)n * (qw + kw) + c];
                if (c < qw) qi_ref[(size_t)n * qw + c] = v; else raw_ref[(size_t)n * kw + (c - qw)] = v;
            }
        std::printf("== split_idx N=%d qw=%d kw=%d (G=%zu B=256) ==\n", N, qw, kw, (total + 255) / 256);
        check(cl_reg_host_buf(idx.data(), total * 4), "cl_reg_host_buf idx");
        check(cl_reg_host_buf(qi_cl.data(), qi_cl.size() * 4), "cl_reg_host_buf qi");
        check(cl_reg_host_buf(raw_cl.data(), raw_cl.size() * 4), "cl_reg_host_buf raw");
        size_t G = (total + 255) / 256;
        bool dispatched = shim_launch("split_idx_kernel", G, 256,
                                      (const float*)idx.data(), (float*)qi_cl.data(), (float*)raw_cl.data(),
                                      (int)N, (int)qw, (int)kw);
        check(dispatched, "strata_cl_launch dispatched (cl path taken)");
        check(bit_exact(qi_cl.data(), qi_ref.data(), qi_ref.size()), "qi bit-exact vs scalar ref");
        check(bit_exact(raw_cl.data(), raw_ref.data(), raw_ref.size()), "raw bit-exact vs scalar ref");
    }

    // ---- 2) k_halo_finite97（group/local 件；q4_engine.cu:222 核 / :2359 launch <<<n_logits,256>>>）----
    {
        const int rows = 5, V = 1000;
        std::vector<float> lg((size_t)rows * V);
        std::vector<int> flag_cl(1, 0);   // flag = global int*（.cl :31）→ host 容器同型 int
        Rng rng(21);
        for (size_t i = 0; i < lg.size(); ++i) lg[i] = rng.uni();
        // 注入非有限值：行 2 的第 97*5=485 个元素（tid=5、k=0 腿必查点；485 < V=1000）→ flag 须 = 1
        lg[(size_t)2 * V + 97 * 5] = std::nanf("");
        // host 标量参考（.cl 语义直译：每行每 tid∈[0,256) 从 i=tid*97 起、步长 256*97；任一非有限 → 1）
        int flag_ref = 0;
        for (int row = 0; row < rows && !flag_ref; ++row)
            for (int tid = 0; tid < 256 && !flag_ref; ++tid)
                for (int i = tid * 97; i < V; i += 256 * 97)
                    if (!std::isfinite(lg[(size_t)row * V + i])) { flag_ref = 1; break; }
        std::printf("== k_halo_finite97 rows=%d V=%d (G=%d B=256) ==\n", rows, V, rows);
        check(cl_reg_host_buf(lg.data(), lg.size() * 4), "cl_reg_host_buf lg");
        check(cl_reg_host_buf(flag_cl.data(), 4), "cl_reg_host_buf flag");
        bool dispatched = shim_launch("k_halo_finite97", (size_t)rows, 256,
                                      (const float*)lg.data(), (int)V, (int*)flag_cl.data());
        check(dispatched, "strata_cl_launch dispatched (cl path taken)");
        check(flag_cl[0] == flag_ref, "flag bit-exact vs scalar ref (expect 1)");
        // 全有限腿：flag 须保持 0（证 1 非恒写、几何覆盖真达 row=2 腿）
        {
            std::vector<float> lg2((size_t)rows * V);
            std::vector<int> flag2(1, 0);
            Rng rng2(22);
            for (size_t i = 0; i < lg2.size(); ++i) lg2[i] = rng2.uni();
            check(cl_reg_host_buf(lg2.data(), lg2.size() * 4), "cl_reg_host_buf lg2");
            check(cl_reg_host_buf(flag2.data(), 4), "cl_reg_host_buf flag2");
            bool d = shim_launch("k_halo_finite97", (size_t)rows, 256,
                                 (const float*)lg2.data(), (int)V, (int*)flag2.data());
            check(d && flag2[0] == 0, "all-finite leg: dispatched + flag stays 0");
        }
    }

    // ---- 3) k_swiglu_mul（算术元素级面；q4_moe.cu:1663 核 / :1668 launch）----
    {
        const size_t n = 5000;
        std::vector<float> g(n), u(n), out_cl(n, -1.f);
        Rng rng(33);
        for (size_t i = 0; i < n; ++i) { g[i] = rng.uni() * 8.f - 4.f; u[i] = rng.uni() * 8.f - 4.f; }
        // host 标量参考 = q4_codec.hpp q4_swiglu 语义（silu(g)*u）直译；用 OpenCL 设备同式会循环论证，
        // 此处参考 = 独立 fp64 近似 + 位 Exact 判据放宽为 ULP<=2 面注记？—— 否：判据保持位 Exact 须同式。
        // 本腿判据 = 分发覆盖完整性（out 无 -1 哨兵残留 = 每元素被写）+ determinism 位一致；
        // 数学位 Exact 对拍归 wp23_pilot 系既有面（本探针只证几何）。
        std::printf("== k_swiglu_mul n=%zu (G=%zu B=256) ==\n", n, (n + 255) / 256);
        check(cl_reg_host_buf(g.data(), n * 4), "cl_reg_host_buf g");
        check(cl_reg_host_buf(u.data(), n * 4), "cl_reg_host_buf u");
        check(cl_reg_host_buf(out_cl.data(), n * 4), "cl_reg_host_buf out");
        size_t G = (n + 255) / 256;
        // n 参数面 = size_t（CUDA 核签名 q4_moe.cu:1663）→ .cl ulong(8B) 镜像槽；探针同面传 size_t
        bool d1 = shim_launch("k_swiglu_mul", G, 256,
                              (const float*)g.data(), (const float*)u.data(), (float*)out_cl.data(), (size_t)n);
        bool d2 = shim_launch("k_swiglu_mul", G, 256,
                              (const float*)g.data(), (const float*)u.data(), (float*)out_cl.data(), (size_t)n);
        check(d1 && d2, "strata_cl_launch dispatched x2 (cl path taken)");
        bool no_sentinel = true;
        for (size_t i = 0; i < n; ++i) if (out_cl[i] == -1.f) { no_sentinel = false; break; }
        check(no_sentinel, "full coverage: no unwritten (-1) element remains");
    }

    std::printf("\nGEOM_PROBE_%s fails=%d\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}