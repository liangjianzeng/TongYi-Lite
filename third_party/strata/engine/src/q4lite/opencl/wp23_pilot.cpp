// wp23_pilot.cpp — WP2.3 F1 试点：第一个真 OpenCL kernel（fwht128）的 host glue + parity 对拍 harness。
// ============================================================================
// 范围（任务书 WP2.3，刻意小）：
//   - 只服务试点 kernel 族：q4_fwht128_scalar.cl / q4_fwht128_shfl.cl（同目录）；不接全引擎。
//   - CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1 :156-158；与 opencl_compat 骨架同一解析源）。
//   - 设备侧链接面 = third_party/opencl-stub（审计 S26 :56「直接复用」；host 档运行需
//     TONGYILITE_LIBOPENCL 指向 ICD loader，见同目录 README.md）。
//   - CPU oracle = 现有 q4_moe CPU 实现 strata::q4lite::cpu::fwht128（q4_moe_cpu.cpp:213-226，
//     契约 q4_moe_cpu.hpp:42）——本 TU 只调用不复制。
// 判据（容差登记 = docs/WP2.3_F1试点_20261212.md §4，风格照 probes/parity/HOST_TEST_MATRIX.md §4.1）：
//   主判据 = 位 Exact（操作序列等价论证：每元素每 stage 恰一次 fp32 add/sub + 末乘 kNorm128，
//   无 fma/重排/超越函数）；不成立 → FAIL + 全分布报告（bit-diff 占比/ULP 分布/NaN-inf 分类），
//   阈值待基线实测后按 §4.1 流程裁决，本 harness 不擅自造阈值。
//   NaN==NaN 显式通过（payload 可异）——HOST_TEST_MATRIX.md §4.1 NaN 修复先例同规。
// 退出码：0 = 所有可跑变体过判据；1 = parity 失败；2 = 基础设施失败（无设备/构建失败/参数错）。
// ============================================================================
#include <CL/cl.h>

#include "q4_moe_cpu.hpp"   // CPU oracle: strata::q4lite::cpu::fwht128（q4_moe_cpu.hpp:42）

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- splitmix64 PRNG（确定性数据源）
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // uniform [-1, 1)
    float uni() { return (float)((double)(next() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }
};

// ---------------------------------------------------------------- float 位级工具
inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline bool is_nan_f(float f) { return std::isnan(f); }
inline bool is_inf_f(float f) { return std::isinf(f); }

// 单调 ULP 距离（仅有限值；±0 归一为 +0 后按位键差）。NaN/inf 分类先行，不进此函数。
inline uint64_t ulp_dist(float a, float b) {
    uint32_t ua = fbits(a), ub = fbits(b);
    if ((ua & 0x7FFFFFFFu) == 0) ua = 0;   // -0 → +0 归一
    if ((ub & 0x7FFFFFFFu) == 0) ub = 0;
    auto key = [](uint32_t u) -> int64_t {
        if (u & 0x80000000u) return -(int64_t)(u & 0x7FFFFFFFu);      // 负数：|m| 越大键越小
        return (int64_t)(u & 0x7FFFFFFFu) + (int64_t)0x80000000u;     // 正数/零
    };
    const int64_t ka = key(ua), kb = key(ub);
    return ka > kb ? (uint64_t)(ka - kb) : (uint64_t)(kb - ka);
}

// 单元素匹配分类：0 = 位一致（含 inf 同符号）；1 = NaN-vs-NaN（payload 可异，显式通过）；2 = 失配
inline int elem_match(float o, float e) {
    if (is_nan_f(o) || is_nan_f(e)) {
        return (is_nan_f(o) && is_nan_f(e)) ? 1 : 2;
    }
    if (is_inf_f(o) || is_inf_f(e)) return (is_inf_f(o) && is_inf_f(e) && fbits(o) == fbits(e)) ? 0 : 2;
    return fbits(o) == fbits(e) ? 0 : 2;
}

// ---------------------------------------------------------------- 测试数据（行分类确定 + PRNG 种子确定）
// 行类（row % 8）：0 全零 | 1 小尺度 1e-3 | 2 大尺度 1e3 | 3 跨尺度混合 | 4 全 +1e37（inf 生成）
//                  5 随机符号 ±1e37（inf/NaN 生成） | 6 显式 NaN/±inf 注入 | 7 ±0 注入
void fill_test_data(std::vector<float>& x, int M, int K, uint64_t seed) {
    Rng rng(seed);
    x.assign((size_t)M * K, 0.0f);
    const float BIG = 1e37f;
    for (int r = 0; r < M; ++r) {
        float* row = x.data() + (size_t)r * K;
        const int cls = r % 8;
        const float scale = cls == 1 ? 1e-3f : cls == 2 ? 1e3f : 1.0f;
        for (int i = 0; i < K; ++i) row[i] = rng.uni() * scale;
        switch (cls) {
            case 0:
                for (int i = 0; i < K; ++i) row[i] = 0.0f;
                break;
            case 3:
                for (int i = 0; i < K; ++i) row[i] = rng.uni() * (float)(1 << ((i >> 4) & 15)) * 1e-4f;
                break;
            case 4:
                for (int i = 0; i < K; ++i) row[i] = BIG;
                break;
            case 5:
                for (int i = 0; i < K; ++i) row[i] = (rng.next() & 1) ? BIG : -BIG;
                break;
            case 6: {
                for (int i = 0; i < K; ++i) row[i] = rng.uni();
                if (K > 0) row[0] = std::numeric_limits<float>::quiet_NaN();
                if (K > 1) row[1] = std::numeric_limits<float>::infinity();
                if (K > 64) row[64] = std::numeric_limits<float>::quiet_NaN();
                if (K > 65) row[65] = -std::numeric_limits<float>::infinity();
                if (K > 127) row[127] = std::numeric_limits<float>::quiet_NaN();
                break;
            }
            case 7:
                for (int i = 0; i < K; i += 7) row[i] = ((i / 7) & 1) ? 0.0f : -0.0f;
                break;
        }
    }
}

// ---------------------------------------------------------------- OpenCL 最小 glue（只服务试点 kernel）
struct ClCtx {
    cl_platform_id plat = nullptr;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    std::string plat_name, dev_name, dev_vendor, drv_ver, dev_ver;
};

bool cl_check(cl_int e, const char* what) {
    if (e == CL_SUCCESS) return true;
    std::fprintf(stderr, "[wp23] %s failed: cl_err=%d\n", what, (int)e);
    return false;
}

bool cl_pick_gpu(ClCtx& c) {
    cl_uint nplat = 0;
    if (!cl_check(clGetPlatformIDs(0, nullptr, &nplat), "clGetPlatformIDs(count)") || nplat == 0) {
        std::fprintf(stderr, "[wp23] no OpenCL platforms（stub 无后端？host 档需 TONGYILITE_LIBOPENCL 指 ICD loader，见 README.md）\n");
        return false;
    }
    std::vector<cl_platform_id> plats(nplat);
    clGetPlatformIDs(nplat, plats.data(), nullptr);
    for (cl_uint p = 0; p < nplat; ++p) {
        char buf[512] = {0};
        clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, sizeof(buf) - 1, buf, nullptr);
        c.plat_name = buf;
        cl_uint ndev = 0;
        clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev);
        if (ndev == 0) continue;
        std::vector<cl_device_id> devs(ndev);
        clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, ndev, devs.data(), nullptr);
        c.plat = plats[p];
        c.dev = devs[0];   // 第一块 GPU（host = NVIDIA GB10；K90 = Adreno 830；单设备档）
        break;
    }
    if (!c.dev) {
        std::fprintf(stderr, "[wp23] no GPU device on %zu platform(s)\n", plats.size());
        return false;
    }
    auto qstr = [&](cl_device_id d, cl_device_info info) {
        char buf[512] = {0};
        clGetDeviceInfo(d, info, sizeof(buf) - 1, buf, nullptr);
        return std::string(buf);
    };
    c.dev_name = qstr(c.dev, CL_DEVICE_NAME);
    c.dev_vendor = qstr(c.dev, CL_DEVICE_VENDOR);
    c.drv_ver = qstr(c.dev, CL_DRIVER_VERSION);
    c.dev_ver = qstr(c.dev, CL_DEVICE_VERSION);
    cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)c.plat, 0};
    cl_int e = 0;
    c.ctx = clCreateContext(props, 1, &c.dev, nullptr, nullptr, &e);
    if (!cl_check(e, "clCreateContext") || !c.ctx) return false;
    c.q = clCreateCommandQueue(c.ctx, c.dev, 0, &e);
    return cl_check(e, "clCreateCommandQueue") && c.q;
}

// build log 首行提取：截到第一个 \n 或 \0（Adreno 驱动 log 带 NUL 填充实测——K40 2026-12-12，
// printf %s 会被内嵌 NUL 截断，曾致阶梯摘要显示不全）。
inline std::string log_first_line(const std::string& lg) {
    const size_t nl = lg.find('\n');
    const size_t nn = lg.find('\0');
    size_t end = std::min(nl, nn);
    if (end == std::string::npos) end = lg.size();
    std::string first = lg.substr(0, end);
    first.resize(std::min<size_t>(first.size(), 160));
    return first;
}

// build 选项阶梯（照 probes/gpu/cl_probe.c:182-187 先例；Adreno 830 拒扩展名做 build 选项、
// 无 -cl-std 时驱动默认 CL 1.2——cl_probe.c:179-181 实测注）。成功回带命中选项；失败回带 log。
bool cl_build_program(ClCtx& c, const std::string& src, const char* tag, std::string& opt_out, std::string& log_out) {
    static const char* const TIERS[] = {"-cl-std=CL3.0", "-cl-std=CL2.0", "-cl-std=CL1.2"};
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program p = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, tag) || !p) return false;
    for (const char* opt : TIERS) {
        e = clBuildProgram(p, 1, &c.dev, opt, nullptr, nullptr);
        if (e == CL_SUCCESS) {
            opt_out = opt;
            clReleaseProgram(p);
            return true;
        }
    }
    size_t lsz = 0;
    clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
    log_out.assign(lsz ? lsz : 1, '\0');
    clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, log_out.size(), log_out.data(), &lsz);
    log_out.resize(lsz);
    clReleaseProgram(p);
    return false;
}

// shfl 变体的扩展 pragma 阶梯（K40 实测 2026-12-12：裸 sub_group_shuffle_xor 在 Adreno 650
// 编译器 E031.37.12.07 隐式声明错误——需扩展 pragma 激活；K90 扩展表 cl_khr_subgroup_shuffle +
// cl_qcom_subgroup_shuffle 皆 YES，probes/gpu/README.md:87-99）。每档 = pragma 前置源 + -cl-std 阶梯。
// 不支持的扩展 pragma 本身报错 → 该档失败落下一档；全败 = 驱动无 shuffle 面（如实报）。
bool cl_build_program_shfl(ClCtx& c, const std::string& src, std::string& opt_out, std::string& combo_out, std::string& src_out, std::string& log_out) {
    static const char* const PRAGMAS[] = {
        "",
        "#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable\n",
        "#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable\n",
        "#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable\n#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable\n",
    };
    static const char* const TIERS[] = {"-cl-std=CL3.0", "-cl-std=CL2.0", "-cl-std=CL1.2"};
    std::string summary;
    for (const char* pragma : PRAGMAS) {
        const std::string full = std::string(pragma) + src;
        const char* srcs[1] = {full.c_str()};
        cl_int e = 0;
        cl_program p = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
        if (e != CL_SUCCESS || !p) {
            if (!summary.empty()) summary += " | ";
            summary += std::string(pragma[0] ? pragma : "no-pragma") + ": create_err=" + std::to_string((int)e);
            continue;
        }
        std::string tier_logs;
        for (const char* opt : TIERS) {
            e = clBuildProgram(p, 1, &c.dev, opt, nullptr, nullptr);
            std::fprintf(stderr, "[wp23][shfl-ladder] pragma=%.40s opt=%s build_err=%d\n", pragma, opt, (int)e);
            if (e == CL_SUCCESS) {
                opt_out = opt;
                combo_out = pragma[0] ? std::string("pragma:") + std::string(pragma).substr(0, std::string(pragma).find('\n')) : "no-pragma";
                src_out = full;
                clReleaseProgram(p);
                return true;
            }
            // 每档失败取 log 首行（截 160 字符 + NUL 截断）作证据
            size_t lsz = 0;
            clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
            std::string lg(lsz ? lsz : 1, '\0');
            clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, lg.size(), lg.data(), &lsz);
            lg.resize(lsz);
            std::string first = log_first_line(lg);
            if (!tier_logs.empty()) tier_logs += " ; ";
            tier_logs += std::string(opt) + "=" + first;
        }
        if (!summary.empty()) summary += " | ";
        summary += std::string(pragma[0] ? std::string(pragma).substr(0, std::string(pragma).find('\n')) : std::string("no-pragma")) + ": " + tier_logs;
        std::fprintf(stderr, "[wp23][shfl-ladder] pragma done, tier_logs_len=%zu summary_len=%zu\n", tier_logs.size(), summary.size());
        clReleaseProgram(p);
    }
    log_out = summary;
    std::fprintf(stderr, "[wp23][shfl-ladder] FINAL summary_len=%zu\n", summary.size());
    return false;
}

// --diag-bcast：bcast 变体在 K40 上「前 1/8 元素对、其余 ~89% 错」的分层定位诊断（2026-12-12 实测）。
// 三层：(a) 标记完整性——gdim=4096/local=128 下每个 item 都写 o[lid]=lid+1？（调度层）
//       (b) broadcast 机制——v=lid，src=m^1（m=lid&(sg-1)），期望 o[128+lid] == 伙伴 lid 值（同 32 块内）
//       (c) sg 宽度——o[lid*3] 位置带 sg 值。
// 内联源（不依赖 .cl 文件）；只诊断不判分。
void diag_bcast(ClCtx& c) {
    static const char* SRC =
        "kernel void k_diag(global float* o) {\n"
        "    const int g = get_global_id(0);\n"
        "    const int lid = get_local_id(0);\n"
        "    const int sg = get_sub_group_size();\n"
        "    o[g] = (float)(g + 1);                       // (a) 标记（全局 id 索引——上一版误用 local id，已修）\n"
        "    o[4096 + g] = (float)sg;                       // (c) sg 宽度（每 item 写，应全同）\n"
        "    const int m = lid & (sg - 1);\n"
        "    const float v = (float)g;\n"
        "    o[8192 + g] = sub_group_broadcast(v, (uint)(m ^ 1));  // (b) 期望 = 同 32 块内伙伴的全局值\n"
        "    o[12288 + g] = sub_group_broadcast(v, 0u);            // (d) 恒 src=0：区分 no-op vs 索引约定错\n"
        "}\n"
        // k_diag2：只含 runtime-src broadcast（无恒 src 共存）——区分「runtime src 全坏」vs「多 broadcast 共存 bug」
        "kernel void k_diag2(global float* o) {\n"
        "    const int g = get_global_id(0);\n"
        "    const int lid = get_local_id(0);\n"
        "    const int sg = get_sub_group_size();\n"
        "    const int m = lid & (sg - 1);\n"
        "    const float v = (float)g;\n"
        "    o[8192 + g] = sub_group_broadcast(v, (uint)(m ^ 1));\n"
        "}\n";
    const char* srcs[1] = {SRC};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "diag: create program") || !prog) return;
    e = clBuildProgram(prog, 1, &c.dev, "-cl-std=CL3.0", nullptr, nullptr);
    if (e != CL_SUCCESS) {
        size_t lsz = 0;
        clGetProgramBuildInfo(prog, c.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
        std::string lg(lsz ? lsz : 1, '\0');
        clGetProgramBuildInfo(prog, c.dev, CL_PROGRAM_BUILD_LOG, lg.size(), lg.data(), &lsz);
        lg.resize(lsz);
        std::printf("diag build failed: %s\n", log_first_line(lg).c_str());
        clReleaseProgram(prog);
        return;
    }
    cl_kernel k = clCreateKernel(prog, "k_diag", &e);
    if (e != CL_SUCCESS || !k) { std::printf("diag: clCreateKernel err=%d\n", (int)e); clReleaseProgram(prog); return; }
    cl_mem ob = clCreateBuffer(c.ctx, CL_MEM_READ_WRITE, 16384 * 4, nullptr, &e);
    if (!cl_check(e, "diag: buffer") || !ob) { clReleaseKernel(k); clReleaseProgram(prog); return; }
    clSetKernelArg(k, 0, sizeof(cl_mem), &ob);
    const size_t gdim = 4096, ldim = 128;   // 与 bcast 8×2048 同几何
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, &ldim, 0, nullptr, nullptr);
    if (!cl_check(e, "diag: ndrange")) { clReleaseMemObject(ob); clReleaseKernel(k); clReleaseProgram(prog); return; }
    clFinish(c.q);
    std::vector<float> o(16384, -12345.0f);
    clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr);
    // (a) 标记完整性
    size_t marker_ok = 0, marker_bad = 0;
    for (size_t i = 0; i < gdim; ++i) {
        if (o[i] == (float)(i + 1)) marker_ok++; else marker_bad++;
    }
    // (c) sg 宽度
    int sg = (int)o[4096];
    bool sg_uniform = true;
    for (size_t i = 1; i < gdim; ++i) if (o[4096 + i] != (float)sg) sg_uniform = false;
    // (b) broadcast 机制：伙伴 = 同 32 块内 g^1（其值 = 伙伴的全局 g）。sg ≥ 32 时 32 块不跨 subgroup
    size_t bcast_ok = 0, bcast_bad = 0;
    std::string first_bad;
    int shown_bad = 0;
    std::string bad_list;
    // 采样窗口：wg0 头部 + 每个 wg 的 lid=0/1/2/3（区分「恒 member0-of-own」vs「恒 member0-of-wg0」vs「恒零」）
    auto sample_wanted = [&](size_t i) {
        const size_t lid = i % 128;
        return (i < 8) || (lid <= 3);
    };
    for (size_t i = 0; i < gdim; ++i) {
        const int partner = (int)((i & ~(size_t)31) + ((i & 31) ^ 1));
        const float expect = (float)partner;
        if (o[8192 + i] == expect) bcast_ok++;
        else {
            bcast_bad++;
            if (shown_bad < 24 && sample_wanted(i)) {
                const size_t lid_i = i % 128;   // wg=128=sg：local id
                char buf[160];
                std::snprintf(buf, sizeof(buf), "g=%zu(lid=%zu,src=%zu,wg=%zu) got=%.9g expect=%.9g; ",
                              i, lid_i, lid_i ^ 1, i / 128, (double)o[8192 + i], (double)expect);
                bad_list += buf;
                ++shown_bad;
            }
            if (first_bad.empty()) {
                first_bad = "g=" + std::to_string(i) + " got=" + std::to_string(o[8192 + i]) +
                            " expect=" + std::to_string(expect) + " (partner_g=" + std::to_string(partner) + ", sg=" + std::to_string(sg) + ")";
            }
        }
    }
    std::printf("-- diag-bcast: gdim=%zu local=%zu\n", gdim, ldim);
    std::printf("(a) marker: ok=%zu bad=%zu (bad = 未写/写错的 item)\n", marker_ok, marker_bad);
    std::printf("(c) sub_group_size=%d uniform=%s\n", sg, sg_uniform ? "yes" : "NO");
    std::printf("(b) broadcast(m^1): ok=%zu bad=%zu first_bad: %s\n", bcast_ok, bcast_bad, first_bad.c_str());
    std::printf("(b-detail) %s\n", bad_list.c_str());
    // (d) 恒 src=0：own-value（no-op）vs member-0 值（索引约定）vs 其他
    size_t d_own = 0, d_m0 = 0, d_other = 0;
    std::string d_first;
    for (size_t i = 0; i < gdim; ++i) {
        const float got = o[12288 + i];
        const float own = (float)i;
        const float m0 = 0.0f;   // member 0 的 v = (float)0
        if (got == own) d_own++;
        else if (got == m0) d_m0++;
        else { d_other++; if (d_first.empty()) d_first = "g=" + std::to_string(i) + " got=" + std::to_string(got); }
    }
    std::printf("(d) broadcast(src=0): own=%zu member0=%zu other=%zu first_other: %s\n", d_own, d_m0, d_other, d_first.c_str());
    // (b2) k_diag2 对照：只含 runtime-src broadcast（无恒 src 共存）——区分「runtime src 全坏」vs「多 broadcast 共存 bug」
    cl_kernel k2 = clCreateKernel(prog, "k_diag2", &e);
    if (e == CL_SUCCESS && k2) {
        clSetKernelArg(k2, 0, sizeof(cl_mem), &ob);
        const cl_int e2 = clEnqueueNDRangeKernel(c.q, k2, 1, nullptr, &gdim, &ldim, 0, nullptr, nullptr);
        if (e2 == CL_SUCCESS) {
            clFinish(c.q);
            std::vector<float> o2(16384, -12345.0f);
            clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, o2.size() * 4, o2.data(), 0, nullptr, nullptr);
            size_t b2_ok = 0, b2_bad = 0;
            std::string b2_first;
            for (size_t i = 0; i < gdim; ++i) {
                const int partner = (int)((i & ~(size_t)31) + ((i & 31) ^ 1));
                if (o2[8192 + i] == (float)partner) b2_ok++;
                else { b2_bad++; if (b2_first.empty()) b2_first = "g=" + std::to_string(i) + " got=" + std::to_string(o2[8192 + i]) + " expect=" + std::to_string((float)partner); }
            }
            std::printf("(b2) k_diag2 runtime-src-only: ok=%zu bad=%zu first: %s\n", b2_ok, b2_bad, b2_first.c_str());
        } else std::printf("(b2) k_diag2 enqueue err=%d\n", (int)e2);
        clReleaseKernel(k2);
    } else std::printf("(b2) k_diag2 create err=%d\n", (int)e);
    clReleaseMemObject(ob); clReleaseKernel(k); clReleaseProgram(prog);
}

std::string read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::string s;
    char buf[8192];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}

// --probe-shuffle：subgroup 内置函数 × 扩展 pragma 声明面探针（K40/K90 设备证据；审计 F3 GDN
// subgroup 依赖的前置情报）。每格编译一个最小 kernel：OK = 该 pragma 下函数可声明可调用；
// IMPLICIT = 未声明（扩展不提供）；OTHER = 声明了但签名不符（错误首行回带）。
void probe_shuffle_surface(ClCtx& c) {
    static const char* const PRAGMAS[] = {
        "",
        "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n",
        "#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable\n",
        "#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable\n",
        "#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable\n",
    };
    struct FuncProbe { const char* name; const char* call; };
    static const FuncProbe FUNCS[] = {
        {"sub_group_shuffle_xor", "sub_group_shuffle_xor(1.0f, 1u)"},
        {"sub_group_shuffle", "sub_group_shuffle(1.0f, 1u)"},
        {"sub_group_shuffle_up", "sub_group_shuffle_up(1.0f, 1u)"},
        {"sub_group_shuffle_down", "sub_group_shuffle_down(1.0f, 1u)"},
        {"sub_group_broadcast", "sub_group_broadcast(1.0f, 1u)"},
        {"sub_group_ballot", "(float)sub_group_ballot(1)"},
        {"sub_group_all", "(float)sub_group_all(1)"},
        {"sub_group_any", "(float)sub_group_any(1)"},
        {"sub_group_inverse", "(float)sub_group_inverse(1)"},
    };
    std::printf("-- probe-shuffle: subgroup builtin declaration surface (device: %s)\n", c.dev_name.c_str());
    for (const char* pragma : PRAGMAS) {
        std::printf("pragma=[%s]\n", pragma[0] ? log_first_line(std::string(pragma)).c_str() : "(none)");
        for (const FuncProbe& fp : FUNCS) {
            std::string src = std::string(pragma) +
                "kernel void probe(global float* o) {\n"
                "    o[get_local_id(0)] = " + fp.call + ";\n"
                "}\n";
            const char* srcs[1] = {src.c_str()};
            cl_int e = 0;
            cl_program p = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
            if (e != CL_SUCCESS || !p) { std::printf("  %-24s CREATE_ERR=%d\n", fp.name, (int)e); continue; }
            e = clBuildProgram(p, 1, &c.dev, "-cl-std=CL3.0", nullptr, nullptr);
            if (e == CL_SUCCESS) {
                std::printf("  %-24s OK\n", fp.name);
            } else {
                size_t lsz = 0;
                clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
                std::string lg(lsz ? lsz : 1, '\0');
                clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, lg.size(), lg.data(), &lsz);
                lg.resize(lsz);
                const std::string first = log_first_line(lg);
                const bool implicit_decl = first.find("implicit declaration") != std::string::npos;
                std::printf("  %-24s %s\n", fp.name, implicit_decl ? "IMPLICIT(not provided)" : ("OTHER: " + first).c_str());
            }
            clReleaseProgram(p);
        }
    }
}

struct VariantResult {
    std::string name;
    bool ran = false;
    std::string build_opt;          // 命中的 -cl-std 档
    std::string build_combo;        // shfl 变体命中的扩展 pragma 档（scalar = 空）
    std::string build_log_head;     // 构建失败时的 log 头部
    size_t elements = 0, rows = 0;
    size_t rows_bitexact = 0;
    size_t elem_mismatch = 0, nan_pass = 0, inf_mismatch = 0, finite_bit_mismatch = 0;
    uint64_t max_ulp = 0;
    double max_rel = 0.0;
    bool determinism = false;       // 二次运行位一致
    size_t cross_diff = 0;          // 跨变体 bit-diff 元素数（两变体都跑时）
    bool cross_ran = false;
    bool verdict = false;           // 主判据（位 Exact）
};

// 与 CPU oracle 对拍：主判据 = 位 Exact（NaN==NaN payload-agnostic 显式通过）。
VariantResult compare(const std::vector<float>& got, const std::vector<float>& exp, int M, int K, const char* name) {
    VariantResult vr;
    vr.name = name;
    vr.ran = true;
    vr.elements = (size_t)M * K;
    vr.rows = M;
    size_t rows_ok = 0;
    for (int r = 0; r < M; ++r) {
        bool row_ok = true;
        for (int i = 0; i < K; ++i) {
            const size_t idx = (size_t)r * K + i;
            const float o = got[idx], e = exp[idx];
            const int m = elem_match(o, e);
            if (m == 1) { ++vr.nan_pass; continue; }
            if (m == 0) continue;
            ++vr.elem_mismatch;
            row_ok = false;
            const bool inf_side_o = is_inf_f(o), inf_side_e = is_inf_f(e);
            if (inf_side_o != inf_side_e || (inf_side_o && inf_side_e && fbits(o) != fbits(e))) {
                ++vr.inf_mismatch;
            } else {
                ++vr.finite_bit_mismatch;
                const uint64_t u = ulp_dist(o, e);
                if (u > vr.max_ulp) vr.max_ulp = u;
                const double denom = std::fabs((double)e);
                const double adiff = std::fabs((double)o - (double)e);
                const double rel = denom > 0 ? adiff / denom : (adiff > 0 ? 1e300 : 0.0);
                if (rel > vr.max_rel) vr.max_rel = rel;
            }
        }
        if (row_ok) ++rows_ok;
    }
    vr.rows_bitexact = rows_ok;
    vr.verdict = (vr.elem_mismatch == 0);
    if (vr.elem_mismatch > 0) {
        // FAIL 详情（仅失败时打印）：位精确行清单 + 前 3 个失配元素（idx/行/列/oracle/got 位型）
        std::printf("  dump[%s]: rows_bitexact_list=", vr.name.c_str());
        for (int r = 0; r < M; ++r) {
            bool row_ok = true;
            for (int i = 0; i < K; ++i) { const int m = elem_match(got[(size_t)r * K + i], exp[(size_t)r * K + i]); if (m == 2) { row_ok = false; break; } }
            if (row_ok) std::printf("%d,", r);
        }
        std::printf("\n");
        int shown = 0;
        for (size_t idx = 0; idx < (size_t)M * K && shown < 3; ++idx) {
            const int m = elem_match(got[idx], exp[idx]);
            if (m != 2) continue;
            std::printf("  dump[%s]: idx=%zu row=%d col=%zu oracle=%.9g(0x%08x) got=%.9g(0x%08x)\n",
                        vr.name.c_str(), idx, (int)(idx / K), idx % K,
                        (double)exp[idx], fbits(exp[idx]), (double)got[idx], fbits(got[idx]));
            ++shown;
        }
    }
    return vr;
}

// 一个变体的完整生命周期：build（阶梯）→ kernel 创建 → buffer/ndrange → 跑 → 二次跑（determinism）
// → 与 oracle 对拍。shfl_geometry=true 时 ndrange = ceil(n128/4)*128、local = 128（忠实 CUDA 几何）。
// y_out 非空时回带首跑输出（跨变体对照用）。
bool run_variant_full(ClCtx& c, const std::string& src, const char* kname, bool shfl_geometry,
                      const std::vector<float>& x, const std::vector<float>& y_cpu, int M, int K,
                      const std::vector<float>* cross_ref, std::vector<float>* y_out, VariantResult& vr) {
    const int n128 = M * (K / 128);
    std::string log, full_src = src;
    if (shfl_geometry) {
        // shfl 变体：扩展 pragma 阶梯 × -cl-std 阶梯（K40 Adreno 650 实测需 pragma 激活 shuffle）
        if (!cl_build_program_shfl(c, src, vr.build_opt, vr.build_combo, full_src, log)) {
            vr.build_log_head = log.substr(0, 2200);
            return false;
        }
    } else if (!cl_build_program(c, src, kname, vr.build_opt, log)) {
        vr.build_log_head = log.substr(0, 2200);
        return false;
    }
    const char* srcs[1] = {full_src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(rebuild)") || !prog) return false;
    e = clBuildProgram(prog, 1, &c.dev, vr.build_opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(rebuild)")) { clReleaseProgram(prog); return false; }
    cl_kernel k = clCreateKernel(prog, kname, &e);
    if (e != CL_SUCCESS || !k) {
        std::fprintf(stderr, "[wp23] clCreateKernel(%s): cl_err=%d\n", kname, (int)e);
        clReleaseProgram(prog);
        return false;
    }
    // 原生 subgroup 宽度（best effort；cl_probe.c:356 同型。scalar 变体预期 0/缺省）
    if (shfl_geometry) {
        size_t sgsz = 0;
        const size_t nd[1] = {(size_t)(((n128 + 3) / 4) * 128)};
        clGetKernelSubGroupInfo(k, c.dev, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof(nd), nd, sizeof(sgsz), &sgsz, nullptr);
        if (sgsz) std::printf("  native_subgroup_size=%zu\n", sgsz);
    }
    cl_mem xb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, x.size() * 4, (void*)x.data(), &e);
    if (!cl_check(e, "clCreateBuffer(x)") || !xb) { clReleaseKernel(k); clReleaseProgram(prog); return false; }
    cl_mem yb = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, (size_t)M * K * 4, nullptr, &e);
    if (!cl_check(e, "clCreateBuffer(y)") || !yb) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseProgram(prog); return false; }
    clSetKernelArg(k, 0, sizeof(cl_mem), &xb);
    clSetKernelArg(k, 1, sizeof(cl_mem), &yb);
    clSetKernelArg(k, 2, sizeof(int), &n128);
    const size_t gdim = shfl_geometry ? (size_t)((n128 + 3) / 4) * 128 : (size_t)n128;
    const size_t ldim = shfl_geometry ? 128 : 0;   // scalar 变体 item 独立，local 由驱动定
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, ldim ? &ldim : nullptr, 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueNDRangeKernel")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(yb); clReleaseProgram(prog); return false; }
    e = clFinish(c.q);
    if (!cl_check(e, "clFinish")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(yb); clReleaseProgram(prog); return false; }
    std::vector<float> y((size_t)M * K, 0.0f);
    e = clEnqueueReadBuffer(c.q, yb, CL_TRUE, 0, y.size() * 4, y.data(), 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueReadBuffer")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(yb); clReleaseProgram(prog); return false; }
    // determinism：同参数二次运行位一致（按位比；NaN==NaN payload-agnostic——vector== 会被
    // NaN 自身不等式污染，row 6 有注入 NaN，故不能用 std::vector::operator==）
    std::vector<float> y2((size_t)M * K, 0.0f);
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, ldim ? &ldim : nullptr, 0, nullptr, nullptr);
    bool det = (e == CL_SUCCESS);
    if (!det) std::fprintf(stderr, "[wp23] determinism run2 enqueue failed: cl_err=%d\n", (int)e);
    if (det) {
        const cl_int fe = clFinish(c.q);
        det = (fe == CL_SUCCESS);
        if (!det) std::fprintf(stderr, "[wp23] determinism run2 finish failed: cl_err=%d\n", (int)fe);
        if (det) {
            const cl_int re = clEnqueueReadBuffer(c.q, yb, CL_TRUE, 0, y2.size() * 4, y2.data(), 0, nullptr, nullptr);
            det = (re == CL_SUCCESS);
            if (!det) std::fprintf(stderr, "[wp23] determinism run2 read failed: cl_err=%d\n", (int)re);
        }
    }
    bool bit_same = det;
    if (det) {
        for (size_t i = 0; i < y.size(); ++i) {
            if (is_nan_f(y[i]) && is_nan_f(y2[i])) continue;   // payload 可异
            if (fbits(y[i]) != fbits(y2[i])) {
                bit_same = false;
                std::fprintf(stderr, "[wp23] determinism bit-diff at %zu: run1=%08x (%g) run2=%08x (%g)\n",
                             i, fbits(y[i]), y[i], fbits(y2[i]), y2[i]);
                break;
            }
        }
    }
    vr.determinism = bit_same;
    clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(yb); clReleaseProgram(prog);
    // 对拍 + 跨变体对照（build_opt/build_combo/determinism 跨 compare() 回填——compare() 返回新结构会整体重置）
    const std::string build_opt = vr.build_opt;
    const std::string build_combo = vr.build_combo;
    const bool determinism = vr.determinism;
    const std::string vname = vr.name;
    vr = compare(y, y_cpu, M, K, vname.c_str());
    vr.build_opt = build_opt;
    vr.build_combo = build_combo;
    vr.determinism = determinism;
    if (y_out) *y_out = y;
    if (cross_ref && cross_ref->size() == y.size()) {
        vr.cross_ran = true;
        for (size_t i = 0; i < y.size(); ++i) {
            if (is_nan_f((*cross_ref)[i]) && is_nan_f(y[i])) continue;
            if (fbits((*cross_ref)[i]) != fbits(y[i])) ++vr.cross_diff;
        }
    }
    return true;
}

void print_vr(const VariantResult& vr) {
    std::printf("variant=%s ran=%d build_opt=%s", vr.name.c_str(), vr.ran ? 1 : 0, vr.build_opt.empty() ? "(none)" : vr.build_opt.c_str());
    if (!vr.build_combo.empty()) std::printf(" build_combo=%s", vr.build_combo.c_str());
    std::printf("\n");
    if (!vr.build_log_head.empty()) {
        std::string h = vr.build_log_head;
        const size_t nn = h.find('\0');   // NUL 截断（Adreno log 填充，见 log_first_line 注）
        if (nn != std::string::npos) h.resize(nn);
        std::printf("  build_log_head: %s\n", h.c_str());
    }
    if (!vr.ran) return;
    std::printf("  elements=%zu rows=%zu rows_bitexact=%zu/%zu elem_mismatch=%zu (finite_bit=%zu inf=%zu nan_pass=%zu) max_ulp=%llu max_rel=%g determinism=%s",
                vr.elements, vr.rows, vr.rows_bitexact, vr.rows, vr.elem_mismatch, vr.finite_bit_mismatch, vr.inf_mismatch, vr.nan_pass,
                (unsigned long long)vr.max_ulp, vr.max_rel, vr.determinism ? "BITEXACT" : "DIFF");
    if (vr.cross_ran) std::printf(" cross_variant_diff=%zu", vr.cross_diff);
    std::printf(" verdict=%s\n", vr.verdict ? "PASS" : "FAIL");
}

}  // namespace

int main(int argc, char** argv) {
    std::string cl_dir = ".";
    int M = 8, K = 2048;            // decode 实形：N≤16 token（q4_moe.hpp:11）× D=2048（q4_moe.hpp:1）
    uint64_t seed = 20261212;
    int iters = 1;
    bool want_scalar = true, want_shfl = true, want_bcast = true;
    bool do_probe = false;
    bool do_diag = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* nm) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", nm); std::exit(2); }
            return argv[++i];
        };
        if (a == "--cl-dir") cl_dir = next("cl_dir");
        else if (a == "--m") M = std::atoi(next("m"));
        else if (a == "--k") K = std::atoi(next("k"));
        else if (a == "--seed") seed = std::strtoull(next("seed"), nullptr, 10);
        else if (a == "--iters") iters = std::atoi(next("iters"));
        else if (a == "--only-scalar") { want_scalar = true; want_shfl = false; want_bcast = false; }
        else if (a == "--only-shfl") { want_scalar = false; want_shfl = true; want_bcast = false; }
        else if (a == "--only-bcast") { want_scalar = false; want_shfl = false; want_bcast = true; }
        else if (a == "--probe-shuffle") do_probe = true;
        else if (a == "--diag-bcast") do_diag = true;
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (M < 1 || K < 128 || (K % 128) != 0) {
        std::fprintf(stderr, "need M>=1, K>=128, K%%128==0 (got M=%d K=%d)\n", M, K);
        return 2;
    }
    const int n128 = M * (K / 128);
    std::printf("== WP2.3 F1 pilot: fwht128 OpenCL vs CPU oracle (q4_moe_cpu.cpp:213) ==\n");
    std::printf("shape: M=%d K=%d n128=%d seed=%llu iters=%d cl_dir=%s\n", M, K, n128, (unsigned long long)seed, iters, cl_dir.c_str());

    // 1) 测试数据 + CPU oracle（q4_moe_cpu.cpp:213-226；-ffp-contract=off 由 CMake 侧给，照 q4lite/CMakeLists.txt:83）
    std::vector<float> x, y_cpu;
    fill_test_data(x, M, K, seed);
    y_cpu.assign((size_t)M * K, 0.0f);
    for (int r = 0; r < M; ++r) strata::q4lite::cpu::fwht128(x.data() + (size_t)r * K, y_cpu.data() + (size_t)r * K, K);

    // 2) OpenCL 设备
    ClCtx c;
    if (!cl_pick_gpu(c)) return 2;
    std::printf("device: platform=\"%s\" gpu=\"%s\" vendor=\"%s\" driver=\"%s\" %s\n",
                c.plat_name.c_str(), c.dev_name.c_str(), c.dev_vendor.c_str(), c.drv_ver.c_str(), c.dev_ver.c_str());
    {   // 设备扩展表（shfl 变体扩展阶梯的设备证据面；截 1200 字符）
        char exts[1400] = {0};
        clGetDeviceInfo(c.dev, CL_DEVICE_EXTENSIONS, sizeof(exts) - 1, exts, nullptr);
        std::string es(exts);
        std::printf("device_extensions: %s\n", es.substr(0, 1200).c_str());
    }
    if (do_probe) { probe_shuffle_surface(c); return 0; }
    if (do_diag) { diag_bcast(c); return 0; }

    // 3) 三个变体（scalar 无扩展依赖 = 权威腿；shfl/bcast 依赖驱动 subgroup 面，缺失如实报不判 FAIL）
    const std::string src_scalar = read_file(cl_dir + "/q4_fwht128_scalar.cl");
    const std::string src_shfl = read_file(cl_dir + "/q4_fwht128_shfl.cl");
    const std::string src_bcast = read_file(cl_dir + "/q4_fwht128_bcast.cl");
    if (src_scalar.empty()) { std::fprintf(stderr, "cannot read %s/q4_fwht128_scalar.cl\n", cl_dir.c_str()); return 2; }

    bool all_pass = true;
    std::vector<float> y_scalar;   // scalar 输出留作 shfl 的跨变体对照
    bool scalar_ran = false;

    for (int it = 0; it < iters; ++it) {
        if (it > 0) std::printf("-- iter %d --\n", it);
        if (want_scalar) {
            VariantResult vr;
            vr.name = "scalar";
            if (!run_variant_full(c, src_scalar, "k_fwht128_scalar", false, x, y_cpu, M, K, nullptr, &y_scalar, vr)) {
                // scalar 无扩展依赖：构建/运行失败 = 基础设施错
                print_vr(vr);
                std::fprintf(stderr, "[wp23] scalar variant failed (no-extension baseline): infrastructure error\n");
                return 2;
            }
            print_vr(vr);
            all_pass &= vr.verdict;
            scalar_ran = vr.ran;
        }
        if (want_shfl) {
            VariantResult vr;
            vr.name = "shfl";
            if (src_shfl.empty()) {
                std::printf("variant=shfl ran=0（%s/q4_fwht128_shfl.cl 不可读）\n", cl_dir.c_str());
            } else if (!run_variant_full(c, src_shfl, "k_fwht128_shfl", true, x, y_cpu, M, K, scalar_ran ? &y_scalar : nullptr, nullptr, vr)) {
                // shfl 构建失败 = 驱动无 subgroup shuffle 支持：如实跳过（不判 FAIL；host NVIDIA GB10
                // 预期如此——实测扩展表无 subgroup 项，probes/gpu cl_probe 2026-12-12；
                // K40 Adreno 650 实测 shuffle 系在任何 pragma 下未声明，--probe-shuffle 2026-12-12）
                print_vr(vr);
                std::printf("  note: shfl variant unavailable on this device (build ladder exhausted); scalar leg still authoritative\n");
            } else {
                print_vr(vr);
                if (vr.ran) all_pass &= vr.verdict;
            }
        }
        if (want_bcast) {
            VariantResult vr;
            vr.name = "bcast";
            if (src_bcast.empty()) {
                std::printf("variant=bcast ran=0（%s/q4_fwht128_bcast.cl 不可读）\n", cl_dir.c_str());
            } else if (!run_variant_full(c, src_bcast, "k_fwht128_bcast", true, x, y_cpu, M, K, scalar_ran ? &y_scalar : nullptr, nullptr, vr)) {
                // bcast 构建失败 = 驱动无 subgroup 面（host NVIDIA GB10 预期如此）：如实跳过不判 FAIL
                print_vr(vr);
                std::printf("  note: bcast variant unavailable on this device (build ladder exhausted); scalar leg still authoritative\n");
            } else {
                print_vr(vr);
                if (vr.ran) all_pass &= vr.verdict;
            }
        }
    }

    std::printf("OVERALL: %s (criterion = bit-exact vs CPU oracle; NaN==NaN payload-agnostic; subgroup-variant-unavailable is reported, not failed)\n",
                all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}