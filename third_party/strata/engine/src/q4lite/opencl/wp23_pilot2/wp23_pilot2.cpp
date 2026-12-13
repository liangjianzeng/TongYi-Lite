// wp23_pilot2.cpp — WP2.3 F1 批次二：k_quant_q8 / k_swiglu_mul / k_sum_z 的 host glue + parity 对拍 harness。
// ============================================================================
// 范围（任务书 WP2.3 批次二，照试点先例刻意小）：
//   - 只服务批次二 scalar 腿三件：../q4_quant_q8_scalar.cl / ../q4_swiglu_mul_scalar.cl /
//     ../q4_sum_z_scalar.cl（.. = opencl/）；不接全引擎；不碰 k_fwht128 三件（批次一只读资产）。
//   - CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；设备侧链接面 = third_party/opencl-stub
//     （审计 S26；host 档运行需 TONGYILITE_LIBOPENCL 指向 ICD loader，见同目录 README.md）。
//   - CPU oracle：quant 腿 = strata::q4lite::cpu::quant_q8（q4_moe_cpu.cpp:195-211）+ fwht 腿前置
//     cpu::fwht128（:213-226）；swiglu 腿 = strata::q4lite::q4_swiglu 本体直调（q4_codec.hpp:68-74，
//     Q4_HD 共享头——CPU 专家路 q4_moe_cpu.cpp:245/:956 同函数）；sumz 腿 = q4_moe_cpu.cpp 无对应
//     CPU 体（z-split 是 GPU GEMM 拆分技术）→ harness 内联固定序和参照（3 行可审计；弱于 cpu:: 系
//     oracle 之处如实登记 = docs/WP2.3_F1批次二_20261212.md §3 注）。
//   - 本 TU 只调用 oracle 不复制（quant/swiglu）；sumz 参照为内联（无既有体可引）。
// 判据（容差登记 = docs/WP2.3_F1批次二_20261212.md §3，风格照试点 §3 + HOST_TEST_MATRIX §4.1）：
//   主判据 = 位 Exact（swiglu/sumz：全行类门控；quant：门控面 = 非 NaN/±inf 注入行）。
//   quant 的 NaN/±inf 注入行（行类 6）= float→int 转换 UB 边面（C++ static_cast<int> 与 OpenCL C
//   双侧未定义）：分布如实报告、不入 gating（= 试点「不可用如实报不判 FAIL」同构纪律，非自造阈值）。
//   NaN==NaN 显式通过（payload 可异）；inf 需同号同位；FAIL 时全分布报告（行/块清单、占比、
//   ULP/rel、前 3 失配位型），不自造阈值。determinism = 同参数二次运行位一致（**入 gating**——
//   严于试点代码面（试点 main 只 gate verdict），与试点判据文本 §3.1「确定性」条一致；文档 §3 登记）。
// 退出码：0 = 所有可跑腿过判据；1 = parity 失败；2 = 基础设施失败（无设备/构建失败/参数错）。
// ============================================================================
#include <CL/cl.h>

#include "q4_moe_cpu.hpp"   // CPU oracle: cpu::quant_q8（q4_moe_cpu.cpp:195）/ cpu::fwht128（:213）/ Q8Block（hpp:25）；
                            // q4_codec.hpp 经 q4_moe_cpu.hpp:17 间接引入（q4_swiglu :68 = swiglu 腿 oracle）

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using strata::q4lite::cpu::Q8Block;

// ---------------------------------------------------------------- splitmix64 PRNG（确定性数据源，试点同型）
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

// ---------------------------------------------------------------- float 位级工具（试点同型）
inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline bool is_nan_f(float f) { return std::isnan(f); }
inline bool is_inf_f(float f) { return std::isinf(f); }

inline uint64_t ulp_dist(float a, float b) {
    uint32_t ua = fbits(a), ub = fbits(b);
    if ((ua & 0x7FFFFFFFu) == 0) ua = 0;   // -0 → +0 归一
    if ((ub & 0x7FFFFFFFu) == 0) ub = 0;
    auto key = [](uint32_t u) -> int64_t {
        if (u & 0x80000000u) return -(int64_t)(u & 0x7FFFFFFFu);
        return (int64_t)(u & 0x7FFFFFFFu) + (int64_t)0x80000000u;
    };
    const int64_t ka = key(ua), kb = key(ub);
    return ka > kb ? (uint64_t)(ka - kb) : (uint64_t)(kb - ka);
}

// 单元素匹配分类：0 = 位一致（含 inf 同符号同位）；1 = NaN-vs-NaN（payload 可异，显式通过）；2 = 失配
inline int elem_match(float o, float e) {
    if (is_nan_f(o) || is_nan_f(e)) {
        return (is_nan_f(o) && is_nan_f(e)) ? 1 : 2;
    }
    if (is_inf_f(o) || is_inf_f(e)) return (is_inf_f(o) && is_inf_f(e) && fbits(o) == fbits(e)) ? 0 : 2;
    return fbits(o) == fbits(e) ? 0 : 2;
}

// ---------------------------------------------------------------- 测试数据（行分类确定 + PRNG 种子确定；试点同型 8 类）
// 行类（row % 8）：0 全零 | 1 小尺度 1e-3 | 2 大尺度 1e3 | 3 跨尺度混合 | 4 全 +1e37（inf 生成）
//                  5 随机符号 ±1e37（inf/NaN 生成） | 6 显式 NaN/±inf 注入（idx 0,1,64,65,127） | 7 ±0 注入
// 行类 6 = quant 腿的 float→int UB 边面（门控排除 + 分布报告）；swiglu/sumz 无该边 → 全行类门控。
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

// ---------------------------------------------------------------- OpenCL 最小 glue（试点同型，只服务批次二 kernel）
struct ClCtx {
    cl_platform_id plat = nullptr;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    std::string plat_name, dev_name, dev_vendor, drv_ver, dev_ver;
};

bool cl_check(cl_int e, const char* what) {
    if (e == CL_SUCCESS) return true;
    std::fprintf(stderr, "[wp23b] %s failed: cl_err=%d\n", what, (int)e);
    return false;
}

bool cl_pick_gpu(ClCtx& c) {
    cl_uint nplat = 0;
    if (!cl_check(clGetPlatformIDs(0, nullptr, &nplat), "clGetPlatformIDs(count)") || nplat == 0) {
        std::fprintf(stderr, "[wp23b] no OpenCL platforms（stub 无后端？host 档需 TONGYILITE_LIBOPENCL 指 ICD loader，见 README.md）\n");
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
        c.dev = devs[0];   // 第一块 GPU（host = NVIDIA GB10；K40 = Adreno 650；单设备档）
        break;
    }
    if (!c.dev) {
        std::fprintf(stderr, "[wp23b] no GPU device on %zu platform(s)\n", plats.size());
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

inline std::string log_first_line(const std::string& lg) {
    const size_t nl = lg.find('\n');
    const size_t nn = lg.find('\0');
    size_t end = std::min(nl, nn);
    if (end == std::string::npos) end = lg.size();
    std::string first = lg.substr(0, end);
    first.resize(std::min<size_t>(first.size(), 160));
    return first;
}

// build 选项阶梯（试点同型：CL3.0 → CL2.0 → CL1.2，照 probes/gpu/cl_probe.c:182-187 先例）。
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

// --probe-math：批次二 scalar 腿所用 OpenCL C 内建面声明探针（试点 --probe-shuffle 同构）。
// 每格编译一个最小 kernel（-cl-std 阶梯）：OK(档) = 可声明可调用；IMPLICIT = 未声明；OTHER = 错误首行回带。
// 证据用途：q4_quant_q8_scalar.cl / q4_swiglu_mul_scalar.cl 的「OpenCL C 1.2 核心」声称的设备实证面。
void probe_math_surface(ClCtx& c) {
    struct FuncProbe { const char* name; const char* body; };
    static const FuncProbe PROBES[] = {
        {"fmax(float,float)",      "o[get_local_id(0)] = fmax(1.0f, 2.0f);"},
        {"fabs(float)",            "o[get_local_id(0)] = fabs(-1.0f);"},
        {"nearbyint(float)",       "o[get_local_id(0)] = nearbyint(1.5f);"},
        {"rint(float)",            "o[get_local_id(0)] = rint(1.5f);"},
        {"round(float)",           "o[get_local_id(0)] = round(1.5f);"},
        {"fmin(float,float)",      "o[get_local_id(0)] = fmin(1.0f, 2.0f);"},
        {"floor(float)",           "o[get_local_id(0)] = floor(1.5f);"},
        {"fma(float,float,float)", "o[get_local_id(0)] = fma(2.0f, 3.0f, 1.0f);"},
        {"as_float(uint)",         "o[get_local_id(0)] = as_float(0x3f800000u);"},
        {"as_uint(float)",         "o[get_local_id(0)] = (float)as_uint(1.0f);"},
        {"min(int,int)",           "o[get_local_id(0)] = (float)min(3, 5);"},
        {"max(int,int)",           "o[get_local_id(0)] = (float)max(3, 5);"},
        {"float-to-int cast",      "o[get_local_id(0)] = (float)(int)1.7f;"},
        {"size_t shift",           "o[get_local_id(0)] = (float)((size_t)3 << 3);"},
    };
    std::printf("-- probe-math: batch-2 scalar builtin declaration surface (device: %s)\n", c.dev_name.c_str());
    for (const FuncProbe& fp : PROBES) {
        const std::string src = std::string("kernel void probe(global float* o) {\n    ") + fp.body + "\n}\n";
        std::string opt, lg;
        if (cl_build_program(c, src, fp.name, opt, lg)) {
            std::printf("  %-26s OK (%s)\n", fp.name, opt.c_str());
        } else {
            const std::string first = log_first_line(lg);
            const bool implicit_decl = first.find("implicit declaration") != std::string::npos;
            std::printf("  %-26s %s\n", fp.name, implicit_decl ? "IMPLICIT(not provided)" : ("OTHER: " + first).c_str());
        }
    }
    // 复合格：struct 定义 + global struct 指针字段读写（quant 腿 Q8BlkOCL 面）
    {
        const std::string src =
            "typedef struct { signed char qs[64]; float d; float s; } PB;\n"
            "kernel void probe(global PB* o) {\n"
            "    PB* p = o + get_local_id(0);\n"
            "    p->qs[3] = (signed char)(int)2.0f;\n"
            "    p->d = fmax(1.0f, 2.0f);\n"
            "    p->s = p->d * (float)3;\n"
            "}\n";
        std::string opt, lg;
        if (cl_build_program(c, src, "struct-surface", opt, lg)) {
            std::printf("  %-26s OK (%s)\n", "struct+global-ptr", opt.c_str());
        } else {
            std::printf("  %-26s OTHER: %s\n", "struct+global-ptr", log_first_line(lg).c_str());
        }
    }
}

// ---------------------------------------------------------------- 浮面子对拍（swiglu/sumz 腿；试点 compare 同构）
struct FloatStats {
    size_t elements = 0, rows = 0, rows_bitexact = 0;
    size_t elem_mismatch = 0, nan_pass = 0, inf_mismatch = 0, finite_bit_mismatch = 0;
    uint64_t max_ulp = 0;
    double max_rel = 0.0;
    bool verdict = false;
};

struct VariantResult {
    std::string name;
    bool ran = false;
    std::string build_opt;
    std::string build_log_head;
    FloatStats st;
    bool determinism = false;
    bool verdict = false;
};

// got/exp 可带行距（sumz 的 out_stride 填充面）；主判据位 Exact，NaN==NaN payload-agnostic，FAIL 时 dump
FloatStats compare_surf(const float* got, size_t got_stride, const float* exp, size_t exp_stride,
                        int M, int K, const char* name) {
    FloatStats fs;
    fs.elements = (size_t)M * K;
    fs.rows = M;
    size_t rows_ok = 0;
    for (int r = 0; r < M; ++r) {
        bool row_ok = true;
        for (int i = 0; i < K; ++i) {
            const float o = got[(size_t)r * got_stride + i], e = exp[(size_t)r * exp_stride + i];
            const int m = elem_match(o, e);
            if (m == 1) { ++fs.nan_pass; continue; }
            if (m == 0) continue;
            ++fs.elem_mismatch;
            row_ok = false;
            const bool inf_side_o = is_inf_f(o), inf_side_e = is_inf_f(e);
            if (inf_side_o != inf_side_e || (inf_side_o && inf_side_e && fbits(o) != fbits(e))) {
                ++fs.inf_mismatch;
            } else {
                ++fs.finite_bit_mismatch;
                const uint64_t u = ulp_dist(o, e);
                if (u > fs.max_ulp) fs.max_ulp = u;
                const double denom = std::fabs((double)e);
                const double adiff = std::fabs((double)o - (double)e);
                const double rel = denom > 0 ? adiff / denom : (adiff > 0 ? 1e300 : 0.0);
                if (rel > fs.max_rel) fs.max_rel = rel;
            }
        }
        if (row_ok) ++rows_ok;
    }
    fs.rows_bitexact = rows_ok;
    fs.verdict = (fs.elem_mismatch == 0);
    if (fs.elem_mismatch > 0) {
        std::printf("  dump[%s]: rows_bitexact_list=", name);
        for (int r = 0; r < M; ++r) {
            bool row_ok = true;
            for (int i = 0; i < K; ++i) {
                const int m = elem_match(got[(size_t)r * got_stride + i], exp[(size_t)r * exp_stride + i]);
                if (m == 2) { row_ok = false; break; }
            }
            if (row_ok) std::printf("%d,", r);
        }
        std::printf("\n");
        int shown = 0;
        for (size_t idx = 0; idx < (size_t)M * K && shown < 3; ++idx) {
            const size_t rr = idx / K, cc = idx % K;
            const int m = elem_match(got[rr * got_stride + cc], exp[rr * exp_stride + cc]);
            if (m != 2) continue;
            std::printf("  dump[%s]: idx=%zu row=%zu col=%zu oracle=%.9g(0x%08x) got=%.9g(0x%08x)\n",
                        name, idx, rr, cc,
                        (double)exp[rr * exp_stride + cc], fbits(exp[rr * exp_stride + cc]),
                        (double)got[rr * got_stride + cc], fbits(got[rr * got_stride + cc]));
            ++shown;
        }
    }
    return fs;
}

void print_vr(const VariantResult& vr) {
    std::printf("variant=%s ran=%d build_opt=%s\n", vr.name.c_str(), vr.ran ? 1 : 0, vr.build_opt.empty() ? "(none)" : vr.build_opt.c_str());
    if (!vr.build_log_head.empty()) {
        std::string h = vr.build_log_head;
        const size_t nn = h.find('\0');
        if (nn != std::string::npos) h.resize(nn);
        std::printf("  build_log_head: %s\n", h.c_str());
    }
    if (!vr.ran) return;
    std::printf("  elements=%zu rows=%zu rows_bitexact=%zu/%zu elem_mismatch=%zu (finite_bit=%zu inf=%zu nan_pass=%zu) max_ulp=%llu max_rel=%g determinism=%s verdict=%s\n",
                vr.st.elements, vr.st.rows, vr.st.rows_bitexact, vr.st.rows, vr.st.elem_mismatch,
                vr.st.finite_bit_mismatch, vr.st.inf_mismatch, vr.st.nan_pass,
                (unsigned long long)vr.st.max_ulp, vr.st.max_rel,
                vr.determinism ? "BITEXACT" : "DIFF", vr.verdict ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------- swiglu 腿 runner
// kernel 几何忠实 q4_moe.cu:1668：gdim = ceil(n/256)*256（kernel 内 i<n 界检 = CUDA 256-thread 界检同构）
bool run_swiglu(ClCtx& c, const std::string& src, const std::vector<float>& g, const std::vector<float>& u,
                const std::vector<float>& oracle, int M, int K, VariantResult& vr) {
    const size_t n = (size_t)M * K;
    std::string log;
    if (!cl_build_program(c, src, "k_swiglu_mul_scalar", vr.build_opt, log)) {
        vr.build_log_head = log.substr(0, 2200);
        return false;
    }
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(swiglu)") || !prog) return false;
    e = clBuildProgram(prog, 1, &c.dev, vr.build_opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(swiglu rebuild)")) { clReleaseProgram(prog); return false; }
    cl_kernel k = clCreateKernel(prog, "k_swiglu_mul_scalar", &e);
    if (e != CL_SUCCESS || !k) {
        std::fprintf(stderr, "[wp23b] clCreateKernel(k_swiglu_mul_scalar): cl_err=%d\n", (int)e);
        clReleaseProgram(prog);
        return false;
    }
    cl_mem gb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * 4, (void*)g.data(), &e);
    cl_mem ub = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * 4, (void*)u.data(), &e);
    cl_mem ob = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, n * 4, nullptr, &e);
    if (!cl_check(e, "clCreateBuffer(swiglu)") || !gb || !ub || !ob) {
        clReleaseKernel(k); clReleaseProgram(prog);
        return false;
    }
    clSetKernelArg(k, 0, sizeof(cl_mem), &gb);
    clSetKernelArg(k, 1, sizeof(cl_mem), &ub);
    clSetKernelArg(k, 2, sizeof(cl_mem), &ob);
    clSetKernelArg(k, 3, sizeof(size_t), &n);
    const size_t gdim = ((n + 255) / 256) * 256;
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueNDRangeKernel(swiglu)")) { clReleaseKernel(k); clReleaseMemObject(gb); clReleaseMemObject(ub); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    e = clFinish(c.q);
    if (!cl_check(e, "clFinish(swiglu)")) { clReleaseKernel(k); clReleaseMemObject(gb); clReleaseMemObject(ub); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    std::vector<float> y(n, 0.0f);
    e = clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, n * 4, y.data(), 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueReadBuffer(swiglu)")) { clReleaseKernel(k); clReleaseMemObject(gb); clReleaseMemObject(ub); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    // determinism：同 buffer 同参数二次运行位一致（NaN==NaN payload-agnostic）
    std::vector<float> y2(n, 0.0f);
    bool det = (clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr) == CL_SUCCESS);
    if (det) det = (clFinish(c.q) == CL_SUCCESS);
    if (det) det = (clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, n * 4, y2.data(), 0, nullptr, nullptr) == CL_SUCCESS);
    bool bit_same = det;
    if (det) {
        for (size_t i = 0; i < n; ++i) {
            if (is_nan_f(y[i]) && is_nan_f(y2[i])) continue;
            if (fbits(y[i]) != fbits(y2[i])) {
                bit_same = false;
                std::fprintf(stderr, "[wp23b] swiglu determinism bit-diff at %zu: run1=%08x run2=%08x\n", i, fbits(y[i]), fbits(y2[i]));
                break;
            }
        }
    }
    clReleaseKernel(k); clReleaseMemObject(gb); clReleaseMemObject(ub); clReleaseMemObject(ob); clReleaseProgram(prog);
    const std::string build_opt = vr.build_opt;
    vr = VariantResult{};
    vr.name = "swiglu";
    vr.build_opt = build_opt;
    vr.ran = true;
    vr.determinism = bit_same;
    vr.st = compare_surf(y.data(), (size_t)K, oracle.data(), (size_t)K, M, K, "swiglu");
    vr.verdict = vr.st.verdict;
    return true;
}

// ---------------------------------------------------------------- sumz 腿 runner
// kernel 几何忠实 q4_moe.cu:2027：gdim = ceil(N*rows/256)*256（kernel 内界检同构）。
// 比较 = got[t*out_stride + r] vs oracle[t*rows + r]（t ∈ [0,N), r ∈ [0,rows)；填充区不比）。
bool run_sumz(ClCtx& c, const std::string& src, const std::vector<float>& part, int nz, size_t zstride,
              int N, int rows, int out_stride, const std::vector<float>& oracle, VariantResult& vr) {
    std::string log;
    if (!cl_build_program(c, src, "k_sum_z_scalar", vr.build_opt, log)) {
        vr.build_log_head = log.substr(0, 2200);
        return false;
    }
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(sumz)") || !prog) return false;
    e = clBuildProgram(prog, 1, &c.dev, vr.build_opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(sumz rebuild)")) { clReleaseProgram(prog); return false; }
    cl_kernel k = clCreateKernel(prog, "k_sum_z_scalar", &e);
    if (e != CL_SUCCESS || !k) {
        std::fprintf(stderr, "[wp23b] clCreateKernel(k_sum_z_scalar): cl_err=%d\n", (int)e);
        clReleaseProgram(prog);
        return false;
    }
    const size_t part_n = part.size();
    cl_mem pb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, part_n * 4, (void*)part.data(), &e);
    cl_mem ob = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, (size_t)N * out_stride * 4, nullptr, &e);
    if (!cl_check(e, "clCreateBuffer(sumz)") || !pb || !ob) { clReleaseKernel(k); clReleaseProgram(prog); return false; }
    clSetKernelArg(k, 0, sizeof(cl_mem), &pb);
    clSetKernelArg(k, 1, sizeof(int), &nz);
    clSetKernelArg(k, 2, sizeof(size_t), &zstride);
    clSetKernelArg(k, 3, sizeof(int), &N);
    clSetKernelArg(k, 4, sizeof(int), &rows);
    clSetKernelArg(k, 5, sizeof(cl_mem), &ob);
    clSetKernelArg(k, 6, sizeof(int), &out_stride);
    const size_t gdim = (((size_t)N * rows + 255) / 256) * 256;
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueNDRangeKernel(sumz)")) { clReleaseKernel(k); clReleaseMemObject(pb); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    e = clFinish(c.q);
    if (!cl_check(e, "clFinish(sumz)")) { clReleaseKernel(k); clReleaseMemObject(pb); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    std::vector<float> y((size_t)N * out_stride, 0.0f);
    e = clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, (size_t)N * out_stride * 4, y.data(), 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueReadBuffer(sumz)")) { clReleaseKernel(k); clReleaseMemObject(pb); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    // determinism
    std::vector<float> y2((size_t)N * out_stride, 0.0f);
    bool det = (clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr) == CL_SUCCESS);
    if (det) det = (clFinish(c.q) == CL_SUCCESS);
    if (det) det = (clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, (size_t)N * out_stride * 4, y2.data(), 0, nullptr, nullptr) == CL_SUCCESS);
    bool bit_same = det;
    if (det) {
        for (int t = 0; t < N && bit_same; ++t) {
            for (int r = 0; r < rows; ++r) {
                const float a = y[(size_t)t * out_stride + r], b = y2[(size_t)t * out_stride + r];
                if (is_nan_f(a) && is_nan_f(b)) continue;
                if (fbits(a) != fbits(b)) {
                    bit_same = false;
                    std::fprintf(stderr, "[wp23b] sumz determinism bit-diff t=%d r=%d: run1=%08x run2=%08x\n", t, r, fbits(a), fbits(b));
                    break;
                }
            }
        }
    }
    clReleaseKernel(k); clReleaseMemObject(pb); clReleaseMemObject(ob); clReleaseProgram(prog);
    const std::string build_opt = vr.build_opt;
    vr = VariantResult{};
    vr.name = "sumz";
    vr.build_opt = build_opt;
    vr.ran = true;
    vr.determinism = bit_same;
    vr.st = compare_surf(y.data(), (size_t)out_stride, oracle.data(), (size_t)rows, N, rows, "sumz");
    vr.verdict = vr.st.verdict;
    return true;
}

// ---------------------------------------------------------------- quant 腿 runner（块面：qs[64] 字节 + d/s 位）
struct QuantResult {
    std::string name;                 // quant_fwht0 / quant_fwht1
    bool ran = false;
    std::string build_opt;
    std::string build_log_head;
    size_t blocks_total = 0, blocks_per_row = 0;
    size_t gated_total = 0, gated_exact = 0;
    size_t ub_total = 0, ub_exact = 0;
    size_t qs_mm_gated = 0, qs_mm_ub = 0;          // qs 字节失配计数
    size_t d_mm_gated = 0, d_mm_ub = 0;            // d 位失配（elem_match==2）
    size_t s_mm_gated = 0, s_mm_ub = 0;            // s 位失配
    size_t d_nan_pass_gated = 0, d_nan_pass_ub = 0, s_nan_pass_gated = 0, s_nan_pass_ub = 0;
    bool determinism = false;
    bool verdict_gated = false;      // 主判据：门控面（非行类 6）全位精确
};

void print_qr(const QuantResult& qr) {
    std::printf("variant=%s ran=%d build_opt=%s\n", qr.name.c_str(), qr.ran ? 1 : 0, qr.build_opt.empty() ? "(none)" : qr.build_opt.c_str());
    if (!qr.build_log_head.empty()) {
        std::string h = qr.build_log_head;
        const size_t nn = h.find('\0');
        if (nn != std::string::npos) h.resize(nn);
        std::printf("  build_log_head: %s\n", h.c_str());
    }
    if (!qr.ran) return;
    std::printf("  blocks_total=%zu (per_row=%zu) gated=%zu/%zu_exact ubface=%zu/%zu_exact\n",
                qr.blocks_total, qr.blocks_per_row, qr.gated_exact, qr.gated_total, qr.ub_exact, qr.ub_total);
    std::printf("  qs_byte_mm(gated/ub)=%zu/%zu d_mm(gated/ub)=%zu/%zu (nan_pass %zu/%zu) s_mm(gated/ub)=%zu/%zu (nan_pass %zu/%zu) determinism=%s verdict_gated=%s\n",
                qr.qs_mm_gated, qr.qs_mm_ub, qr.d_mm_gated, qr.d_mm_ub, qr.d_nan_pass_gated, qr.d_nan_pass_ub,
                qr.s_mm_gated, qr.s_mm_ub, qr.s_nan_pass_gated, qr.s_nan_pass_ub,
                qr.determinism ? "BITEXACT" : "DIFF", qr.verdict_gated ? "PASS" : "FAIL");
    if (!qr.verdict_gated) std::printf("  note: gated-face mismatch = parity FAIL (distribution above; no threshold invented)\n");
    if (qr.ub_total > 0) {
        std::printf("  note: ubface = row-class-6 (NaN/±inf injected) float→int UB edge — reported, not gated (docs §3)\n");
    }
}

bool run_quant(ClCtx& c, const std::string& src, const std::vector<float>& x, int M, int K, int fwht,
               const std::vector<Q8Block>& cpu, QuantResult& qr) {
    const int n128 = M * (K / 128);
    const int blocks_per_row = K / 64;
    const size_t nblk = (size_t)n128 * 2;
    std::string log;
    if (!cl_build_program(c, src, "k_quant_q8_scalar", qr.build_opt, log)) {
        qr.build_log_head = log.substr(0, 2200);
        return false;
    }
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(quant)") || !prog) return false;
    e = clBuildProgram(prog, 1, &c.dev, qr.build_opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(quant rebuild)")) { clReleaseProgram(prog); return false; }
    cl_kernel k = clCreateKernel(prog, "k_quant_q8_scalar", &e);
    if (e != CL_SUCCESS || !k) {
        std::fprintf(stderr, "[wp23b] clCreateKernel(k_quant_q8_scalar): cl_err=%d\n", (int)e);
        clReleaseProgram(prog);
        return false;
    }
    const size_t xbytes = (size_t)M * K * 4;
    cl_mem xb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, xbytes, (void*)x.data(), &e);
    cl_mem ob = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, nblk * sizeof(Q8Block), nullptr, &e);
    if (!cl_check(e, "clCreateBuffer(quant)") || !xb || !ob) { clReleaseKernel(k); clReleaseProgram(prog); return false; }
    clSetKernelArg(k, 0, sizeof(cl_mem), &xb);
    clSetKernelArg(k, 1, sizeof(cl_mem), &ob);
    clSetKernelArg(k, 2, sizeof(int), &n128);
    clSetKernelArg(k, 3, sizeof(int), &fwht);
    const float d127 = 127.0f;   // 除数经参数传入（.cl 头注「除数映射」：防常数除强度归约，值 = 原式 127.0f）
    clSetKernelArg(k, 4, sizeof(float), &d127);
    const size_t gdim = (size_t)n128;
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueNDRangeKernel(quant)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    e = clFinish(c.q);
    if (!cl_check(e, "clFinish(quant)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    std::vector<Q8Block> y(nblk);
    e = clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, nblk * sizeof(Q8Block), y.data(), 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueReadBuffer(quant)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return false; }
    // determinism：二次运行（qs 字节严格；d/s NaN==NaN payload-agnostic）
    std::vector<Q8Block> y2(nblk);
    bool det = (clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr) == CL_SUCCESS);
    if (det) det = (clFinish(c.q) == CL_SUCCESS);
    if (det) det = (clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, nblk * sizeof(Q8Block), y2.data(), 0, nullptr, nullptr) == CL_SUCCESS);
    bool bit_same = det;
    if (det) {
        for (size_t b = 0; b < nblk && bit_same; ++b) {
            if (std::memcmp(y[b].qs, y2[b].qs, 64) != 0) { bit_same = false; std::fprintf(stderr, "[wp23b] quant determinism qs-diff block=%zu\n", b); break; }
            if (elem_match(y[b].d, y2[b].d) == 2 || elem_match(y[b].s, y2[b].s) == 2) {
                bit_same = false;
                std::fprintf(stderr, "[wp23b] quant determinism d/s-diff block=%zu\n", b);
                break;
            }
        }
    }
    clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog);
    // 对拍：门控面（row%8 != 6）gating；UB 边面（row%8 == 6）报告
    const std::string build_opt = qr.build_opt;
    QuantResult fresh;
    fresh.name = qr.name;
    fresh.build_opt = build_opt;
    fresh.ran = true;
    fresh.determinism = bit_same;
    fresh.blocks_per_row = (size_t)blocks_per_row;
    fresh.blocks_total = nblk;
    int shown = 0;
    int shown_ub = 0;
    std::vector<int> gated_bad_list;
    for (size_t b = 0; b < nblk; ++b) {
        const size_t row = b / (size_t)blocks_per_row;
        const bool ubface = (row % 8) == 6;
        const Q8Block& gp = y[b];
        const Q8Block& ep = cpu[b];
        bool qs_ok = true;
        size_t qs_mm = 0;
        for (int i = 0; i < 64; ++i) {
            if (gp.qs[i] != ep.qs[i]) { qs_ok = false; ++qs_mm; }
        }
        const int dm = elem_match(gp.d, ep.d);
        const int sm = elem_match(gp.s, ep.s);
        const bool exact = qs_ok && dm != 2 && sm != 2;
        if (ubface) {
            ++fresh.ub_total;
            if (exact) ++fresh.ub_exact;
            fresh.qs_mm_ub += qs_mm;
            if (dm == 2) ++fresh.d_mm_ub; else if (dm == 1) ++fresh.d_nan_pass_ub;
            if (sm == 2) ++fresh.s_mm_ub; else if (sm == 1) ++fresh.s_nan_pass_ub;
            if (!exact && shown_ub < 3) {
                std::printf("  ubface-example: block=%zu row=%zu class=6 qs_mm=%zu d oracle=%.9g(0x%08x) got=%.9g(0x%08x) s oracle=%.9g(0x%08x) got=%.9g(0x%08x)\n",
                            b, row, qs_mm,
                            (double)ep.d, fbits(ep.d), (double)gp.d, fbits(gp.d),
                            (double)ep.s, fbits(ep.s), (double)gp.s, fbits(gp.s));
                ++shown_ub;
            }
        } else {
            ++fresh.gated_total;
            if (exact) ++fresh.gated_exact;
            fresh.qs_mm_gated += qs_mm;
            if (dm == 2) ++fresh.d_mm_gated; else if (dm == 1) ++fresh.d_nan_pass_gated;
            if (sm == 2) ++fresh.s_mm_gated; else if (sm == 1) ++fresh.s_nan_pass_gated;
            if (!exact && gated_bad_list.size() < 40) gated_bad_list.push_back((int)b);
            if (!exact && shown < 3) {
                std::printf("  gated-mismatch: block=%zu row=%zu qs_mm=%zu d oracle=%.9g(0x%08x) got=%.9g(0x%08x) s oracle=%.9g(0x%08x) got=%.9g(0x%08x)\n",
                            b, row, qs_mm,
                            (double)ep.d, fbits(ep.d), (double)gp.d, fbits(gp.d),
                            (double)ep.s, fbits(ep.s), (double)gp.s, fbits(gp.s));
                ++shown;
            }
        }
    }
    if (!gated_bad_list.empty()) {
        std::printf("  dump[quant]: gated_blocks_not_exact=");
        for (size_t i = 0; i < gated_bad_list.size(); ++i) std::printf("%d%s", gated_bad_list[i], i + 1 < gated_bad_list.size() ? "," : "");
        std::printf("%s\n", gated_bad_list.size() >= 40 ? " (capped at 40)" : "");
    }
    fresh.verdict_gated = (fresh.gated_exact == fresh.gated_total);
    qr = fresh;
    return true;
}

// --probe-semantics：除法/舍入语义面探针（quant 腿冒烟 FAIL 取证后的隔离面；2026-12-12 host 入册）。
// 三组：(a) 除数形态——kernel 参数除 / 变量除 / 常数除（对照 = 强度归约假设面）/ 递归 1/d；
//        (b) rint 平局——±63.5 / ±0.5 / ±1.5 / ±2.5 / 63.5 邻值（RN-even 期望 = 64/-64/0/2/2/-2/63/64）；
//        (c) 全部与宿主 golden（IEEE 除 + std::nearbyint 默认模式）位比对。
// 证据用途：q4_quant_q8_scalar.cl 的「除数映射 + rint 映射」声称的设备实证（host + K40 回带入册）。
void probe_semantics(ClCtx& c) {
    static const char* SRC =
        "kernel void probe(global const float* xy, global float* o, float c127) {\n"
        "    o[0] = xy[0] / c127;      // 参数除数（quant 腿 d127 映射面）\n"
        "    o[1] = xy[1] / xy[2];     // 变量除数（quant 腿 inv = 1/d 同族）\n"
        "    o[2] = xy[3] / 127.0f;    // 常数除数（对照：强度归约假设面）\n"
        "    o[3] = 1.0f / xy[4];      // 递归（变量）\n"
        "    o[4] = rint(63.5f);\n"
        "    o[5] = rint(-63.5f);\n"
        "    o[6] = rint(0.5f);\n"
        "    o[7] = rint(1.5f);\n"
        "    o[8] = rint(2.5f);\n"
        "    o[9] = rint(-2.5f);\n"
        "    o[10] = rint(63.499996f);\n"
        "    o[11] = rint(63.500004f);\n"
        "}\n";
    std::printf("-- probe-semantics: division/rint semantics surface (device: %s)\n", c.dev_name.c_str());
    const float amax52 = 0.00178600522f;   // 冒烟 blk52 实测 amax（取证程序值）
    const float xy[5] = {amax52, 1.0f, 7.0f, amax52, 3.0f};
    std::string opt, lg;
    if (!cl_build_program(c, SRC, "probe-semantics", opt, lg)) {
        std::printf("  build FAILED: %s\n", log_first_line(lg).c_str());
        return;
    }
    const char* srcs[1] = {SRC};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(probe-semantics)")) return;
    e = clBuildProgram(prog, 1, &c.dev, opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(probe-semantics)")) { clReleaseProgram(prog); return; }
    cl_kernel k = clCreateKernel(prog, "probe", &e);
    if (e != CL_SUCCESS || !k) { std::fprintf(stderr, "[wp23b] clCreateKernel(probe): cl_err=%d\n", (int)e); clReleaseProgram(prog); return; }
    cl_mem xb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(xy), (void*)xy, &e);
    cl_mem ob = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, 12 * 4, nullptr, &e);
    const float c127 = 127.0f;
    clSetKernelArg(k, 0, sizeof(cl_mem), &xb);
    clSetKernelArg(k, 1, sizeof(cl_mem), &ob);
    clSetKernelArg(k, 2, sizeof(float), &c127);
    const size_t gdim = 1;
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueNDRangeKernel(probe-semantics)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return; }
    e = clFinish(c.q);
    if (!cl_check(e, "clFinish(probe-semantics)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return; }
    std::vector<float> o(12, 0.0f);
    e = clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, 12 * 4, o.data(), 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueReadBuffer(probe-semantics)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return; }
    clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog);
    // 宿主 golden（IEEE 除 + std::nearbyint 默认 RN-even）
    const float gold[12] = {
        amax52 / 127.0f,          // o[0] 参数除
        1.0f / 7.0f,              // o[1] 变量除
        amax52 / 127.0f,          // o[2] 常数除（同值；设备侧若强度归约将异此 golden）
        1.0f / 3.0f,              // o[3] 递归
        std::nearbyint(63.5f),    // o[4] 期望 64（RN-even）
        std::nearbyint(-63.5f),   // o[5] 期望 -64
        std::nearbyint(0.5f),     // o[6] 期望 0
        std::nearbyint(1.5f),     // o[7] 期望 2
        std::nearbyint(2.5f),     // o[8] 期望 2
        std::nearbyint(-2.5f),    // o[9] 期望 -2
        std::nearbyint(63.499996f),  // o[10] 期望 63
        std::nearbyint(63.500004f),  // o[11] 期望 64
    };
    static const char* const NAMES[12] = {
        "div arg-divisor", "div var-divisor", "div const-divisor", "recip 1/d",
        "rint(63.5)", "rint(-63.5)", "rint(0.5)", "rint(1.5)", "rint(2.5)", "rint(-2.5)",
        "rint(63.499996)", "rint(63.500004)",
    };
    for (int i = 0; i < 12; ++i) {
        const bool match = (fbits(o[i]) == fbits(gold[i])) || (is_nan_f(o[i]) && is_nan_f(gold[i]));
        std::printf("  %-18s device=%.9g(0x%08x) golden=%.9g(0x%08x) %s\n",
                    NAMES[i], (double)o[i], fbits(o[i]), (double)gold[i], fbits(gold[i]), match ? "MATCH" : "MISMATCH");
    }
}

// ---------------------------------------------------------------- 矩阵面（照试点 §3/§4 先例）
struct QSFace { int M, K; uint64_t seed; int iters; };
// quant/swiglu 面 = 4 形状 ×2 iter（seed 20261212）+ 4 seeds @8×2048 = 12 腿/kernel（试点 §4 host 面同构）
static const QSFace QS_FACE[] = {
    {8, 2048, 20261212ULL, 2}, {16, 2048, 20261212ULL, 2}, {1, 128, 20261212ULL, 2}, {64, 8192, 20261212ULL, 2},
    {8, 2048, 1, 1}, {8, 2048, 7, 1}, {8, 2048, 42, 1}, {8, 2048, 20261212ULL, 1},
};
struct SZFace { int N, rows, nz, out_stride; uint64_t seed; int iters; };
// sumz 面 = 5 形状（首项 ×2 iter；含 out_stride=259 填充面）+ 4 seeds = 10 腿
static const SZFace SZ_FACE[] = {
    {8, 256, 2, 256, 20261212ULL, 2}, {16, 128, 3, 128, 20261212ULL, 1}, {1, 64, 7, 64, 20261212ULL, 1},
    {64, 512, 5, 512, 20261212ULL, 1}, {8, 256, 2, 259, 20261212ULL, 1},
    {8, 256, 2, 256, 1, 1}, {8, 256, 2, 256, 7, 1}, {8, 256, 2, 256, 42, 1}, {8, 256, 2, 256, 20261212ULL, 1},
};

}  // namespace

int main(int argc, char** argv) {
    std::string cl_dir = ".";
    std::string kernel_sel = "all";
    int M = 8, K = 2048;            // decode 实形：N≤16 token × D=2048（q4_moe.hpp:1）
    uint64_t seed = 20261212;
    int iters = 1;
    bool matrix = false;
    int fwht_sel = 2;               // 2 = both, 0/1 = 单腿
    bool do_probe = false;
    bool do_probe_sem = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* nm) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", nm); std::exit(2); }
            return argv[++i];
        };
        if (a == "--cl-dir") cl_dir = next("cl_dir");
        else if (a == "--kernel") kernel_sel = next("kernel");
        else if (a == "--m") M = std::atoi(next("m"));
        else if (a == "--k") K = std::atoi(next("k"));
        else if (a == "--seed") seed = std::strtoull(next("seed"), nullptr, 10);
        else if (a == "--iters") iters = std::atoi(next("iters"));
        else if (a == "--matrix") matrix = true;
        else if (a == "--fwht") { const std::string v = next("fwht"); fwht_sel = v == "0" ? 0 : v == "1" ? 1 : 2; }
        else if (a == "--probe-math") do_probe = true;
        else if (a == "--probe-semantics") do_probe_sem = true;
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (kernel_sel != "all" && kernel_sel != "quant" && kernel_sel != "swiglu" && kernel_sel != "sumz") {
        std::fprintf(stderr, "--kernel must be all|quant|swiglu|sumz (got %s)\n", kernel_sel.c_str());
        return 2;
    }
    if (M < 1 || K < 128 || (K % 128) != 0) {
        std::fprintf(stderr, "need M>=1, K>=128, K%%128==0 (got M=%d K=%d)\n", M, K);
        return 2;
    }
    const bool want_quant = (kernel_sel == "all" || kernel_sel == "quant");
    const bool want_swiglu = (kernel_sel == "all" || kernel_sel == "swiglu");
    const bool want_sumz = (kernel_sel == "all" || kernel_sel == "sumz");

    std::printf("== WP2.3 F1 batch-2: quant_q8 / swiglu_mul / sum_z OpenCL vs CPU oracle ==\n");
    std::printf("mode=%s kernel=%s shape: M=%d K=%d seed=%llu iters=%d fwht=%s cl_dir=%s\n",
                matrix ? "matrix" : "single", kernel_sel.c_str(), M, K, (unsigned long long)seed, iters,
                fwht_sel == 2 ? "both" : (fwht_sel == 0 ? "0" : "1"), cl_dir.c_str());

    // 1) OpenCL 设备（一次；证据面 = 设备名/驱动/扩展表）
    ClCtx c;
    if (!cl_pick_gpu(c)) return 2;
    std::printf("device: platform=\"%s\" gpu=\"%s\" vendor=\"%s\" driver=\"%s\" %s\n",
                c.plat_name.c_str(), c.dev_name.c_str(), c.dev_vendor.c_str(), c.drv_ver.c_str(), c.dev_ver.c_str());
    {
        char exts[1400] = {0};
        clGetDeviceInfo(c.dev, CL_DEVICE_EXTENSIONS, sizeof(exts) - 1, exts, nullptr);
        std::string es(exts);
        std::printf("device_extensions: %s\n", es.substr(0, 1200).c_str());
    }
    if (do_probe) { probe_math_surface(c); return 0; }
    if (do_probe_sem) { probe_semantics(c); return 0; }

    // 2) .cl 源
    const std::string src_quant = want_quant ? read_file(cl_dir + "/q4_quant_q8_scalar.cl") : std::string();
    const std::string src_swiglu = want_swiglu ? read_file(cl_dir + "/q4_swiglu_mul_scalar.cl") : std::string();
    const std::string src_sumz = want_sumz ? read_file(cl_dir + "/q4_sum_z_scalar.cl") : std::string();
    if (want_quant && src_quant.empty()) { std::fprintf(stderr, "cannot read %s/q4_quant_q8_scalar.cl\n", cl_dir.c_str()); return 2; }
    if (want_swiglu && src_swiglu.empty()) { std::fprintf(stderr, "cannot read %s/q4_swiglu_mul_scalar.cl\n", cl_dir.c_str()); return 2; }
    if (want_sumz && src_sumz.empty()) { std::fprintf(stderr, "cannot read %s/q4_sum_z_scalar.cl\n", cl_dir.c_str()); return 2; }

    bool all_pass = true;

    // 3) quant + swiglu 腿（共用 M×K 面）
    if (want_quant || want_swiglu) {
        struct Leg { int M, K; uint64_t seed; };
        std::vector<Leg> legs;
        if (matrix) {
            for (const QSFace& f : QS_FACE) {
                for (int it = 0; it < f.iters; ++it) legs.push_back({f.M, f.K, f.seed});
            }
        } else {
            for (int it = 0; it < iters; ++it) legs.push_back({M, K, seed});
        }
        for (size_t li = 0; li < legs.size(); ++li) {
            const Leg& L = legs[li];
            std::vector<float> g, u;
            fill_test_data(g, L.M, L.K, L.seed);
            for (int fwht = 0; fwht <= 1; ++fwht) {
                if (want_quant && (fwht_sel != 2 && fwht_sel != fwht)) continue;
                std::printf("-- leg %zu: kernel=quant fwht=%d shape=%dx%d seed=%llu --\n", li, fwht, L.M, L.K, (unsigned long long)L.seed);
                // CPU oracle：fwht 腿 = cpu::fwht128 前置（q4_moe_cpu.cpp:213-226）+ cpu::quant_q8（:195-211）
                const int blocks_per_row = L.K / 64;
                std::vector<Q8Block> cpu_out((size_t)L.M * blocks_per_row);
                std::vector<float> tmp(L.K);
                for (int r = 0; r < L.M; ++r) {
                    const float* src_row = g.data() + (size_t)r * L.K;
                    Q8Block* dst_row = cpu_out.data() + (size_t)r * blocks_per_row;
                    if (fwht) {
                        strata::q4lite::cpu::fwht128(src_row, tmp.data(), L.K);
                        strata::q4lite::cpu::quant_q8(tmp.data(), dst_row, L.K);
                    } else {
                        strata::q4lite::cpu::quant_q8(src_row, dst_row, L.K);
                    }
                }
                QuantResult qr;
                qr.name = std::string("quant_fwht") + (fwht ? '1' : '0');
                if (!run_quant(c, src_quant, g, L.M, L.K, fwht, cpu_out, qr)) {
                    print_qr(qr);
                    std::fprintf(stderr, "[wp23b] quant variant failed (scalar baseline, no-extension): infrastructure error\n");
                    return 2;
                }
                print_qr(qr);
                all_pass &= qr.verdict_gated;
            }
            if (want_swiglu) {
                std::printf("-- leg %zu: kernel=swiglu shape=%dx%d seed=%llu --\n", li, L.M, L.K, (unsigned long long)L.seed);
                fill_test_data(u, L.M, L.K, L.seed + 1);   // u 面 = seed+1（确定性；文档 §3 登记）
                std::vector<float> oracle((size_t)L.M * L.K);
                for (size_t i = 0; i < oracle.size(); ++i) oracle[i] = strata::q4lite::q4_swiglu(g[i], u[i], 0.0f, 0);
                VariantResult vr;
                vr.name = "swiglu";
                if (!run_swiglu(c, src_swiglu, g, u, oracle, L.M, L.K, vr)) {
                    print_vr(vr);
                    std::fprintf(stderr, "[wp23b] swiglu variant failed (scalar baseline): infrastructure error\n");
                    return 2;
                }
                print_vr(vr);
                all_pass &= vr.verdict && vr.determinism;
            }
        }
    }

    // 4) sumz 腿
    if (want_sumz) {
        struct Leg { int N, rows, nz, out_stride; uint64_t seed; };
        std::vector<Leg> legs;
        if (matrix) {
            for (const SZFace& f : SZ_FACE) {
                for (int it = 0; it < f.iters; ++it) legs.push_back({f.N, f.rows, f.nz, f.out_stride, f.seed});
            }
        } else {
            legs.push_back({M, K, 2, K, seed});   // 单形状模式：N=M rows=K nz=2 out_stride=K
        }
        for (size_t li = 0; li < legs.size(); ++li) {
            const Leg& L = legs[li];
            if (L.N < 1 || L.rows < 1 || L.nz < 1 || L.out_stride < L.rows) {
                std::fprintf(stderr, "sumz leg invalid: N=%d rows=%d nz=%d out_stride=%d\n", L.N, L.rows, L.nz, L.out_stride);
                return 2;
            }
            std::printf("-- leg %zu: kernel=sumz N=%d rows=%d nz=%d out_stride=%d seed=%llu --\n",
                        li, L.N, L.rows, L.nz, L.out_stride, (unsigned long long)L.seed);
            // part 布局 [nz][N*rows]：fill 面 = nz*N 行 × rows 列（行类跨 plane 分布）
            std::vector<float> part;
            fill_test_data(part, L.nz * L.N, L.rows, L.seed);
            const size_t zstride = (size_t)L.N * L.rows;
            // oracle = 内联固定序和（无既有 CPU 体；3 行可审计 = 文档 §3 注）
            std::vector<float> oracle((size_t)L.N * L.rows);
            for (int t = 0; t < L.N; ++t) {
                for (int r = 0; r < L.rows; ++r) {
                    const size_t i = (size_t)t * L.rows + r;
                    float a = part[i];
                    for (int z = 1; z < L.nz; ++z) a += part[(size_t)z * zstride + i];
                    oracle[(size_t)t * L.rows + r] = a;
                }
            }
            VariantResult vr;
            vr.name = "sumz";
            if (!run_sumz(c, src_sumz, part, L.nz, zstride, L.N, L.rows, L.out_stride, oracle, vr)) {
                print_vr(vr);
                std::fprintf(stderr, "[wp23b] sumz variant failed (scalar baseline): infrastructure error\n");
                return 2;
            }
            print_vr(vr);
            all_pass &= vr.verdict && vr.determinism;
        }
    }

    std::printf("OVERALL: %s (criterion = bit-exact vs CPU oracle; quant UB-edge face (row-class 6) reported not gated; NaN==NaN payload-agnostic; determinism reported)\n",
                all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}