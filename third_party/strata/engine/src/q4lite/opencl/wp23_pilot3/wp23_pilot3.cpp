// wp23_pilot3.cpp — WP2.3 F1 批次三：k_halo_finite97 / div255(k_div255) / k_halo_ple_seed_dequant 的 host glue + parity 对拍 harness。
// ============================================================================
// 范围（任务书 WP2.3 批次三，照试点/批次二先例刻意小）：
//   - 只服务批次三 scalar 腿三件：../q4_halo_finite97_scalar.cl / ../q4_div255_scalar.cl /
//     ../q4_halo_ple_seed_dequant_scalar.cl（.. = opencl/）；不接全引擎；批次一/二资产只读。
//   - CL 类型单源 = OpenCL-Headers <CL/cl.h>（审计 §4.1）；设备侧链接面 = third_party/opencl-stub
//     （审计 S26；host 档运行需 TONGYILITE_LIBOPENCL 指向 ICD loader，见同目录 README.md）。
//   - CPU oracle（三件皆 harness 内联，无既有 cpu:: 体可引——如实登记文档 §3）：
//       finite97 腿 = std::isfinite 对同一步长子采样集 {t*97 + k*bdim*97} 直译（控制面非数学核）；
//       div255 腿   = (float)u / 255.0f（host IEEE 真除；q4_moe_test.cpp:104-115 同判 oracle）；
//       ple 腿      = host fp16→fp32（ldexp 双精度精确构造，独立于 .cl 位操作实现 → 两实现互证）
//                     + int8 符号扩展 + 单乘（IEEE）。
//   - 本 TU 只调用/内联 oracle，不复制 .cl 数学。
// 判据（容差登记 = docs/WP2.3_F1批次三_20261212.md §3，风格照批次二 §3 + HOST_TEST_MATRIX §4.1）：
//   主判据 = 位 Exact（div255/ple：全元素门控；finite97：flag 位一致 0/1）。
//   NaN==NaN 显式通过（payload 可异）；inf 需同号同位；FAIL 时全分布报告（元素/ULP/rel、前 3 失配位型），
//   不自造阈值。determinism = 同参数二次运行位一致（**入 gating**——批次二先例）。
//   ple 的 seed_idx < 0 槽 = 原核早退不写（:234-235）→ 该槽不入对拍（host 侧补路语义，登记 §3）。
// 退出码：0 = 所有可跑腿过判据；1 = parity 失败；2 = 基础设施失败（无设备/构建失败/参数错）。
// ============================================================================
#include <CL/cl.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- splitmix64 PRNG（确定性数据源，试点/批次二同型）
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
    float uni() { return (float)((double)(next() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }
    int rint(int lo, int hi) { return lo + (int)(next() % (uint64_t)(hi - lo + 1)); }   // [lo, hi]
};

// ---------------------------------------------------------------- float 位级工具（试点/批次二同型）
inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline bool is_nan_f(float f) { return std::isnan(f); }
inline bool is_inf_f(float f) { return std::isinf(f); }

inline uint64_t ulp_dist(float a, float b) {
    uint32_t ua = fbits(a), ub = fbits(b);
    if ((ua & 0x7FFFFFFFu) == 0) ua = 0;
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
    if (is_inf_f(o) || is_inf_f(e)) {
        return (is_inf_f(o) && is_inf_f(e) && fbits(o) == fbits(e)) ? 0 : 2;
    }
    return fbits(o) == fbits(e) ? 0 : 2;
}

inline std::string log_first_line(const std::string& s) {
    size_t p = s.find('\n');
    return p == std::string::npos ? s : s.substr(0, p);
}

// ---------------------------------------------------------------- OpenCL 最小 glue（试点/批次二同型，只服务批次三 kernel）
struct ClCtx {
    cl_platform_id plat = nullptr;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    std::string dev_name;
    std::string dev_vendor;
    cl_device_type dev_type = 0;
    uint32_t max_mem = 0;
    int max_compute_units = 0;
    size_t max_workitem_dims = 0;
    size_t max_workgroup_size = 0;
    bool local_mem_type = false;
    std::vector<std::string> extensions;
};

bool cl_check(cl_int e, const char* what) {
    if (e == CL_SUCCESS) return true;
    std::fprintf(stderr, "[wp23b3] %s: cl_err=%d\n", what, (int)e);
    return false;
}

bool cl_pick_gpu(ClCtx& c) {
    cl_uint nplat = 0;
    if (!cl_check(clGetPlatformIDs(0, nullptr, &nplat), "clGetPlatformIDs(count)") || nplat == 0) {
        std::fprintf(stderr, "[wp23b3] no OpenCL platform\n");
        return false;
    }
    std::vector<cl_platform_id> plats(nplat);
    clGetPlatformIDs(nplat, plats.data(), nullptr);
    for (cl_platform_id p : plats) {
        size_t sz = 0;
        clGetPlatformInfo(p, CL_PLATFORM_NAME, 0, nullptr, &sz);
        std::string nm(sz, '\0');
        if (sz) clGetPlatformInfo(p, CL_PLATFORM_NAME, sz, nm.data(), nullptr);
        cl_uint ndev = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) continue;
        std::vector<cl_device_id> dev(ndev);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, ndev, dev.data(), nullptr);
        for (cl_device_id d : dev) {
            size_t sz2 = 0;
            clGetDeviceInfo(d, CL_DEVICE_NAME, 0, nullptr, &sz2);
            std::string nm2(sz2, '\0');
            if (sz2) clGetDeviceInfo(d, CL_DEVICE_NAME, sz2, nm2.data(), nullptr);
            if (nm2.find("Intel") != std::string::npos) continue;   // 主机 face 上 CPU 软件光栅面非对拍目标
            c.plat = p;
            c.dev = d;
            break;
        }
        if (c.dev) break;
    }
    if (!c.dev) {
        std::fprintf(stderr, "[wp23b3] no GPU device found\n");
        return false;
    }
    cl_int e = 0;
    c.ctx = clCreateContext(nullptr, 1, &c.dev, nullptr, nullptr, &e);
    if (!cl_check(e, "clCreateContext")) return false;
    c.q = clCreateCommandQueue(c.ctx, c.dev, 0, &e);
    if (!cl_check(e, "clCreateCommandQueue")) return false;
    auto strprop = [&](cl_device_info info, std::string& out) {
        size_t sz = 0;
        clGetDeviceInfo(c.dev, info, 0, nullptr, &sz);
        out.resize(sz);
        if (sz) clGetDeviceInfo(c.dev, info, sz, out.data(), nullptr);
    };
    strprop(CL_DEVICE_NAME, c.dev_name);
    strprop(CL_DEVICE_VENDOR, c.dev_vendor);
    clGetDeviceInfo(c.dev, CL_DEVICE_TYPE, sizeof(c.dev_type), &c.dev_type, nullptr);
    clGetDeviceInfo(c.dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(c.max_mem), &c.max_mem, nullptr);
    clGetDeviceInfo(c.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(c.max_compute_units), &c.max_compute_units, nullptr);
    clGetDeviceInfo(c.dev, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(c.max_workitem_dims), &c.max_workitem_dims, nullptr);
    clGetDeviceInfo(c.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(c.max_workgroup_size), &c.max_workgroup_size, nullptr);
    clGetDeviceInfo(c.dev, CL_DEVICE_LOCAL_MEM_TYPE, sizeof(c.local_mem_type), &c.local_mem_type, nullptr);
    size_t esz = 0;
    clGetDeviceInfo(c.dev, CL_DEVICE_EXTENSIONS, 0, nullptr, &esz);
    std::string ext(esz, '\0');
    if (esz) clGetDeviceInfo(c.dev, CL_DEVICE_EXTENSIONS, esz, ext.data(), nullptr);
    size_t pos = 0;
    while (pos < ext.size()) {
        size_t nx = ext.find(' ', pos);
        if (nx == std::string::npos) nx = ext.size();
        std::string tok = ext.substr(pos, nx - pos);
        if (!tok.empty() && tok[0] == ' ') tok.erase(0, 1);
        while (!tok.empty() && tok[0] == ' ') tok.erase(0, 1);
        if (!tok.empty()) c.extensions.push_back(tok);
        pos = nx + 1;
    }
    return true;
}

// 构建阶梯（照 probes/gpu/cl_probe.c:182-187 + 批次二先例）：-cl-std=CL3.0 → CL2.0 → CL1.2；
// 全档失败时回退无 -cl-std。scalar 腿只用 OpenCL C 1.2 核心内建（无扩展依赖）→ CL1.2 应可编译。
bool cl_build_program(ClCtx& c, const std::string& src, const char* tag, std::string& opt_out, std::string& log_out) {
    static const char* kOpts[] = {"-cl-std=CL3.0", "-cl-std=CL2.0", "-cl-std=CL1.2", ""};
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource")) return false;
    bool ok = false;
    for (const char* opt : kOpts) {
        log_out.clear();
        e = clBuildProgram(prog, 1, &c.dev, opt, nullptr, nullptr);
        if (e == CL_SUCCESS) {
            ok = true;
            opt_out = opt;
            break;
        }
        size_t ll = 0;
        clGetProgramBuildInfo(prog, c.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ll);
        log_out.resize(ll);
        if (ll) clGetProgramBuildInfo(prog, c.dev, CL_PROGRAM_BUILD_LOG, ll, log_out.data(), nullptr);
        std::fprintf(stderr, "[wp23b3] build(%s, %s) failed: %s\n", tag, opt[0] ? opt : "(none)", log_first_line(log_out).c_str());
    }
    if (!ok) {
        clReleaseProgram(prog);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- --probe-math：批次三 scalar 腿所用 OpenCL C 内建面声明探针
// （试点 --probe-shuffle / 批次二 --probe-math 同构）。逐函数编译，报 OK / 失败首行。
void probe_math_surface(ClCtx& c) {
    struct FuncProbe { const char* name; const char* body; };
    static const FuncProbe PROBES[] = {
        // 批次三新增声明面：finite97 的 isfinite 系 + ple 的 uchar/位运算/静态 inline/while
        {"isfinite", "kernel void p(global const float* i, global float* o){ o[0] = isfinite(i[0]) ? 1.0f : 0.0f; }\n"},
        {"isinf", "kernel void p(global const float* i, global float* o){ o[0] = isinf(i[0]) ? 1.0f : 0.0f; }\n"},
        {"isnan", "kernel void p(global const float* i, global float* o){ o[0] = isnan(i[0]) ? 1.0f : 0.0f; }\n"},
        {"fma", "kernel void p(global const float* i, global float* o){ o[0] = fma(i[0], i[1], i[2]); }\n"},
        {"fabs", "kernel void p(global const float* i, global float* o){ o[0] = fabs(i[0]); }\n"},
        {"fmax-fmin", "kernel void p(global const float* i, global float* o){ o[0] = fmax(i[0], i[1]); o[1] = fmin(i[0], i[1]); }\n"},
        {"floor", "kernel void p(global const float* i, global float* o){ o[0] = floor(i[0]); }\n"},
        {"as_float", "kernel void p(global const uint* i, global float* o){ o[0] = as_float(i[0]); }\n"},
        {"as_uint", "kernel void p(global const float* i, global uint* o){ o[0] = as_uint(i[0]); }\n"},
        {"uint-bitops", "kernel void p(global const uint* i, global uint* o){ uint a = i[0], b = i[1] & 15u; o[0] = ((a >> b) & (a << b)) | (a ^ i[1]) | (~a & 0xFFFFu); }\n"},
        {"int-cast", "kernel void p(global const float* i, global int* o){ o[0] = (int)i[0]; }\n"},
        {"uint-cast", "kernel void p(global const float* i, global uint* o){ o[0] = (uint)i[0]; }\n"},
        {"uchar-schar", "kernel void p(global const uchar* i, global float* o){ o[0] = (float)(int)(signed char)i[0]; }\n"},
        {"static-inline", "static inline float f(float x){ return x * 2.0f; }\nkernel void p(global const float* i, global float* o){ o[0] = f(i[0]); }\n"},
        {"while-loop", "kernel void p(global const uint* i, global uint* o){ uint m = i[0] & 0x3FFu, q = 0u, t = m >> 1u; while (t != 0u) { t >>= 1u; ++q; } o[0] = q; }\n"},
        // 批次二已证面（回归参照）：nearbyint / struct+global-ptr
        {"nearbyint", "kernel void p(global const float* i, global float* o){ o[0] = nearbyint(i[0]); }\n"},
    };
    std::printf("-- probe-math: batch-3 scalar built-in declaration surface (device: %s)\n", c.dev_name.c_str());
    for (const auto& fp : PROBES) {
        std::string opt, lg;
        if (cl_build_program(c, fp.body, fp.name, opt, lg)) {
            std::printf("  %-16s OK (%s)\n", fp.name, opt.c_str());
        } else {
            std::printf("  %-16s BUILD-FAIL: %s\n", fp.name, log_first_line(lg).c_str());
        }
    }
    // 复合格：global struct 指针 + uchar 数组读（ple 腿 Q8_0 块面）
    {
        const std::string src =
            "typedef struct { unsigned short sc; signed char q[32]; } PB34;\n"
            "kernel void probe(global const PB34* rows, global float* o) {\n"
            "    PB34* r = (PB34*)(rows + get_global_id(0));\n"
            "    o[0] = (float)(int)r->q[get_local_id(0) & 31u] * (float)r->sc;\n"
            "}\n";
        std::string opt, lg;
        if (cl_build_program(c, src, "struct34-surface", opt, lg)) {
            std::printf("  %-16s OK (%s)\n", "struct34+uchar", opt.c_str());
        } else {
            std::printf("  %-16s OTHER: %s\n", "struct34+uchar", log_first_line(lg).c_str());
        }
    }
}

// ---------------------------------------------------------------- --probe-semantics：批次三除法语义面探针
// div255 腿的唯一除法 = rcp = 1.0f / 255.0f（常数/常数，编译期折叠）。批次二实测「运行数 / 常数除」
// 非一致 IEEE（文档 §5.3）；本探针实证「常数/常数」折叠面是否 IEEE（host golden = fl(1/255)）。
// 参照组：运行数/常数、运行数/运行数、递归（批次二同型，回归参照）。
void probe_semantics(ClCtx& c) {
    static const char* SRC =
        "kernel void probe(global const float* xy, global float* o) {\n"
        "    o[0] = 1.0f / 255.0f;     // div255 rcp：常数/常数（编译期折叠面；golden = fl(1/255)）\n"
        "    o[1] = xy[0] / 255.0f;    // 运行数 / 常数除（参照：批次二 §5.3 非一致面）\n"
        "    o[2] = xy[1] / xy[2];     // 运行数 / 运行数（参照）\n"
        "    o[3] = 1.0f / xy[3];      // 递归（变量；参照）\n"
        "    o[4] = 256.0f / 255.0f;   // 常数/常数（对照：div255 尾步同族）\n"
        "}\n";
    std::printf("-- probe-semantics: batch-3 division semantics surface (device: %s)\n", c.dev_name.c_str());
    const float xy[4] = {0.00178600522f, 1.0f, 7.0f, 3.0f};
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
    if (e != CL_SUCCESS || !k) { std::fprintf(stderr, "[wp23b3] clCreateKernel(probe): cl_err=%d\n", (int)e); clReleaseProgram(prog); return; }
    cl_mem xb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(xy), (void*)xy, &e);
    cl_mem ob = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, 5 * 4, nullptr, &e);
    clSetKernelArg(k, 0, sizeof(cl_mem), &xb);
    clSetKernelArg(k, 1, sizeof(cl_mem), &ob);
    const size_t gdim = 1;
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &gdim, nullptr, 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueNDRangeKernel(probe-semantics)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return; }
    e = clFinish(c.q);
    if (!cl_check(e, "clFinish(probe-semantics)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return; }
    std::vector<float> o(5, 0.0f);
    e = clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, 5 * 4, o.data(), 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueReadBuffer(probe-semantics)")) { clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog); return; }
    // host golden（IEEE 除 / 编译期常数折叠参照）
    const float g0 = 1.0f / 255.0f;          // fl(1/255)
    const float g1 = xy[0] / 255.0f;
    const float g2 = xy[1] / xy[2];
    const float g3 = 1.0f / xy[3];
    const float g4 = 256.0f / 255.0f;
    const float golden[5] = {g0, g1, g2, g3, g4};
    const char* labels[5] = {"div255-rcp 1/255 const/const", "run/const 255", "run/run", "recip 1/x", "const/const 256/255"};
    int mism = 0;
    for (int i = 0; i < 5; ++i) {
        const bool bit_ok = fbits(o[i]) == fbits(golden[i]);
        const uint64_t u = bit_ok ? 0 : ulp_dist(o[i], golden[i]);
        if (!bit_ok) ++mism;
        std::printf("  o[%d] %-30s dev=%.9g(0x%08x) golden=%.9g(0x%08x) ulp=%llu %s\n", i, labels[i],
                    (double)o[i], fbits(o[i]), (double)golden[i], fbits(golden[i]), (unsigned long long)u,
                    bit_ok ? "MATCH" : "MISMATCH");
    }
    std::printf("  semantics mismatches = %d / 5 (host IEEE golden; div255 rcp = 项 0)\n", mism);
    clReleaseKernel(k); clReleaseMemObject(xb); clReleaseMemObject(ob); clReleaseProgram(prog);
}

// ---------------------------------------------------------------- host fp16→fp32 oracle（ple 腿；独立于 .cl 位操作实现）
// IEEE-754 binary16 → binary32 精确（fp16 值域 ⊂ fp32）。用 ldexp 双精度精确构造（与 .cl 的位重建互证）。
inline float host_half_to_float(uint32_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0x1F) {
        if (mant == 0) return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        return std::numeric_limits<float>::quiet_NaN();
    }
    double v;
    if (exp == 0) {
        v = std::ldexp((double)mant, -24);                                  // 次正规：mant × 2^-24
    } else {
        v = std::ldexp(1.0 + (double)mant / 1024.0, (int)exp - 15);         // 正规：(1+mant/1024) × 2^(exp-15)
    }
    return (float)(sign ? -v : v);
}

// ---------------------------------------------------------------- 浮面子对拍（div255/ple 腿；批次二 compare 同构）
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

FloatStats compare_surf(const float* got, size_t got_stride, const float* exp, size_t exp_stride, int M, int K, const char* name) {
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
    const FloatStats& fs = vr.st;
    std::printf("  elements=%zu rows=%zu rows_bitexact=%zu elem_mismatch=%zu nan_pass=%zu inf_mismatch=%zu "
                "finite_bit_mismatch=%zu max_ulp=%llu max_rel=%.6g\n",
                fs.elements, fs.rows, fs.rows_bitexact, fs.elem_mismatch, fs.nan_pass, fs.inf_mismatch,
                fs.finite_bit_mismatch, (unsigned long long)fs.max_ulp, fs.max_rel);
    std::printf("  determinism=%s verdict=%s\n", vr.determinism ? "BITEXACT" : "DIFF", vr.verdict ? "PASS" : "FAIL");
    if (!vr.verdict) std::printf("  note: verdict FAIL = parity mismatch vs CPU oracle (distribution above; no threshold invented)\n");
}

// ---------------------------------------------------------------- finite97 腿 runner（flag 标量对拍）
struct F97Face { int n_rows, V; uint64_t seed; int inject; };   // inject: 0=全有限 1=nan子采样 2=+inf子采样 3=-inf子采样 4=非子采样位置

// host oracle：同一步长子采样集 {t*97 + k*bdim*97} 的 isfinite 直译（bdim = 256 = kernel local）
bool finite97_oracle(const std::vector<float>& lg, int n_rows, int V, int bdim) {
    for (int row = 0; row < n_rows; ++row) {
        for (int t = 0; t < bdim; ++t) {
            for (int i = t * 97; i < V; i += bdim * 97) {
                if (!std::isfinite(lg[(size_t)row * V + (size_t)i])) return true;
            }
        }
    }
    return false;
}

void run_finite97_face(ClCtx& c, const std::string& src, const F97Face& F, bool& verdict, bool& determinism) {
    Rng rng(F.seed);
    const int bdim = 256;
    std::vector<float> lg((size_t)F.n_rows * F.V, 0.0f);
    for (auto& v : lg) v = rng.uni() * 3.0f;
    // 注入：子采样位置（i = t*97 + k*bdim*97）或非子采样位置（i=1）
    const bool sub_inject = (F.inject >= 1 && F.inject <= 3);
    if (F.inject == 1) lg[(size_t)0 * F.V + 0] = std::numeric_limits<float>::quiet_NaN();          // row0 i=0（子采样 t=0,k=0）
    else if (F.inject == 2) lg[(size_t)0 * F.V + 97 * 3] = std::numeric_limits<float>::infinity();  // row0 i=291（子采样 t=3,k=0）
    else if (F.inject == 3) lg[(size_t)1 * F.V + 0] = -std::numeric_limits<float>::infinity();     // row1 i=0（子采样）
    else if (F.inject == 4) lg[(size_t)0 * F.V + 1] = std::numeric_limits<float>::quiet_NaN();     // row0 i=1（非子采样 → flag 应仍 0）
    (void)sub_inject;
    const bool expected = finite97_oracle(lg, F.n_rows, F.V, bdim);

    std::string log;
    std::string opt;
    if (!cl_build_program(c, src, "k_halo_finite97_scalar", opt, log)) {
        std::printf("  finite97 build FAILED: %s\n", log_first_line(log).c_str());
        verdict = false; determinism = false;
        return;
    }
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(finite97)")) { verdict = false; determinism = false; return; }
    e = clBuildProgram(prog, 1, &c.dev, opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(finite97)")) { clReleaseProgram(prog); verdict = false; determinism = false; return; }
    cl_kernel k = clCreateKernel(prog, "k_halo_finite97_scalar", &e);
    if (e != CL_SUCCESS || !k) { std::fprintf(stderr, "[wp23b3] clCreateKernel(finite97): cl_err=%d\n", (int)e); clReleaseProgram(prog); verdict = false; determinism = false; return; }

    auto run_once = [&](int* got_flag) -> bool {
        cl_mem lb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, lg.size() * 4, (void*)lg.data(), &e);
        if (!cl_check(e, "clCreateBuffer(finite97 lg)")) { clReleaseKernel(k); clReleaseProgram(prog); return false; }
        int zero = 0;
        cl_mem fb = clCreateBuffer(c.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int), &zero, &e);   // 镜像 cudaMemsetAsync(d_fin,0)
        if (!cl_check(e, "clCreateBuffer(finite97 flag)")) { clReleaseMemObject(lb); clReleaseKernel(k); clReleaseProgram(prog); return false; }
        clSetKernelArg(k, 0, sizeof(cl_mem), &lb);
        clSetKernelArg(k, 1, sizeof(int), &F.V);
        clSetKernelArg(k, 2, sizeof(cl_mem), &fb);
        const size_t gdim[1] = {(size_t)F.n_rows * bdim};
        const size_t ldim[1] = {(size_t)bdim};
        e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, gdim, ldim, 0, nullptr, nullptr);
        if (!cl_check(e, "clEnqueueNDRangeKernel(finite97)")) { clReleaseMemObject(lb); clReleaseMemObject(fb); clReleaseKernel(k); clReleaseProgram(prog); return false; }
        e = clFinish(c.q);
        if (!cl_check(e, "clFinish(finite97)")) { clReleaseMemObject(lb); clReleaseMemObject(fb); clReleaseKernel(k); clReleaseProgram(prog); return false; }
        e = clEnqueueReadBuffer(c.q, fb, CL_TRUE, 0, sizeof(int), got_flag, 0, nullptr, nullptr);
        clReleaseMemObject(lb); clReleaseMemObject(fb);
        if (!cl_check(e, "clEnqueueReadBuffer(finite97)")) { clReleaseKernel(k); clReleaseProgram(prog); return false; }
        return true;
    };

    int flag1 = -1, flag2 = -1;
    const bool ok1 = run_once(&flag1);
    const bool ok2 = run_once(&flag2);   // determinism 腿
    clReleaseKernel(k); clReleaseProgram(prog);
    if (!ok1 || !ok2) { verdict = false; determinism = false; return; }
    determinism = (flag1 == flag2);
    verdict = (flag1 == (expected ? 1 : 0)) && determinism;
    std::printf("  finite97 face rows=%d V=%d seed=%llu inject=%d → expected_flag=%d got_flag=%d %s determinism=%s\n",
                F.n_rows, F.V, (unsigned long long)F.seed, F.inject, expected ? 1 : 0, flag1,
                verdict ? "PASS" : "FAIL", determinism ? "BITEXACT" : "DIFF");
}

// ---------------------------------------------------------------- div255 腿 runner（256 元素面 + determinism）
void run_div255(ClCtx& c, const std::string& src, int iters, VariantResult& vr) {
    vr.name = "div255";
    std::string log;
    if (!cl_build_program(c, src, "k_div255_scalar", vr.build_opt, log)) {
        vr.build_log_head = log.substr(0, 2200);
        return;
    }
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(div255)")) return;
    e = clBuildProgram(prog, 1, &c.dev, vr.build_opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(div255)")) { clReleaseProgram(prog); return; }
    cl_kernel k = clCreateKernel(prog, "k_div255_scalar", &e);
    if (e != CL_SUCCESS || !k) { std::fprintf(stderr, "[wp23b3] clCreateKernel(div255): cl_err=%d\n", (int)e); clReleaseProgram(prog); return; }

    std::vector<float> first(256, 0.0f), last(256, 0.0f);
    bool ok = true;
    for (int it = 0; it < iters && ok; ++it) {
        cl_mem ob = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, 256 * 4, nullptr, &e);
        if (!cl_check(e, "clCreateBuffer(div255)")) { ok = false; break; }
        clSetKernelArg(k, 0, sizeof(cl_mem), &ob);
        const size_t gdim[1] = {256};
        const size_t ldim[1] = {256};
        e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, gdim, ldim, 0, nullptr, nullptr);
        if (!cl_check(e, "clEnqueueNDRangeKernel(div255)")) { clReleaseMemObject(ob); ok = false; break; }
        e = clFinish(c.q);
        if (!cl_check(e, "clFinish(div255)")) { clReleaseMemObject(ob); ok = false; break; }
        std::vector<float>& dst = (it == 0) ? first : last;
        e = clEnqueueReadBuffer(c.q, ob, CL_TRUE, 0, 256 * 4, dst.data(), 0, nullptr, nullptr);
        clReleaseMemObject(ob);
        if (!cl_check(e, "clEnqueueReadBuffer(div255)")) { ok = false; break; }
    }
    clReleaseKernel(k); clReleaseProgram(prog);
    if (!ok) return;

    std::vector<float> oracle(256);
    for (int u = 0; u < 256; ++u) oracle[u] = (float)u / 255.0f;   // q4_moe_test.cpp:113 同判 oracle
    vr.st = compare_surf(first.data(), 1, oracle.data(), 1, 1, 256, "div255");
    vr.determinism = true;
    for (int u = 0; u < 256; ++u) if (fbits(first[u]) != fbits(last[u])) { vr.determinism = false; break; }
    vr.ran = true;
    vr.verdict = vr.st.verdict && vr.determinism;
}

// ---------------------------------------------------------------- ple_seed 腿 runner（面 + fp16 全表 + determinism）
struct PLEFace { int n_slots, head_dim; uint64_t seed; int scale_mode; };   // scale_mode: 0=正规 1=边界 2=随机位型

// 生成 Q8_0 表 + seed_idx + oracle。返回 ple_emb oracle [n_slots × head_dim]，active[slot] = seed_idx[slot] >= 0。
void ple_gen(const PLEFace& F, std::vector<uint8_t>& q8_rows, std::vector<int>& seed_idx, std::vector<float>& oracle, std::vector<char>& active) {
    const int n_groups = F.head_dim / 32;
    const int row_bytes = n_groups * 34;
    const int n_q8_rows = 64;   // 种子行池
    Rng rng(F.seed);
    q8_rows.assign((size_t)n_q8_rows * row_bytes, 0);
    seed_idx.assign(F.n_slots, -1);
    oracle.assign((size_t)F.n_slots * F.head_dim, 0.0f);
    active.assign(F.n_slots, 0);

    // 固定边界 fp16 位型表
    static const uint32_t kEdge[10] = {0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x7FFF};

    auto gen_scale = [&](int mode) -> uint32_t {
        if (mode == 1) return kEdge[rng.rint(0, 9)];
        if (mode == 2) return rng.next() & 0xFFFF;
        // mode 0：正规数（exp ∈ [1,30]）
        const uint32_t exp = rng.rint(1, 30);
        const uint32_t mant = rng.rint(0, 1023);
        const uint32_t sign = rng.rint(0, 1);
        return (sign << 15) | (exp << 10) | mant;
    };

    // 1) Q8_0 表行一次性生成（与 slot 解耦——多 slot 共享同一种子行时内容一致，oracle 与核读同值）
    for (int r = 0; r < n_q8_rows; ++r) {
        uint8_t* row = q8_rows.data() + (size_t)r * row_bytes;
        for (int b = 0; b < n_groups; ++b) {
            const uint32_t sc_bits = gen_scale(F.scale_mode);
            row[b * 34 + 0] = (uint8_t)(sc_bits & 0xFF);
            row[b * 34 + 1] = (uint8_t)((sc_bits >> 8) & 0xFF);
            for (int l = 0; l < 32; ++l) row[b * 34 + 2 + l] = (uint8_t)(int8_t)rng.rint(-128, 127);
        }
    }
    // 2) 每 slot：seed_idx（随机种子行；边界模式末槽 -1 测早退）+ oracle（读该行反量化）
    for (int slot = 0; slot < F.n_slots; ++slot) {
        const int idx = (F.scale_mode == 1 && slot == F.n_slots - 1) ? -1 : rng.rint(0, n_q8_rows - 1);
        seed_idx[slot] = idx;
        if (idx < 0) { active[slot] = 0; continue; }
        active[slot] = 1;
        const uint8_t* row = q8_rows.data() + (size_t)idx * row_bytes;
        for (int d = 0; d < F.head_dim; ++d) {
            const int b = d >> 5, l = d & 31;
            const uint32_t sc_bits = (uint32_t)row[b * 34] | ((uint32_t)row[b * 34 + 1] << 8);
            const float sc = host_half_to_float(sc_bits);
            const int qraw = (int)row[b * 34 + 2 + l];
            const int q = qraw > 127 ? qraw - 256 : qraw;
            oracle[(size_t)slot * F.head_dim + d] = sc * (float)q;
        }
    }
}

void run_ple_face(ClCtx& c, const std::string& src, const PLEFace& F, bool& verdict, bool& determinism, FloatStats& st_out) {
    std::vector<uint8_t> q8_rows;
    std::vector<int> seed_idx;
    std::vector<float> oracle;
    std::vector<char> active;
    ple_gen(F, q8_rows, seed_idx, oracle, active);
    const int n_groups = F.head_dim / 32;
    const int row_bytes = n_groups * 34;

    std::string log, opt;
    if (!cl_build_program(c, src, "k_halo_ple_seed_dequant_scalar", opt, log)) {
        std::printf("  ple build FAILED: %s\n", log_first_line(log).c_str());
        verdict = false; determinism = false;
        return;
    }
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(ple)")) { verdict = false; determinism = false; return; }
    e = clBuildProgram(prog, 1, &c.dev, opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(ple)")) { clReleaseProgram(prog); verdict = false; determinism = false; return; }
    cl_kernel k = clCreateKernel(prog, "k_halo_ple_seed_dequant_scalar", &e);
    if (e != CL_SUCCESS || !k) { std::fprintf(stderr, "[wp23b3] clCreateKernel(ple): cl_err=%d\n", (int)e); clReleaseProgram(prog); verdict = false; determinism = false; return; }

    auto run_once = [&](std::vector<float>& out) -> bool {
        std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());   // 哨兵：未写槽 = NaN（早退槽不判）
        cl_mem qb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, q8_rows.size(), (void*)q8_rows.data(), &e);
        if (!cl_check(e, "clCreateBuffer(ple q8)")) { clReleaseKernel(k); clReleaseProgram(prog); return false; }
        cl_mem sb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, seed_idx.size() * 4, (void*)seed_idx.data(), &e);
        if (!cl_check(e, "clCreateBuffer(ple seed_idx)")) { clReleaseMemObject(qb); clReleaseKernel(k); clReleaseProgram(prog); return false; }
        cl_mem eb = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, out.size() * 4, nullptr, &e);
        if (!cl_check(e, "clCreateBuffer(ple emb)")) { clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseKernel(k); clReleaseProgram(prog); return false; }
        clSetKernelArg(k, 0, sizeof(cl_mem), &qb);
        clSetKernelArg(k, 1, sizeof(int), &row_bytes);
        clSetKernelArg(k, 2, sizeof(int), &F.head_dim);
        clSetKernelArg(k, 3, sizeof(cl_mem), &sb);
        clSetKernelArg(k, 4, sizeof(cl_mem), &eb);
        const size_t gdim[1] = {(size_t)F.n_slots * F.head_dim};
        const size_t ldim[1] = {(size_t)F.head_dim};
        e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, gdim, ldim, 0, nullptr, nullptr);
        if (!cl_check(e, "clEnqueueNDRangeKernel(ple)")) { clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseMemObject(eb); clReleaseKernel(k); clReleaseProgram(prog); return false; }
        e = clFinish(c.q);
        if (!cl_check(e, "clFinish(ple)")) { clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseMemObject(eb); clReleaseKernel(k); clReleaseProgram(prog); return false; }
        e = clEnqueueReadBuffer(c.q, eb, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr);
        clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseMemObject(eb);
        if (!cl_check(e, "clEnqueueReadBuffer(ple)")) { clReleaseKernel(k); clReleaseProgram(prog); return false; }
        return true;
    };

    std::vector<float> got((size_t)F.n_slots * F.head_dim, 0.0f), got2(got.size(), 0.0f);
    const bool ok1 = run_once(got);
    const bool ok2 = run_once(got2);
    clReleaseKernel(k); clReleaseProgram(prog);
    if (!ok1 || !ok2) { verdict = false; determinism = false; return; }

    // determinism：active 槽位一致
    determinism = true;
    for (int slot = 0; slot < F.n_slots && determinism; ++slot) {
        if (!active[slot]) continue;
        for (int d = 0; d < F.head_dim; ++d) {
            if (fbits(got[(size_t)slot * F.head_dim + d]) != fbits(got2[(size_t)slot * F.head_dim + d])) { determinism = false; break; }
        }
    }
    // parity：active 槽 vs oracle（NaN==NaN payload-agnostic 由 elem_match 处理）
    st_out = FloatStats();
    st_out.elements = 0; st_out.rows = F.n_slots;
    size_t rows_ok = 0;
    for (int slot = 0; slot < F.n_slots; ++slot) {
        if (!active[slot]) continue;
        ++st_out.elements;   // 计 active 槽（近似行）
        bool row_ok = true;
        for (int d = 0; d < F.head_dim; ++d) {
            const float o = got[(size_t)slot * F.head_dim + d];
            const float ex = oracle[(size_t)slot * F.head_dim + d];
            const int m = elem_match(o, ex);
            if (m == 1) { ++st_out.nan_pass; continue; }
            if (m == 0) continue;
            ++st_out.elem_mismatch;
            row_ok = false;
            if (st_out.elem_mismatch <= 3) {
                std::printf("  dump[ple]: slot=%d d=%d oracle=%.9g(0x%08x) got=%.9g(0x%08x) sc_mode=%d\n",
                            slot, d, (double)ex, fbits(ex), (double)o, fbits(o), F.scale_mode);
            }
        }
        if (row_ok) ++rows_ok;
    }
    st_out.rows_bitexact = rows_ok;
    st_out.verdict = (st_out.elem_mismatch == 0);
    verdict = st_out.verdict && determinism;
    std::printf("  ple face slots=%d head_dim=%d seed=%llu scale_mode=%d active_slots=%zu elem_mismatch=%zu nan_pass=%zu %s determinism=%s\n",
                F.n_slots, F.head_dim, (unsigned long long)F.seed, F.scale_mode, (size_t)st_out.rows_bitexact,
                st_out.elem_mismatch, st_out.nan_pass, verdict ? "PASS" : "FAIL", determinism ? "BITEXACT" : "DIFF");
}

// ---------------------------------------------------------------- ple fp16 解码全表验证（65536 位型，经 ple 核 q=1 路）
// 用 ple_seed 核本身验证 half_bits_to_float_ocl：构造 head_dim=32（1 组）、int8 全 1、scale = 第 slot 个位型
// → 输出[slot] = decode(scale)。与 host_half_to_float 全表位比对（NaN==NaN payload-agnostic）。
void run_ple_fp16_table(ClCtx& c, const std::string& src, bool& verdict) {
    const int nslots = 65536, head_dim = 32, row_bytes = 34;
    std::vector<uint8_t> q8_rows((size_t)nslots * row_bytes, 0);
    std::vector<int> seed_idx(nslots);
    std::vector<float> oracle(nslots);
    for (int slot = 0; slot < nslots; ++slot) {
        const uint32_t bits = (uint32_t)slot;
        q8_rows[(size_t)slot * row_bytes + 0] = (uint8_t)(bits & 0xFF);
        q8_rows[(size_t)slot * row_bytes + 1] = (uint8_t)((bits >> 8) & 0xFF);
        for (int l = 0; l < 32; ++l) q8_rows[(size_t)slot * row_bytes + 2 + l] = (uint8_t)(int8_t)1;   // q=1 → out = decode(scale)
        seed_idx[slot] = slot;
        oracle[slot] = host_half_to_float(bits);
    }
    std::string log, opt;
    if (!cl_build_program(c, src, "k_halo_ple_seed_dequant_scalar(fp16-table)", opt, log)) {
        std::printf("  ple-fp16-table build FAILED: %s\n", log_first_line(log).c_str());
        verdict = false;
        return;
    }
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource(ple-table)")) { verdict = false; return; }
    e = clBuildProgram(prog, 1, &c.dev, opt.c_str(), nullptr, nullptr);
    if (!cl_check(e, "clBuildProgram(ple-table)")) { clReleaseProgram(prog); verdict = false; return; }
    cl_kernel k = clCreateKernel(prog, "k_halo_ple_seed_dequant_scalar", &e);
    if (e != CL_SUCCESS || !k) { std::fprintf(stderr, "[wp23b3] clCreateKernel(ple-table): cl_err=%d\n", (int)e); clReleaseProgram(prog); verdict = false; return; }
    cl_mem qb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, q8_rows.size(), (void*)q8_rows.data(), &e);
    cl_mem sb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, seed_idx.size() * 4, (void*)seed_idx.data(), &e);
    cl_mem eb = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, (size_t)nslots * head_dim * 4, nullptr, &e);
    if (!cl_check(e, "clCreateBuffer(ple-table)")) { clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseMemObject(eb); clReleaseKernel(k); clReleaseProgram(prog); verdict = false; return; }
    clSetKernelArg(k, 0, sizeof(cl_mem), &qb);
    clSetKernelArg(k, 1, sizeof(int), &row_bytes);
    clSetKernelArg(k, 2, sizeof(int), &head_dim);
    clSetKernelArg(k, 3, sizeof(cl_mem), &sb);
    clSetKernelArg(k, 4, sizeof(cl_mem), &eb);
    const size_t gdim[1] = {(size_t)nslots * head_dim};
    const size_t ldim[1] = {(size_t)head_dim};
    e = clEnqueueNDRangeKernel(c.q, k, 1, nullptr, gdim, ldim, 0, nullptr, nullptr);
    if (!cl_check(e, "clEnqueueNDRangeKernel(ple-table)")) { clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseMemObject(eb); clReleaseKernel(k); clReleaseProgram(prog); verdict = false; return; }
    e = clFinish(c.q);
    if (!cl_check(e, "clFinish(ple-table)")) { clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseMemObject(eb); clReleaseKernel(k); clReleaseProgram(prog); verdict = false; return; }
    std::vector<float> out((size_t)nslots * head_dim, 0.0f);
    e = clEnqueueReadBuffer(c.q, eb, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr);
    clReleaseMemObject(qb); clReleaseMemObject(sb); clReleaseMemObject(eb); clReleaseKernel(k); clReleaseProgram(prog);
    if (!cl_check(e, "clEnqueueReadBuffer(ple-table)")) { verdict = false; return; }

    size_t mism = 0, nan_pass = 0;
    uint64_t max_ulp = 0;
    int shown = 0;
    for (int slot = 0; slot < nslots; ++slot) {
        const float o = out[(size_t)slot * head_dim + 0];   // b=0 → 每 d 同值；取 d=0
        const float ex = oracle[slot];
        const int m = elem_match(o, ex);
        if (m == 1) { ++nan_pass; continue; }
        if (m == 0) continue;
        ++mism;
        const uint64_t u = ulp_dist(o, ex);
        if (u > max_ulp) max_ulp = u;
        if (shown < 5) {
            std::printf("  dump[ple-fp16-table]: bits=0x%04x oracle=%.9g(0x%08x) got=%.9g(0x%08x)\n",
                        slot, (double)ex, fbits(ex), (double)o, fbits(o));
            ++shown;
        }
    }
    verdict = (mism == 0);
    std::printf("  ple-fp16-table: 65536 位型全表 decode vs host ldexp oracle: mismatch=%zu nan_pass=%zu max_ulp=%llu %s\n",
                mism, nan_pass, (unsigned long long)max_ulp, verdict ? "PASS" : "FAIL");
}

}  // namespace（helper 止；main 须在全局作用域）

// ---------------------------------------------------------------- 矩阵面
int main(int argc, char** argv) {
    std::string cl_dir = ".";
    bool do_matrix = false, do_probe = false, do_probe_sem = false, do_fp16_table = false;
    std::string kernel_sel = "all";
    uint64_t seed = 20261212;
    int iters = 2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cl-dir" && i + 1 < argc) cl_dir = argv[++i];
        else if (a == "--matrix") do_matrix = true;
        else if (a == "--probe-math") do_probe = true;
        else if (a == "--probe-semantics") do_probe_sem = true;
        else if (a == "--fp16-table") do_fp16_table = true;
        else if (a == "--kernel" && i + 1 < argc) kernel_sel = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "[wp23b3] unknown arg: %s\n", a.c_str()); return 2; }
    }

    ClCtx c;
    if (!cl_pick_gpu(c)) return 2;
    std::printf("device: %s (%s) type=%llu CU=%d max WG=%zu max mem=%u\next count=%zu\n",
                c.dev_name.c_str(), c.dev_vendor.c_str(), (unsigned long long)c.dev_type,
                c.max_compute_units, c.max_workgroup_size, c.max_mem, c.extensions.size());

    if (do_probe) { probe_math_surface(c); return 0; }
    if (do_probe_sem) { probe_semantics(c); return 0; }

    // 读 .cl 源
    auto read_cl = [&](const char* name) -> std::string {
        std::string path = cl_dir + "/" + name;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "[wp23b3] cannot open %s\n", path.c_str()); std::exit(2); }
        std::string s;
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
        std::fclose(f);
        return s;
    };
    const std::string src_f97 = read_cl("q4_halo_finite97_scalar.cl");
    const std::string src_div = read_cl("q4_div255_scalar.cl");
    const std::string src_ple = read_cl("q4_halo_ple_seed_dequant_scalar.cl");

    if (do_fp16_table) {
        bool v = false;
        run_ple_fp16_table(c, src_ple, v);
        return v ? 0 : 1;
    }

    bool all_pass = true;

    if (kernel_sel == "all" || kernel_sel == "finite97") {
        std::printf("== finite97 faces ==\n");
        static const F97Face F97_FACE[] = {
            {8, 60000, seed, 0},          // 全有限 → flag 0
            {8, 60000, seed, 1},          // nan 子采样 → flag 1
            {8, 60000, seed, 2},          // +inf 子采样 → flag 1
            {16, 60000, seed + 1, 3},     // -inf 子采样 → flag 1
            {8, 60000, seed + 2, 4},      // nan 非子采样位置 → flag 0（步长 97 只查子采样集）
            {1, 128, seed + 3, 0},        // 小 V 全有限 → flag 0
            {1, 128, seed + 4, 1},        // 小 V nan 子采样 → flag 1
        };
        for (const auto& F : F97_FACE) {
            bool v = false, det = false;
            run_finite97_face(c, src_f97, F, v, det);
            all_pass &= v;
        }
    }

    if (kernel_sel == "all" || kernel_sel == "div255") {
        std::printf("== div255 face ==\n");
        VariantResult vr;
        run_div255(c, src_div, iters, vr);
        print_vr(vr);
        all_pass &= vr.ran && vr.verdict;
    }

    if (kernel_sel == "all" || kernel_sel == "ple") {
        std::printf("== ple_seed faces ==\n");
        static const PLEFace PLE_FACE[] = {
            {8, 128, seed, 0},        // 正规 scale
            {16, 64, seed + 1, 0},    // 正规 scale，head_dim 64
            {8, 128, seed + 2, 1},    // 边界 scale（含末槽 -1 早退）
            {16, 64, seed + 3, 2},    // 随机位型 scale
        };
        for (const auto& F : PLE_FACE) {
            bool v = false, det = false;
            FloatStats st;
            run_ple_face(c, src_ple, F, v, det, st);
            all_pass &= v;
        }
        bool tv = false;
        run_ple_fp16_table(c, src_ple, tv);
        all_pass &= tv;
    }

    std::printf("OVERALL: %s (criterion = bit-exact vs CPU oracle; finite97 flag 位一致; ple seed_idx<0 槽早退不判; NaN==NaN payload-agnostic; determinism 入 gating)\n",
                all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}