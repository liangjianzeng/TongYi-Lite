// ============================================================================
// wp23_pilot6.cpp — WP2.3 批次六：split_idx 索引拆列核转写对拍（agent-30 转录
// 2026-12-12 15:3x；批次一~五 wp23_pilot{,2,3,4,5} 同制）。
//
// 判据面（用户裁决 2026-12-12 15:0x/15:1x）：移植判据不走 CUDA 面；oracle = host
//   软件参考位 Exact + 设备复验。本核 = q4_attn.cu:105 split_idx_kernel：
//   index_qk_proj [N][(qw+kw)] → qi [N][qw] + raw [N][kw]（行主序逐元素分流）。
//   纯拷贝/分流无算术 → 位 Exact 无歧义面。oracle = host 直译同式（size_t 除/模 +
//   c < qw 分流），位级判定（f2u 比对）。
// 边界覆盖（配置面）：常规 16/8、qi 空（qw=0）、raw 空（kw=0）、最小 1×(1+1)、
//   非整幂 13/7（界检线程面：global 向上取整到 128 倍数，越界线程须静默返回）。
// determinism：同输入两次发射，输出位级相等。
// 范围刻意小：glue 只服务批次六，不接全引擎。
// 构建（host 快路，g++ 直编）：
//   g++ -O2 -std=c++17 -DCL_TARGET_OPENCL_VERSION=200 -I<strata>/third_party/OpenCL-Headers \
//       wp23_pilot6.cpp -o wp23_pilot6 -L/usr/lib/aarch64-linux-gnu -l:libOpenCL.so.1.0.0
//   ./wp23_pilot6 --cl-dir <strata>/engine/src/q4lite/opencl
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

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint32_t u32() { return (uint32_t)(next() >> 32); }
    float uni() { return (float)(next() >> 11) * (1.0f / 9007199254740992.0f); }
};

struct ClCtx {
    cl_platform_id plat = nullptr;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    std::string dev_name;
};
static bool cl_check(cl_int e, const char* what) {
    if (e == CL_SUCCESS) return true;
    std::fprintf(stderr, "[wp23b6] %s: cl_err=%d\n", what, (int)e);
    return false;
}
static bool cl_pick_gpu(ClCtx& c) {
    cl_uint nplat = 0;
    if (!cl_check(clGetPlatformIDs(0, nullptr, &nplat), "clGetPlatformIDs") || nplat == 0) return false;
    std::vector<cl_platform_id> plats(nplat);
    clGetPlatformIDs(nplat, plats.data(), nullptr);
    for (cl_platform_id p : plats) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) continue;
        std::vector<cl_device_id> dev(ndev);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, ndev, dev.data(), nullptr);
        for (cl_device_id d : dev) {
            size_t sz = 0; clGetDeviceInfo(d, CL_DEVICE_NAME, 0, nullptr, &sz);
            std::string nm(sz, '\0'); if (sz) clGetDeviceInfo(d, CL_DEVICE_NAME, sz, nm.data(), nullptr);
            if (nm.find("Intel") != std::string::npos) continue;
            c.plat = p; c.dev = d; c.dev_name = nm; break;
        }
        if (c.dev) break;
    }
    if (!c.dev) { std::fprintf(stderr, "[wp23b6] no GPU device\n"); return false; }
    cl_int e = 0;
    c.ctx = clCreateContext(nullptr, 1, &c.dev, nullptr, nullptr, &e);
    if (!cl_check(e, "clCreateContext")) return false;
    c.q = clCreateCommandQueue(c.ctx, c.dev, 0, &e);
    return cl_check(e, "clCreateCommandQueue");
}
static bool cl_build(ClCtx& c, const std::string& src, const char* tag, cl_program& prog_out) {
    static const char* kOpts[] = {"-cl-std=CL3.0", "-cl-std=CL2.0", "-cl-std=CL1.2", ""};
    const char* srcs[1] = {src.c_str()};
    cl_int e = 0;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, srcs, nullptr, &e);
    if (!cl_check(e, "clCreateProgramWithSource")) return false;
    for (const char* opt : kOpts) {
        e = clBuildProgram(prog, 1, &c.dev, opt, nullptr, nullptr);
        if (e == CL_SUCCESS) { prog_out = prog; return true; }
        size_t ll = 0; clGetProgramBuildInfo(prog, c.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &ll);
        std::string log(ll, '\0'); if (ll) clGetProgramBuildInfo(prog, c.dev, CL_PROGRAM_BUILD_LOG, ll, log.data(), nullptr);
        std::fprintf(stderr, "[wp23b6] build(%s,%s) fail: %.120s\n", tag, opt[0] ? opt : "(none)", log.c_str());
    }
    clReleaseProgram(prog);
    return false;
}
static std::string read_file(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return {};
    std::string out; char buf[65536]; size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) out.append(buf, n);
    std::fclose(fp);
    return out;
}
static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
struct Tally { size_t total = 0, fail = 0; std::string first_fail; };

// 未写哨兵：0x7FC0DEAD（quiet NaN 位型）——oracle 同填，任何漏写元素必失配。
static const uint32_t kSentinel = 0x7FC0DEADu;

// ================================================================ split_idx parity
// qi/raw 全量位级比对（含哨兵残留面）+ determinism（两次发射位级相等）。
// global 向上取整到 128 倍数 → 越界线程须静默返回（界检面）。
static bool run_split_idx(ClCtx& c, const std::string& src, size_t N, int qw, int kw, Tally& T, bool& det) {
    cl_program prog; if (!cl_build(c, src, "split_idx", prog)) return false;
    cl_kernel k = clCreateKernel(prog, "k_split_idx_scalar", nullptr);
    const size_t per = (size_t)qw + (size_t)kw;          // 行宽（qw+kw，非负）
    const size_t total = N * per;                        // 元素总数
    Rng r(0x6A4A123ull);
    std::vector<float> idx(total);
    for (size_t i = 0; i < total; ++i) {
        // 混合值面：常规均匀 + 极值域（含 ±0/inf/nan/次正规——纯拷贝面，位 Exact 判定）
        const uint32_t m = r.u32() % 16u;
        if (m == 0u)      idx[i] = std::numeric_limits<float>::infinity() * (r.u32() & 1u ? 1.0f : -1.0f);
        else if (m == 1u) idx[i] = std::nanf("");
        else if (m == 2u) idx[i] = (r.u32() & 1u) ? 0.0f : -0.0f;
        else if (m == 3u) idx[i] = std::pow(2.0f, (int)(r.u32() % 40) - 20) * ((r.u32() & 1u) ? 1.0f : -1.0f);
        else              idx[i] = (r.uni() * 2.0f - 1.0f) * std::pow(2.0f, (int)(r.u32() % 40) - 20);
    }
    const size_t nqi = N * (size_t)qw, nraw = N * (size_t)kw;
    std::vector<uint32_t> qi(nqi ? nqi : 1, kSentinel), raw(nraw ? nraw : 1, kSentinel);
    std::vector<uint32_t> qi2(nqi ? nqi : 1, kSentinel), raw2(nraw ? nraw : 1, kSentinel);
    cl_mem bi = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY,  (total ? total : 1) * sizeof(float), nullptr, nullptr);
    cl_mem bq = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, (nqi  ? nqi  : 1) * sizeof(float), nullptr, nullptr);
    cl_mem br = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, (nraw ? nraw : 1) * sizeof(float), nullptr, nullptr);
    clSetKernelArg(k, 0, sizeof(cl_mem), &bi);
    clSetKernelArg(k, 1, sizeof(cl_mem), &bq);
    clSetKernelArg(k, 2, sizeof(cl_mem), &br);
    const int Ni = (int)N;
    clSetKernelArg(k, 3, sizeof(int), &Ni);
    clSetKernelArg(k, 4, sizeof(int), &qw);
    clSetKernelArg(k, 5, sizeof(int), &kw);
    clEnqueueWriteBuffer(c.q, bi, CL_TRUE, 0, (total ? total : 1) * sizeof(float), idx.data(), 0, nullptr, nullptr);
    // 界检面：global 向上取整到 128 倍数（total==0 时仍发 128 线程，全体界检返回）
    const size_t g = ((total + 127u) / 128u) * 128u;
    const size_t g1 = g ? g : 128u;
    auto run_once = [&](std::vector<uint32_t>& oq, std::vector<uint32_t>& or_) {
        clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr);
        clFinish(c.q);
        if (nqi)  clEnqueueReadBuffer(c.q, bq, CL_TRUE, 0, nqi  * sizeof(float), oq.data(), 0, nullptr, nullptr);
        if (nraw) clEnqueueReadBuffer(c.q, br, CL_TRUE, 0, nraw * sizeof(float), or_.data(), 0, nullptr, nullptr);
        clFinish(c.q);
    };
    run_once(qi, raw);
    run_once(qi2, raw2);
    det = (qi == qi2) && (raw == raw2);
    // oracle = host 直译 split_idx_kernel 同式（size_t 除/模 + c < qw 分流）
    std::vector<uint32_t> oq(nqi, kSentinel), or_(nraw, kSentinel);
    for (size_t i = 0; i < total; ++i) {
        const size_t t = i / per;
        const int c_ = (int)(i % per);
        const float v = idx[i];
        if (c_ < qw) { std::memcpy(oq.data() + t * (size_t)qw + c_, &v, sizeof(float)); }
        else         { std::memcpy(or_.data() + t * (size_t)kw + (c_ - qw), &v, sizeof(float)); }
    }
    T.total = total;
    for (size_t i = 0; i < nqi; ++i) {
        if (qi[i] != oq[i]) {
            T.fail++;
            if (T.first_fail.empty()) { char b[160]; std::snprintf(b, sizeof(b), "qi[i=%zu] N=%zu qw=%d kw=%d dev=%08x host=%08x", i, N, qw, kw, qi[i], oq[i]); T.first_fail = b; }
        }
    }
    for (size_t i = 0; i < nraw; ++i) {
        if (raw[i] != or_[i]) {
            T.fail++;
            if (T.first_fail.empty()) { char b[160]; std::snprintf(b, sizeof(b), "raw[i=%zu] N=%zu qw=%d kw=%d dev=%08x host=%08x", i, N, qw, kw, raw[i], or_[i]); T.first_fail = b; }
        }
    }
    clReleaseMemObject(bi); clReleaseMemObject(bq); clReleaseMemObject(br); clReleaseKernel(k); clReleaseProgram(prog);
    return true;
}

int main(int argc, char** argv) {
    std::string cl_dir = "engine/src/q4lite/opencl";
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--cl-dir") && i + 1 < argc) cl_dir = argv[++i];
    ClCtx c;
    if (!cl_pick_gpu(c)) { std::fprintf(stderr, "[wp23b6] FATAL no gpu\n"); return 2; }
    std::printf("[wp23b6] device: %s\n", c.dev_name.c_str());
    std::string src = read_file(cl_dir + "/q4_split_idx_scalar.cl");
    if (src.empty()) { std::fprintf(stderr, "[wp23b6] FATAL cannot read q4_split_idx_scalar.cl\n"); return 2; }
    struct Cfg { size_t N; int qw, kw; const char* tag; };
    const Cfg cfgs[] = {
        {1000, 16, 8,  "typical 16/8"},
        {37,    0, 5,  "qi empty (qw=0)"},
        {37,    5, 0,  "raw empty (kw=0)"},
        {1,     1, 1,  "minimal 1x(1+1)"},
        {4096, 13, 7,  "non-pow2 13/7 + bound threads"},
    };
    int rc = 0; size_t grand_total = 0, grand_fail = 0; bool all_det = true;
    for (auto& cf : cfgs) {
        Tally T; bool det = false;
        std::printf("\n== split_idx N=%zu qw=%d kw=%d (%s) ==\n", cf.N, cf.qw, cf.kw, cf.tag);
        if (!run_split_idx(c, src, cf.N, cf.qw, cf.kw, T, det)) { rc = 2; continue; }
        grand_total += T.total; grand_fail += T.fail; all_det = all_det && det;
        std::printf("  total=%zu fail=%zu determinism=%s\n", T.total, T.fail, det ? "PASS" : "FAIL");
        if (T.fail || !det) { if (T.fail) std::printf("  FIRST_FAIL: %s\n", T.first_fail.c_str()); rc = 1; }
    }
    std::printf("\nGRAND total=%zu fail=%zu determinism=%s\n", grand_total, grand_fail, all_det ? "PASS" : "FAIL");
    std::printf("%s\n", (rc == 0 && grand_fail == 0 && all_det) ? "SMALL_PROBE_PASS fails=0" : "SMALL_PROBE_FAIL");
    return (rc == 0 && grand_fail == 0 && all_det) ? 0 : 1;
}