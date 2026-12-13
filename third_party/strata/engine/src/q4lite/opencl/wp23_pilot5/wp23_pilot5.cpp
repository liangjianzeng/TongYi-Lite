// ============================================================================
// wp23_pilot5.cpp — WP2.3 F1 批次五：gamma / fill_ones / fill_pos 小尺度·索引核转写对拍
// （lead 自做 2026-12-12 15:2x；批次一~四 wp23_pilot{,2,3,4} 同制）。
//
// 判据面（用户裁决 2026-12-12 15:0x/15:1x）：移植判据不走 CUDA 面；oracle = host 软件参考位 Exact
//   + 设备复验。本批三核皆位 Exact 无歧义面：
//   - gamma      = q4_attn.cu:148 gamma_kernel（out[i] = 1.0f + w[i]，RMSNorm gamma scale）。
//   - fill_ones  = q4_attn.cu:153 fill_ones_kernel（p[i] = v，整数拷贝）。
//   - fill_pos   = q4_attn.cu:99  fill_pos_kernel（pos[i] = pos0 + i/per，纯整数）。
//   oracle = host 直译同式（单加 / 整数拷贝 / 整除加），位级判定。
//
// 范围刻意小：批次四之后的最小自包含小尺度/索引核三件；glue 只服务批次五，不接全引擎。
// 构建（host 快路，g++ 直编）：
//   g++ -O2 -std=c++17 -DCL_TARGET_OPENCL_VERSION=200 -I<strata>/third_party/OpenCL-Headers \
//       wp23_pilot5.cpp -o wp23_pilot5 -L/usr/lib/aarch64-linux-gnu -l:libOpenCL.so.1.0.0
//   ./wp23_pilot5 --cl-dir <strata>/engine/src/q4lite/opencl
// ============================================================================
#include <CL/cl.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    std::fprintf(stderr, "[wp23b5] %s: cl_err=%d\n", what, (int)e);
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
    if (!c.dev) { std::fprintf(stderr, "[wp23b5] no GPU device\n"); return false; }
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
        std::fprintf(stderr, "[wp23b5] build(%s,%s) fail: %.120s\n", tag, opt[0] ? opt : "(none)", log.c_str());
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

// ================================================================ gamma parity（out = 1 + w）
static bool run_gamma(ClCtx& c, const std::string& src, size_t n, Tally& T, bool& det) {
    cl_program prog; if (!cl_build(c, src, "gamma", prog)) return false;
    cl_kernel k = clCreateKernel(prog, "k_gamma_scalar", nullptr);
    Rng r(0x6A4A123ull);
    std::vector<float> in(n);
    for (size_t i = 0; i < n; ++i) in[i] = (r.uni()*2.0f-1.0f) * std::pow(2.0f, (int)(r.u32()%40)-20);
    std::vector<float> out(n, 0.0f), out2(n, 0.0f);
    cl_mem bw = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY, n*sizeof(float), nullptr, nullptr);
    cl_mem bo = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, n*sizeof(float), nullptr, nullptr);
    clSetKernelArg(k, 0, sizeof(cl_mem), &bw); clSetKernelArg(k, 1, sizeof(cl_mem), &bo);
    // 2026-12-12 参数宽度修复：n 镜像 q4_attn.cu:148/:658 launch 实参 = int（4B），非 cl_ulong。
    int ni = (int)n; clSetKernelArg(k, 2, sizeof(int), &ni);
    clEnqueueWriteBuffer(c.q, bw, CL_TRUE, 0, n*sizeof(float), in.data(), 0, nullptr, nullptr);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bo, CL_TRUE, 0, n*sizeof(float), out.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bo, CL_TRUE, 0, n*sizeof(float), out2.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    det = (out == out2);
    T.total = n;
    for (size_t i = 0; i < n; ++i) {
        float exp = 1.0f + in[i];
        if (f2u(out[i]) != f2u(exp)) {
            T.fail++;
            if (T.first_fail.empty()) { char b[160]; std::snprintf(b, sizeof(b), "i=%zu in=%a dev=%a host=%a", i, in[i], out[i], exp); T.first_fail = b; }
        }
    }
    clReleaseMemObject(bw); clReleaseMemObject(bo); clReleaseKernel(k); clReleaseProgram(prog);
    return true;
}

// ================================================================ fill_ones parity（p[i] = v）
static bool run_fill_ones(ClCtx& c, const std::string& src, size_t n, Tally& T, bool& det) {
    cl_program prog; if (!cl_build(c, src, "fill_ones", prog)) return false;
    cl_kernel k = clCreateKernel(prog, "k_fill_ones_scalar", nullptr);
    int v = -7;   // 负常数面（镜像 fill 语义）
    std::vector<int32_t> out(n, 0), out2(n, 0);
    cl_mem bp = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, n*sizeof(int32_t), nullptr, nullptr);
    clSetKernelArg(k, 0, sizeof(cl_mem), &bp); clSetKernelArg(k, 1, sizeof(int), &v);
    cl_ulong nn = (cl_ulong)n; clSetKernelArg(k, 2, sizeof(cl_ulong), &nn);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bp, CL_TRUE, 0, n*sizeof(int32_t), out.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bp, CL_TRUE, 0, n*sizeof(int32_t), out2.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    det = (out == out2);
    T.total = n;
    for (size_t i = 0; i < n; ++i) {
        if (out[i] != v) {
            T.fail++;
            if (T.first_fail.empty()) { char b[120]; std::snprintf(b, sizeof(b), "i=%zu dev=%d host=%d", i, out[i], v); T.first_fail = b; }
        }
    }
    clReleaseMemObject(bp); clReleaseKernel(k); clReleaseProgram(prog);
    return true;
}

// ================================================================ fill_pos parity（pos[i] = pos0 + i/per）
static bool run_fill_pos(ClCtx& c, const std::string& src, size_t rows, int per, int pos0, Tally& T, bool& det) {
    cl_program prog; if (!cl_build(c, src, "fill_pos", prog)) return false;
    cl_kernel k = clCreateKernel(prog, "k_fill_pos_scalar", nullptr);
    std::vector<int32_t> out(rows, 0), out2(rows, 0);
    cl_mem bp = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, rows*sizeof(int32_t), nullptr, nullptr);
    // 2026-12-12 参数序修复：set-arg 面镜像 q4_attn.cu:99 签名/:732-737 launch 实参序
    //   (pos, rows, per, pos0)；rows 与 launch 实参同 = int（4B）。
    clSetKernelArg(k, 0, sizeof(cl_mem), &bp);
    int rows_i = (int)rows;
    clSetKernelArg(k, 1, sizeof(int), &rows_i); clSetKernelArg(k, 2, sizeof(int), &per); clSetKernelArg(k, 3, sizeof(int), &pos0);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &rows, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bp, CL_TRUE, 0, rows*sizeof(int32_t), out.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &rows, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bp, CL_TRUE, 0, rows*sizeof(int32_t), out2.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    det = (out == out2);
    T.total = rows;
    for (size_t i = 0; i < rows; ++i) {
        int32_t exp = pos0 + (int32_t)(i / (size_t)per);
        if (out[i] != exp) {
            T.fail++;
            if (T.first_fail.empty()) { char b[120]; std::snprintf(b, sizeof(b), "i=%zu per=%d pos0=%d dev=%d host=%d", i, per, pos0, out[i], exp); T.first_fail = b; }
        }
    }
    clReleaseMemObject(bp); clReleaseKernel(k); clReleaseProgram(prog);
    return true;
}

int main(int argc, char** argv) {
    std::string cl_dir = "engine/src/q4lite/opencl";
    size_t n = 60000, rows = 4096; int per = 4, pos0 = 100;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--cl-dir") && i+1 < argc) cl_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--n") && i+1 < argc) n = (size_t)std::atol(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows") && i+1 < argc) rows = (size_t)std::atol(argv[++i]);
    }
    ClCtx c;
    if (!cl_pick_gpu(c)) { std::fprintf(stderr, "[wp23b5] FATAL no gpu\n"); return 2; }
    std::printf("[wp23b5] device: %s\n", c.dev_name.c_str());
    int rc = 0;
    struct { const char* name; const char* file; } kerns[] = {
        {"gamma", "q4_gamma_scalar.cl"}, {"fill_ones", "q4_fill_ones_scalar.cl"}, {"fill_pos", "q4_fill_pos_scalar.cl"}};
    for (auto& kn : kerns) {
        std::string src = read_file(cl_dir + "/" + kn.file);
        if (src.empty()) { std::fprintf(stderr, "[wp23b5] FATAL cannot read %s\n", kn.file); return 2; }
        Tally T; bool det = false;
        std::printf("\n== %s (%s) ==\n", kn.name, kn.file);
        if (!std::strcmp(kn.name, "gamma"))          { if (!run_gamma(c, src, n, T, det)) rc = 2; }
        else if (!std::strcmp(kn.name, "fill_ones")) { if (!run_fill_ones(c, src, n, T, det)) rc = 2; }
        else                                         { if (!run_fill_pos(c, src, rows, per, pos0, T, det)) rc = 2; }
        std::printf("  total=%zu fail=%zu determinism=%s\n", T.total, T.fail, det ? "PASS" : "FAIL");
        if (T.fail) { std::printf("  FIRST_FAIL: %s\n", T.first_fail.c_str()); rc = 1; }
    }
    std::printf("\n%s\n", rc == 0 ? "SMALL_PROBE_PASS fails=0" : "SMALL_PROBE_FAIL");
    return rc;
}