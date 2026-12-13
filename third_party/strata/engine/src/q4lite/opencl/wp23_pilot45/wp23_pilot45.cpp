// ============================================================================
// wp23_pilot45.cpp — WP2.3 F1 批次四+五合并设备探针（agent-29，2026-12-12）。
// 来源：../wp23_pilot4/wp23_pilot4.cpp（to_f16 / to_bf16 / dequant_q8_0）
//       ../wp23_pilot5/wp23_pilot5.cpp（gamma / fill_ones / fill_pos）。
// 纪律：两 host harness 只读——oracle 逻辑（oracle_f16 / oracle_bf / oracle_bf_lo /
//   oracle_f32_from_f16 / f2u / is_finite）、六个 run_* 函数体、RNG 种子与测试向量
//   逐字照抄；仅共享 glue（Rng/ClCtx/cl_check/cl_pick_gpu/cl_build/read_file/Tally）
//   去重一份、消息前缀统一 [wp23b45]、双 main 合并为本文件 main。
// 判据面照批次四/五（用户裁决 2026-12-12 15:0x/15:1x）：移植判据不走 CUDA 面；
//   oracle = host 软件/硬件参考位 Exact + 设备复验。本探针 = 设备复验腿（小米13
//   Adreno 740）：to_f16 用 aarch64 `_Float16` 硬件 RN-even 转换参考（设备 CPU 即
//   aarch64，同 host 判据面）；其余位运算直译。位级判定 = 输出位型 Exact。
// determinism：每 kernel 同参二次运行位一致（照 harness 原逻辑）。
// 构建（android，NDK r28 + arm64-v8a + android-35；CMakeLists 同目录，照 wp23_pilot3 制）：
//   cmake -S engine/src/q4lite/opencl/wp23_pilot45 -B engine/build/wp23-pilot45/android \
//     -DCMAKE_TOOLCHAIN_FILE=$NDK_R28/build/cmake/android.toolchain.cmake \
//     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
//   cmake --build engine/build/wp23-pilot45/android -j
// 设备运行：
//   adb -s <小米13> push <binary> <6 .cl> /data/local/tmp/
//   adb -s <小米13> shell 'cd /data/local/tmp && LD_LIBRARY_PATH=/data/local/tmp \
//     ./wp23_pilot45 --cl-dir /data/local/tmp'
// 退出码：0 = 全过 / 1 = parity 失败 / 2 = 基础设施失败（照批次四/五）。
// ============================================================================
#include <CL/cl.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------- Rng（批次先例同构）
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint32_t u32() { return (uint32_t)(next() >> 32); }
    float uni() { return (float)(next() >> 11) * (1.0f / 9007199254740992.0f); }  // [0,1)
};

// ---------------------------------------------------------------- OpenCL glue（pilot3 ClCtx 精简；批次四/五同构去重）
struct ClCtx {
    cl_platform_id plat = nullptr;
    cl_device_id dev = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    std::string dev_name;
};
static bool cl_check(cl_int e, const char* what) {
    if (e == CL_SUCCESS) return true;
    std::fprintf(stderr, "[wp23b45] %s: cl_err=%d\n", what, (int)e);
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
    if (!c.dev) { std::fprintf(stderr, "[wp23b45] no GPU device\n"); return false; }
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
        std::fprintf(stderr, "[wp23b45] build(%s,%s) fail: %.120s\n", tag, opt[0] ? opt : "(none)", log.c_str());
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
static bool is_finite(float f) { return std::isfinite(f); }

// ---------------------------------------------------------------- 计数
struct Tally { size_t total = 0, fail = 0; std::string first_fail; };

// ---------------------------------------------------------------- 失败 dump（诊断面，--dump-fail N；oracle 逻辑零改动，
// 只在比对失败分支加打印；批次四 ylo 腿设备复验失败表征用，agent-29 2026-12-12）
static int g_dump = 0;
static int g_dump_limit = 0;
static size_t g_dumped = 0;

// ================================================================ 批次四 oracle（照抄 wp23_pilot4.cpp，逐字）
// ---------------------------------------------------------------- oracle：to_f16（aarch64 _Float16 硬件）
static uint16_t oracle_f16(float f) { _Float16 h = (_Float16)f; uint16_t b; std::memcpy(&b, &h, 2); return b; }
// ---------------------------------------------------------------- oracle：to_bf16（kernels.cu:47-56 逐字）
static uint16_t oracle_bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 64u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static uint16_t oracle_bf_lo(float f, uint16_t hi) {
    uint32_t hu = (uint32_t)hi << 16; float hf; std::memcpy(&hf, &hu, 4);
    return oracle_bf(f - hf);
}
// ---------------------------------------------------------------- oracle：dequant f32_from_f16（f16_bits.hpp:73 逐字）
static float oracle_f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0u) {
        if (man == 0u) out = sign;
        else { uint32_t m = man; int s = 0; while ((m & 0x400u) == 0u) { m <<= 1; ++s; }
               out = sign | ((uint32_t)(113 - s) << 23) | ((m & 0x3FFu) << 13); }
    } else if (ex == 31u) out = sign | 0x7F800000u | (man << 13);
    else out = sign | ((ex - 15u + 127u) << 23) | (man << 13);
    float f; std::memcpy(&f, &out, 4);
    return f;
}

// ================================================================ 批次四 parity（照抄 wp23_pilot4.cpp 函数体）
// ================================================================ to_f16 parity
static bool run_to_f16(ClCtx& c, const std::string& src, size_t n_rand, Tally& T, bool& det) {
    cl_program prog; if (!cl_build(c, src, "to_f16", prog)) return false;
    cl_kernel k = clCreateKernel(prog, "k_to_f16_scalar", nullptr);
    // 测试值：边界 + 随机有限
    std::vector<float> xs;
    float edges[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 65504.0f, 65520.0f, 65536.0f,
                     65504.0f*(1.0f+1.0f/2048.0f), 6.1035156e-5f, 1.0f/1024.0f, 1.0f/2048.0f,
                     1.17549435e-38f, 1e-40f, -1e-40f, 1e38f, -1e38f, 3.4e38f,
                     INFINITY, -INFINITY, 16384.0f, 32768.0f, 49152.0f, 57344.0f, 61440.0f, 63488.0f, 64512.0f};
    for (float e : edges) if (is_finite(e) || std::isinf(e)) xs.push_back(e);
    Rng r(0xC0FFEE1234ull);
    for (size_t i = 0; i < n_rand; ++i) {
        uint32_t bits = r.u32();
        float f; std::memcpy(&f, &bits, 4);
        if (is_finite(f)) xs.push_back(f);           // 随机位型取有限腿
        else { float g = (r.uni()*2.0f-1.0f) * std::pow(2.0f, (int)(r.u32()%40)-20); if (is_finite(g)) xs.push_back(g); }
    }
    size_t n = xs.size();
    std::vector<float> in = xs;
    std::vector<uint16_t> out(n, 0xFFFF), out2(n, 0xFFFF);
    cl_mem bx = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY, n*sizeof(float), nullptr, nullptr);
    cl_mem by = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, n*sizeof(uint16_t), nullptr, nullptr);
    clSetKernelArg(k, 0, sizeof(cl_mem), &bx); clSetKernelArg(k, 1, sizeof(cl_mem), &by);
    cl_ulong nn = (cl_ulong)n; clSetKernelArg(k, 2, sizeof(cl_ulong), &nn);
    clEnqueueWriteBuffer(c.q, bx, CL_TRUE, 0, n*sizeof(float), in.data(), 0, nullptr, nullptr);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, by, CL_TRUE, 0, n*sizeof(uint16_t), out.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    // determinism：再跑一遍比对
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, by, CL_TRUE, 0, n*sizeof(uint16_t), out2.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    det = (out == out2);
    T.total = n;
    for (size_t i = 0; i < n; ++i) {
        uint16_t exp = oracle_f16(in[i]);
        if (out[i] != exp) {
            T.fail++;
            if (T.first_fail.empty()) { char b[160]; std::snprintf(b, sizeof(b), "i=%zu in=%a dev=0x%04X hw=0x%04X", i, in[i], out[i], exp); T.first_fail = b; }
        }
    }
    clReleaseMemObject(bx); clReleaseMemObject(by); clReleaseKernel(k); clReleaseProgram(prog);
    return true;
}

// ================================================================ to_bf16 parity
static bool run_to_bf16(ClCtx& c, const std::string& src, size_t n_rand, Tally& T, bool& det) {
    cl_program prog; if (!cl_build(c, src, "to_bf16", prog)) return false;
    cl_kernel k = clCreateKernel(prog, "k_to_bf16_scalar", nullptr);
    std::vector<float> xs;
    float edges[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.3895314e38f, -3.3895314e38f, 3.4e38f,
                     INFINITY, -INFINITY, 1.17549435e-38f, 1e-40f, 16777216.0f, 16777217.0f};
    for (float e : edges) xs.push_back(e);
    Rng r(0xBEEF00123ull);
    for (size_t i = 0; i < n_rand; ++i) {
        uint32_t bits = r.u32(); float f; std::memcpy(&f, &bits, 4);
        xs.push_back(f);   // bf16 对 NaN/inf 位型也确定（位运算直译），全位型收
    }
    size_t n = xs.size();
    std::vector<float> in = xs;
    std::vector<uint16_t> outy(n, 0xFFFF), outl(n, 0xFFFF), outy2(n, 0xFFFF);
    cl_mem bx = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY, n*sizeof(float), nullptr, nullptr);
    cl_mem by = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, n*sizeof(uint16_t), nullptr, nullptr);
    cl_mem bl = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, n*sizeof(uint16_t), nullptr, nullptr);
    clSetKernelArg(k, 0, sizeof(cl_mem), &bx); clSetKernelArg(k, 1, sizeof(cl_mem), &by); clSetKernelArg(k, 2, sizeof(cl_mem), &bl);
    cl_ulong nn = (cl_ulong)n; clSetKernelArg(k, 3, sizeof(cl_ulong), &nn);
    clEnqueueWriteBuffer(c.q, bx, CL_TRUE, 0, n*sizeof(float), in.data(), 0, nullptr, nullptr);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, by, CL_TRUE, 0, n*sizeof(uint16_t), outy.data(), 0, nullptr, nullptr);
    clEnqueueReadBuffer(c.q, bl, CL_TRUE, 0, n*sizeof(uint16_t), outl.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, by, CL_TRUE, 0, n*sizeof(uint16_t), outy2.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    det = (outy == outy2);
    T.total = n;
    size_t n_ylo = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ey = oracle_bf(in[i]);
        if (outy[i] != ey) {   // y 高腿：全位型比对（bf 位运算确定，NaN quiet 化路径亦含）
            T.fail++;
            if (T.first_fail.empty()) { char b[200]; std::snprintf(b, sizeof(b), "y i=%zu in=%a devy=0x%04X hwy=0x%04X", i, in[i], outy[i], ey); T.first_fail = b; }
            if (g_dump && g_dumped < (size_t)g_dump_limit) { g_dumped++;
                std::printf("  DUMP y i=%zu inbits=0x%08X in=%a devy=0x%04X hwy=0x%04X\n", i, f2u(in[i]), in[i], outy[i], ey); }
        }
        if (is_finite(in[i])) {   // ylo 低腿：仅有限输入（inf-inf / nan-x → NaN 载荷 implementation-defined，源 CUDA 核同歧义面）
            n_ylo++;
            uint16_t el = oracle_bf_lo(in[i], ey);
            if (outl[i] != el) {
                T.fail++;
                if (T.first_fail.empty()) { char b[200]; std::snprintf(b, sizeof(b), "ylo i=%zu in=%a devl=0x%04X hwl=0x%04X", i, in[i], outl[i], el); T.first_fail = b; }
                if (g_dump && g_dumped < (size_t)g_dump_limit) { g_dumped++;
                    // 表征面（诊断打印，不参与判定）：ey / host 残差位型 / 设备 ylo 位型
                    uint32_t hu = (uint32_t)ey << 16; float hf; std::memcpy(&hf, &hu, 4);
                    float res = in[i] - hf;
                    std::printf("  DUMP ylo i=%zu inbits=0x%08X in=%a devl=0x%04X hwl=0x%04X ey=0x%04X resbits=0x%08X res=%a\n",
                                i, f2u(in[i]), in[i], outl[i], el, ey, f2u(res), res); }
            }
        }
    }
    std::printf("  [to_bf16] y 全位型 %zu；ylo 有限腿 %zu（inf/nan ylo = 歧义边界不判）\n", n, n_ylo);
    clReleaseMemObject(bx); clReleaseMemObject(by); clReleaseMemObject(bl); clReleaseKernel(k); clReleaseProgram(prog);
    return true;
}

// ================================================================ dequant_q8_0 parity
static bool run_dequant(ClCtx& c, const std::string& src, size_t n_blocks, Tally& T, bool& det) {
    cl_program prog; if (!cl_build(c, src, "dequant_q8_0", prog)) return false;
    cl_kernel k = clCreateKernel(prog, "k_dequant_q8_0_scalar", nullptr);
    Rng r(0xDEE012345ull);
    std::vector<uint8_t> blocks(n_blocks*34);
    for (size_t b = 0; b < n_blocks; ++b) {
        // scale = 随机正规 fp16 位型（exp∈[1,30]）→ 有限 d，乘法位型确定
        uint32_t e = 1 + r.u32()%30; uint32_t m = r.u32() & 0x3FFu; uint32_t sgn = (r.u32()&1u)<<15;
        uint16_t dbits = (uint16_t)(sgn | (e<<10) | m);
        blocks[b*34+0] = (uint8_t)(dbits & 0xFF); blocks[b*34+1] = (uint8_t)(dbits >> 8);
        for (int i = 0; i < 32; ++i) blocks[b*34+2+i] = (uint8_t)r.u32();
    }
    std::vector<float> oracle(n_blocks*32);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint16_t dbits = (uint16_t)(blocks[b*34+0] | ((uint16_t)blocks[b*34+1] << 8));
        float d = oracle_f32_from_f16(dbits);
        for (int i = 0; i < 32; ++i) { int q = (int8_t)blocks[b*34+2+i]; oracle[b*32+i] = (float)q * d; }
    }
    std::vector<float> out(n_blocks*32, 0.0f), out2(n_blocks*32, 0.0f);
    cl_mem bb = clCreateBuffer(c.ctx, CL_MEM_READ_ONLY, n_blocks*34, nullptr, nullptr);
    cl_mem bo = clCreateBuffer(c.ctx, CL_MEM_WRITE_ONLY, n_blocks*32*sizeof(float), nullptr, nullptr);
    clSetKernelArg(k, 0, sizeof(cl_mem), &bb); clSetKernelArg(k, 1, sizeof(cl_mem), &bo);
    cl_ulong nb = (cl_ulong)n_blocks; clSetKernelArg(k, 2, sizeof(cl_ulong), &nb);
    clEnqueueWriteBuffer(c.q, bb, CL_TRUE, 0, n_blocks*34, blocks.data(), 0, nullptr, nullptr);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n_blocks, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bo, CL_TRUE, 0, n_blocks*32*sizeof(float), out.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &n_blocks, nullptr, 0, nullptr, nullptr);
    clFinish(c.q);
    clEnqueueReadBuffer(c.q, bo, CL_TRUE, 0, n_blocks*32*sizeof(float), out2.data(), 0, nullptr, nullptr);
    clFinish(c.q);
    det = (out == out2);
    T.total = n_blocks*32;
    for (size_t i = 0; i < n_blocks*32; ++i) {
        if (f2u(out[i]) != f2u(oracle[i])) {
            T.fail++;
            if (T.first_fail.empty()) { char b[160]; std::snprintf(b, sizeof(b), "i=%zu dev=%a oracle=%a", i, out[i], oracle[i]); T.first_fail = b; }
        }
    }
    clReleaseMemObject(bb); clReleaseMemObject(bo); clReleaseKernel(k); clReleaseProgram(prog);
    return true;
}

// ================================================================ 批次五 parity（照抄 wp23_pilot5.cpp 函数体）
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

// ================================================================ 合并 main（批次四+五顺序：b4 三件 → b5 三件）
int main(int argc, char** argv) {
    std::string cl_dir = "engine/src/q4lite/opencl";
    size_t n_rand = 60000, n_blocks = 4096, rows = 4096; int per = 4, pos0 = 100;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--cl-dir") && i+1 < argc) cl_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--n") && i+1 < argc) n_rand = (size_t)std::atol(argv[++i]);
        else if (!std::strcmp(argv[i], "--blocks") && i+1 < argc) n_blocks = (size_t)std::atol(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows") && i+1 < argc) rows = (size_t)std::atol(argv[++i]);
        else if (!std::strcmp(argv[i], "--dump-fail") && i+1 < argc) { g_dump = 1; g_dump_limit = std::atoi(argv[++i]); }
    }
    ClCtx c;
    if (!cl_pick_gpu(c)) { std::fprintf(stderr, "[wp23b45] FATAL no gpu\n"); return 2; }
    std::printf("[wp23b45] device: %s\n", c.dev_name.c_str());
    int rc = 0;
    struct { const char* name; const char* file; } kerns[] = {
        // 批次四（wp23_pilot4 序）
        {"to_f16", "q4_to_f16_scalar.cl"}, {"to_bf16", "q4_to_bf16_scalar.cl"}, {"dequant_q8_0", "q4_dequant_q8_0_scalar.cl"},
        // 批次五（wp23_pilot5 序）
        {"gamma", "q4_gamma_scalar.cl"}, {"fill_ones", "q4_fill_ones_scalar.cl"}, {"fill_pos", "q4_fill_pos_scalar.cl"}};
    for (auto& kn : kerns) {
        std::string src = read_file(cl_dir + "/" + kn.file);
        if (src.empty()) { std::fprintf(stderr, "[wp23b45] FATAL cannot read %s\n", kn.file); return 2; }
        Tally T; bool det = false;
        std::printf("\n== %s (%s) ==\n", kn.name, kn.file);
        if      (!std::strcmp(kn.name, "to_f16"))      { if (!run_to_f16(c, src, n_rand, T, det)) rc = 2; }
        else if (!std::strcmp(kn.name, "to_bf16"))     { if (!run_to_bf16(c, src, n_rand, T, det)) rc = 2; }
        else if (!std::strcmp(kn.name, "dequant_q8_0")){ if (!run_dequant(c, src, n_blocks, T, det)) rc = 2; }
        else if (!std::strcmp(kn.name, "gamma"))       { if (!run_gamma(c, src, n_rand, T, det)) rc = 2; }
        else if (!std::strcmp(kn.name, "fill_ones"))   { if (!run_fill_ones(c, src, n_rand, T, det)) rc = 2; }
        else                                           { if (!run_fill_pos(c, src, rows, per, pos0, T, det)) rc = 2; }
        std::printf("  total=%zu fail=%zu determinism=%s\n", T.total, T.fail, det ? "PASS" : "FAIL");
        if (T.fail) { std::printf("  FIRST_FAIL: %s\n", T.first_fail.c_str()); rc = 1; }
    }
    std::printf("\n%s\n", rc == 0 ? "PILOT45_PROBE_PASS fails=0" : "PILOT45_PROBE_FAIL");
    return rc;
}