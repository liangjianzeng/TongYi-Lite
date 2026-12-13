#pragma once
// q4_cl_rt.hpp — WP2.2 cl 绑定批次最小 runtime glue（lead 2026-12-12 14:2x，agent-23 零交付接手）。
// 面：cl context/queue 自举（device 0）+ program build（.cl 源文本）+ kernel create/set args +
// NDRange launch（1D/3D）+ finish。仅编译面/自测面；engine 集成点 = WP2.2 后续批次（launch 拦截面裁决在册）。
// 头面 = third_party/OpenCL-Headers（CL/cl.h）；link 面 = libOpenCL.so.1.0.0（host GB10 OpenCL 3.0 实测面）。
#include <CL/cl.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::q4lite::clrt {

inline const char* cl_str(cl_int e) {
    switch (e) {
    case CL_SUCCESS: return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
    case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
    case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
    case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
    default: return "CL_OTHER";
    }
}

struct Context {
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    std::string device_name;
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& o) noexcept
        : ctx(o.ctx), q(o.q), device_name(std::move(o.device_name)) { o.ctx = nullptr; o.q = nullptr; }
    Context& operator=(Context&& o) noexcept {
        if (this != &o) {
            if (q) clReleaseCommandQueue(q);
            if (ctx) clReleaseContext(ctx);
            ctx = o.ctx; q = o.q; device_name = std::move(o.device_name);
            o.ctx = nullptr; q = nullptr;
        }
        return *this;
    }
    ~Context() {
        if (q) clReleaseCommandQueue(q);
        if (ctx) clReleaseContext(ctx);
    }
    bool init(std::string* err = nullptr) {
        cl_uint np = 0;
        cl_int e = clGetPlatformIDs(0, nullptr, &np);
        if (e != CL_SUCCESS || np == 0) { if (err) *err = "no platform " + std::string(cl_str(e)); return false; }
        std::vector<cl_platform_id> plats(np);
        e = clGetPlatformIDs(np, plats.data(), nullptr);
        if (e != CL_SUCCESS) { if (err) *err = cl_str(e); return false; }
        // 设备选择（2026-12-12 lead）：优先 GPU——Android 移植面 = Adreno GPU（K90/K40/小米13），
        //   host GB10 亦 GPU；GPU 类无设备则回退 TYPE_ALL（对齐 pilot cl_pick_gpu 面，避免多设备时误选 CPU）。
        cl_uint n = 0;
        cl_device_type picked = CL_DEVICE_TYPE_ALL;
        if (clGetDeviceIDs(plats[0], CL_DEVICE_TYPE_GPU, 0, nullptr, &n) == CL_SUCCESS && n > 0) {
            picked = CL_DEVICE_TYPE_GPU;
        } else {
            n = 0;
            e = clGetDeviceIDs(plats[0], CL_DEVICE_TYPE_ALL, 0, nullptr, &n);
            if (e != CL_SUCCESS || n == 0) { if (err) *err = "no device " + std::string(cl_str(e)); return false; }
        }
        std::vector<cl_device_id> devs(n);
        e = clGetDeviceIDs(plats[0], picked, n, devs.data(), nullptr);
        if (e != CL_SUCCESS) { if (err) *err = cl_str(e); return false; }
        char name[256] = {0};
        clGetDeviceInfo(devs[0], CL_DEVICE_NAME, sizeof(name), name, nullptr);
        device_name = name;
        ctx = clCreateContext(nullptr, 1, &devs[0], nullptr, nullptr, &e);
        if (e != CL_SUCCESS || !ctx) { if (err) *err = cl_str(e); return false; }
        q = clCreateCommandQueue(ctx, devs[0], 0, &e);
        if (e != CL_SUCCESS || !q) { if (err) *err = cl_str(e); return false; }
        return true;
    }
    cl_device_id dev0() const {
        cl_device_id d = nullptr;
        clGetContextInfo(ctx, CL_CONTEXT_DEVICES, sizeof(d), &d, nullptr);
        return d;
    }
};

struct Program {
    cl_program prog = nullptr;
    ~Program() { if (prog) clReleaseProgram(prog); }
    Program() = default;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&& o) noexcept : prog(o.prog) { o.prog = nullptr; }
    Program& operator=(Program&& o) noexcept {
        if (this != &o) { if (prog) clReleaseProgram(prog); prog = o.prog; o.prog = nullptr; }
        return *this;
    }
    bool build(const Context& c, const std::string& src, std::string* err = nullptr) {
        const char* s = src.c_str();
        size_t l = src.size();
        prog = clCreateProgramWithSource(c.ctx, 1, &s, &l, nullptr);
        if (!prog) { if (err) *err = "createProgramWithSource null"; return false; }
        cl_device_id d0 = c.dev0();
        cl_int e = clBuildProgram(prog, 1, &d0, "", nullptr, nullptr);
        if (e != CL_SUCCESS) {
            char log[8192] = {0};
            clGetProgramBuildInfo(prog, c.dev0(), CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            if (err) *err = std::string(cl_str(e)) + " buildlog: " + log;
            return false;
        }
        return true;
    }
};

struct Kernel {
    cl_kernel k = nullptr;
    ~Kernel() { if (k) clReleaseKernel(k); }
    bool make(const Context& c, const Program& p, const char* name, std::string* err = nullptr) {
        k = clCreateKernel(p.prog, name, nullptr);
        if (!k) { if (err) *err = std::string("createKernel ") + name + " null"; return false; }
        return true;
    }
    cl_int set(cl_uint idx, const void* p, size_t sz) { return clSetKernelArg(k, idx, sz, p); }
    cl_int set_mem(cl_uint idx, cl_mem m) { return clSetKernelArg(k, idx, sizeof(cl_mem), &m); }
    cl_int launch(const Context& c, const std::vector<size_t>& g, const std::vector<size_t>& b) {
        return clEnqueueNDRangeKernel(c.q, k, g.size(), nullptr, g.data(),
                                      b.empty() ? nullptr : b.data(), 0, nullptr, nullptr);
    }
};

inline void finish(const Context& c) { clFinish(c.q); }

}  // namespace strata::q4lite::clrt