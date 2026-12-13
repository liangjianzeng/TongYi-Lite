// strata_opencl_compat.h — opencl_compat 接缝骨架（根头，WP2.2 首步交付）
// ============================================================================
// 出处：WP2.2 前置 = WP2.1 审计 §5.3 执行排序第 1 条
//   （docs/WP2.1_后端接缝审计_20261212.md:208「先做 S4/S10/S11（opencl_compat 头 +
//   与 cpu_compat 的互斥判定）——这是 38 处 include 条件化（S13）的前置」）。
// 设计依据：docs/架构设计_Strata引擎third_party分支与实现规划_20261212.md:102
//   （「新增 include/strata/opencl_compat/：提供 cuda 类型的最小子集别名……仅在
//   STRATA_BACKEND_OPENCL 下生效；q4lite hpp 的 cuda include 改为经 compat 头条件包含」）。
// 先例：include/strata/hip_compat/cuda_runtime.h:2（「Included only by STRATA_ENABLE_HIP
//   builds」）+ 宏映射带 :19-135；include/strata/cpu_compat/（D4 桩；台账
//   docs/执行状态台账_Strata第二引擎.md:91「白名单新目录 = 零上游冲突面」）。
//
// 本单范围（仅骨架，三件）：
//   §1 与 cpu_compat 的互斥判定链（判定源回指 CMake _q4_no_gpu 与 q4_main 后端选择点）；
//   §2 CL 类型别名层（类型经 <CL/cl.h> 解析；解析源 = app third_party/OpenCL-Headers，
//      审计 §4.1 :156-158；不复制 CL 头字节进 strata 树）；
//   §3 CL 错误码 → cudaError_t 风格映射表骨架（仅已审计接缝涉及的错误面）。
// 非本单范围（WP2.2 批次）：照 hip_compat 8 头规模的 cuda 系同名头全家（审计 S10 :40）、
//   38 个 hpp/cuh 的 include 行逐处条件化（S13 :43）、CMake 三态选路（S1-S3 :31-33）、
//   kernels/opencl/ 运行时（审计 §4.4 :168-173）。
// 纪律：本头当前无消费方、未接任何 force-include；未改 cpu_compat/ 既有文件、未改
//   CMakeLists、未改上游源（本单只新增本文件与同目录 README.md）。
// ============================================================================
#pragma once

// ---- §1 互斥判定链（opencl_compat ↔ cpu_compat）--------------------------------
//
// 判定链（书写顺序 = 优先级）：
//   Tier A  STRATA_BACKEND_OPENCL 已定义           → opencl_compat 生效（本文件表面）
//   Tier B  __ANDROID__ / Q4LITE_NO_GPU 已定义     → cpu_compat（D4 桩）表面，本头不适用
//   Tier C  两者皆未定义                           → 真实工具链档（CUDA/HIP 等），本头不适用
//
// 判定源（逐处回指）：
//   编译期·cpu_compat 侧：CMake `_q4_no_gpu = ANDROID OR Q4LITE_NO_GPU`
//     （src/q4lite/CMakeLists.txt:135-137，delta D3；cpu_compat include 目录 :229 +
//     strata_cpu_guards.hpp force-include :235-236；守卫锚注释 cpu_compat/strata_cpu_guards.hpp:1-20）。
//     注意：Q4LITE_NO_GPU 现状是 CMake-only 变量（CMakeLists.txt:135-136，全树无
//     target_compile_definitions 透传位）——预处理器链上 Tier B 实际只能由 __ANDROID__
//     原生触发；host CPU-only parity 构建（Q4LITE_NO_GPU=ON，CMakeLists.txt:136）经
//     CMake include 路径进桩、不经此宏。若后续批次要本链成为唯一判定源，CMake 批次
//     须补 Q4LITE_NO_GPU 宏透传（现状缺口，已核 CMakeLists.txt 全文仅 :135-136 两处）。
//   编译期·opencl 侧：STRATA_BACKEND_OPENCL 宏名出处 = 架构设计 :102；CMake 侧定义机制
//     照 STRATA_USE_HIP=1 先例（src/q4lite/CMakeLists.txt:150
//     `target_compile_definitions(q4lite_hip_rt INTERFACE STRATA_USE_HIP=1 ...)`）。
//   运行期·后端选择消费点（= q4_main）：q4_main.cpp:410-415（`#if !defined(STRATA_USE_HIP)`
//     门内 cudaSetDevice + cudaMemGetInfo 按显存选 prefill chunk）与 :562-573
//     （cudaSetDevice / q4_free_device_bytes + integrated / elastic auto
//     `!integrated && vmm_available()` / vram-cap ballast cudaMalloc / embed-host auto
//     total<20GiB）——审计 S20（:50）：「main 的直调 CUDA 是 D4 桩的最大消费面（桩必须
//     陪跑）；OpenCL 路若用 opencl_compat 别名则 main 可零改动——compat 头必须覆盖 main
//     用到的全部 API」。Tier A 上这些 cuda 名经 opencl_compat 封装解析；Tier B 上解析到
//     D4 桩（cpu_compat/cuda_runtime.h:110-158 对应面）。
//   K90 注记：目标机是 Android，OpenCL 构建同时满足 __ANDROID__ 与 STRATA_BACKEND_OPENCL
//     ——链序把 STRATA_BACKEND_OPENCL 放首位，Tier A 胜出。D3 现状「ANDROID 无条件走
//     CPU shim」（审计 S2 :32）改为「按选项选路」属 WP2.2 CMake 批次（S1-S3 同批，
//     审计 §5.3 第 2 条 :209），非本单。
// ------------------------------------------------------------------------------

#if defined(STRATA_BACKEND_OPENCL) && defined(Q4LITE_NO_GPU)
// 显式互斥冲突：opencl 档与 cpu_compat 档同时被请求。两个 compat 目录不得同时前置
// （审计 S4 :34「同名头冲突：cpu_compat 与 opencl_compat 不能同时前置……CMake 判定要写清」）。
// 注：Q4LITE_NO_GPU 现状非编译期宏（见上），本闸只防未来批次透传后两档同开的误配。
#error "STRATA_BACKEND_OPENCL and Q4LITE_NO_GPU are mutually exclusive: opencl tier vs cpu_compat tier (audit S4, WP2.1:34)"
#endif

#if defined(STRATA_BACKEND_OPENCL)

// ===== Tier A：opencl_compat 生效 =====
#define STRATA_OPENCL_COMPAT_ACTIVE 1

#if defined(Q4_CPU_SMEM_ELEMS)
// 绊线：Q4_CPU_SMEM_ELEMS 仅由 cpu_compat D4 桩定义（cpu_compat/cuda_runtime.h:406）。
// 它已可见 = 桩表面已进本 TU = 两个 compat 目录同时上了 include 路径。
// （尽力检测：只抓「桩先于本头被 include」的次序；主互斥保证 = CMake include 路径
//  互斥，审计 S4 :34，WP2.2 CMake 批次落。）
#error "opencl_compat and cpu_compat are both active: D4 stub surface (Q4_CPU_SMEM_ELEMS) already pulled in (audit S4, WP2.1:34)"
#endif

// ---- §2 CL 类型别名层 ----------------------------------------------------------
// 类型唯一来源 = Khronos OpenCL-Headers（app third_party/OpenCL-Headers/CL/，18 头实测
// ls；审计 §4.1 :156-158「engine 侧 opencl 构建的 CL/cl.h 解析源」）。opencl-stub 消费
// 同一份 <CL/cl.h>（third_party/opencl-stub/opencl_stub.c:13）——不存在第二个类型来源，
// dlopen 面（opencl-stub）只解决链接/运行期符号转发，不提供 typedef（复用 vs 重实现判定
// 全文见同目录 README.md §3）。
// 纪律：不复制 CL 头字节进 strata 树；include 路径由 WP2.2 CMake 批次给出（先例：
// third_party/opencl-stub/CMakeLists.txt:7 ${OpenCL_INCLUDE_DIR}；
// OpenCL-Headers/CMakeLists.txt:23-24 的 OpenCL::Headers INTERFACE 目标）。
#if !defined(__has_include)
#error "opencl_compat requires __has_include (C++17 toolchain: NDK r26+ clang / host GCC 13 both provide it)"
#elif !__has_include(<CL/cl.h>)
#error "<CL/cl.h> not on the include path: the WP2.2 CMake batch must add OpenCL-Headers (app third_party/OpenCL-Headers) to the search path (audit 4.1, WP2.1:156-158)"
#else
#include <CL/cl.h>   // cl_platform_id/device_id/context/command_queue/mem/program/kernel/event: cl.h:35-42；cl_int: cl_platform.h:151/257；C++ extern "C" 守卫: cl.h:23
#endif

namespace strata::opencl_compat {
// CL 句柄面别名（骨架期最小集；cuda 侧 device/stream/event/half/dim3 等价物全套 =
// WP2.2 批次的同名头，审计 S10 :40，架构设计 :102）。
using platform_id   = cl_platform_id;
using device_id     = cl_device_id;
using context       = cl_context;
using command_queue = cl_command_queue;
using program       = cl_program;
using kernel        = cl_kernel;
using mem           = cl_mem;
using event         = cl_event;
using int_t         = cl_int;
}  // namespace strata::opencl_compat

// ---- §3 CL 错误码 → cudaError_t 风格映射表骨架 ----------------------------------
// cuda 侧名面 = D4 桩枚举镜像（cpu_compat/cuda_runtime.h:13-21：cudaSuccess/InvalidValue/
// MemoryAllocation/NotSupported/NotReady/Unknown）——q4_main/q4_engine 错误分支实际消费的
// 名字集。值为 D4 本地约定（如 NotReady=60，非 CUDA ABI 的 600）：树内跨档一致、分支同构，
// opencl 档不与真实 CUDA 运行期共存（NDK 无 CUDA 工具链，审计 S3 :33）。
// cuda 系类型面的最终归属 = WP2.2 批次 opencl_compat/cuda_runtime.h（S10 :40）：届时应
// include 本头复用本节值，不得重定义（enum 重定义即编译错）。批次若决定改归属，可定义
// STRATA_OPENCL_COMPAT_DEFER_CUDA_ERROR_SURFACE 跳过本节。
#ifndef STRATA_OPENCL_COMPAT_DEFER_CUDA_ERROR_SURFACE
typedef int cudaError_t;
enum cudaErrorEnum {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotSupported = 8,
    cudaErrorNotReady = 60,
    cudaErrorUnknown = 999,
};
#endif

namespace strata::opencl_compat {
// 映射表（骨架）：仅已审计接缝涉及的错误面入表；表随 WP2.2 批次逐缝增长。
// CL 码值回指：third_party/OpenCL-Headers/CL/cl.h:193-247（实测）。
// stub 语义注记：opencl-stub 无驱动时直接返回 0（CL_SUCCESS）——CL_FORWARD 宏
// （opencl_stub.c:131-141）在库缺失时 `return 0`（:136-138）；文件头注释 :10-11「the shim
// returns CL_SUCCESS with zero platforms/errors so the backend simply finds no devices and
// the app falls back to CPU」。即：无驱动路不进本映射表，CPU 兜底的判定点是设备枚举
// （零 platform，opencl_stub.c:113-123 的 clGetPlatformIDs 探测），不是错误映射。
inline cudaError_t map_error(cl_int cl_err) {
    switch (cl_err) {
        case CL_SUCCESS:                       // 0,  cl.h:193
            return cudaSuccess;                // S20(:50)/S23(:53)/S24(:54) 全部成功路
        case CL_INVALID_VALUE:                 // -30, cl.h:218
            return cudaErrorInvalidValue;      // S23(:53) 参数面
        case CL_INVALID_MEM_OBJECT:            // -38, cl.h:226
            return cudaErrorInvalidValue;      // S23(:53) 句柄面
        case CL_MEM_OBJECT_ALLOCATION_FAILURE: // -4,  cl.h:197
        case CL_OUT_OF_HOST_MEMORY:            // -6,  cl.h:199（K90 UMA：host≈device 内存）
        case CL_OUT_OF_RESOURCES:              // -5,  cl.h:198
            return cudaErrorMemoryAllocation;  // S23(:53)/S24(:54) 分配面（716 处裸调，审计 §3.4 :149）
        case CL_DEVICE_NOT_FOUND:              // -1,  cl.h:194
            return cudaErrorNotSupported;      // S20(:50) 设备查询面；无驱动兜底见上方 stub 注记
        case CL_BUILD_PROGRAM_FAILURE:         // -11, cl.h:204
        case CL_INVALID_BINARY:                // -42, cl.h:230
        case CL_INVALID_KERNEL_NAME:           // -46, cl.h:234
        case CL_INVALID_KERNEL_DEFINITION:     // -47, cl.h:235
        case CL_INVALID_KERNEL:                // -48, cl.h:236
        case CL_INVALID_KERNEL_ARGS:           // -52, cl.h:240
            return cudaErrorUnknown;           // kernel/program 构建面：归属 = kernels/opencl/
                                               // 错误门（审计 §4.4 第 2 条 :171；S25 :55 metal
                                               // stubs 先例），骨架期先映 Unknown，批次设计错误门
                                               // 时（bad-kernel probe→fallback→REFUSE 三层）再细分
        case CL_MAP_FAILURE:                   // -12, cl.h:205
            return cudaErrorUnknown;           // S24(:54) pinned/map 面（clEnqueueMapBuffer 路）；
                                               // 归属 = kernels/opencl/ 运行时批次
        default:
            return cudaErrorUnknown;           // 999：表增长默认
    }
}
}  // namespace strata::opencl_compat

#elif defined(__ANDROID__) || defined(Q4LITE_NO_GPU)

// ===== Tier B：cpu_compat（D4 桩）表面，本头不适用 =====
// 判定源：CMake _q4_no_gpu（src/q4lite/CMakeLists.txt:135-137）；cpu_compat include 目录
// :229；strata_cpu_guards.hpp force-include :235-236。
// 本头出现在此档 = include 路径选路错误（审计 S4 :34 同名头冲突）。
#error "opencl_compat is not applicable on the cpu_compat (D4 stub) tier: check include-path routing (CMakeLists.txt:226-236; audit S4, WP2.1:34)"

#else

// ===== Tier C：真实工具链档（CUDA/HIP 等），本头不适用 =====
// 先例立场：hip_compat/cuda_runtime.h:2「Included only by STRATA_ENABLE_HIP builds.
// CUDA builds use NVIDIA headers.」
#error "opencl_compat is not applicable on the CUDA/HIP toolchain tier: this header is active only under STRATA_BACKEND_OPENCL (arch design 2.1:102)"

#endif  // tier decision chain
