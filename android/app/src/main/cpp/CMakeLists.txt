cmake_minimum_required(VERSION 3.22.1)

project("tongyilite_native" VERSION 0.1.3 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# --------------------------------------------------------------------------
# Locate llama.cpp source (submodule at project root third_party/llama.cpp)
# --------------------------------------------------------------------------
# Go up: cpp → main → src → app → android → TongYi-Lite (project root) = 5 levels
set(PROJECT_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../..)
set(LLAMA_CPP_DIR ${PROJECT_ROOT_DIR}/third_party/llama.cpp)

if(NOT EXISTS "${LLAMA_CPP_DIR}/src/llama.cpp")
    message(FATAL_ERROR "llama.cpp not found at: ${LLAMA_CPP_DIR}")
endif()

if(NOT EXISTS ${LLAMA_CPP_DIR}/src/llama.cpp)
    message(FATAL_ERROR
        "llama.cpp not found at ${LLAMA_CPP_DIR}.\n"
        "Run: git submodule update --init --recursive"
    )
endif()

# --------------------------------------------------------------------------
# llama.cpp build options
# --------------------------------------------------------------------------
# Disable features incompatible with Android NDK cross-compilation
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP ON CACHE BOOL "" FORCE)
# ggml-cpu KleidiAI optimized kernels. llama.cpp b10176 fetches this via
# FetchContent from GitHub at configure time (ggml/src/ggml-cpu/CMakeLists.txt
# downloads kleidiai-v1.24.0-src.tar.gz). The build sandbox has no GitHub access,
# so we VENDOR the source locally (third_party/kleidiai, cloned from the official
# repo at tag v1.24.0) and point FetchContent at it via
# FETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD -> no network needed at configure time.
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
set(KLEIDIAI_VENDOR_DIR ${PROJECT_ROOT_DIR}/third_party/kleidiai)
if(NOT EXISTS "${KLEIDIAI_VENDOR_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "KleidiAI source not found at ${KLEIDIAI_VENDOR_DIR}. Run: git clone --depth 1 --branch v1.24.0 https://github.com/ARM-software/kleidiai ${KLEIDIAI_VENDOR_DIR}")
endif()
# NOTE(b11028 upgrade): upstream renamed the FetchContent project from
# `KleidiAI_Download` (<=fe8156f) to `kleidiai`, so the override variable is now
# FETCHCONTENT_SOURCE_DIR_KLEIDIAI. Set BOTH names so the vendored source is used
# regardless of the llama.cpp tree version -- a mismatched name means CMake tries
# a network download and, if someone softens the failure, silently disables the
# KleidiAI kernels (silent ~2x CPU slowdown; see the -O3 incident in AGENTS.md).
set(FETCHCONTENT_SOURCE_DIR_KLEIDIAI ${KLEIDIAI_VENDOR_DIR} CACHE STRING "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD ${KLEIDIAI_VENDOR_DIR} CACHE STRING "" FORCE)
message(STATUS "KleidiAI vendored source -> ${KLEIDIAI_VENDOR_DIR}")
# The Android debug variant compiles with -O0 and no NDEBUG, leaving llama.cpp's
# quantized matmul kernels unoptimized -> ~0.6 tok/s on a 0.5B model. Force -O3
# -DNDEBUG. NDEBUG also makes get_logits_ith return nullptr (not GGML_ABORT) on
# out-of-range, so the JNI null-check actually works.
#
# CRITICAL: setting only CMAKE_C_FLAGS_DEBUG is NOT enough. The Android NDK
# toolchain re-applies its own debug flags (-g) for the Debug config and clobbers
# that variable (verified: the current build's compile_commands.json shows -march
# but NO -O3 and NO -DNDEBUG on ggml-cpu / kleidiai sources -> CPU quantized
# matmul ran unoptimized at ~0.6-1.2 tok/s, i.e. exactly the "all models equally
# slow / pre-KleidiAI" symptom). Use directory-scoped add_compile_options /
# add_compile_definitions instead, which the NDK toolchain cannot clobber and
# which propagate to the llama / ggml-cpu / kleidiai / mtmd subdirectory targets.
set(CMAKE_C_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "" FORCE)
add_compile_options(-O3)
add_compile_definitions(NDEBUG)
# Target the device's real microarchitecture so ggml-cpu / KleidiAI can emit
# dotprod + i8mm kernels instead of the slow armv8-a baseline. This APK only
# ships to the test device (SM8735 / Adreno 825, Armv9), so the narrower -march
# is safe. Host vulkan-shaders-gen uses its own host toolchain (ExternalProject,
# see host-toolchain-mingw.cmake / host-toolchain-linux.cmake) and is
# unaffected by this flag.
#
# Set via GGML_CPU_ARM_ARCH (NOT a manual -march flag): ggml-cpu's KleidiAI
# kernels are gated by the arch extensions. Historically this was
# armv8.2-a+dotprod for Cortex-A78 compatibility; 2026-10-15 真机 A/B (K90/830,
# 64 tok 交替控温) 证实 v86 满血档 +23% (5.59 vs 4.55 t/s)，故升到官方
# MiniCPM-V-Apps 同款满血档 —— 当时 APK 仅发 SM8735 / 8 Gen3(740) / 8 Gen5(K90)
# 三台 Armv9 测试机。
# [k40fix 2026-11-07] 车队扩入 K40/alioth（SD865, Cortex-A77 = armv8.2）后满血档
# 在真机 SIGILL（ILL_ILLOPC，pc@libggml-cpu.so ggml_graph_compute 内核，i8mm/bf16
# 指令 A77 无实现 → 未定义指令）。i8mm/bf16 是 A78+ 才有的扩展，回退到
# armv8.2-a+dotprod+fp16（A77 有 dotprod+fp16，全车队可跑）：
#   - K40：消除 decode SIGILL（app-face 收口前置条件）；
#   - 740/830/K90：功能与数值零变化，仅 CPU offload 档位回到 2026-10-15 之前的
#     dotprod 档（重型算子在 GPU，CPU 档位影响有限；若要找回 +23% CPU 纯解码，
#     需上 GGML_CPU_ALL_VARIANTS 运行时派发，另行立项）。
set(GGML_CPU_ARM_ARCH armv8.2-a+dotprod+fp16 CACHE STRING "" FORCE)

# Vulkan GPU acceleration requires the LunarG SDK (glslc) plus a native host
# C++ compiler on the build machine (to build `vulkan-shaders-gen`).
option(GGML_VULKAN "ggml: use Vulkan for GPU acceleration" OFF)
if(DEFINED ANDROID_ABI AND ANDROID_ABI STREQUAL "arm64-v8a")
    # Host dispatch (Win/Linux dual-host): the Vulkan backend needs a Vulkan
    # SDK (glslc + vulkan.hpp) plus a host C++ toolchain to build
    # `vulkan-shaders-gen` (ExternalProject).
    #   Windows host: LunarG SDK at C:/VulkanSDK + MinGW-w64 GCC
    #                 (host-toolchain-mingw.cmake)
    #   Linux host:   SDK dir assembled by tool/setup_vulkan_sdk.sh
    #                 (default ~/vulkan-sdk) + host GCC
    #                 (host-toolchain-linux.cmake)
    # The VULKAN_SDK environment variable overrides the SDK dir on both hosts.
    # If anything is absent, skip the Vulkan backend so the build still
    # succeeds (OpenCL + CPU remain); see README.
    if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        set(_vk_sdk_default "C:/VulkanSDK/1.4.357.0")
        set(_vk_host_tc "${CMAKE_CURRENT_SOURCE_DIR}/host-toolchain-mingw.cmake")
        set(_vk_glslc "glslc.exe")
    else()
        if(DEFINED ENV{HOME})
            set(_vk_sdk_default "$ENV{HOME}/vulkan-sdk")
        else()
            set(_vk_sdk_default "/opt/vulkan-sdk")
        endif()
        set(_vk_host_tc "${CMAKE_CURRENT_SOURCE_DIR}/host-toolchain-linux.cmake")
        set(_vk_glslc "glslc")
    endif()
    set(_vk_sdk "${_vk_sdk_default}")
    if(DEFINED ENV{VULKAN_SDK} AND IS_DIRECTORY "$ENV{VULKAN_SDK}")
        set(_vk_sdk "$ENV{VULKAN_SDK}")
    endif()
    if(EXISTS "${_vk_sdk}/Bin/${_vk_glslc}" AND EXISTS "${_vk_sdk}/Include/vulkan/vulkan.hpp" AND EXISTS "${_vk_host_tc}")
        set(GGML_VULKAN ON CACHE BOOL "" FORCE)
        message(STATUS "Vulkan ENABLED (GPU backend) for arm64-v8a (host=${CMAKE_HOST_SYSTEM_NAME}, sdk=${_vk_sdk})")
    else()
        set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
        message(WARNING "Vulkan SDK (${_vk_sdk}/Bin/${_vk_glslc}) / host toolchain (${_vk_host_tc}) missing -> Vulkan backend skipped; OpenCL + CPU remain")
    endif()

    # Point FindVulkan (glslc) and find_package(SPIRV-Headers) at the LunarG SDK.
    set(ENV{VULKAN_SDK} "${_vk_sdk}")
    # The Android toolchain sets CMAKE_FIND_ROOT_PATH_MODE_PROGRAM=ONLY, so
    # FindVulkan's find_program(glslc) cannot see the host SDK's Bin/
    # (symptom: "Vulkan_GLSLC_EXECUTABLE-NOTFOUND" in shader compile lines).
    # Pin it to the dispatched SDK dir, same technique as SPIRV-Headers_DIR.
    if(EXISTS "${_vk_sdk}/Bin/${_vk_glslc}")
        set(Vulkan_GLSLC_EXECUTABLE "${_vk_sdk}/Bin/${_vk_glslc}" CACHE FILEPATH "glslc used for ggml-vulkan shader generation" FORCE)
        message(STATUS "Vulkan_GLSLC_EXECUTABLE -> ${Vulkan_GLSLC_EXECUTABLE}")
    endif()
    # RESEARCH(vendor fix): use the newer glslc (shaderc v2026.3) from the local
    # study SDK for SPIR-V generation -- numerically verified on Adreno 825
    # (unpack8/Int8 + subgroup + fusion fixes were validated with this exact
    # compiler). Headers/libs still come from the full LunarG SDK above.
    set(_vk_glslc_new "${PROJECT_ROOT_DIR}/_study/vkcli/sdk/vksdk-new/Bin/glslc.exe")
    if(EXISTS "${_vk_glslc_new}")
        set(Vulkan_GLSLC_EXECUTABLE "${_vk_glslc_new}" CACHE FILEPATH "glslc used for ggml-vulkan shader generation" FORCE)
        message(STATUS "glslc override -> ${_vk_glslc_new}")
    endif()
    # Explicitly hint find_package(SPIRV-Headers) at the SDK config dir so the
    # Vulkan backend configures reliably regardless of CMAKE_PREFIX_PATH state.
    set(SPIRV-Headers_DIR "${_vk_sdk}/Lib/cmake/SPIRV-Headers" CACHE PATH "SPIRV-Headers cmake config" FORCE)

    # ggml calls find_package(SPIRV-Headers CONFIG REQUIRED). The Android
    # toolchain sets CMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY, so config packages
    # living on the Windows host are invisible. Pin the directory directly.
    # (SPIRV-Headers is header-only and is not actually included by
    # ggml-vulkan.cpp -- it only needs to satisfy the find_package call.)
    if(EXISTS "${_vk_sdk}/Lib/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake")
        set(SPIRV-Headers_DIR "${_vk_sdk}/Lib/cmake/SPIRV-Headers" CACHE PATH "" FORCE)
        message(STATUS "SPIRV-Headers_DIR -> ${SPIRV-Headers_DIR}")
        # [v1.1.1 升级判例 2026-12-09] llama.cpp v1.1.1 起 ggml-vulkan/CMakeLists.txt
        # target_link_libraries(... SPIRV-Headers::SPIRV-Headers)，CMake Generate 步
        # 校验 imported target 的 INTERFACE_INCLUDE_DIRECTORIES 实存。而
        # setup_vulkan_sdk.sh 组装的 SPIRV-HeadersConfig.cmake 声明
        # ${prefix}/include（小写），SDK 布局却是 Include/（大写，LunarG 惯例）——
        # 路径从未匹配过；v0.9.0 不 link 该 target 所以从未触发，v1.1.1 直接
        # FATAL（"Imported target includes non-existent path"）。用 v1.1.1 官方
        # 逃生舱 GGML_VULKAN_SPIRV_INCLUDE_DIR 覆盖为实存目录。SPIRV-Headers 是
        # header-only 且 ggml-vulkan 源码实际不 include 它，目录内容无关紧要，
        # 只需存在即过校验。
        set(GGML_VULKAN_SPIRV_INCLUDE_DIR "${_vk_sdk}/Include" CACHE PATH "" FORCE)
        message(STATUS "GGML_VULKAN_SPIRV_INCLUDE_DIR -> ${GGML_VULKAN_SPIRV_INCLUDE_DIR}")
    else()
        message(WARNING "SPIRV-HeadersConfig.cmake not found under ${_vk_sdk}")
    endif()

    # ggml-vulkan builds `vulkan-shaders-gen` as a host tool. The build host
    # may have no MSVC (Windows) or a restricted toolchain (Android cross),
    # so we pin a dedicated host toolchain per host OS (dispatched above:
    # MinGW-w64 on Windows, host GCC on Linux).
    if(EXISTS "${_vk_host_tc}")
        set(GGML_VULKAN_SHADERS_GEN_TOOLCHAIN "${_vk_host_tc}" CACHE FILEPATH "Host toolchain for vulkan-shaders-gen" FORCE)
        message(STATUS "Vulkan shaders-gen host toolchain -> ${_vk_host_tc}")
    else()
        message(WARNING "host toolchain ${_vk_host_tc} missing; ggml may fail to find a host C++ compiler")
    endif()

    # On Android the Vulkan loader (libvulkan.so) is provided by the OS at
    # runtime. ggml links `Vulkan::Vulkan`, which FindVulkan would otherwise
    # resolve to the Windows import lib (vulkan-1.lib) shipped in the LunarG
    # SDK. That PE/COFF lib cannot be linked by the Android (ELF/lld) linker,
    # so force the loader to the NDK stub for aarch64.
    # The NDK sysroot only ships the C header <vulkan/vulkan.h>; the C++
    # bindings <vulkan/vulkan.hpp> that ggml-vulkan.cpp includes come from the
    # LunarG SDK. CMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY hides the host SDK
    # from find_path(), so pin the include dir explicitly. Using the SDK
    # headers for both .h and .hpp keeps the struct/enum definitions in sync.
    if(EXISTS "${_vk_sdk}/Include/vulkan/vulkan.hpp")
        set(Vulkan_INCLUDE_DIR "${_vk_sdk}/Include" CACHE PATH "Vulkan headers (LunarG SDK)" FORCE)
        message(STATUS "Vulkan_INCLUDE_DIR -> ${Vulkan_INCLUDE_DIR}")
    else()
        message(WARNING "vulkan.hpp not found under ${_vk_sdk}/Include")
    endif()

    if(DEFINED ANDROID_NDK)
        # Use the stub matching the app's minSdk. The API 24 stub only exports
        # Vulkan 1.0 entry points, so ggml-vulkan fails to link with
        # "undefined symbol: vkGetPhysicalDeviceFeatures2" (Vulkan 1.1, API 28+).
        if(DEFINED ANDROID_PLATFORM_LEVEL)
            set(_vk_api "${ANDROID_PLATFORM_LEVEL}")
        else()
            set(_vk_api 33)
        endif()
        # NDK prebuilt dir name follows the BUILD HOST (windows-x86_64 /
        # linux-x86_64 / linux-aarch64 / darwin-*); the sysroot layout is
        # identical across them.
        if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
            set(_ndk_host_tags "windows-x86_64")
        elseif(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
            set(_ndk_host_tags "linux-aarch64;linux-x86_64")
        else()
            set(_ndk_host_tags "linux-x86_64;linux-aarch64")
        endif()
        set(_vk_stub "")
        foreach(_tag ${_ndk_host_tags})
            set(_cand "${ANDROID_NDK}/toolchains/llvm/prebuilt/${_tag}/sysroot/usr/lib/aarch64-linux-android/${_vk_api}/libvulkan.so")
            if(EXISTS "${_cand}")
                set(_vk_stub "${_cand}")
                break()
            endif()
        endforeach()
        if(_vk_stub)
            set(Vulkan_LIBRARY "${_vk_stub}" CACHE FILEPATH "Android Vulkan loader stub" FORCE)
            message(STATUS "Vulkan loader -> ${_vk_stub}")
        else()
            message(WARNING "NDK Vulkan stub not found under ${ANDROID_NDK}/toolchains/llvm/prebuilt/{${_ndk_host_tags}}; linking may fail")
        endif()
    else()
        message(WARNING "ANDROID_NDK not defined; cannot pin Vulkan loader stub")
    endif()
endif()

# --------------------------------------------------------------------------
# OpenCL GPU backend (second GPU path, alongside Vulkan)
# --------------------------------------------------------------------------
# The ggml-opencl backend supports Q4_K (incl. Q4_K_M) matmul on contiguous
# F32 activations with Adreno-optimized kernels (GGML_OPENCL_USE_ADRENO_KERNELS,
# default ON). llama.rn runs Android GPU offload on this backend (Adreno 700+),
# while our Vulkan path is numerically corrupt on Adreno 825 — hence both are
# compiled so the user can pick at runtime.
option(GGML_OPENCL "ggml: use OpenCL" OFF)
if(DEFINED ANDROID_ABI AND ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_OPENCL ON CACHE BOOL "" FORCE)
    # [tongyi dense4b 2026-10-31] Match the perf-kit build flags: without these the
    # APK lib ships generic kernels (4.0 MB vs 12.3 MB with Adreno-optimized
    # matmul) and app GPU decode loses to CPU even where llama-bench wins.
    set(GGML_OPENCL_EMBED_KERNELS ON CACHE BOOL "" FORCE)
    set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
    set(GGML_OPENCL_TARGET_VERSION 300 CACHE STRING "" FORCE)
    # [TongYi-Lite 2026-11-01 S1 发射税] 事件计时（cl_event profiling）→ 每内核真实 GPU ns。
    # S1 判决需要把 host 等待与 GPU 执行分开：NO_FA 打平证明慢在内核执行侧，
    # 需要 profiling 事件把每内核 GPU 时间按名字列出来（flush_profiling_batch 已有批量落日志）。
    set(GGML_OPENCL_PROFILING ON CACHE BOOL "" FORCE)
    message(STATUS "OpenCL ENABLED (GPU backend) for arm64-v8a")

    # Android NDK has no OpenCL SDK; vendor the Khronos headers (header-only)
    # and resolve the loader at runtime (dlopen) like llama.rn does. Pre-seed
    # the variables find_package(OpenCL) would produce so its REQUIRED call
    # inside ggml-opencl/CMakeLists.txt succeeds on the Android toolchain
    # (where CMAKE_FIND_ROOT_PATH_MODE_* hide host packages).
    set(_ocl_hdr "${PROJECT_ROOT_DIR}/third_party/OpenCL-Headers")
    # fallback: derive from source dir (cpp -> project root is 4 levels up)
    if(NOT EXISTS "${_ocl_hdr}/CL/cl.h")
        set(_ocl_hdr "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/OpenCL-Headers")
    endif()
    if(EXISTS "${_ocl_hdr}/CL/cl.h")
        set(OpenCL_INCLUDE_DIR "${_ocl_hdr}" CACHE PATH "Vendored Khronos OpenCL-Headers" FORCE)
        set(OpenCL_INCLUDE_DIRS "${_ocl_hdr}" CACHE PATH "Vendored Khronos OpenCL-Headers" FORCE)
        message(STATUS "OpenCL_INCLUDE_DIR -> ${_ocl_hdr}")
    else()
        message(WARNING "OpenCL-Headers not found at ${_ocl_hdr}; OpenCL backend will fail to configure")
    endif()
    # On Android the OpenCL loader (libOpenCL.so) is provided by the OS at
    # runtime; ggml-opencl links ${OpenCL_LIBRARIES} directly against cl*
    # symbols, so we must satisfy those at link time with our stub library
    # (the real libOpenCL.so from the device overrides the stub's weak
    # symbols at load time via <uses-native-library required="false">).
    # The stub target is created BEFORE add_subdirectory(llama) because
    # ggml-opencl/CMakeLists.txt does target_link_libraries(... PRIVATE
    # ${OpenCL_LIBRARIES}) during its own configure step.
    if(DEFINED ANDROID_NDK)
        add_subdirectory(${PROJECT_ROOT_DIR}/third_party/opencl-stub ${CMAKE_CURRENT_BINARY_DIR}/opencl-stub)
        set(OpenCL_LIBRARIES opencl_stub CACHE FILEPATH "OpenCL link-time stub (weak; overridden by device libOpenCL.so)" FORCE)
        set(OpenCL_LIBRARY opencl_stub CACHE FILEPATH "OpenCL link-time stub (weak; overridden by device libOpenCL.so)" FORCE)
        message(STATUS "OpenCL_LIBRARIES -> opencl_stub (weak; device libOpenCL.so at runtime)")
    else()
        set(OpenCL_LIBRARIES "" CACHE FILEPATH "OpenCL loader (none)" FORCE)
    endif()
endif()

# --------------------------------------------------------------------------
# Hexagon NPU backend (A-line ggml-hexagon) -- M1 R1, 2026-12-23
# --------------------------------------------------------------------------
# [R1 更正，见 docs/NPU新线方案_2026-12-21.md 🛑R1 块 + npu-restart/m1/M1_prereg.md
# 修订 R1 + 账本 M1-SETUP-001] M1 载体 = 本 APK 内置 vendored ggml-hexagon
# （GGML_HEXAGON=ON）。MobiInfer APK 降级为三用途：① M0 探针载体 ② 参照侧
# ③ 预构 skel 供体。D1 配对腿的后端控制在本 App 的 JNI/env，不在 MobiInfer。
#
# 工具链分割（宿主 = x64 Windows；SDK 的 qaic/hexagon-clang 是 Linux ELF）：
# 独立 Hexagon SDK 6.7.0.0 在仓库外 E:\MyLLM\hexagon\6.7.0.0（机器本地路径，
# 与上面 Vulkan SDK 同模式；环境变量 HEXAGON_SDK_ROOT 可覆盖）。IDL 产物由
# WSL 预生成入 ggml-hexagon/htp/（htp_iface.h/_stub.c/_skel.c，随仓提交）；
# HTP skel（libggml-htp-vXX.so）由 WSL 预构后入 jniLibs/arm64-v8a/
# （Android FastRPC 从 app 解包 lib 目录加载；DSPRPC_CONTROL_UNSIGNED_MODULE
# ⇒ 无需签名）。GGML_HEXAGON_HOST_PREBUILT 正是接进
# ggml-hexagon/CMakeLists.txt 的这套开关。
# 首机构建即 SELinux 域墙实测（11-13 判例打在 QNN 路径；A-line FastRPC-direct
# 在普通 App 域已被 MobiInfer M0 011/019/020/024 证明可走）——不预判。
option(GGML_HEXAGON "ggml: use Hexagon NPU" OFF)
if(DEFINED ANDROID_ABI AND ANDROID_ABI STREQUAL "arm64-v8a")
    # [L251 2026-12-26] Linux 宿主（DGX Spark 打包常态，tool/build_apk.sh）候选补全：
    # 原候选只有 Windows 路径（M1 R1 时期宿主=Windows），Linux 上四门恒缺席 ⇒ hexagon
    # 被 FORCE OFF＝P2 换装库永远进不了 APK。本机 stub SDK 四件套齐验（$HOME/hexagon/6.7.0.0）。
    set(_hex_sdk "")
    foreach(_hex_cand "$ENV{HEXAGON_SDK_ROOT}" "$ENV{HOME}/hexagon/6.7.0.0" "E:/MyLLM/hexagon/6.7.0.0")
        if(_hex_cand AND IS_DIRECTORY "${_hex_cand}")
            set(_hex_sdk "${_hex_cand}")
            break()
        endif()
    endforeach()
    if(_hex_sdk
       AND EXISTS "${_hex_sdk}/hexagon_sdk.json"
       AND EXISTS "${_hex_sdk}/build/cmake/hexagon_fun.cmake"
       AND EXISTS "${_hex_sdk}/incs/rpcmem.h"
       AND EXISTS "${PROJECT_ROOT_DIR}/third_party/llama.cpp/ggml/src/ggml-hexagon/htp/htp_iface_stub.c")
        set(GGML_HEXAGON ON CACHE BOOL "" FORCE)
        set(GGML_HEXAGON_HOST_PREBUILT ON CACHE BOOL "" FORCE)
        set(HEXAGON_SDK_ROOT "${_hex_sdk}" CACHE PATH "Hexagon SDK (HLOS-side headers)" FORCE)
        # HEXAGON_TOOLS_ROOT: ggml-hexagon/CMakeLists.txt auto-derives it from
        # hexagon_sdk.json when unset; unused in host-prebuilt mode anyway.
        message(STATUS "Hexagon ENABLED (NPU backend, host-prebuilt mode) for arm64-v8a; SDK=${_hex_sdk}")
    else()
        set(GGML_HEXAGON OFF CACHE BOOL "" FORCE)
        message(WARNING "Hexagon SDK / pre-generated IDL not found (tried HEXAGON_SDK_ROOT env + $ENV{HOME}/hexagon/6.7.0.0 + E:/MyLLM/hexagon/6.7.0.0); Hexagon NPU backend skipped; OpenCL + CPU remain")
    endif()
endif()

# --------------------------------------------------------------------------
# llmlib: static library from llama.cpp
# --------------------------------------------------------------------------
# Build the `common` utils library too. It carries the official speculative
# (MTP/NextN) decoding driver (common/speculative.{h,cpp}) plus the higher-level
# common_sampler that common_speculative_* depends on. LLAMA_BUILD_COMMON
# defaults to LLAMA_STANDALONE (OFF when llama.cpp is used as a subdirectory),
# so we force it ON here. cpp-httplib is vendored under
# ${LLAMA_CPP_DIR}/vendor/cpp-httplib, so the offline build works without
# FetchContent hitting the network (same reason KleidiAI is vendored).
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} ${CMAKE_CURRENT_BINARY_DIR}/llama)

# --------------------------------------------------------------------------
# mtmd: llama.cpp mainline ships vision/multimodal here. mmproj (multimodal
# projector) loading + image encoding live in the `mtmd` library, NOT the core
# `llama` library. Build it as a separate library and link into tongyilite_jni.
# MTMD_VIDEO auto-disables (LLAMA_SUBPROCESS off) so no ffmpeg is needed.
# --------------------------------------------------------------------------
# mtmd/CMakeLists.txt reads ${LLAMA_VERSION_BASE} for its VERSION property.
# That variable is set INSIDE the llama subdirectory scope (llama.cpp CMakeLists
# lines 6-9), so it is NOT visible here nor in the sibling mtmd subdirectory —
# without it, set_target_properties(mtmd PROPERTIES VERSION ${...}) fails with
# "incorrect number of arguments". Define it in our scope before mtmd configures.
if(NOT DEFINED LLAMA_BUILD_NUMBER)
    set(LLAMA_BUILD_NUMBER "0")
endif()
set(LLAMA_VERSION_MAJOR "0")
set(LLAMA_VERSION_MINOR "1")
set(LLAMA_VERSION_PATCH "2")
set(LLAMA_VERSION_BASE "${LLAMA_VERSION_MAJOR}.${LLAMA_VERSION_MINOR}.${LLAMA_VERSION_PATCH}")
add_subdirectory(${LLAMA_CPP_DIR}/tools/mtmd ${CMAKE_CURRENT_BINARY_DIR}/mtmd)

# --------------------------------------------------------------------------
# tongyilite_jni: our JNI bridge
# --------------------------------------------------------------------------
add_library(tongyilite_jni SHARED
    tongyilite_jni.cpp
)

target_compile_features(tongyilite_jni PRIVATE cxx_std_17)

target_include_directories(tongyilite_jni PRIVATE
    ${LLAMA_CPP_DIR}/src
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/common
    ${LLAMA_CPP_DIR}/ggml/include
    ${LLAMA_CPP_DIR}/ggml/src
    ${LLAMA_CPP_DIR}/tools/mtmd
)

target_link_libraries(tongyilite_jni
    llama
    llama-common
    llama-common-base
    mtmd
    android
    log
    dl
)

# --------------------------------------------------------------------------
# Build options (tune these per device tier)
# --------------------------------------------------------------------------
if(DEFINED ANDROID_ABI AND ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_definitions(tongyilite_jni PRIVATE GGML_SYSTEM_ARCH=ARM)
endif()
