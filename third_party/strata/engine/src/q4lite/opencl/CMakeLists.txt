# engine/src/q4lite/opencl/CMakeLists.txt — WP2.3 F1 试点独立构建工程。
# ============================================================================
# 纪律（任务书 WP2.3）：
#   - 独立目录构建（engine/build/wp23-pilot/{host,android}），不碰既有构建目录；
#   - 不碰 src/q4lite/CMakeLists.txt 判定区（D6 区只读）、不碰 cpu_compat/、
#     cu_to_cpu_shim.py、tests/ 既有测试；本工程不被任何上层 CMake include。
#   - 与 q4lite 独立工程同制（src/q4lite/CMakeLists.txt:1-3「Standalone」先例），
#     但只编试点三件：wp23_pilot.cpp + CPU oracle（q4_moe_cpu.cpp）+ opencl-stub。
# 构建（host）：
#   cmake -S engine/src/q4lite/opencl -B engine/build/wp23-pilot/host -DCMAKE_BUILD_TYPE=Release
#   cmake --build engine/build/wp23-pilot/host -j
#   运行（host ICD loader 显式指路，opencl-stub 机制见 probes/gpu/build.sh:69-73 注）：
#   TONGYILITE_LIBOPENCL=/usr/lib/aarch64-linux-gnu/libOpenCL.so.1 \
#     engine/build/wp23-pilot/host/wp23_pilot --cl-dir engine/src/q4lite/opencl
# 构建（android，NDK r28 + arm64-v8a + android-35，照 probes/gpu/build.sh android 档先例）：
#   cmake -S engine/src/q4lite/opencl -B engine/build/wp23-pilot/android \
#     -DCMAKE_TOOLCHAIN_FILE=$NDK_R28/build/cmake/android.toolchain.cmake \
#     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
#   cmake --build engine/build/wp23-pilot/android -j
# CL 头单源 = app third_party/OpenCL-Headers（审计 §4.1 :156-158；NDK r28 sysroot 无 CL/ 头，
#   probes/gpu/build.sh 实测注同判）。
# ============================================================================
cmake_minimum_required(VERSION 3.24)
project(strata_wp23_pilot LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 路径锚：engine 根 = 本目录 ../../..（opencl → q4lite → src → engine）；
# 工作区 third_party = engine 根 ../..（engine → strata → third_party）
get_filename_component(ENGINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
get_filename_component(WORKSPACE_THIRD_PARTY "${ENGINE_ROOT}/../../" ABSOLUTE)
set(OPENCL_HEADERS_DIR "${WORKSPACE_THIRD_PARTY}/OpenCL-Headers")
set(OPENCL_STUB_SRC "${WORKSPACE_THIRD_PARTY}/opencl-stub/opencl_stub.c")
if(NOT EXISTS "${OPENCL_HEADERS_DIR}/CL/cl.h")
    message(FATAL_ERROR "OpenCL-Headers not found at ${OPENCL_HEADERS_DIR} (audit 4.1 single source)")
endif()
if(NOT EXISTS "${OPENCL_STUB_SRC}")
    message(FATAL_ERROR "opencl-stub not found at ${OPENCL_STUB_SRC} (audit S26 direct reuse)")
endif()

# CPU oracle：现有 q4_moe CPU 实现（q4_moe_cpu.cpp:213 fwht128）。
# -ffp-contract=off 照 q4lite/CMakeLists.txt:83 同文件同旗标（该文件头注 :1 明示要求）。
add_executable(wp23_pilot
    "${CMAKE_CURRENT_SOURCE_DIR}/wp23_pilot.cpp"
    "${ENGINE_ROOT}/src/q4lite/q4_moe_cpu.cpp"
    "${OPENCL_STUB_SRC}")
set_source_files_properties("${ENGINE_ROOT}/src/q4lite/q4_moe_cpu.cpp" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# opencl-stub 用 glibc 的 Dl_info/dladdr/PATH_PATH_MAX 门控（probes/gpu/build.sh:69-73 实测注：
# glibc link.h/limits.h 门在 __USE_GNU 后；bionic 无此门控）。仅 host（glibc）档需要。
if(NOT ANDROID)
    set_source_files_properties("${OPENCL_STUB_SRC}" PROPERTIES COMPILE_OPTIONS "-D_GNU_SOURCE")
endif()
target_include_directories(wp23_pilot PRIVATE
    "${OPENCL_HEADERS_DIR}"          # <CL/cl.h> 单源（审计 §4.1）
    "${ENGINE_ROOT}/src/q4lite")     # q4_moe_cpu.hpp / q4_codec.hpp（oracle 契约头）
target_link_libraries(wp23_pilot PRIVATE dl)

# CL 目标版本：host 档不定义（驱动/阶梯自决，照 probes/gpu cl_probe 的 -cl-std 阶梯先例——
# 阶梯在 harness 内：CL3.0 → CL2.0 → CL1.2）；WP2.2 的 CL_TARGET_OPENCL_VERSION=200 缺省
# 属 q4lite 主构建判定区（D6），本试点工程不碰。

# .cl 拷到构建目录（运行便利性；设备档另行 push，见 README.md）
add_custom_command(TARGET wp23_pilot POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/q4_fwht128_scalar.cl"
        "${CMAKE_CURRENT_SOURCE_DIR}/q4_fwht128_shfl.cl"
        "${CMAKE_CURRENT_SOURCE_DIR}/q4_fwht128_bcast.cl"
        "${CMAKE_CURRENT_BINARY_DIR}/"
    COMMENT "copy pilot .cl sources next to the binary")