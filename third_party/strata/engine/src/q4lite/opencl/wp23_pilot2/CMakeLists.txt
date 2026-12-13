# engine/src/q4lite/opencl/wp23_pilot2/CMakeLists.txt — WP2.3 F1 批次二独立构建工程。
# ============================================================================
# 纪律（任务书 WP2.3 批次二）：
#   - 独立目录构建（engine/build/wp23-pilot2/{host,android}），不碰既有构建目录
#     （wp23-pilot/ 批次一资产只读）；不碰 src/q4lite/CMakeLists.txt 判定区（D6 区只读）、
#     cpu_compat/、cu_to_cpu_shim.py、tests/；本工程不被任何上层 CMake include。
#   - 与批次一试点工程同制（../CMakeLists.txt 先例），只编批次二件：wp23_pilot2.cpp +
#     CPU oracle（q4_moe_cpu.cpp）+ opencl-stub。.cl 源在 ../（opencl/ 目录，任务书落点）。
# 构建（host）：
#   cmake -S engine/src/q4lite/opencl/wp23_pilot2 -B engine/build/wp23-pilot2/host -DCMAKE_BUILD_TYPE=Release
#   cmake --build engine/build/wp23-pilot2/host -j
#   运行（host ICD loader 显式指路，opencl-stub 机制见 probes/gpu/build.sh:69-73 注）：
#   TONGYILITE_LIBOPENCL=/usr/lib/aarch64-linux-gnu/libOpenCL.so.1 \
#     engine/build/wp23-pilot2/host/wp23_pilot2 --cl-dir engine/src/q4lite/opencl --matrix
# 构建（android，NDK r28 + arm64-v8a + android-35，照批次一/pilots/gpu 先例）：
#   cmake -S engine/src/q4lite/opencl/wp23_pilot2 -B engine/build/wp23-pilot2/android \
#     -DCMAKE_TOOLCHAIN_FILE=$NDK_R28/build/cmake/android.toolchain.cmake \
#     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
#   cmake --build engine/build/wp23-pilot2/android -j
# CL 头单源 = app third_party/OpenCL-Headers（审计 §4.1；NDK r28 sysroot 无 CL/ 头，
#   批次一 CMakeLists 同判）。
# ============================================================================
cmake_minimum_required(VERSION 3.24)
project(strata_wp23_pilot2 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 路径锚：.cl 面 = 本目录 ..（opencl/）；engine 根 = opencl/../../..（opencl → q4lite → src → engine）；
# 工作区 third_party = engine 根 ../..（engine → strata → third_party）
get_filename_component(OPENCL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(ENGINE_ROOT "${OPENCL_DIR}/../../.." ABSOLUTE)
get_filename_component(WORKSPACE_THIRD_PARTY "${ENGINE_ROOT}/../../" ABSOLUTE)
set(OPENCL_HEADERS_DIR "${WORKSPACE_THIRD_PARTY}/OpenCL-Headers")
set(OPENCL_STUB_SRC "${WORKSPACE_THIRD_PARTY}/opencl-stub/opencl_stub.c")
if(NOT EXISTS "${OPENCL_HEADERS_DIR}/CL/cl.h")
    message(FATAL_ERROR "OpenCL-Headers not found at ${OPENCL_HEADERS_DIR} (audit 4.1 single source)")
endif()
if(NOT EXISTS "${OPENCL_STUB_SRC}")
    message(FATAL_ERROR "opencl-stub not found at ${OPENCL_STUB_SRC} (audit S26 direct reuse)")
endif()

# CPU oracle：现有 q4_moe CPU 实现（quant_q8 :195 / fwht128 :213；q4_codec.hpp 经 q4_moe_cpu.hpp 引入）。
# -ffp-contract=off 照批次一试点工程同文件同旗标（q4lite/CMakeLists.txt:83 先例）。
add_executable(wp23_pilot2
    "${CMAKE_CURRENT_SOURCE_DIR}/wp23_pilot2.cpp"
    "${ENGINE_ROOT}/src/q4lite/q4_moe_cpu.cpp"
    "${OPENCL_STUB_SRC}")
set_source_files_properties("${ENGINE_ROOT}/src/q4lite/q4_moe_cpu.cpp" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# opencl-stub 用 glibc 的 Dl_info/dladdr/PATH_PATH_MAX 门控（批次一同判；bionic 无此门控）。仅 host 档需要。
if(NOT ANDROID)
    set_source_files_properties("${OPENCL_STUB_SRC}" PROPERTIES COMPILE_OPTIONS "-D_GNU_SOURCE")
endif()
target_include_directories(wp23_pilot2 PRIVATE
    "${OPENCL_HEADERS_DIR}"          # <CL/cl.h> 单源（审计 §4.1）
    "${ENGINE_ROOT}/src/q4lite")     # q4_moe_cpu.hpp / q4_codec.hpp（oracle 契约头）
target_link_libraries(wp23_pilot2 PRIVATE dl)

# .cl 拷到构建目录（运行便利性；设备档另行 push，见 README.md）
add_custom_command(TARGET wp23_pilot2 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${OPENCL_DIR}/q4_quant_q8_scalar.cl"
        "${OPENCL_DIR}/q4_swiglu_mul_scalar.cl"
        "${OPENCL_DIR}/q4_sum_z_scalar.cl"
        "${CMAKE_CURRENT_BINARY_DIR}/"
    COMMENT "copy batch-2 .cl sources next to the binary")