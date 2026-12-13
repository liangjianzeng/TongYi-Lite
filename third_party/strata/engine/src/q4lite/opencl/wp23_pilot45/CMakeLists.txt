# engine/src/q4lite/opencl/wp23_pilot45/CMakeLists.txt — WP2.3 F1 批次四+五合并设备探针独立构建工程。
# ============================================================================
# 纪律（任务书：小米13 设备侧 OpenCL kernel 复验，批次四+五合并探针）：
#   - 独立目录构建（engine/build/wp23-pilot45/android），不碰既有构建目录
#     （wp23-pilot/ = 批次一资产只读、wp23-pilot2/ = 批次二只读、wp23-pilot3/ = 批次三只读）；
#     不碰 src/q4lite/CMakeLists.txt 判定区（D6 区只读）、cpu_compat/、cu_to_cpu_shim.py、tests/；
#     本工程不被任何上层 CMake include。
#   - 与批次三试点工程同制（../wp23_pilot3/CMakeLists.txt 先例），只编合并探针件：
#     wp23_pilot45.cpp + opencl-stub。.cl 源在 ../（opencl/ 目录，任务书落点）；
#     6 件 .cl（批次四 to_f16/to_bf16/dequant_q8_0 + 批次五 gamma/fill_ones/fill_pos）与
#     host harness（../wp23_pilot4/、../wp23_pilot5/）只读，oracle 逻辑逐字照抄进合并探针。
#   - oracle 全 harness 内联（to_f16 = aarch64 _Float16 硬件参考 / to_bf16 = 位运算直译 /
#     dequant = f32_from_f16 位直译 / gamma = 单加 / fill_ones = 整数拷贝 / fill_pos = 整除加）
#     → 不编 q4_moe_cpu.cpp（与批次三同判）。
# 构建（android，NDK r28 + arm64-v8a + android-35，照批次一/二/三先例）：
#   cmake -S engine/src/q4lite/opencl/wp23_pilot45 -B engine/build/wp23-pilot45/android \
#     -DCMAKE_TOOLCHAIN_FILE=$NDK_R28/build/cmake/android.toolchain.cmake \
#     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
#   cmake --build engine/build/wp23-pilot45/android -j
# CL 头单源 = app third_party/OpenCL-Headers（审计 §4.1；NDK r28 sysroot 无 CL/ 头，
#   批次一/二/三 CMakeLists 同判）。设备链接面 = app third_party/opencl-stub（审计 S26；
#   dlopen 设备 /vendor/lib64/libOpenCL.so）。
# ============================================================================
cmake_minimum_required(VERSION 3.24)
project(strata_wp23_pilot45 LANGUAGES C CXX)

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

# 批次四+五合并探针只编 harness + opencl-stub（oracle 全内联，无 q4_moe_cpu.cpp）。
add_executable(wp23_pilot45
    "${CMAKE_CURRENT_SOURCE_DIR}/wp23_pilot45.cpp"
    "${OPENCL_STUB_SRC}")
# opencl-stub 用 glibc 的 Dl_info/dladdr/PATH_PATH_MAX 门控（批次一/二/三同判；bionic 无此门控）。仅 host 档需要。
if(NOT ANDROID)
    set_source_files_properties("${OPENCL_STUB_SRC}" PROPERTIES COMPILE_OPTIONS "-D_GNU_SOURCE")
endif()
target_include_directories(wp23_pilot45 PRIVATE
    "${OPENCL_HEADERS_DIR}")     # <CL/cl.h> 单源（审计 §4.1）
target_link_libraries(wp23_pilot45 PRIVATE dl)

# .cl 拷到构建目录（运行便利性；设备档另行 push，见任务书）
add_custom_command(TARGET wp23_pilot45 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${OPENCL_DIR}/q4_to_f16_scalar.cl"
        "${OPENCL_DIR}/q4_to_bf16_scalar.cl"
        "${OPENCL_DIR}/q4_dequant_q8_0_scalar.cl"
        "${OPENCL_DIR}/q4_gamma_scalar.cl"
        "${OPENCL_DIR}/q4_fill_ones_scalar.cl"
        "${OPENCL_DIR}/q4_fill_pos_scalar.cl"
        "${CMAKE_CURRENT_BINARY_DIR}/"
    COMMENT "copy batch-4/5 .cl sources next to the binary")