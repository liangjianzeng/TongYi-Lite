cmake_minimum_required(VERSION 3.22)
project(tern_probe CXX)
set(CMAKE_CXX_STANDARD 17)

# G2 三元精度探针构建（与 _probe/moe_probe/CMakeLists.txt 同配方家族）。
# GGML_OPENCL=ON + oclstub：D 版 DGX（NVIDIA ICD）上 stub dlopen 真 libOpenCL，
# GPU 可用（内核级探针）；e2e 跑 G2 用 argv ngl=0 压回纯 CPU。
get_filename_component(TYL_REPO_ROOT ${CMAKE_CURRENT_LIST_DIR}/../.. ABSOLUTE)
if(NOT LLAMA_DIR)
  set(LLAMA_DIR ${TYL_REPO_ROOT}/third_party/llama.cpp)
endif()
if(NOT OpenCL_INCLUDE_DIR)
  set(OpenCL_INCLUDE_DIR ${TYL_REPO_ROOT}/third_party/OpenCL-Headers CACHE PATH "" FORCE)
endif()
if(NOT OpenCL_LIBRARY)
  set(OpenCL_LIBRARY ${TYL_REPO_ROOT}/_probe/oclstub_build/opencl-stub/libopencl_stub.so CACHE FILEPATH "" FORCE)
endif()

set(GGML_OPENCL ON CACHE BOOL "" FORCE)
set(GGML_OPENCL_EMBED_KERNELS ON CACHE BOOL "" FORCE)
if("$ENV{TYL_MESA_LEG}" STREQUAL "")
    set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
endif()
set(GGML_BUILD_TESTS ON CACHE BOOL "" FORCE)
macro(llama_add_compile_flags)
endmacro()

add_subdirectory(${LLAMA_DIR}/ggml ggml)

set(LLAMA_BUILD_COMMON ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama-src)

function(tyl_add_probe name)
  if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/${name}.cpp)
    add_executable(${name} ${name}.cpp)
    target_include_directories(${name} PRIVATE
      ${LLAMA_DIR}/ggml/src ${LLAMA_DIR}/ggml/include
      ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR} ${LLAMA_DIR}/common
      ${LLAMA_DIR}/vendor
      ${OpenCL_INCLUDE_DIR})
    target_link_libraries(${name} PRIVATE ${ARGN})
  endif()
endfunction()

# [WP-A2 2026-11-29] requant_experts 吃 llama-imatrix GGUF（common/imatrix-loader），加链 llama-common
tyl_add_probe(requant_experts ggml llama-common)
tyl_add_probe(ptq1_0_kernel_probe ggml ${OpenCL_LIBRARY})

# G2 KL 探针驱动：复用 moe_probe 的 minicpm_e2e（split-MoE e2e，含 slot runtime）
if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/../moe_probe/minicpm_e2e.cpp)
  add_executable(minicpm_e2e ${CMAKE_CURRENT_LIST_DIR}/../moe_probe/minicpm_e2e.cpp)
  target_include_directories(minicpm_e2e PRIVATE
    ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR} ${LLAMA_DIR}/common)
  target_link_libraries(minicpm_e2e PRIVATE llama llama-common)
endif()
