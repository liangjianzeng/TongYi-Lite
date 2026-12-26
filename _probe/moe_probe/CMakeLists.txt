cmake_minimum_required(VERSION 3.22)
project(moe_probe CXX)
set(CMAKE_CXX_STANDARD 17)

# [2026-10-20 双宿主化 · Mesa 线接管] 路径不再写死 E:/DTXY：默认由本文件位置推导仓库根，
# Windows / Linux aarch64 共用同一份；要指别处仍可用 -DLLAMA_DIR= / -DOpenCL_LIBRARY= 覆盖。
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
# TYL_MESA_LEG=1 时不再 FORCE Adreno 内核路径（Mesa/ir3 腿走通用内核，
# 绕 LLVM "Unsupported vector type with 32 elements" abort——C1-P1 R-008）。
# 默认（空）行为不变：vendor 腿仍 FORCE ON。
if("$ENV{TYL_MESA_LEG}" STREQUAL "")
    set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
endif()
# [探针重建 2026-12-26] 摘 ggml/tests：现树 fork 的 ggml/tests/test-backend-ops.cpp 与自家头漂移
# （引用已被删除的 ggml_diag_mask_inf / GGML_PREC_DEFAULT），修它得动 third_party（禁改区）。
# 探针（含 moe_probe4）零依赖该 test target，整体 OFF；要恢复 Mesa 对拍线时改回 ON 并先修 fork 侧。
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
# stub: tests/CMakeLists.txt uses this root-only cmake helper
macro(llama_add_compile_flags)
endmacro()

add_subdirectory(${LLAMA_DIR}/ggml ggml)

# 探针清单：源文件在位才建（历史上 probe5-9 / svm_probe 只存在于其中一台宿主，
# 缺源曾让 Linux 侧 configure 直接失败 —— Mesa 线要求"换机即可复现测量"，故在此收口）。
function(tyl_add_probe name)
  cmake_parse_arguments(TYL "" "" "SOURCES" ${ARGN})
  set(_libs ${TYL_UNPARSED_ARGUMENTS})
  set(_srcs ${TYL_SOURCES})
  if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/${name}.cpp)
    add_executable(${name} ${name}.cpp ${_srcs})
    target_include_directories(${name} PRIVATE
      ${LLAMA_DIR}/ggml/src ${LLAMA_DIR}/ggml/include
      ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR} ${LLAMA_DIR}/common
      ${OpenCL_INCLUDE_DIR})
    # [探针重建 2026-12-26] 原 if(FALSE AND …) 死分支把额外链接项（svm_probe 的
    # ${OpenCL_LIBRARY}）吞了 → 直调 cl* 的探针 ld 报 undefined。一律 ggml＋附加库。
    target_link_libraries(${name} PRIVATE ggml ${_libs})
  else()
    message(STATUS "[moe_probe] 跳过缺失探针源：${name}.cpp")
  endif()
endfunction()

tyl_add_probe(moe_probe)
tyl_add_probe(moe_probe2)
tyl_add_probe(moe_probe3)
tyl_add_probe(moe_probe4 ggml)
# [P12 2026-12-26] 分组 dequant-once（线B P3 GO/L164 大手术）A/B + 双路对拍腿：
# 形状组照 probe4（IQ3_XXS gateup2048×512/down512×2048 E160 u16），[BENCH] 契约同
# probe4 分析器；被测闸 = GGML_OPENCL_MOE_DQONCE（臂进程级）。
tyl_add_probe(moe_probe12 ggml)
# [P13 2026-12-26] iq3_xxs bit-plane repack（GPU 友好布局）A/B + 三臂对拍腿：
# 形状组照 probe4/12（IQ3_XXS gateup2048×512/down512×2048 E160 u16），[BENCH] 契约同
# probe4 分析器；被测闸 = GGML_OPENCL_MOE_REPACK(+_TILED)（臂进程级），G2 对拍先行门。
tyl_add_probe(moe_probe13 ggml)
tyl_add_probe(moe_probe5)
tyl_add_probe(moe_probe6)
tyl_add_probe(moe_probe7)
tyl_add_probe(moe_probe8)
tyl_add_probe(moe_probe9)
tyl_add_probe(svm_probe ${OpenCL_LIBRARY})
tyl_add_probe(ssm_probe)
# [腿C 2026-12-24] NPU↔GPU hop 税探针：需 hexagon+OpenCL 双后端经 sched 强制跨硅边。
# 仅 GGML_HEXAGON=ON 的构建目录会真正用到 hexagon（见 build-legc）。
tyl_add_probe(legc_fence ${OpenCL_LIBRARY})
# [腿C 减hop重评 2026-12-24 · L181 预注册] B1 批量提交摊薄曲线 + B2 双线程并发诊断。
tyl_add_probe(legc_batch ${OpenCL_LIBRARY})
# [腿C′ 2026-12-24 · L185 预注册] verify 行桶化 GEMM V 计价：Q4_K 权重×f32 激活
# mul_mat M∈{1,2,3,4,6}，NPU/GPU/CPU 三臂同形。需 hexagon+OpenCL 双后端（build-legc）。
tyl_add_probe(legc_rowbucket ${OpenCL_LIBRARY})
# [P-2 2026-12-24 · L189 预注册] M>1 全 trunk 链 HTP 覆盖：单层合成图
# （L178 形状 + L175 op 族 + minicpm5-moe.cpp 真实链路），hexagon 直连后端
# EXIT=0 门线 + NMSE 对拍。需 GGML_HEXAGON=ON 的构建目录（build-legc）。
tyl_add_probe(legp2_graphcover ${OpenCL_LIBRARY})
# [P-1 2026-12-24 · L189/L190 预注册] KV HTP 跨 buft 访问可行性＋成本结构：
# set_rows(f16 KV 写，cpy_k 生产形态) + flash_attn_ext(f16 K/V 读)，k/v cache
# 钉放 hex/ocl/cpu 三场景经 sched 跨硅边。需 GGML_HEXAGON=ON 的构建目录（build-legc）。
tyl_add_probe(legp1_kvaccess ${OpenCL_LIBRARY})
# [探针重建 2026-12-26] 摘 graph_ops_export：moe_probe4 只链 ggml，不依赖它；且其唯一下游消费者
# test-backend-ops 已随 GGML_BUILD_TESTS=OFF 摘除（见上）。源仍烂在 llama_n_layer(model)——现树
# 正名是 llama_model_n_layer(model)（llama.h:616），Mesa 线要复活本 target 时改那一行 + 改回 ON 即可。
# tyl_add_probe(graph_ops_export llama ggml)

set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama-src)

if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/minicpm_e2e.cpp)
  add_executable(minicpm_e2e minicpm_e2e.cpp)
  target_include_directories(minicpm_e2e PRIVATE
    ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR} ${LLAMA_DIR}/common)
  target_link_libraries(minicpm_e2e PRIVATE llama llama-common)
endif()

# [R-061 2026-10-27] 通用文本贪心解码探针（跨代 H2′ 复现：K40/Ling-tiny/qwen0.5b，协议对齐 minicpm_e2e 读数面）
if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/ling_e2e.cpp)
  add_executable(ling_e2e ling_e2e.cpp)
  target_include_directories(ling_e2e PRIVATE
    ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR} ${LLAMA_DIR}/common)
  target_link_libraries(ling_e2e PRIVATE llama llama-common)
  target_link_options(ling_e2e PRIVATE -rdynamic)
endif()

# [Mesa 线 P4] 把上游 tests/test-export-graph-ops.cpp 编出来：它导出**真实 decode/prefill 图**的
# 算子+形状清单，喂给 test-backend-ops --test-file，就能问 GPUOpenCL "生产图里哪些算子落 CPU"。
# 上游把 LLAMA_BUILD_TESTS 关了（下面第 60 行），所以在这里点名建，不改上游一行。
set(EXPORT_OPS_SRC ${LLAMA_DIR}/tests/test-export-graph-ops.cpp)
if(EXISTS ${EXPORT_OPS_SRC})
  add_executable(test-export-graph-ops ${EXPORT_OPS_SRC})
  target_include_directories(test-export-graph-ops PRIVATE
    ${LLAMA_DIR}/include ${LLAMA_DIR}/src ${LLAMA_DIR} ${LLAMA_DIR}/common ${LLAMA_DIR}/tests)
  target_link_libraries(test-export-graph-ops PRIVATE llama llama-common)
endif()
