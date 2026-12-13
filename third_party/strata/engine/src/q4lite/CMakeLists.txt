# strata-q4-lite: the Qwen4-35B-A3B (.strata v1.1, Compact / Balanced / Ultra) CUDA engine.  Standalone like src/ling32:
#
#   cmake -S engine/src/q4lite -B build-q4lite -DQ4LITE_CUDA_ARCH="86" [-G Ninja]
#   cmake --build build-q4lite -j
#
# Compiles Ling's generic S_K kernels (src/ling32, not edited) and the Flash-Next kernels at the q4_lite geometry into its own target; the shape
# component is `strata-q4-lite`.  strata-engine and strata-ling32 are not touched.
cmake_minimum_required(VERSION 3.24)
project(strata_q4lite LANGUAGES C CXX)

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# the model shape the shared kernels are compiled for: q4_lite (include/strata/core/geometries/q4_lite.hpp)
set(STRATA_GEOMETRY "q4_lite" CACHE STRING "")
include(${engine_root}/cmake/strata_geometry.cmake)

# The ONE version: engine/CMakeLists.txt (like Ling)
set(Q4LITE_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT Q4LITE_VERSION)
  file(READ "${engine_root}/CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(Q4LITE_VERSION "${CMAKE_MATCH_1}")
endif()
message(STATUS "strata-q4-lite version ${Q4LITE_VERSION}")

set(Q4LITE_CUDA_ARCH "86" CACHE STRING "CUDA architectures (semicolon list)")
option(Q4LITE_HIP "Build for AMD (HIP, wave32 RDNA2 / RDNA3 / RDNA4) instead of CUDA" OFF)
option(Q4LITE_BW_Q4 "NVIDIA multi-gen Engine B paths (STRATA_NV_Q4 / STRATA_BW_Q4, sm_70..sm_120a): OFF = the switch is ignored and every card runs the stock path (q4_bw.hpp)" OFF)
set(Q4LITE_HIP_ARCH "gfx1201" CACHE STRING "HIP architectures (semicolon list)")
if(Q4LITE_HIP)
  set(CMAKE_HIP_ARCHITECTURES ${Q4LITE_HIP_ARCH})   # before the first target
endif()
option(Q4LITE_VENDORED_ZSTD "Link the bundled zstd decoder even when the system has libzstd (release packages)" OFF)
find_package(Threads REQUIRED)

# --- zstd (the reader only decompresses) ---
find_library(ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
find_path(ZSTD_INCLUDE_DIR zstd.h)
if(NOT Q4LITE_VENDORED_ZSTD AND ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
  set(_zstd_link "${ZSTD_LIBRARY}")
  set(_zstd_inc "${ZSTD_INCLUDE_DIR}")
else()
  set(_zd "${engine_root}/third_party/zstd-dec")
  add_library(strata_zstd_dec STATIC
    ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
    ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
    ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
  target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
  target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  set(_zstd_link strata_zstd_dec)
  set(_zstd_inc "")
endif()

# gguf_reader.cpp is the `strata-gguf` CLI's main(): here it only supplies the header-only reader's out-of-line symbols.  Without this define the linker pulls the object out of the archive
# for any weak std::string symbol it happens to define and the executable gets a second main().
set_source_files_properties(${engine_root}/src/artifact/gguf_reader.cpp PROPERTIES COMPILE_DEFINITIONS STRATA_GGUF_MAIN_DISABLED)

option(Q4LITE_RDNA23_AVX512 "Build AVX-512 hybrid MoE worker for STRATA_RDNA23" ON)

# --- the CPU core: container reader, S_K codecs, manifest, PLE hash and table reader ---
add_library(q4lite_core STATIC
  ${engine_root}/src/artifact/strata_reader.cpp
  ${engine_root}/src/artifact/gguf_reader.cpp
  ${engine_root}/src/artifact/dequant.cpp
  ${engine_root}/src/quant/sk_codecs.cpp
  ${engine_root}/src/platform/direct_file.cpp
  ${engine_root}/src/platform/memory.cpp
  ${engine_root}/src/kernels/ngram.cpp
  ${engine_root}/src/ngram/ple_reader.cpp
  ${engine_root}/src/ling32/ling32_vision.cpp
  q4_file.cpp
  q4_ple.cpp
  q4_moe_cpu.cpp
  q4_moe_cpu_rdna23.cpp
  q4_tier.cpp q4_draft.cpp
  ${engine_root}/src/spec/suffix_drafter.cpp)
target_include_directories(q4lite_core PUBLIC ${engine_root}/include ${_zstd_inc})
target_link_libraries(q4lite_core PUBLIC ${_zstd_link} Threads::Threads)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  set_source_files_properties(${engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(q4_moe_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  if(Q4LITE_RDNA23_AVX512)
    # #795: only the kernel file gets the AVX-512 flags (no STL, no shared inline code in it); the pool, the CPU check and the self-test
    # (q4_moe_cpu_rdna23.cpp, q4_moe_cpu.cpp) stay on the baseline ISA, because every q4lite build reaches them, CUDA included.
    target_sources(q4lite_core PRIVATE q4_moe_cpu_rdna23_avx512.cpp)
    set_source_files_properties(q4_moe_cpu_rdna23_avx512.cpp PROPERTIES
      COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-mfma;-mf16c;-ffp-contract=off"
      COMPILE_DEFINITIONS "Q4LITE_HAVE_RDNA23_AVX512=1")
    set_source_files_properties(q4_moe_cpu_rdna23.cpp q4_moe_cpu.cpp PROPERTIES COMPILE_DEFINITIONS "Q4LITE_HAVE_RDNA23_AVX512=1")
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND MSVC)
  # cl.exe / clang-cl / icx: no target attribute, so the SpecMoEOff++ pool's AVX2 kernels are their own file (/arch:AVX2) and the AVX-512
  # kernels the same file as above (/arch:AVX512).  The pool and the CPU checks (cpuid) stay on the baseline ISA (#795).  Contraction off
  # on all of them (clang-cl / icx: /fp:precise alone allows it), so every tier is the scalar expert bit for bit.
  if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
    set(_q4_fp "/fp:precise;/clang:-ffp-contract=off")
    set(_q4_avx512_defs "Q4LITE_HAVE_RDNA23_AVX512=1")
  else()
    set(_q4_fp "/fp:precise")
    set(_q4_avx512_defs "Q4LITE_HAVE_RDNA23_AVX512=1;__restrict__=__restrict")   # (cl.exe: that file spells restrict the GCC way)
  endif()
  target_sources(q4lite_core PRIVATE q4_moe_cpu_avx2.cpp)
  set_source_files_properties(q4_moe_cpu_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;${_q4_fp}")
  set_source_files_properties(q4_moe_cpu.cpp q4_moe_cpu_rdna23.cpp PROPERTIES COMPILE_OPTIONS "${_q4_fp}")
  set_property(SOURCE q4_moe_cpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS Q4LITE_HAVE_SPEC_AVX2_TU=1)
  if(Q4LITE_RDNA23_AVX512)
    target_sources(q4lite_core PRIVATE q4_moe_cpu_rdna23_avx512.cpp)
    set_source_files_properties(q4_moe_cpu_rdna23_avx512.cpp PROPERTIES
      COMPILE_OPTIONS "/arch:AVX512;${_q4_fp}" COMPILE_DEFINITIONS "${_q4_avx512_defs}")
    set_property(SOURCE q4_moe_cpu_rdna23.cpp q4_moe_cpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS Q4LITE_HAVE_RDNA23_AVX512=1)
  endif()
endif()

# Delta D3/D4: the GPU source list is a variable so the ANDROID/CPU path can shim each file
# instead of compiling it with a CUDA toolchain. (Set BEFORE the GPU-part wrap: the wrap is
# skipped on the CPU path and the shim loop below needs the list; _ling too.)
set(_ling ${engine_root}/src/ling32)
set(_q4_gpu_sources
  # Ling's generic kernels (S_K GEMV / GEMM, FWHT, Q8_1, routed experts, grouped experts), compiled unchanged
  ${_ling}/ling32_kernels.cu ${_ling}/ling32_layers.cu ${_ling}/ling32_moe_tc.cu ${_ling}/ling32_mla_exp.cu ${_ling}/ling32_mla_exp_hip.cu ${_ling}/ling32_vision_gpu.cu
  ${engine_root}/src/kernels/cuda/mla_latent_attn.cu
  ${engine_root}/src/kernels/cuda/dflash2.cu
  # Qwen4
  q4_model.cu q4_glue.cu q4_gemv.cu q4_hc.cu q4_router.cu q4_moe.cu q4_loop.cu q4_engine.cu q4_mtp.cu q4_spec.cu q4_tier.cu q4_ssd_tier.cu q4_rdna23.cu q4_specmoeoff.cu
  q4_vhead_bw.cu q4_lru_bw.cu q4_prefill_bw.cu q4_qsa_bw.cu q4_qsa_tc_bw.cu q4_sealkv_bw.cu q4_mtp_bw.cu q4_tree_bw.cu q4_batch_bw.cu
  q4_verify_bw.cu q4_dflash2_bw.cu
  # Q4-ELASTIC: the experts and the KV pools in virtual memory (core/vmm.hpp)
  q4_elastic.cu q4_kv_elastic.cu ${engine_root}/src/core/vmm.cpp)

# --- WP2.2 four-state backend routing skeleton (delta D6; audit S1-S3/S5 + S2, WP2.1 §5.3 item 2 :209) ---
# Four states, decision order = priority; aligned with include/strata/opencl_compat/strata_opencl_compat.h §1 Tier A/B/C:
#   Tier A   Q4LITE_OPENCL             → STRATA_BACKEND_OPENCL=1 (opencl_compat surface; this block adds the decision +
#                                        include-path skeleton ONLY — .cl transcription / kernels/opencl/ runtime =
#                                        WP2.2 later batches, audit §4.4 :168-173; no .cu is compiled on this tier)
#   Tier B   ANDROID || Q4LITE_NO_GPU  → _q4_no_gpu (cpu_compat/D4 stub surface, existing delta D3/D4 :135-137/:226-285)
#   Tier C   Q4LITE_HIP                → STRATA_USE_HIP=1 (hip_compat surface, precedent :150) + STRATA_BACKEND_HIP=1 marker
#   Tier C'  otherwise (upstream default) → CUDA toolchain (:158-162) + STRATA_BACKEND_CUDA=1 marker
# The STRATA_BACKEND_CUDA/STRATA_BACKEND_HIP markers are decision-chain labels only: no source reads them yet
# (tree-wide grep STRATA_BACKEND = opencl_compat skeleton only, 2026-12-12); they give the .cl-transcription
# batches one compile-time state name per tier. The header's Tier C does not distinguish HIP from CUDA — the
# split here is q4lite-local (opencl_compat.h:31 "真实工具链档（CUDA/HIP 等）").
# S8 decision (audit §5.2 item 1 :199): this standalone project includes no engine-top cmake/backends/*.cmake
# (tree grep: only cmake/strata_geometry.cmake :17 + q4_mixer_sources.cmake) → the opencl skeleton stays inline
# here; cmake/backends/opencl.cmake is NOT created this batch (registered as a later-batch option if the engine
# top-level ever needs the opencl tier — audit S7 :37 says the top level stays out of Qwen4 scope).
option(Q4LITE_OPENCL "Build for OpenCL (Adreno/K90): opencl_compat tier, no CUDA/HIP toolchain (WP2.2 skeleton, delta D6)" OFF)
option(Q4LITE_OPENCL_CL "OpenCL tier sub-face: route launch sites through cl dispatch (WP2.2 full-TU integration batch, delta D10)" OFF)
if(Q4LITE_OPENCL AND Q4LITE_NO_GPU)
  # S2/S4 mutual exclusion (audit :32-34; opencl_compat.h §1 gate :59-63 is the compile-time twin of this gate):
  # the opencl tier and the cpu_compat (D4 stub) tier must not both route — two compat include surfaces cannot coexist.
  # delta D11 candidate (2026-12-12 14:3x, lead 裁决): ANDROID 移出互斥面 — ANDROID+Q4LITE_OPENCL = 设备
  # opencl 档（Adreno/K90 真目标面；opencl_stub dlopen 链接面）；ANDROID 默认档（OPENCL off）= Tier B cpu
  # shim 面不变（:183 闸门 NOT Q4LITE_OPENCL 守卫保留）。NO_GPU+OPENCL 仍互斥（双 CPU-stub 路由面冲突）。
  message(FATAL_ERROR "Q4LITE_OPENCL is mutually exclusive with the cpu_compat tier (Q4LITE_NO_GPU): opencl tier vs D4 stub tier (audit S2/S4, WP2.1:32-34; D11: ANDROID 移出互斥面)")
endif()
if(Q4LITE_OPENCL AND Q4LITE_HIP)
  # S1 (audit :31): one backend tier per build; opencl must be its own option and never reuse the CUDA/HIP bits (S7 :37).
  message(FATAL_ERROR "Q4LITE_OPENCL and Q4LITE_HIP are mutually exclusive: one backend tier per build (audit S1, WP2.1:31)")
endif()
if(Q4LITE_OPENCL)
  set(_q4_opencl ON)
else()
  set(_q4_opencl OFF)
endif()
if(_q4_opencl)
  # OpenCL headers resolution source = app third_party/OpenCL-Headers (audit §4.1 :156-158; sibling of the strata
  # tree: engine_root/../.. = third_party). The include dir must CONTAIN CL/ (strata_opencl_compat.h:88-91 hard-
  # errors without <CL/cl.h> on the path). Precedent: opencl-stub/CMakeLists.txt:7 ${OpenCL_INCLUDE_DIR}.
  set(Q4LITE_OPENCL_HEADERS_DIR "${engine_root}/../../OpenCL-Headers" CACHE PATH "OpenCL-Headers root (the dir containing CL/; audit 4.1)")
  if(NOT EXISTS "${Q4LITE_OPENCL_HEADERS_DIR}/CL/cl.h")
    message(FATAL_ERROR "Q4LITE_OPENCL_HEADERS_DIR=${Q4LITE_OPENCL_HEADERS_DIR} has no CL/cl.h (OpenCL-Headers = app third_party/OpenCL-Headers, audit 4.1 :156-158)")
  endif()
  # CL target version (closes the agent-10 gap, opencl_compat/README.md:78-81): undefined = cl_version.h:21-23
  # default 310 (OpenCL 3.1) — above the K40 driver (OpenCL 2.0, ledger §4 G1). Default here = 200 (the K90+K40
  # cross-device floor; K90 = OpenCL 3.0 may raise to 300 via the cache var). Valid values = cl_version.h:25-34.
  set(Q4LITE_OPENCL_CL_VERSION "200" CACHE STRING "CL_TARGET_OPENCL_VERSION value (100/110/120/200/210/220/300/310, cl_version.h:25-34)")
  if(NOT Q4LITE_OPENCL_CL_VERSION MATCHES "^(100|110|120|200|210|220|300|310)$")
    message(FATAL_ERROR "Q4LITE_OPENCL_CL_VERSION=${Q4LITE_OPENCL_CL_VERSION} is not a valid cl_version.h value (100/110/120/200/210/220/300/310)")
  endif()
endif()

# --- the GPU part ---
# Delta D3 (Android/NDK): no CUDA/HIP toolchain — the whole GPU part is skipped and
# strata-q4-lite links q4lite_core (CPU/NEON tier) with a compile-only CUDA shim header.
if((ANDROID OR Q4LITE_NO_GPU) AND NOT Q4LITE_OPENCL)  # delta D6 (audit S2 :32): ANDROID no longer forces the cpu shim unconditionally — Q4LITE_OPENCL routes to Tier A instead (decision block above)
  set(_q4_no_gpu ON)  # Q4LITE_NO_GPU: host CPU-only parity build (delta D3 extension)
endif()
set(_ling ${engine_root}/src/ling32)
if(NOT _q4_no_gpu AND NOT _q4_opencl)  # delta D6: the opencl tier compiles no .cu (no CUDA/HIP toolchain; .cl transcription = later batch, audit S3 :33/S5 :35)
if(Q4LITE_HIP)
  # AMD wave32 RDNA (gfx1030 .. gfx1201): the same sources through the hip_compat shim, as src/ling32 does (LING32_HIP)
  set(CMAKE_HIP_STANDARD 17)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  set(_hc "${engine_root}/include/strata/hip_compat")
  file(GLOB _q4_cu_files CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cu" "${_ling}/*.cu")
  set_source_files_properties(${_q4_cu_files} ${engine_root}/src/kernels/cuda/mla_latent_attn.cu ${engine_root}/src/kernels/cuda/dflash2.cu PROPERTIES LANGUAGE HIP)
  add_library(q4lite_hip_rt INTERFACE)
  target_include_directories(q4lite_hip_rt BEFORE INTERFACE "${_hc}" "${engine_root}/include")
  target_compile_definitions(q4lite_hip_rt INTERFACE STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1)
  file(TO_CMAKE_PATH "${_hc}/cuda_runtime.h" _hc_force)
  file(TO_CMAKE_PATH "${_hc}/cuda_fp16.h" _hc_force_fp16)
  target_compile_options(q4lite_hip_rt INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_hc_force}>"
                                              "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_hc_force}>" "$<$<COMPILE_LANGUAGE:HIP>:-w>")
  target_link_libraries(q4lite_hip_rt INTERFACE hip::host)
  set(_q4_rt q4lite_hip_rt)
else()
  set(CMAKE_CUDA_ARCHITECTURES ${Q4LITE_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(_q4_rt CUDA::cudart)
endif()
add_library(q4lite_gpu STATIC ${_q4_gpu_sources})
# delta D6: four-state decision-chain markers (Tier C naming alignment, opencl_compat.h §1; decision block above).
# No source reads these yet (tree grep 2026-12-12) — reserved for the .cl-transcription batches' compile-time state gate.
if(Q4LITE_HIP)
  target_compile_definitions(q4lite_gpu PUBLIC STRATA_BACKEND_HIP=1)
else()
  target_compile_definitions(q4lite_gpu PUBLIC STRATA_BACKEND_CUDA=1)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu")
  # the token mixers: Flash-Next kernels at the q4_lite geometry + q4_gdn / q4_attn (q4_mixer_sources.cmake)
  include(${CMAKE_CURRENT_SOURCE_DIR}/q4_mixer_sources.cmake)
  if(Q4LITE_HIP)
    set_source_files_properties(${Q4_MIXER_KERNELS} PROPERTIES LANGUAGE HIP)   # the same files, compiled as HIP through the hip_compat shim
  endif()
  target_sources(q4lite_gpu PRIVATE q4_mixers_fn.cu ${Q4_MIXER_KERNELS})
  target_compile_definitions(q4lite_gpu PUBLIC ${Q4_MIXER_DEFS})
  if(Q4LITE_HIP)
    # clang has no --use_fast_math (left out: the HIP mixers run in plain float math); gdn_chunk.cu takes __half from the shim's cuda_fp16.h
    set_source_files_properties(${engine_root}/src/prefill/gdn_chunk.cu PROPERTIES COMPILE_OPTIONS "-include;${_hc_force_fp16}")
  else()
    set_source_files_properties(${Q4_MIXER_FASTMATH} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
    # a package with an sm_70 image (the cuda12 one): the prompt attention's Volta kernels (m8n8k4) go into that one file; without them a V100 launched the
    # sm_75+ MMA kernel, which is a trap below sm_75, on every prompt of about 40 tokens or more.  Every other file and the sm_75+ code are as before.
    set(_q4_below75 OFF)
    foreach(_a IN LISTS Q4LITE_CUDA_ARCH)
      string(REGEX REPLACE "(a|-.*$)" "" _base "${_a}")
      if(_base MATCHES "^[0-9]+$" AND _base GREATER_EQUAL 70 AND _base LESS 75)
        set(_q4_below75 ON)
      endif()
    endforeach()
    if(_q4_below75)
      set_property(SOURCE ${engine_root}/src/kernels/cuda/qsa_prompt_attn.cu APPEND PROPERTY COMPILE_DEFINITIONS STRATA_PA_VOLTA_KERNELS=1)
    endif()
  endif()
  target_include_directories(q4lite_gpu PRIVATE ${engine_root}/third_party/ggml)
else()
  target_sources(q4lite_gpu PRIVATE q4_mixers_stub.cpp)
endif()
target_include_directories(q4lite_gpu PUBLIC ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR} ${_ling})
target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)
if(NOT Q4LITE_HIP AND Q4LITE_BW_Q4)
  target_compile_definitions(q4lite_gpu PUBLIC Q4LITE_BW_Q4_ENABLED=1)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(_q4_has_120 OFF)
    set(_q4_has_120a OFF)
    foreach(_a IN LISTS Q4LITE_CUDA_ARCH)
      if(_a MATCHES "^120a")
        set(_q4_has_120a ON)
      elseif(_a MATCHES "^120($|-)")
        set(_q4_has_120 ON)
      endif()
    endforeach()
    if(_q4_has_120 AND NOT _q4_has_120a)
      target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120a,code=sm_120a>)
    endif()
  endif()
endif()
if(NOT Q4LITE_HIP AND "60" IN_LIST Q4LITE_CUDA_ARCH)
  # Pascal GP100 (sm_60) has no dp4a: Ling's dev header calls it unguarded, so a plain-arithmetic __dp4a is force-included for the sm_60 pass (q4_dp4a_compat.cuh)
  target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-include;${CMAKE_CURRENT_SOURCE_DIR}/q4_dp4a_compat.cuh>)
endif()
target_link_libraries(q4lite_gpu PUBLIC q4lite_core ${_q4_rt})
if(NOT Q4LITE_HIP)
  set_target_properties(q4lite_gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
endif()  # Delta D3: end of GPU-part wrap (ANDROID skips all of the above)

add_executable(strata-q4-lite q4_main.cpp)
target_compile_definitions(strata-q4-lite PRIVATE Q4LITE_VERSION="${Q4LITE_VERSION}")
if(_q4_no_gpu)
  target_link_libraries(strata-q4-lite PRIVATE q4lite_core)
  # delta D6 (closes the agent-10 gap, opencl_compat/README.md:54-57): Q4LITE_NO_GPU preprocessor pass-through.
  # The compat decision chain reads this macro (opencl_compat.h:30 Tier B / :59-63 double-open gate / :171);
  # it was CMake-only (:135-136). Tree-wide grep: no source consumes Q4LITE_NO_GPU → zero upstream behavior
  # change; q4lite_core needs no pass-through (CPU-only sources, no compat header on its include path).
  target_compile_definitions(strata-q4-lite PRIVATE Q4LITE_NO_GPU=1)
  # Delta D4: cpu_compat stubs make <cuda_runtime.h>/<cuda_fp16.h> resolve without a CUDA/HIP toolchain
  target_include_directories(strata-q4-lite PRIVATE ${engine_root}/include/strata/cpu_compat ${CMAKE_CURRENT_SOURCE_DIR} ${_ling})
  # Delta D4 round 3: force-include the CPU-compat guard header first in EVERY TU.  It pulls in
  # cpu_compat/cuda_runtime.h before any source include (device headers included before
  # <cuda_runtime.h> - dp4a.hpp, pdl.hpp, nv8211.hpp's CUDART_VERSION gate - then parse) and supplies
  # CPU stand-ins for the __CUDACC__-guarded namespace members (bw:: Blackwell primitives,
  # kernels:: mrope helpers) whose upstream definitions never compile on this tier.
  target_compile_options(strata-q4-lite PRIVATE
    "-include" "${engine_root}/include/strata/cpu_compat/strata_cpu_guards.hpp")
  # Delta D4: CPU shims of every GPU-side source — launch sites rewritten, kernels become
  # plain functions; non-.cu entries (vmm.cpp) are CPU-safe and go in as-is.
  set(_q4_cpu_shim_srcs)
  # Delta D4 round 6: the CPU closure mirrors the GPU link set EXACTLY - _q4_gpu_sources plus the
  # token-mixer set (q4_mixer_sources.cmake sets Q4_MIXER_KERNELS: the gdn/attn/qsa/rope/kv kernels
  # + q4_mixers_fn.cu itself, or its CPU placeholder stub when that file is absent).  Rounds 4-5
  # compiled clean and linked only up to the gdn_* family precisely because this set was missing;
  # every .cu below goes through the same shim pipeline (launch stripping + per-source include dir
  # + the force-included cpu_compat guards).  Q4_MIXER_DEFS must match the GPU compile definitions
  # (q/k head pairing + verify-window T), or the shims would disagree with q4lite_core's ODR.
  include(${CMAKE_CURRENT_SOURCE_DIR}/q4_mixer_sources.cmake)
  target_compile_definitions(strata-q4-lite PRIVATE ${Q4_MIXER_DEFS})
  list(APPEND _q4_gpu_sources ${Q4_MIXER_KERNELS})
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu")
    list(APPEND _q4_gpu_sources ${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu)
  else()
    list(APPEND _q4_gpu_sources ${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_stub.cpp)
  endif()
  foreach(_gpu_src IN LISTS _q4_gpu_sources)
    get_filename_component(_gpu_ext ${_gpu_src} EXT)
    if(NOT _gpu_ext STREQUAL ".cu")
      target_sources(strata-q4-lite PRIVATE ${_gpu_src})
      continue()
    endif()
    get_filename_component(_gpu_base ${_gpu_src} NAME)
    get_filename_component(_gpu_abs ${_gpu_src} ABSOLUTE)
    set(_gpu_shim ${CMAKE_CURRENT_BINARY_DIR}/cpu_shim/${_gpu_base}.cpp)
    set(_cl_flag "")
    if(Q4LITE_OPENCL_CL)
      set(_cl_flag "--cl")
    endif()
    add_custom_command(
      OUTPUT ${_gpu_shim}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/cpu_shim
      COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/cu_to_cpu_shim.py ${_gpu_abs} ${_gpu_shim} ${_cl_flag}
      DEPENDS ${_gpu_abs} ${CMAKE_CURRENT_SOURCE_DIR}/cu_to_cpu_shim.py
      VERBATIM)
    # the shim keeps its original .cu directory on its include search: quoted includes that do not
    # travel with the launch-stripped copies (e.g. "mla_latent_attn_tc.inc") resolve from there.
    get_filename_component(_gpu_dir ${_gpu_abs} DIRECTORY)
    set_source_files_properties(${_gpu_shim} PROPERTIES INCLUDE_DIRECTORIES ${_gpu_dir})
    list(APPEND _q4_cpu_shim_srcs ${_gpu_shim})
  endforeach()
  target_sources(strata-q4-lite PRIVATE ${_q4_cpu_shim_srcs})
  # show every stub-gap error in one round (stub convergence aid, D4)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(strata-q4-lite PRIVATE -ferror-limit=0)
  else()
    target_compile_options(strata-q4-lite PRIVATE -fmax-errors=0)
  endif()
  if(ANDROID)
    target_link_options(strata-q4-lite PRIVATE "-Wl,--error-limit=0")
  endif()
elseif(_q4_opencl)
  # WP2.2 opencl tier skeleton (delta D6; audit S1-S5). No CUDA/HIP toolchain (find_package(CUDAToolkit) is the
  # NDK fail-point, audit S3 :33 — fully bypassed), no .cu sources (cu_to_cpu_shim is NOT reused, audit S5 :35:
  # the shim strips launches for CPU stand-ins; the opencl tier really executes, via .cl = later batch).
  # Link surface = q4lite_core only; q4_main.cpp's compile surface (cuda names via the opencl_compat same-name
  # header family, audit S10 :40) is filled by the .cl-transcription batch — this skeleton does not promise a build.
  target_link_libraries(strata-q4-lite PRIVATE q4lite_core)
  # opencl_compat include-path skeleton (same routing position as the cpu_compat precedent :229; the same-name
  # header family = S10 later batch). Include-path exclusivity vs cpu_compat (audit S4 :34): this branch and the
  # _q4_no_gpu branch above are mutually exclusive by construction (decision block FATAL_ERROR gates).
  target_include_directories(strata-q4-lite PRIVATE
    ${engine_root}/include/strata/opencl_compat
    ${Q4LITE_OPENCL_HEADERS_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR} ${_ling})
  # Tier A decision macro (opencl_compat.h §1; mechanism follows the STRATA_USE_HIP precedent :150) + explicit
  # CL target version (closes the agent-10 version gap; decision block above). The Q4LITE_NO_GPU pass-through is
  # Tier B only — deliberately NOT defined here (the :59-63 double-open gate is guarded by the FATAL_ERROR above).
  target_compile_definitions(strata-q4-lite PRIVATE
    STRATA_BACKEND_OPENCL=1
    CL_TARGET_OPENCL_VERSION=${Q4LITE_OPENCL_CL_VERSION})
  # delta D8 candidate (lead 2026-12-12 14:0x ruling): the opencl tier promises a LINKABLE build — the engine
  # host body (.cu sources) goes through the same cpu-shim pipeline as Tier B (:297-345), so q4_main links
  # Q4Engine::reset/forward et al; the .cl kernels themselves remain a later batch (this loop gives host
  # orchestration only; device bodies stay stubbed/launched-stripped as on Tier B).
  target_include_directories(strata-q4-lite PRIVATE ${engine_root}/include/strata/cpu_compat)
  target_compile_options(strata-q4-lite PRIVATE
    "-include" "${CMAKE_CURRENT_SOURCE_DIR}/strata_cl_force.hpp")
  include(${CMAKE_CURRENT_SOURCE_DIR}/q4_mixer_sources.cmake)
  target_compile_definitions(strata-q4-lite PRIVATE ${Q4_MIXER_DEFS})
  list(APPEND _q4_gpu_sources ${Q4_MIXER_KERNELS})
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu")
    list(APPEND _q4_gpu_sources ${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu)
  else()
    list(APPEND _q4_gpu_sources ${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_stub.cpp)
  endif()
  set(_q4_cpu_shim_srcs_oc)
  foreach(_gpu_src IN LISTS _q4_gpu_sources)
    get_filename_component(_gpu_ext ${_gpu_src} EXT)
    if(NOT _gpu_ext STREQUAL ".cu")
      target_sources(strata-q4-lite PRIVATE ${_gpu_src})
      continue()
    endif()
    get_filename_component(_gpu_base ${_gpu_src} NAME)
    get_filename_component(_gpu_abs ${_gpu_src} ABSOLUTE)
    set(_gpu_shim ${CMAKE_CURRENT_BINARY_DIR}/cpu_shim/${_gpu_base}.cpp)
    # 2026-12-12 17:4x cl-gap 点亮（cl-geom-fix 几何雷拆除后的直接下游）：opencl 档 shim 循环传 --cl，
    # 把 launch 改写成 STRATA_CL_LAUNCH（注册命中+rt.ready+全参 find_mem 可映射 → cl enqueue+回读腿，
    # 否则落既有 lane-replay，零退化）。镜像 Tier B :328-335 _cl_flag 模式；Q4LITE_OPENCL_CL off 时
    # _cl_flag_oc 空、命令不带 --cl、行为与改前逐字节一致（默认路径不变，opt-in 纪律）。
    set(_cl_flag_oc "")
    if(Q4LITE_OPENCL_CL)
      set(_cl_flag_oc "--cl")
    endif()
    add_custom_command(
      OUTPUT ${_gpu_shim}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/cpu_shim
      COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/cu_to_cpu_shim.py ${_gpu_abs} ${_gpu_shim} ${_cl_flag_oc}
      DEPENDS ${_gpu_abs} ${CMAKE_CURRENT_SOURCE_DIR}/cu_to_cpu_shim.py
      VERBATIM)
    get_filename_component(_gpu_dir ${_gpu_abs} DIRECTORY)
    set_source_files_properties(${_gpu_shim} PROPERTIES INCLUDE_DIRECTORIES ${_gpu_dir})
    list(APPEND _q4_cpu_shim_srcs_oc ${_gpu_shim})
  endforeach()
  target_sources(strata-q4-lite PRIVATE ${_q4_cpu_shim_srcs_oc})
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(strata-q4-lite PRIVATE -ferror-limit=0)
  else()
    target_compile_options(strata-q4-lite PRIVATE -fmax-errors=0)
  endif()
  if(Q4LITE_OPENCL_CL)
    # WP2.2 全 TU 集成批次：dispatch header force-include + OpenCL 库 link（libOpenCL 直链面注记：
    # 开发 symlink 缺 = .so.1.0.0 直查；find_library 失败面 = replay fallback 注记不阻断）。
    # 伞头面注记：strata_cl_force.hpp 已含 dispatch（STRATA_BACKEND_OPENCL 守卫内）；
    # CMake 重复 -include token 去重面 = 裸路径多文件败根因（2026-12-12 14:2x 注记）。
    # OpenCL 链接面分档（2026-12-12 14:3x）：ANDROID = opencl_stub dlopen 面（/vendor/lib64/libOpenCL.so
    # 运行期 dlopen；manifest uses-native-library 面；无驱动 = 零设备 CPU 回退注记）；host = 直链面。
    if(ANDROID)
      set(OpenCL_INCLUDE_DIR "${engine_root}/../../OpenCL-Headers" CACHE PATH "" FORCE)
      add_subdirectory(${engine_root}/../../opencl-stub ${CMAKE_CURRENT_BINARY_DIR}/opencl-stub)
      target_link_libraries(strata-q4-lite PRIVATE opencl_stub)
    else()
      find_library(STRATA_OPENCL_LIBRARY NAMES OpenCL libOpenCL
        HINTS /usr/lib/aarch64-linux-gnu /usr/lib)
      if(NOT STRATA_OPENCL_LIBRARY)
        find_file(STRATA_OPENCL_LIBRARY NAMES libOpenCL.so.1.0.0 libOpenCL.so.1
          HINTS /usr/lib/aarch64-linux-gnu /usr/lib)
      endif()
      if(STRATA_OPENCL_LIBRARY)
        target_link_libraries(strata-q4-lite PRIVATE ${STRATA_OPENCL_LIBRARY})
      else()
        message(WARNING "Q4LITE_OPENCL_CL: OpenCL library not found; cl dispatch links absent (replay fallback)")
      endif()
    endif()
  endif()
else()
  target_link_libraries(strata-q4-lite PRIVATE q4lite_gpu)
  if(NOT Q4LITE_HIP)
    set_target_properties(strata-q4-lite PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
endif()

# the prompt side of pictures (placeholder expansion, M-RoPE layout): no GPU, no weights
enable_testing()
add_executable(q4_vision_prompt_test ${engine_root}/tests/q4lite/q4_vision_prompt_test.cpp)
target_link_libraries(q4_vision_prompt_test PRIVATE q4lite_core)
add_test(NAME q4_vision_prompt_test COMMAND q4_vision_prompt_test)

# #795: no AVX-512 outside the kernels of q4_moe_cpu_rdna23_avx512.cpp in the CPU core every q4lite build links (tools/check_isa_guard.py, needs binutils)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME q4lite_isa_guard_check COMMAND ${Python3_EXECUTABLE} ${engine_root}/../tools/check_isa_guard.py $<TARGET_FILE:q4lite_core>)
    set_tests_properties(q4lite_isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
endif()

# the SpecMoEOff++ CPU expert pool: every SIMD tier of this CPU and build against its scalar tier, 0 ULP, codes 1..8 (no GPU)
add_executable(q4_specmoeoff_cpu_test ${engine_root}/tests/q4lite/q4_specmoeoff_cpu_test.cpp)
target_include_directories(q4_specmoeoff_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(q4_specmoeoff_cpu_test PRIVATE q4lite_core)
add_test(NAME q4_specmoeoff_cpu_test COMMAND q4_specmoeoff_cpu_test)

# the CUDA reserve of a start with the MTP drafter follows the chunk and the context (header only, no GPU)
add_executable(q4_mtp_reserve_test ${engine_root}/tests/q4lite/q4_mtp_reserve_test.cpp)
target_include_directories(q4_mtp_reserve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME q4_mtp_reserve_test COMMAND q4_mtp_reserve_test)

# the lane term of the Q4_G64 MTP GEMV (header only, no GPU)
add_executable(q4_mtp_q4math_test ${engine_root}/tests/q4lite/q4_mtp_q4math_test.cpp)
target_include_directories(q4_mtp_q4math_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME q4_mtp_q4math_test COMMAND q4_mtp_q4math_test)

# Phase 2 PR 2.3: SpecMoEOff++ CPU SIMD parity (all 8 S_K codecs), PLE hash (EOS + image_tok), 72-B IQ4_NL GPU dequant, k(s) solver
if(NOT _q4_no_gpu AND NOT _q4_opencl)  # Delta D3: GPU-linked q4lite tests skipped on ANDROID; delta D6: also skipped on the opencl tier (q4lite_gpu does not exist there)
add_executable(q4_specmoeoff_test ${engine_root}/tests/q4lite/q4_specmoeoff_test.cpp)
target_link_libraries(q4_specmoeoff_test PRIVATE q4lite_gpu)
if(NOT Q4LITE_HIP)
  set_target_properties(q4_specmoeoff_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
add_test(NAME q4_specmoeoff_test COMMAND q4_specmoeoff_test)

if(NOT Q4LITE_HIP)
  add_executable(test_monomoe_swapab ${engine_root}/tests/q4lite/test_monomoe_swapab.cu)
  target_link_libraries(test_monomoe_swapab PRIVATE q4lite_gpu)
  set_target_properties(test_monomoe_swapab PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_test(NAME test_monomoe_swapab COMMAND test_monomoe_swapab)

  add_executable(test_pr24_prefill ${engine_root}/tests/q4lite/test_pr24_prefill.cu)
  target_link_libraries(test_pr24_prefill PRIVATE q4lite_gpu)
  set_target_properties(test_pr24_prefill PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_test(NAME test_pr24_prefill COMMAND test_pr24_prefill)
endif()
endif()  # Delta D3: end of GPU-linked tests guard
