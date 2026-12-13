# opencl_compat/ — 接缝骨架（WP2.2 首步交付，2026-12-12）

> 派单出处：WP2.2 前置 = WP2.1 审计 §5.3 执行排序第 1 条
> （docs/WP2.1_后端接缝审计_20261212.md:208「先做 S4/S10/S11（opencl_compat 头 + 与
> cpu_compat 的互斥判定）——这是 38 处 include 条件化（S13）的前置」）。
> 本目录交付物：`strata_opencl_compat.h`（骨架根头）+ 本 README。
> 边界：未改 cpu_compat/ 既有文件、未改 CMakeLists、未改上游源；骨架头无消费方，
> 构建面归 stub-convergence / WP2.2 批次（本单不跑构建）。

## 1. 骨架范围声明

**在范围内（本单已交）**：

| 件 | 位置 | 说明 |
|---|---|---|
| 互斥判定链 | strata_opencl_compat.h §1 | Tier A（STRATA_BACKEND_OPENCL）/ Tier B（__ANDROID__‖Q4LITE_NO_GPU → cpu_compat）/ Tier C（真实工具链）；含两道互斥闸（显式双开 #error + D4 桩标记绊线 Q4_CPU_SMEM_ELEMS） |
| CL 类型别名层 | strata_opencl_compat.h §2 | 经 `<CL/cl.h>` 解析（唯一类型来源）；`strata::opencl_compat` 命名空间 9 个句柄别名 |
| 错误映射表骨架 | strata_opencl_compat.h §3 | cl_int → cudaError_t 风格；仅已审计接缝错误面入表；cuda 错误名面 = D4 桩枚举镜像（cpu_compat/cuda_runtime.h:13-21） |

**不在范围内（WP2.2 批次，回指审计）**：

- 照 hip_compat 8 头规模的 cuda 系**同名头全家**（cuda_runtime.h/cuda_fp16.h/…，审计 S10
  :40「opencl_compat 面预计同量级」；hip_compat 实测 7 文件见
  include/strata/hip_compat/ ls）——本骨架只是该全家的根头，批次落地时同名头应 include
  本骨架复用判定链与错误面。
- cuda 侧 device/stream/event/half/dim3 等价物**全套**别名（架构设计 :102）——归批次的
  同名头；本骨架只交 CL 句柄面。
- **38 处 hpp/cuh include 行逐处条件化**（审计 S13 :43；实测复算：src/q4lite 下
  `grep -l "cuda_runtime\|cuda\.h\|__half\|__CUDA_ARCH__\|dim3" *.hpp *.cuh` = 38，与
  审计 §0 :18 一致）——本单只交判定宏与骨架，条件化改动属后续批次。
- CMake 三态选路（S1-S3）、opencl.cmake 落点（S8）、kernels/opencl/ 运行时与
  cl-program-cache（审计 §4.4 :168-173）。

## 2. 判定链摘要（判定源逐处回指）

| Tier | 条件 | 判定源 |
|---|---|---|
| A（opencl_compat 生效） | `STRATA_BACKEND_OPENCL` 已定义（链首优先） | 宏名出处 = 架构设计 :102；CMake 定义机制照 STRATA_USE_HIP=1 先例（src/q4lite/CMakeLists.txt:150） |
| B（cpu_compat/D4 桩表面，本头不适用） | `__ANDROID__` 或 `Q4LITE_NO_GPU` 已定义 | CMake `_q4_no_gpu = ANDROID OR Q4LITE_NO_GPU`（CMakeLists.txt:135-137，delta D3）；cpu_compat include 目录 :229 + strata_cpu_guards.hpp force-include :235-236 |
| C（真实工具链档，本头不适用） | 两者皆未定义 | 先例立场 = hip_compat/cuda_runtime.h:2「Included only by STRATA_ENABLE_HIP builds」 |

**运行期后端选择消费点（= q4_main，任务书所指判定源）**：q4_main.cpp:410-415
（`#if !defined(STRATA_USE_HIP)` 门内 cudaSetDevice + cudaMemGetInfo 选 prefill chunk）与
:562-573（cudaSetDevice / q4_free_device_bytes + integrated / elastic auto
`!integrated && vmm_available()` / vram-cap ballast / embed-host auto total<20GiB）——
审计 S20（:50）：compat 头必须覆盖 main 用到的全部 API，OpenCL 路 main 可零改动。

**两道互斥闸**：
1. `STRATA_BACKEND_OPENCL` 与 `Q4LITE_NO_GPU` 同时定义 → #error（审计 S4 :34 同名头冲突）。
2. Tier A 下 `Q4_CPU_SMEM_ELEMS` 已可见（仅 cpu_compat/cuda_runtime.h:406 定义）→ #error
   （D4 桩表面已进本 TU = 两 compat 目录同上前 include 路径；绊线只抓桩先 include 的次序，
   主保证 = CMake include 路径互斥，归 WP2.2 批次）。

**已知缺口（如实登记）**：Q4LITE_NO_GPU 现状是 CMake-only 变量（CMakeLists.txt:135-136，
全树无 target_compile_definitions 透传）——预处理器链上 Tier B 实际只能由 `__ANDROID__`
原生触发；host CPU-only parity 构建经 CMake include 路径进桩、不经此宏。若后续批次要
判定链成为唯一判定源，CMake 批次须补宏透传。

**K90 注记**：目标机 Android，OpenCL 构建同时满足 `__ANDROID__` 与 `STRATA_BACKEND_OPENCL`
——链序 STRATA_BACKEND_OPENCL 在前，Tier A 胜出。D3「ANDROID 无条件走 CPU shim」
（CMakeLists.txt:133-135）改「按选项选路」= 审计 S2（:32），归 WP2.2 CMake 批次（§5.3 第 2 条 :209），非本单。

## 3. 与 opencl-stub dlopen 面的关系：复用判定

**结论：复用 opencl-stub 的链接/运行期面，不重实现；opencl_compat 头只做编译期表面，两者正交。**

- opencl-stub（third_party/opencl-stub/opencl_stub.c，296 行实测）= Android dlopen 分派
  shim：运行期 dlopen /vendor/lib64 真库并转发 cl* 符号（:1-13 头注释；:74-129 cl_load
  候选路径 + 平台探测验收）；无驱动时返回 CL_SUCCESS + 零 platform → CPU 兜底
  （:10-11、:136-138）。审计 S26（:56）已判定「直接复用：engine 侧只需链 opencl_stub
  而非 libOpenCL」。
- **类型来源唯一**：stub 自身也消费 `<CL/cl.h>`（opencl_stub.c:13）——不存在「dlopen 面
  typedef」这第二来源；任务书「经 <CL/cl.h> 或 dlopen 面」二选一在实证上收敛为前者。
  OpenCL-Headers（CL/ 18 头实测 ls）= engine 侧 opencl 构建的 CL/cl.h 解析源（审计 §4.1
  :156-158）。**纪律：不复制 CL 头字节进 strata 树**；include 路径先例 =
  opencl-stub/CMakeLists.txt:7 `${OpenCL_INCLUDE_DIR}` 或 OpenCL-Headers/CMakeLists.txt:23-24
  的 `OpenCL::Headers` INTERFACE 目标。
- **目标版本注记（本单语法自检实测）**：不定义 `CL_TARGET_OPENCL_VERSION` 时
  cl_version.h:22 pragma 缺省 310（OpenCL 3.1）；K90 驱动 = OpenCL 3.0（build 0800.75.1，
  台账 §4 G1）、K40 = OpenCL 2.0（台账 §4 G1 行）——WP2.2 批次须显式定目标版本宏，
  否则 3.1 缺省面与 K40 档不一致。
- stub 转发面实测（本单逐符号读 opencl_stub.c 全文）：platform/device/context/queue/
  buffer/image/kernelArg/buildProgram/CreateProgramWithBinary（program 二进制缓存入口——
  cl-program-cache donor 落点已通，审计 §4.2 :162）/CreateProgramWithIL/SVM 族等 40+ 入口
  （typedef 面 :23-70，定义面 :143-296）。
- **扩展函数入口核对（回指审计 §5.2 未确认第 5 项，本单给出实测答案）**：stub **转发**
  `clGetExtensionFunctionAddressForPlatform`（typedef :57，定义 :247-249）；**未转发**
  旧式 `clGetExtensionFunctionAddress`（:23-70 typedef 面与 :143-296 定义面均无此符号，
  实测核对）。剩余子问题「引擎接缝是否需要旧式入口」= 未确认静态分析（骨架期无消费方）；
  注意 K90 dp4a 路（cl_khr_integer_dot_product，台账 §4 G1 实测 khr+qcom8 双在）是
  kernel 语言扩展（编译选项面），惯用法从 donor fa_tune.h 转（审计 §4.4 第 4 条 :173），
  不走 host 扩展入口。

## 4. 审计 §5.2 未确认 6 项回指（docs/WP2.1_后端接缝审计_20261212.md:197-204）

| # | 未确认项（审计行） | 本单状态 |
|---|---|---|
| 1 | S8：q4lite 独立工程是否 include engine 顶层 cmake/backends/*.cmake（:199） | 仍开放；opencl.cmake 落点归 WP2.2 CMake 批次（本单不改 CMake） |
| 2 | S13：38 个 cuda-include 中 8 个 .cuh 的「host 也见 vs 纯 device」逐件判定（:200） | 仍开放；归 38 处条件化批次（本单只交判定宏） |
| 3 | S15：PDL 调用点是否存在「PDL 关闭即错误」假设（:201） | 仍开放；opencl 档 PDL 面参照 strata_cpu_guards.hpp:49-76 替身先例 |
| 4 | S19：device.cu 的 DeviceArena 实现细节（:202） | 仍开放；骨架不涉 arena（归 WP2.2 运行时批次） |
| 5 | opencl_stub.c 是否转发 clGetExtensionFunctionAddress（:203） | **本单实测部分收口**：平台级入口转发（opencl_stub.c:247-249）、旧式入口未转发（:23-70/:143-296 实测无）；「引擎是否需要旧式入口」仍未确认静态分析 |
| 6 | CPU 档 forward 在 launch 剥除下的实际执行语义（:204） | 与本单无关（CPU 档面） |

## 5. 错误映射表范围与增长规则

- 入表面 = 已审计接缝涉及的错误面：S20（设备/显存查询，q4_main.cpp:415/562-573）、
  S23（716 处裸 Malloc/Free/Memcpy/Memset，审计 :53）、S24（pinned host，q4_model.cu:199/505，
  审计 :54）。CL 码值回指 OpenCL-Headers/CL/cl.h:193-247（实测）。
- kernel/program 构建面（CL_BUILD_PROGRAM_FAILURE 等）骨架期映 cudaErrorUnknown：归属 =
  kernels/opencl/ 错误门（审计 §4.4 第 2 条 :171；S25 :55 metal stubs 先例），批次设计
  「bad-kernel probe→fallback→REFUSE 三层」时再细分。
- 无驱动路不进映射表：stub 库缺失时 CL_FORWARD 直接 `return 0`（opencl_stub.c:136-138），
  CPU 兜底判定点 = 设备枚举零 platform（:113-123）。
- 增长规则：WP2.2 批次每审计一个新接缝错误面（如 S21 graph 族），向 map_error 增一行并回指
  接缝编号；默认分支保持 cudaErrorUnknown。

## 6. 证据索引（本单实测，全部 2026-12-12 树内）

- 审计文档：docs/WP2.1_后端接缝审计_20261212.md（S4 :34、S10 :40、S11 :41、S13 :43、
  S20 :50、S23 :53、S24 :54、S26 :56、§4.1 :156-158、§4.2 :160-162、§4.4 :168-173、
  §5.2 :197-204、§5.3 :206-212）。
- 架构设计：docs/架构设计_Strata引擎third_party分支与实现规划_20261212.md:102（opencl_compat
  设计 + STRATA_BACKEND_OPENCL）、:260（目录位）。
- 台账：docs/执行状态台账_Strata第二引擎.md:91（D4 白名单先例）、:22（冲突规则：
  stub-convergence 持 cpu_compat/——本单未触碰）、:57（WP2.1 行）。
- 树内先例：include/strata/hip_compat/cuda_runtime.h:2/:12-14/:19-135；
  include/strata/cpu_compat/cuda_runtime.h:13-21/:406；
  include/strata/cpu_compat/strata_cpu_guards.hpp:1-27/:49-76。
- q4lite 面：src/q4lite/CMakeLists.txt:135-137/:150/:226-236；q4_main.cpp:410-415/:562-573；
  q4_halo.hpp:18（「HIP builds: the hip_compat shim of the same name」同名头先例）。
- app third_party：OpenCL-Headers/CL/（18 头实测）；cl.h:23/:35-42/:193-247；
  cl_platform.h:151/:257；OpenCL-Headers/CMakeLists.txt:23-24；
  opencl-stub/opencl_stub.c:1-13/:13/:23-70/:74-129/:131-141/:136-138/:247-249；
  opencl-stub/CMakeLists.txt:6-8。
