# M1 裁决三件套 · 可执行探针包（Strata 第二引擎 / TongYi-Lite）

- 位置：`TongYi-Lite/probes/m1/`（本目录）· 日期：2026-12-15 · 施工：M1 探针包施工代理（lead 派单）
- 目的：为 **M1 裁决会**（性能计划 §4.2）产出可复现的机器读数：**T0 空发骨架 ＋ P1 GPU DRAM 读带宽 ＋
  P2 多块 cl_mem 池**（三件套）＋ 顺带支 **P3 能力机读 / P6 UFS slab 随机 / P8 LMK soak**。
- 目标机：**K90**（Adreno 830 / 16GB / Android 17 / OpenCL 3.0 QUALCOMM build 0800.75.1 / 12 CU /
  subgroup 宽 64 / dp4a 扩展在 / `CL_DEVICE_MAX_MEM_ALLOC_SIZE=1024MiB` 实测）
  adb 目标 `<redacted-tailscale-830>:5555`（备用 `<redacted-serial-830>` USB / `<redacted-lan-830>:5555` WiFi）。正确性机 K40=`<redacted-serial-k40>`。
- 正本依据：`docs/性能计划_GPU主导15tps_分期施工_20261215.md`（§4.1 判据表 / §4.2 裁决会 / §1 纪律）
  · `docs/复盘评估_Strata_OpenCL多轮优化_20261215.md`（§2·L1/L2/L5、§5·P1 决策闭账）
- **本包只出数，不写任何结论**；Go / 条件 Go / No-Go 由裁决会拍板（拍板权在人）。

---

## 0. 判据不许事后改（预注册声明）

> **本表是 M1 全部探针判据的唯一正本**，逐行照抄
> `docs/性能计划_GPU主导15tps_分期施工_20261215.md` §4.1（含"绿/黄/红"三档全文与 §0 No-Go 行）。
> 各探针 .c 里出现的阈值只是**本表的常数拷贝**（文件头均有"正本＝README 预注册表 X 行"回指）。
>
> **规则（性能计划 §1·R2 制度化）**：
> 1. 上机开跑后**本表任何一格不得修改**；要改判据＝另立一轮预注册并写明理由，旧表留档不覆盖。
> 2. 违例＝该组裁决无效（R2 原文："违例＝裁决无效"），须重跑。
> 3. 探针参数（REPS/CHUNK_MIB/LAUNCHES/…）可调，但**判据档位与阈值不可调**；调过参数的读数必须在
>    `logs/<UTC>/` 里留下 `*_CFG` 行自证口径，且不得把不同参数的读数混进同一次裁决。
> 4. 本表之外的任何"读数好不好"的说法都不构成判据（例如 P1w 写带宽、T0 逐发同步地板属**档案位**，
>    性能计划未预注册 ⇒  SUMMARY 标 `—`，不参与裁决）。

### 0.1 M1 预注册判据表（照抄 性能计划 §4.1，一字不改）

| 探针 | 方法 | 绿 | 黄 | 红 |
|---|---|---|---|---|
| **T0 空发骨架** | GEN8 同型但 ~1200 发/token 全换 no-op 小核，仅 token 边界一次 event 收口；测 decode 窗墙钟 | ≤20ms/tok（保留 1200 发可行） | 20-40ms（**融合降发数变必选**，M3 计划并入） | >40ms（只有 megakernel/persistent 一路＝高风险，或整体转 M2' 减发优先） |
| **P1 GPU DRAM 读带宽** | ≥1GiB cl_mem 流式读核（fp32 累加防优化掉），5-run 中位，GB/s | ≥40 | 25-40（15 t/s 需字节瘦身补差，风险+） | **<25 → GPU 主导 15 t/s No-Go，转 R2** |
| **P2 多块 cl_mem 池** | 8×1GiB 并存创建+读写校验+释放；再试目标池 4-6GiB 实配 | 全成功 | 总量成功但 >4GiB 触顶（缩池+CPU 腿加权） | 多块并存失败 → 试 P7/AHB/map；全败 → GPU 只做 prefill |
| P3 能力机读 | 直接跑树内 `third_party/mesa-kgsl/tools/{cl_cmdbuf_probe.c, cl_subgroup_probe.c}` + dp4a/fp16x2 canary 上 K90 | 出机读结论即达标（能力数据进 M3 弹药库） | — | — |
| P6 UFS slab 随机 | 16MiB 步长 320 次/1s 模式实测 GB/s + p95 | ≥0.9 且 p95<3ms | 0.5-0.9 | <0.5（SSD 备胎位也收紧 f 下限） |
| P7 AHB 零拷贝 | clImportMemoryARM/QCOM export 路径最小样机 | 成功 → M2 写面改造换 map 语义 | 部分成功 | 失败（维持拷贝语义，M2 预算按现案） |
| P8 LMK soak（后台跑） | 11-13GiB RSS 前台服务 30min，lmkd 事件记录 | 无 kill | 有 kill 可缓解（adj/priority 试验） | 必死 → 驻留上限按实测缩 |

**No-Go 触发（照抄 性能计划 §0 目标卡）**：P1 探针 GPU 有效读带宽 <25GB/s → GPU 主导线终止，转 R2 CPU-first
主轴（GPU 一期只做 prefill）。

**裁决会输出（照抄 §4.2）**：Go（P1 绿 ∧ P2 绿）→ M2 全案开工；条件 Go（P1 黄 ∧/∧ T0 黄）→ M2 开工但
融合降发数/字节瘦身提前为必选项；No-Go（P1 红）→ GPU 主导线终止；全部原始数据＋判定入 `evidence/M1/`。

> **本包覆盖范围（如实点名）**：T0 / P1 / P2 / P3 / P6 / P8 六支可执行；
> **P7（AHB 零拷贝）与 P10（命令缓冲原型）不在本包内**——P7 需 AHardwareBuffer 样机（M2 写面改造的前置件，
> 单独排期），P10 由本包一并交叉编译的树内 `cl_cmdbuf_probe` 出能力面＋基线计时（其判据行本表未列）。
> P3 行要求的"dp4a/fp16x2 canary"由 P3 的扩展位机读 ＋ 树内 `cl_subgroup_probe` 覆盖，
> **fp16x2 真核速 canary 与 dp4a 惯用法 canary 属 M3 弹药库工序**（本包只出"扩展在不在＋查询位是什么"）。

---

## 1. 口径表（报告必须点名；性能计划 §1·R7）

| 口径 | 定义（本包唯一算法） |
|---|---|
| GB/s | kernel **有效字节 ÷ 墙钟**。P1：墙钟＝该轮 enqueue + `clFinish` 的 `CLOCK_MONOTONIC` 差；有效字节＝该轮被 kernel 读（或写）一遍的全部字节。P6：墙钟＝该档全部 submit+wait 全程；有效字节＝`pread` 真正读到的字节 |
| 中位 | 升序排序后取中位数；**偶数个样本取两中间值算术平均**。P1 正式跑固定 5 次（＋warmup 2 次不计时）；T0 每体制 8 个 token（＋warm 1 个不计时） |
| p50 / p95（P6） | **单次 `pread` 调用**延迟的分位：升序后取第 `ceil(p·n)` 个（1-based） |
| working set（P1） | 成功并存的全部 chunk 字节（目标 ≥1536MiB；分配失败会折半重试并打 `WARN`，**不外推**） |
| 有效读带宽（P1） | 读核＝`float4` 流式读＋`float4` 累加＋永假谓词写 sink（防编译器消除读腿）；核源原样打进日志 `P1_KERNEL_BEGIN/END` |
| slab 字节（P6） | `1638400 B = 1600 KiB = 400×4096`（任务书"1.6MiB"的 4KiB 对齐取整；输出以字节为准） |
| 偏移序列（P6） | 固定种子 xorshift64*，**槽对齐随机（有放回）**——模仿 ring 复用同批槽；`adjacent_dup` 自证 |
| token 墙钟（T0） | 一个 token 内全部 `clEnqueueNDRangeKernel`（＋体制对应的收口 `clFinish`）的墙钟；`per_launch_us = 中位 token ÷ 发数 × 1e3` |
| 核谱（T0） | default 谱＝尺寸在 `32·2^k`（k=0..7 ⇒ 32..4096）栅格上等概率抽，种子固定＝**骨架近似**；`T0_SPECTRUM=census` ＝按台账波4.5 top4 计数（norm_rot 567 / gdn_step_norm 426 / moe triad 280 / gemv_sk 105）加权，**每族尺寸区间是 ASSUMED（可 env 覆写），不是实测** |
| RSS（P8） | 三路互校：`dumpsys meminfo <pid>`（Android 权威）／holder 自报 `/proc/self/statm`／`/proc/pressure/memory`（内核压力） |
| RSS 存活判定（P8） | `pidof` 连续 3 个采样点为空 ∧ done 标记缺失 ⇒ `killed=1`；正常跑完必写 `$HOLDER_DONE` |
| SUPPORTED_OPS 掩码（P3） | 自定义位表（不用厂商私有语义）：bit0 `cl_khr_subgroups`、bit1 ballot、bit2 shuffle、bit3 shuffle_relative、bit4 clustered_reduce、bit5 rotate、bit6 extended_types、bit7 non_uniform_vote、bit8 non_uniform_arithmetic、bit9 named_barrier、bit10 `cl_qcom_subgroup_shuffle` |

---

## 2. 构建

```bash
cd TongYi-Lite/probes/m1
bash build_probe.sh check        # host 语法自检：逐 .c -fsyntax-only（含 P1 的 -DWRITE=1 与各 -DM1_USE_LINK=1 变体）
                                 #   ＋ 树内复用源 ＋ 全部 .sh（bash 脚本走 bash -n，POSIX 脚本走 sh -n）
bash build_probe.sh android      # NDK 交叉全产 → dist/（arm64-v8a / android-33 / -O2）＋ md5 ＋ ELF aarch64 自检
bash build_probe.sh stub         # 额外现编 dist/stub/libOpenCL.so（源＝third_party/opencl-stub/opencl_stub.c，未改一字节）
bash build_probe.sh link         # stub ＋ 以 -DM1_USE_LINK=1 链 libOpenCL.so 的第二形态 → dist/link/
bash build_probe.sh clean
# 环境变量：NDK=… / ANDROID_PLATFORM=33 / HOST_CC=clang / CL_HEADERS=… / STUB_SRC=…
```

构建器＝**NDK clang 直编**（`$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/clang`，
`-target aarch64-linux-android33 --sysroot=$NDK/…/sysroot -fPIE -pie -O2`），**不走 cmake**；
P6 另需 `-pthread`（脚本自动补）。OpenCL 头一律用**树内** `third_party/OpenCL-Headers`（NDK sysroot 无 `CL/`）。

### 2.1 装载策略（重要坑：NDK 没有 libOpenCL 导入桩）

任务书原口径是"链接期用 NDK 自带的 OpenCL stub 链 `libOpenCL.so`"。**本机实测不成立**：

- `find $NDK -name 'libOpenCL*'` ＝ **零命中**（NDK r28.2.13676358）；
  `sysroot/usr/lib/aarch64-linux-android/33/` 里只有 `libOpenMAXAL.so / libOpenSLES.so` 等，**没有 `libOpenCL.so`**；
  sysroot 也没有 `CL/cl.h`。⇒ 链接期无库可链。
- 处置（lead 已批准）：**默认 dlopen**。四支 GPU 探针（P1/P2/P3/T0）自含同一份装载层：
  候选 `$PROBE_OCL → libOpenCL.so → /vendor/lib64/libOpenCL.so → /system/lib64/libOpenCL.so`，
  并且**"能枚举出 ≥1 个 platform"才认**——照 `third_party/opencl-stub/opencl_stub.c:104-124` 的实测教训
  （Android 系统代理 `libOpenCL.so` 能 dlopen 成功却对 `/data` 进程返回 0 platform，"dlopen 成功即接受"会误判成无驱动）。
- 备选形态（保留，不改默认）：`bash build_probe.sh link` ＝ 现编 `opencl-stub` 当链接期库，
  探针以 `-DM1_USE_LINK=1` 编译（符号经 `dlsym(RTLD_DEFAULT)` 解析，DT_NEEDED 指向 `libOpenCL.so`）。
  运行期需把 stub 放进可搜索路径，或 `TONGYILITE_LIBOPENCL=/vendor/lib64/libOpenCL.so` 指定真驱动。
- 收益：`.c` **只依赖 OpenCL 头 + libc/libdl**（无第三方库、无链接期设备库依赖），符合本包约束。

---

## 3. 一键跑（推荐）

```bash
cd TongYi-Lite/probes/m1
./run_m1.sh                       # 预检 → push dist/* → /data/local/tmp/m1/ → P1 P1w P2 P3(+树内两支) T0 P6 → SUMMARY
./run_m1.sh --p8                  # 另跑 P8 长跑档（30min LMK soak；单独档，别与上面混跑）
./run_m1.sh --probes=P1,P3,T0     # 子集（P1|P1w|P2|P3|T0|P6）
M1_SERIAL=<redacted-serial-830> ./run_m1.sh    # 换 adb 目标（USB 备用；网络设备的 -s 必须是 IP:5555，型号名不能当 -s）
./run_m1.sh --push-only           # 只推产物（P8 自备被测体时用）
```

- **设备不可达 ⇒ fail-loud 退出非零**（打 `adb devices -l` 供核对，退出码 2），不静默跳过。
- 日志：设备侧 `/data/local/tmp/m1/logs/<探针>.log` → **`adb pull` 回 repo 内
  `TongYi-Lite/probes/m1/logs/<UTC时间戳>/<探针>.log`**（另存 `preflight.log` / `md5sums.txt` /
  `README.snapshot.md`＝**判据快照**，防"事后改表"）。**禁 /tmp 单链**（性能计划 §1·R5）。
- SUMMARY 表：每行＝`读数项 ｜ 读数 ｜ 预注册阈值 ｜ 绿/黄/红`，阈值全部从本表引用（脚本只做机械对账）。

---

## 4. 每探针：命令行示例 ＋ 判据行 ＋ 输出契约

### P1 — GPU DRAM 读带宽（`P1_gpu_bw.c`）→ 判据：绿≥40 / 黄25-40 / 红<25 GB/s
```bash
adb -s <redacted-tailscale-830>:5555 shell 'cd /data/local/tmp/m1 && PROBE_OCL=/vendor/lib64/libOpenCL.so ./P1_gpu_bw'
# 写带宽变体（同一源 -DWRITE=1 编出，计划未预注册 ⇒ 档案位）
adb -s <redacted-tailscale-830>:5555 shell 'cd /data/local/tmp/m1 && ./P1_gpu_bw_write'
CHUNK_MIB=512 CHUNKS=3 REPS=9 WARM=3 GWS=8192 LWS=256 ./P1_gpu_bw     # 复算/敏感性
```
- 形态：`2 × 768MiB = 1536MiB`（≥1.5GiB，分两块绕 `CL_DEVICE_MAX_MEM_ALLOC_SIZE=1024MiB` 单块上限）；
  warmup 2 ＋ 正式 5 取中位；每块单独计时一轮 ＋ **合轮**（working set 整体过一遍）各出 `MEDIAN`。
- 判据行：`P1_RESULT mode=read working_set_mib=… median_gbps=… reps=5 warm=2`
- 其它机读行：`P1_CFG …`、`BW_READ chunk=N run=k wall_ms=… GB/s=…`、`BW_READ chunk=N MEDIAN …`、
  `BW_READ_full run=k …`、`BW_READ_full MEDIAN …`、`CLOCK [tag] cur_clk_mhz=…`、`ALLOC chunk=N mib=…`、
  `NOTE: clCreateBuffer(…MiB) err=-40 ⇒ 折半重试`、`WARN: working set … < 预注册目标 1536 MiB`。

### P2 — 多块 cl_mem 池（`P2_multiblock.c`）→ 判据：绿 全成功 / 黄 >4GiB 触顶 / 红 并存失败
```bash
adb -s <redacted-tailscale-830>:5555 shell 'cd /data/local/tmp/m1 && ./P2_multiblock'          # 512MiB×N，N≤20（⇒ 触到 10GiB）
BLOCK_MIB=1024 MAX_BLOCKS=8 ./P2_multiblock                                          # 复刻计划"8×1GiB"表述
VERIFY_KIB=4096 BLOCK_MIB=256 MAX_BLOCKS=32 ./P2_multiblock
```
- 每块：`clEnqueueWriteBuffer(1MiB pattern, CL_TRUE)` → `clFinish` → `clEnqueueReadBuffer` → 逐 uint 校验；
  **全部已建块持有到末尾**，再做一趟**全池复验**（抓"后建块顶掉先建块内容"）后统一释放。
- 判据行：`POOL_RESULT total_blocks=X total_mib=Y` ＋ `P2_RESULT block_mib=… blocks=… total_mib=…
  reverify_bad=… stop_reason=max_blocks_reached|first_failure reached_4gib=0|1 reached_6gib=0|1 …`
- 每块行：`BLOCK i=N ok=1 create_ms=… write_ms=… read_ms=… verify=PASS words=… resident_mib=… mem_available_mib=…`；
  失败时 `ok=0 stage=create|write|finish|verify err=-N <CL_名>`（**不猜原因，err 码原样出**）。

### P3 — 能力机读（`P3_caps.c` ＋ 树内 `cl_subgroup_probe` / `cl_cmdbuf_probe`）→ 判据：出机读结论即达标
```bash
adb -s <redacted-tailscale-830>:5555 shell 'cd /data/local/tmp/m1 && ./P3_caps'
P3_DEV=Adreno P3_ALL_DEVICES=1 P3_MAP_MIB=8 ./P3_caps            # 选设备 / 每颗都打 / map 冒烟缓冲
./cl_subgroup_probe ; NLAN=2048 REPS=200 ./cl_cmdbuf_probe       # 树内资产（计划 §4.1 P3 行原文要求）
```
- 覆盖面（任务书逐项）：platform/device 字符串全集 ＋ **extension 逐项打行**（`EXT idx=N name=…`）；
  dp4a/int8 系（`cl_khr_integer_dot_product`/`cl_qcom_dot_product8`/`cl_khr_int8_*` ＋
  `INTEGER_DOT_PRODUCT_CAPABILITIES`／accel 8bit／4x8packed 原值）；subgroup（`cl_khr_subgroups` ＋ KHR 各 op
  ＋ `MAX_NUM_SUB_GROUPS`/`SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS`/`SUB_GROUP_SIZES(0x4108)`/
  `PREFERRED_WORK_GROUP_SIZE_MULTIPLE` ＋ 核级 `clGetKernelSubGroupInfo` 两形态 ＋ SUPPORTED_OPS 掩码）；
  fp16（`cl_khr_fp16` ＋ `HALF_FP_CONFIG` 位 ＋ `OPENCL_C_FEATURES` 的 `__opencl_c_fp16*` 计算位面）；
  `MAX_COMPUTE_UNITS` ＋ 队列/原子/图像/SVM 位；零拷贝候选（`cl_import_memory_arm` /
  `cl_qcom_export_cl_mem_from_memory_android` / `cl_khr_external_memory` 系）；命令缓冲
  （`cl_qcom_command_buffers` / `cl_ext_command_buffers` / `cl_khr_command_buffer` ＋ 9 个 `*KHR` 入口点可解析性）；
  map 缓存冒烟三案（MAP_WRITE→UNMAP→读回 / 写腿→MAP_READ / RW map 写回）。**纯查询＋冒烟，安全**。
- 判据行：`P3_RESULT machine_readable=1 …`；冒烟行 `MAP_SMOKE case=… consistent=0|1`、
  `CAP kernel_sgb launch_err=0`、`FAM family=… ext=… present=0|1`、`CMDBUF_FN name=… resolvable=0|1`。

### T0 — 空发骨架（`T0_skeleton.c`）→ 判据（打在**批量体**上）：绿≤20 / 黄20-40 / 红>40 ms/token
```bash
adb -s <redacted-tailscale-830>:5555 shell 'cd /data/local/tmp/m1 && ./T0_skeleton'      # 1170 发/token × 8 token × 2 体制
LAUNCHES=1170 TOKENS=8 T0_SEED=20261215 SIZE_MIN=32 SIZE_MAX=4096 ./T0_skeleton
T0_SPECTRUM=census ./T0_skeleton            # 台账 top4 核计数加权（族内尺寸区间＝ASSUMED，日志自标）
T0_LWS=0 ./T0_skeleton                      # 本地尺寸交驱动选（对照）
T0_RESET_ARGS=1 ./T0_skeleton               # 每发前重设 args（含 dispatch 设参腿成本，对照）
```
- 两体制**都必测**：① `sync`＝每发后立刻 `clFinish`（复现现状 eager 逐发同步地板）；
  ② `batched`＝token 边界一次 `clFinish`（M2 §5.2 事件化提交的形态）。另出"空 token"地板（0 发＋一次收口）
  以分离 `clFinish` 自身成本。no-op 核只读 64KiB L2 常驻小缓冲 ⇒ 不掺带宽，只测发射税。
- 判据行（任务书指定格式）：
  `SKELETON sync_ms=… batched_ms=… per_launch_sync_us=… per_launch_batched_us=…`
  ＋ `SKELETON_VERDICT batched=green|yellow|red green_ms=20.0 yellow_ms=40.0 (判据正本＝README 预注册表 T0 行)`
  ＋ 每 token 一行 `T0_TOKEN regime=sync|batched tok=k ms=…` ＋ `T0_HIST size=32:n …`。

### P6 — UFS slab 随机读（`P6_ufs_slab.c`）→ 判据：绿 ≥0.9GB/s 且 p95<3ms / 黄 0.5-0.9 / 红 <0.5
```bash
adb -s <redacted-tailscale-830>:5555 shell 'cd /data/local/tmp/m1 && ./P6_ufs_slab /data/local/tmp/m1/p6_slab.bin'
FILE_MB=256 SLAB_BYTES=1638400 READS=320 SEED=20261215 ./P6_ufs_slab     # 缺省即此
RECREATE=1 ./P6_ufs_slab                # 重建代理文件（fsync 后重测）
./P6_ufs_slab /data/local/tmp/m1/model.bin 32      # 真模型文件上取 32 次（快速探针档）
```
- 读形态对齐引擎 `q4_ssd_tier.cu` 的 `stage()`：4KiB 对齐、每次一整块、同层多读并发；
  冷态＝**优先 `O_DIRECT`**，不支持则 `buffered + 每读前 posix_fadvise(DONTNEED)` 逼近冷（**mode 行点名**）；
  开跑前整文件 `DONTNEED` ＋ 尽力 `drop_caches`（无权限只 `NOTE`）。单线程与 4 线程两档。
- 每档一行：`P6_PASS mode=direct|cold_buffered threads=1|4 reads=320 ok=… err=… slab_bytes=1638400
  total_bytes=… wall_ms=… GB/s=… p50_ms=… p95_ms=… median_ms=…`；`mode=direct skipped=1 reason=…` 也照实出。
- 判据行：`P6_RESULT reads=… slab_bytes=… total_bytes=…`。

### P8 — LMK 驻留 soak（`P8_lmk_soak.sh` ＋ `P8_rss_holder.c`）→ 判据：绿 无 kill / 黄 可缓解 / 红 必死
```bash
./P8_lmk_soak.sh                                   # 默认 12288MiB × 1800s × 30s 采样（计划口径 11-13GiB/30min）
./P8_lmk_soak.sh --mib=11264 --secs=1800 --interval=20
M1_SERIAL=<redacted-serial-830> ./P8_lmk_soak.sh                # USB 备用机
# 被测体单独手跑（看它自己怎么被杀）：
adb -s <redacted-tailscale-830>:5555 shell 'cd /data/local/tmp/m1 && HOLDER_DONE=/data/local/tmp/m1/p8_done ./P8_rss_holder 12288 300'
```
- 被测体＝`P8_rss_holder`（匿名页 `mmap`+touch 到目标 RSS 并驻留，按 `HOLDER_SAMPLE_S` 自报 `rss_mib`；
  正常跑完写 `$HOLDER_DONE` 标记。为什么要有它：shell 侧没有"顶 12GiB RSS 并驻留"的现成工具）。
- **三路采样**（K90 是 HyperOS，`lmkd` tag 可能不全 ⇒ 三路全采，空源如实记 `P8_NOTES …empty=1`）：
  ① `dumpsys meminfo <pid>` ② `/proc/pressure/memory`（PSI）③ `logcat -d -s lmkd` ＋ `-b all -s lmkd` ＋
  全 buffer grep `lowmemorykiller|lmkd|am_kill|Killing …adj|killed … due to` ＋ `/sys/module/lowmemorykiller/*`；
  另采 `oom_score_adj`（黄档 adj/priority 试验的前置物证）与 `/proc/meminfo`。
- 每采样点一行：`P8_SAMPLE t_s=… alive=… holder_rss_mib=… dumpsys_rss_mib=… oom_score_adj=…
  mem_available_mib=… psi="…" lmkd_kill_lines=… lmkd_broad_lines=…`。
- 判据行：`LMK_RESULT killed=0|1 max_rss_mib=… samples=… hold_completed=0|1 lmkd_kill_lines=… lmkd_broad_lines=…`。

---

## 5. 产物清单与 md5（NDK r28.2.13676358 / arm64-v8a / android-33 / -O2 实产，2026-12-15）

| 二进制 | 源 | md5 |
|---|---|---|
| `P1_gpu_bw` | `P1_gpu_bw.c` | `507532914f494df730e20b5e175dfcac` |
| `P1_gpu_bw_write` | `P1_gpu_bw.c -DWRITE=1` | `7015d71a32e046edd57d30d8a6f427a7` |
| `P2_multiblock` | `P2_multiblock.c` | `68eac4b15883160b9db0a8b9a6ed0959` |
| `P3_caps` | `P3_caps.c` | `429d69f13c0b852641e8a06430991069` |
| `T0_skeleton` | `T0_skeleton.c` | `161b49ef34e33c1853a7b26daedbad46` |
| `P6_ufs_slab` | `P6_ufs_slab.c` | `5f32899a439b87d4ba53e9b6ad07ef1e` |
| `P8_rss_holder` | `P8_rss_holder.c` | `76d7e77f1a2e183ec22bc0fd7010aafd` |
| `cl_subgroup_probe` | 树内 `third_party/mesa-kgsl/tools/cl_subgroup_probe.c`（**源未改**，out-of-tree 编） | `fe8abefbb2d37dbbaeb8110f659c0c37` |
| `cl_cmdbuf_probe` | 树内 `third_party/mesa-kgsl/tools/cl_cmdbuf_probe.c`（**源未改**） | `f58a86712a6cf585e08063b74941a193` |

`bash build_probe.sh android` 每次会把清单写进 `dist/MD5SUMS.txt`，`run_m1.sh` 再抄进
`logs/<UTC>/md5sums.txt`（md5 钉版，性能计划 §1·R5）；产物一律校验为 `ELF 64-bit ARM aarch64`。

**自验结果（host 侧，未上机）**：`bash build_probe.sh check` ＝ **18 项全绿**（6 支 `.c` 的 `-fsyntax-only
-Wall -Wextra` ＋ P1 的 `-DWRITE=1` 与 4 支的 `-DM1_USE_LINK=1` 变体 ＋ 树内两支持久化源 ＋ 2 支 POSIX 源
＋ 3 支 shell 的 `bash -n`）；`bash build_probe.sh android` ＝ 9 个产物全 OK 且均 ELF aarch64；
`bash build_probe.sh link` ＝ stub ＋ 4 支 DT_NEEDED 形态产物 OK。

---

## 6. 设备侧风险预警（施工代理自验发现，跑前请 lead 过一遍）

1. **1GiB 双块路径**（P1 主形态）：`clCreateBuffer(768MiB)` 本身在 `MAX_MEM_ALLOC_SIZE=1024MiB` 之下应成，
   但 **UMA 上 GPU 可见内存＝DRAM**，1.5GiB 双块在 MemAvailable 低时会返回
   `CL_INVALID_BUFFER_SIZE(-40)` 或 `CL_OUT_OF_RESOURCES(-6)`。P1 的处理是**折半重试并打 `NOTE`/`WARN`**，
   读数仍按**实测字节**出、**绝不外推**——裁决时请认 `P1_RESULT working_set_mib=`，
   working set <1536MiB 的那次读数只能当参考，不能当 P1 判据数（否则是"用小块测出的高分"充数）。
2. **P2 会真把设备内存压到 10GiB 量级**（512MiB×20 持有到末尾）。这本身就是判据，但副作用：
   ① 可能触发 LMK 杀别的进程（P8 之前跑 P2 时，请**跑完 P2 等 30s** 再起 P8，否则 P8 的"无 kill"会被污染）；
   ② 若 P2 之后紧接着跑 P1/P6，页缓存/内存压力未回稳会压低读数 ⇒ `run_m1.sh` 的顺序是
   **P1 → P1w → P2 → P3 → T0 → P6**（带宽在池之前、P6 在最后），别随意改顺序；改了就注明。
3. **Android 17 上 `/data` 可执行文件不能 DT_NEEDED 链 `/vendor/lib64/libOpenCL.so`**（`opencl_stub.c:79-83`
   记着 Android 16 同款坑）。默认 dlopen 路径已规避；若有人非但不用默认还去跑 `dist/link/` 形态，
   要么把 stub 放到 linker 可搜索路径，要么 `TONGYILITE_LIBOPENCL=/vendor/lib64/libOpenCL.so`，
   否则会得到"符号解析失败"这种与判据无关的假失败。
4. **T0 批量体的队列深度**：1170 发小 NDRange 一次性入队，Adreno ICD 可能在队列满时**阻塞 host**，
   于是"批量体"读数里混进了驱动节流——这不是 bug，是 M2 会真实撞上的东西；但它会让 batched 读数偏保守。
   复测手段：`LAUNCHES=400 ./T0_skeleton` 与 `T0_RESET_ARGS=1` 对照，看是否线性。
5. **P3 的 map 冒烟（MAP_WRITE→UNMAP→读回）**是**读一致性冒烟**，不是"map 能替代拷贝"的证明：Adreno ICD 的
   `USE_HOST_PTR` 拷贝语义（复盘 §2·L2 CASE_B 实锤）可能让三案全 `consistent=1` 却在零拷贝路径上仍是拷贝。
   P3 的 `FAM family=zerocopy present=…` ＋ `CMDBUF_FN resolvable=…` 只是入场券，P7 才是判据（本包不含）。
6. **P6 的 O_DIRECT 可用性未知**：`/data` 若为 f2fs 且内核未开，`open(O_DIRECT)` 直接 `EINVAL`；
   脚本会打 `mode=direct skipped=1 reason=open_EINVAL_22` 并退到 `cold_buffered`（fadvise 逼近冷）。
   **两档读数量级不同**（direct 是裸 UFS，cold_buffered 掺了内核路径），裁决 P6 时请按 `mode=` 点名用哪档，
   并优先认 direct 档；`drop_caches` 需 root，shell 身份通常拿不到（只 `NOTE`，不致命）。
7. **P8 在 HyperOS 上 `logcat -s lmkd` 可能空**（tag 被裁／改名或走 kernel lmkd）。所以三路都采并写
   `P8_NOTES lmkd_tag_empty=… psi_empty=… lmk_sysfs_empty=…`；**三路全空时 `killed=0` 不足以判绿**——
   此时以"holder 正常写完 done 标记 ＋ `pidof` 全程在场 ＋ RSS 曲线不塌"为准，并在纪要里注明证据弱。
   另：12288MiB 目标在 16GB 机上是**故意压到边缘**，跑之前请把前台大应用退掉、关省电优化，否则 kill 归因不清。
8. **`/data/local/tmp` 可执行文件不做 min-sdk 强制**（`probes/gpu/build.sh` 已实测 android-35 产物可在
   Android 13/17 跑）⇒ 本包 android-33 产物在 K90 与 K40 都应可跑；K40 若要跑，注意其
   `MAX_MEM_ALLOC_SIZE` 与 `MemAvailable` 都更小，P1 会走折半路径。

---

## 7. 文件清单

```
probes/m1/
├── README.md              本文件（判据正本 ＋ 口径 ＋ 命令 ＋ 风险）
├── build_probe.sh         构建（check / android / stub / link / clean）
├── run_m1.sh              一键 driver（预检 → push → 依序跑 → 日志入 repo → SUMMARY 对预注册表）
├── P1_gpu_bw.c            GPU DRAM 读带宽（-DWRITE=1 变体＝写带宽）
├── P2_multiblock.c        多块 cl_mem 池（512MiB×N 并存 ＋ 全池复验）
├── P3_caps.c              能力机读（字符串/扩展逐项/dp4a/subgroup/fp16/队列原子图像/零拷贝/命令缓冲/map 冒烟）
├── T0_skeleton.c          空发骨架（1170 发/token × sync|batched 两体制）
├── P6_ufs_slab.c          UFS slab 随机读（O_DIRECT / fadvise 逼近冷 × 1|4 线程）
├── P8_lmk_soak.sh         LMK 30min soak（host 侧 adb 驱动，三路采样）
├── P8_rss_holder.c        P8 被测体（匿名页顶 RSS 并驻留）
├── dist/                  交叉产物 ＋ MD5SUMS.txt（构建产物，非源）
└── logs/<UTC>/            每次跑的日志（repo 内；run_m1.sh 自动建，含 README.snapshot.md 判据快照）
```

约束遵守：`.c` **单文件自含**（装载层是副本不是共享头，见 §2.1），只依赖 OpenCL 头 ＋ libc/libdl（P6 另 `-pthread`）；
**不引第三方库**；代码内无猜测性结论，阈值一律注明"正本＝本 README 预注册表"；引擎共享树
（`third_party/strata/engine`、`third_party/mesa-kgsl`）**零改动**（树内探针只读编译）。

*本包由 M1 探针包施工代理制作；跑设备由 lead 统一执行（跑前有环境闸）。*
