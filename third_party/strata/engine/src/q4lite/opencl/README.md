# engine/src/q4lite/opencl/ — WP2.3 F1 试点：第一个真 OpenCL kernel

范围刻意小：F1 专家族 decode 路径的 **fwht128**（FWHT-128 激活旋转，decode 流水线第一级，
q4_moe.cu:1230-1238 / 发射点 :1358）转写为 .cl 并真机对拍（CPU oracle = q4_moe_cpu.cpp:213-226）。
选点理由 / 三变体全文 / parity 数 / 设备证据 / 未确认项 = `docs/WP2.3_F1试点_20261212.md`
（工作区 docs/）。glue 只服务试点 kernel，不接全引擎。

## 文件

| 文件 | 内容 |
|---|---|
| `q4_fwht128_scalar.cl` | FWHT-128 可移植标量变体（一 work-item 一 128 块；OpenCL 1.2 核心，无扩展依赖；逐字镜像 CPU 循环 q4_moe_cpu.cpp:217-223）——权威腿 |
| `q4_fwht128_shfl.cl` | FWHT-128 warp 结构忠实转写（wg=128 = 4 块 × 32 lane；sub_group_shuffle_xor；两处有意差异见文件头注） |
| `q4_fwht128_bcast.cl` | 同几何 broadcast 变体（sub_group_broadcast 替代 shuffle；K40 动因 = shuffle 系无声明路径而 broadcast 可声明，WP2.3 文档 §5.3） |
| `wp23_pilot.cpp` | host glue（build 阶梯 4 pragma × 3 -cl-std + buffer + ndrange）+ parity harness（CPU oracle 对拍 + 位级判定 + determinism + 跨变体对照 + FAIL 分布报告）+ 诊断面（--probe-shuffle / --diag-bcast） |
| `CMakeLists.txt` | 独立构建工程（不碰 q4lite 主判定区/D6；host + android 双档） |

## 构建与运行

```sh
# host（本机 aarch64；ICD loader 显式指路——opencl-stub dlopen 机制，probes/gpu/build.sh 先例）
cmake -S engine/src/q4lite/opencl -B engine/build/wp23-pilot/host -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build/wp23-pilot/host -j
TONGYILITE_LIBOPENCL=/usr/lib/aarch64-linux-gnu/libOpenCL.so.1 \
  engine/build/wp23-pilot/host/wp23_pilot --cl-dir engine/src/q4lite/opencl

# android（NDK r28 + arm64-v8a + android-35，照 probes/gpu/build.sh android 档）
cmake -S engine/src/q4lite/opencl -B engine/build/wp23-pilot/android \
  -DCMAKE_TOOLCHAIN_FILE=$NDK_R28/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build/wp23-pilot/android -j

# 设备（K40 = adb -s <redacted-serial> USB；K90 = <redacted-tailscale>:5555 WiFi——通道恢复后用；
#  跑完息屏 input keyevent 26 + 零残留 rm 推送文件 + ps 核验）
adb -s <redacted-serial> push engine/build/wp23-pilot/android/wp23_pilot \
  engine/src/q4lite/opencl/q4_fwht128_scalar.cl engine/src/q4lite/opencl/q4_fwht128_shfl.cl \
  engine/src/q4lite/opencl/q4_fwht128_bcast.cl /data/local/tmp/
adb -s <redacted-serial> shell 'chmod 755 /data/local/tmp/wp23_pilot && /data/local/tmp/wp23_pilot --cl-dir /data/local/tmp'
```

harness 参数：`--cl-dir`（.cl 目录）、`--m/--k`（形状，默认 8×2048 = decode 实形）、
`--seed`、`--iters`、`--only-scalar/--only-shfl/--only-bcast`、`--probe-shuffle`（subgroup
内建函数 × 扩展 pragma 声明面矩阵）、`--diag-bcast`（broadcast 分层诊断：标记完整性/sg 宽/
runtime-src vs 恒 src/共存排除）。退出码 0=过判据 / 1=parity 失败 / 2=基础设施失败。

## 判据与链接面

- 主判据 = 位 Exact（操作序列等价：每元素每 stage 恰一次 fp32 add/sub + 末乘 kNorm128；
  无 fma/重排/超越函数）；NaN==NaN payload-agnostic（HOST_TEST_MATRIX.md §4.1 先例同规）；
  FAIL 时输出分布报告（行清单/占比/ULP/rel/前 3 失配位型）但**不自造阈值**（§4.1 流程先例）。
  容差登记 = docs/WP2.3_F1试点_20261212.md §3 + HOST_TEST_MATRIX §4.1 agent-14 补记。
- CL 类型单源 = app `third_party/OpenCL-Headers`（审计 §4.1）；设备链接面 = app
  `third_party/opencl-stub`（审计 S26「直接复用」；host 档需 `TONGYILITE_LIBOPENCL` 指
  ICD loader——stub 默认路径表无带版本号 loader 名，opencl_stub.c:78 实测）。
- shfl/bcast 变体在驱动 subgroup 面缺失时 build 失败 = 如实报告跳过（不判 FAIL；scalar 腿
  仍权威）。实测：host NVIDIA GB10 扩展表无 subgroup 项；K40 Adreno 650 shuffle 系任何
  pragma 下无声明路径、broadcast runtime-src 错编译恒回 0（恒 src 正确）——WP2.3 文档 §5.3。

## 实测结果快照（2026-12-12）

- host（GB10，OpenCL 3.0 CUDA 13.0.100）：scalar 12 腿全位 Exact（4 形状 ×2 iter + 4 seeds）；
  shfl/bcast 如实报不可用。
- K40（Adreno 650，OpenCL 2.0，serial <redacted-serial>）：scalar 7 组全位 Exact；shfl 不可编译
  （12 组合）；bcast 可编译但 runtime broadcast 错编译 → 对拍 FAIL（机制取证完整）。
- K90：三通道断（通道事件）→ 补跑清单 = WP2.3 文档 §6。
- 证据日志 = engine/build/wp23-pilot/*.log。