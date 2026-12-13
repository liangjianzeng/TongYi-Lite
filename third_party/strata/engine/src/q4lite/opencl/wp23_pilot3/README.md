# engine/src/q4lite/opencl/wp23_pilot3/ — WP2.3 F1 批次三：finite97 / div255 / ple_seed_dequant 转写对拍

范围照批次一/二先例刻意小：decode 发射序批次二（k_quant_q8 / k_swiglu_mul / k_sum_z）之后的**最小自包含
kernel** 三件转写为 .cl 并双面对拍（host GB10 + K40 Adreno 650）。选批理由 / 被否候选 / .cl 全文引用 /
parity 数 / 未确认项 = `docs/WP2.3_F1批次三_20261212.md`（工作区 docs/）。glue 只服务批次三 kernel，
不接全引擎；批次一/二资产（../q4_fwht128_*.cl、../q4_{quant_q8,swiglu_mul,sum_z}_scalar.cl、../wp23_pilot*.cpp、
../CMakeLists.txt、../wp23_pilot2/）只读。

## 文件

| 文件 | 内容 |
|---|---|
| `../q4_halo_finite97_scalar.cl` | serve-loop 有限性检查标量变体（逐字镜像 q4_engine.cu:222-226；步长 97 子采样 isfinite + 同值 flag 写；oracle = isfinite 直译）——权威腿 |
| `../q4_div255_scalar.cl` | u/255 正确舍入除替代标量变体（逐字镜像 q4_moe.cu:82-88 div255 + :1257 k_div255；位技巧 + 单步 fma 残差；oracle = 真除 (float)u/255.0f）——权威腿 |
| `../q4_halo_ple_seed_dequant_scalar.cl` | PLE 热种子 Q8_0 反量化标量变体（逐字镜像 q4_engine.cu:229-240；fp16→fp32 精确解码手写位操作 = 无 cl_khr_fp16 依赖 + int8 符号扩展 + 单乘；oracle = host fp16 ldexp 构造互证）——权威腿 |
| `wp23_pilot3.cpp` | host glue（-cl-std 阶梯 + buffer + ndrange 忠实 CUDA 几何）+ parity harness（oracle 对拍 + 位级判定 + determinism + FAIL dump）+ `--probe-math` 声明面探针 + `--probe-semantics` 除法语义面探针 + `--fp16-table` fp16 解码全表验证 |
| `CMakeLists.txt` | 独立构建工程（不碰 q4lite 主判定区/D6；host + android 双档；批次一/二工程同制；oracle 全内联 → 不编 q4_moe_cpu.cpp） |

## 构建与运行

```sh
# host（本机 aarch64；ICD loader 显式指路——opencl-stub dlopen 机制，probes/gpu/build.sh 先例）
cmake -S engine/src/q4lite/opencl/wp23_pilot3 -B engine/build/wp23-pilot3/host -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build/wp23-pilot3/host -j
TONGYILITE_LIBOPENCL=/usr/lib/aarch64-linux-gnu/libOpenCL.so.1 \
  engine/build/wp23-pilot3/host/wp23_pilot3 --cl-dir engine/src/q4lite/opencl --matrix

# android（NDK r28 + arm64-v8a + android-35）
cmake -S engine/src/q4lite/opencl/wp23_pilot3 -B engine/build/wp23-pilot3/android \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build/wp23-pilot3/android -j

# 设备（K40 = adb -s <redacted-serial> USB；K90 暂停令 2026-12-12 用户裁决——不跑/零接触）
adb -s <redacted-serial> push engine/build/wp23-pilot3/android/wp23_pilot3 \
  engine/src/q4lite/opencl/q4_halo_finite97_scalar.cl engine/src/q4lite/opencl/q4_div255_scalar.cl \
  engine/src/q4lite/opencl/q4_halo_ple_seed_dequant_scalar.cl /data/local/tmp/
adb -s <redacted-serial> shell 'chmod 755 /data/local/tmp/wp23_pilot3 && /data/local/tmp/wp23_pilot3 --cl-dir /data/local/tmp --matrix'
# 设备纪律：跑完 rm 推送文件 + input keyevent 26 息屏 + ps 零残留核验（批次一/二同规）
```

harness 参数：`--cl-dir`（.cl 目录）、`--matrix`（全矩阵面：finite97 = 7 形状；div255 = 1 面 ×iters；
ple = 4 形状 + fp16 全表）、`--kernel finite97|div255|ple|all`、`--seed`（默认 20261212）、`--iters`
（div255 determinism 腿数，默认 2）、`--probe-math`（批次三 scalar 内建面声明探针 × -cl-std 阶梯）、
`--probe-semantics`（div255 rcp 常数/常数除 + 参照除型 vs host IEEE golden）、`--fp16-table`（fp16 解码
65536 位型全表 vs host ldexp oracle）。退出码 0=过判据 / 1=parity 失败 / 2=基础设施失败。

## 判据与链接面

- 主判据 = 位 Exact（div255/ple 全元素；finite97 = flag 位一致 0/1）。NaN==NaN payload-agnostic；inf
  同号同位；determinism 入 gating（同参数二次运行位一致；批次二先例）。ple 的 seed_idx < 0 槽 = 原核
  早退不写（q4_engine.cu:234-235）→ 该槽不入对拍（host 侧补路语义，登记文档 §3）。FAIL 时全分布报告
  不自造阈值（HOST_TEST_MATRIX §4.1「先基线后裁决」流程）。容差登记 = 批次三文档 §3 + §4.1 补记。
- CL 类型单源 = app `third_party/OpenCL-Headers`（审计 §4.1）；设备链接面 = app `third_party/opencl-stub`
  （审计 S26；host 档需 `TONGYILITE_LIBOPENCL` 指 ICD loader）。
- 批次三无 warp/shfl/bcast 变体（三件皆逐 work-item 标量核，无 warp 集合操作面）；scalar 腿权威。
- div255 的唯一除法 = rcp = 1.0f/255.0f（常数/常数，编译期折叠）——`--probe-semantics` 项 0 实证设备
  折叠面 vs host IEEE golden；若某面非 IEEE → rcp 改走 q4_div_ocl(1,255) 兜底（批次二除法纪律，登记
  文档 §2）。ple 的 fp16→fp32 = 精确解码（无运行时除法、无超越函数）→ 位精确可论证 + `--fp16-table`
  全表实证。