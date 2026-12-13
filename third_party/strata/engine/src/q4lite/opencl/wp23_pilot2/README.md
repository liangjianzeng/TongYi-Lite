# engine/src/q4lite/opencl/wp23_pilot2/ — WP2.3 F1 批次二：quant_q8 / swiglu_mul / sum_z 转写对拍

范围照批次一试点先例刻意小：F1 专家族 decode 路径 k_fwht128（批次一）之后的**最小自包含 kernel**
三件转写为 .cl 并双面对拍（host GB10 + K40 Adreno 650）。选批理由 / 被否候选 / .cl 全文引用 /
parity 数 / 未确认项 = `docs/WP2.3_F1批次二_20261212.md`（工作区 docs/）。glue 只服务批次二
kernel，不接全引擎；批次一资产（../q4_fwht128_*.cl、../wp23_pilot.cpp、../CMakeLists.txt）只读。

## 文件

| 文件 | 内容 |
|---|---|
| `../q4_quant_q8_scalar.cl` | Q8_1 量化标量变体（一 work-item 一 128 块；runtime fwht 旗标 = template<bool FWHT> 两实例化；逐字镜像 cpu::quant_q8 q4_moe_cpu.cpp:195-211 + fwht 腿前置 cpu::fwht128 :213-226）——权威腿 |
| `../q4_swiglu_mul_scalar.cl` | 逐元素 SwiGLU 标量变体（q4_expf/q4_silu/q4_swiglu 逐字转写 q4_codec.hpp:44-74；fmaf→fma / floorf→floor / union→as_float 映射见文件头注） |
| `../q4_sum_z_scalar.cl` | z-split 固定序归约标量变体（逐字镜像 q4_moe.cu:1913-1920；无既有 CPU 体 → harness 内联参照，文档 §3 注） |
| `wp23_pilot2.cpp` | host glue（-cl-std 阶梯 + buffer + ndrange 忠实 CUDA 几何）+ parity harness（oracle 对拍 + 位级判定 + determinism + quant UB 边面分布报告 + FAIL dump）+ `--probe-math` 声明面探针 |
| `CMakeLists.txt` | 独立构建工程（不碰 q4lite 主判定区/D6；host + android 双档；批次一工程同制） |

## 构建与运行

```sh
# host（本机 aarch64；ICD loader 显式指路——opencl-stub dlopen 机制，probes/gpu/build.sh 先例）
cmake -S engine/src/q4lite/opencl/wp23_pilot2 -B engine/build/wp23-pilot2/host -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build/wp23-pilot2/host -j
TONGYILITE_LIBOPENCL=/usr/lib/aarch64-linux-gnu/libOpenCL.so.1 \
  engine/build/wp23-pilot2/host/wp23_pilot2 --cl-dir engine/src/q4lite/opencl --matrix

# android（NDK r28 + arm64-v8a + android-35）
cmake -S engine/src/q4lite/opencl/wp23_pilot2 -B engine/build/wp23-pilot2/android \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build/wp23-pilot2/android -j

# 设备（K40 = adb -s <redacted-serial> USB；K90 暂停令 2026-12-12 用户裁决——不跑）
adb -s <redacted-serial> push engine/build/wp23-pilot2/android/wp23_pilot2 \
  engine/src/q4lite/opencl/q4_quant_q8_scalar.cl engine/src/q4lite/opencl/q4_swiglu_mul_scalar.cl \
  engine/src/q4lite/opencl/q4_sum_z_scalar.cl /data/local/tmp/
adb -s <redacted-serial> shell 'chmod 755 /data/local/tmp/wp23_pilot2 && /data/local/tmp/wp23_pilot2 --cl-dir /data/local/tmp --matrix'
# 设备纪律：跑完 rm 推送文件 + input keyevent 26 息屏 + ps 零残留核验（批次一同规）
```

harness 参数：`--cl-dir`（.cl 目录）、`--matrix`（全矩阵面：quant/swiglu = 4 形状 ×2 iter +
4 seeds = 12 腿/kernel × fwht 两腿；sumz = 5 形状 + 4 seeds）、`--m/--k/--seed/--iters`
（单形状模式，默认 8×2048 ×1）、`--kernel quant|swiglu|sumz|all`、`--fwht 0|1|both`（quant 腿）、
`--probe-math`（批次二 scalar 内建面声明探针：fmax/fabs/nearbyint/fmin/floor/fma/as_float/as_uint/
min/max(int)/(int) 转换/struct 面 × -cl-std 阶梯）。退出码 0=过判据 / 1=parity 失败 / 2=基础设施失败。

## 判据与链接面

- 主判据 = 位 Exact（swiglu/sumz 全行类；quant 门控面 = 非 NaN/±inf 注入行）。quant 行类 6
  = float→int 转换 UB 边面（C++/OpenCL C 双侧未定义）→ 分布如实报告不入 gating（试点
  「不可用如实报不判 FAIL」同构纪律，非自造阈值）。NaN==NaN payload-agnostic；inf 同号同位；
  determinism 入 gating（严于试点代码面，与试点判据文本一致）。FAIL 时全分布报告不自造阈值
  （HOST_TEST_MATRIX §4.1「先基线后裁决」流程）。容差登记 = 批次二文档 §3 + §4.1 补记。
- CL 类型单源 = app `third_party/OpenCL-Headers`（审计 §4.1）；设备链接面 = app
  `third_party/opencl-stub`（审计 S26；host 档需 `TONGYILITE_LIBOPENCL` 指 ICD loader）。
- 批次二无 warp/shfl/bcast 变体：K40 shuffle 系无声明路径 + bcast runtime-src 错编译（批次一
  §5.3 实测）、host NVIDIA 扩展表无 subgroup 项（批次一 §4）——两设备面均不可编译，记理由跳过
  （任务书「变体可选」面）；scalar 腿权威。