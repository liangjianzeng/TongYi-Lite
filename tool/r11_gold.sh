#!/bin/bash
# [tongyi R11b] q6_K/q6k 双臂金标收网（K90 空闲时一键；纪律=r9_ab_v2 同款被动取证）
# 用法: TYL_ADB_DEV=<tailscale-ip>:5555 bash tool/r11_gold.sh   # 或首参数传 adb 目标。
# 真值不落仓（推送闸门内网 IP 拦截判例，同 r9_ab_v2.py 纪律）——DEV 侧从私有区取。
set -u
D="${1:-${TYL_ADB_DEV:?需要 TYL_ADB_DEV=<ip>:5555 或首参数（真值存私有区，不落仓）}}"
B="$(cd "$(dirname "$0")/.." && pwd)/_probe/moe_probe/build-ndk"
cleanup() { timeout 30 adb -s "$D" shell "rm -f /sdcard/vk_flags.conf /storage/emulated/0/Android/data/com.tongyi.lite/files/vk_flags.conf 2>/dev/null" 2>/dev/null; }
trap cleanup EXIT
cd "$B" || { echo "build dir missing"; exit 1; }
ABS="$PWD/../../oclstub_build/opencl-stub/libopencl_stub.so"
patchelf --replace-needed "$ABS" libOpenCL.so.1 ggml/src/ggml-opencl/libggml-opencl.so 2>/dev/null
patchelf --replace-needed libopencl_stub.so libOpenCL.so.1 ggml/src/ggml-opencl/libggml-opencl.so 2>/dev/null
# 三件套全推（K30 预跑判例 2026-12-18：干净目录缺 libggml-base.so = CANNOT LINK；
# patchelf 漏跑 = libopencl_stub.so 悬挂依赖，两坑都在这行前防住）
timeout 120 adb -s "$D" push moe_probe4 ggml/src/ggml-opencl/libggml-opencl.so ggml/src/libggml-base.so /data/local/tmp/iq3moe/ || exit 1
echo "=== ROUND A: Q6K 双臂（env on）==="
timeout 900 adb -s "$D" shell "cd /data/local/tmp/iq3moe && MOE_PROBE_Q5K=1 MOE_PROBE_SKIP_I2X=1 GGML_OPENCL_MOE_GEMM_Q6K=1 LD_LIBRARY_PATH=. ./moe_probe4 > q6k_gold.log 2>&1; echo RC=\$?; tr -d '\\000' < q6k_gold.log | grep -aE 'Q6K-|R11-GEMM|R11-GEMV|R11-REFUSE|worst over' | tail -20"
echo "=== ROUND B: 默认关零扰动（无 Q6K env，全家桶应无 R11 行）==="
timeout 900 adb -s "$D" shell "cd /data/local/tmp/iq3moe && MOE_PROBE_Q5K=1 MOE_PROBE_SKIP_I2X=1 MOE_PROBE_SKIP_Q6K=1 LD_LIBRARY_PATH=. ./moe_probe4 > q6k_zero.log 2>&1; echo RC=\$?; tr -d '\\000' < q6k_zero.log | grep -ac 'GPU NMSE=0.000000'; tr -d '\\000' < q6k_zero.log | grep -ac 'R11-'"
echo "=== ROUND C: i2x UNI finite 复跑 ==="
timeout 900 adb -s "$D" shell "cd /data/local/tmp/iq3moe && MOE_PROBE_UNI=1 MOE_PROBE_Q5K=1 MOE_PROBE_I2X_ONLY=1 MOE_PROBE_I2X_GEMM_ONLY=1 GGML_OPENCL_MOE_GEMM_IQ2XS=1 LD_LIBRARY_PATH=. ./moe_probe4 > i2x_uni6.log 2>&1; echo RC=\$?; tr -d '\\000' < i2x_uni6.log | grep -a 'worst over 8' | tail -3; tr -d '\\000' < i2x_uni6.log | grep -ac 'non-finite'"
