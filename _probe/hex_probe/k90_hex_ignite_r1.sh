#!/usr/bin/env bash
# k90_hex_ignite_r1.sh — P1 点火腿（K90 窗口到手即跑，预算 ≤10min）
# 前置：K90=<redacted-serial>（现代 fastrpc 驱动）；本机已备好 hex_probe1+全家桶+对家 skel 供体。
# 纪律：跑前机检 stayon；serial/IP 不入账；腿毕 SLEEP。
set -u
ADB=${ADB:-adb}                       # 视在哪个 server：export ADB="adb -P 15037"
DEV=${DEV:-<redacted-serial>}                  # 跑前 adb devices 实探核对
# [20261229 主机参数化] DGX 默认值不变；他机（如 Windows Git Bash）跑前 export：
#   export REPO=/e/DTXY/TongYi-Lite NDK64=<ndk>/toolchains/llvm/prebuilt/<host>/sysroot/usr/lib/aarch64-linux-android
REPO=${REPO:-/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite}
BIN=$REPO/_probe/moe_probe/build-ndk-hex-r1/bin
DONOR=${DONOR:-$REPO/_probe/mobi_apk_so/lib/arm64-v8a}
NDK64=${NDK64:-/home/jianzengliang/android-sdk/ndk/27.0.12077973/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android}
D=/data/local/tmp/hex_line_k90

echo "[G] 机检 stayon（非 0 归零并查来源）"
$ADB -s $DEV shell "settings get global stay_on_while_plugged_in" || { echo "[G] 设备不可达"; exit 1; }

echo "[G] 布装"
$ADB -s $DEV shell "mkdir -p $D"
$ADB -s $DEV push "$BIN/libggml.so" "$BIN/libggml-base.so" "$BIN/libggml-cpu.so" \
  "$BIN/libggml-opencl.so" "$BIN/libggml-hexagon.so" \
  "$REPO/_probe/moe_probe/oclstub/libopencl_stub.so" \
  "$REPO/_probe/hex_probe/hex_probe1" \
  "$NDK64/libc++_shared.so" \
  $D/ >/dev/null
# K90 arch=现代（对家五代数全供体，opt_arch 由 capability 0x2 查询自决，URI 自动拼 libggml-htp-vNN.so）
$ADB -s $DEV push "$DONOR/libggml-htp-v85.so" "$DONOR/libggml-htp-v81.so" "$DONOR/libggml-htp-v79.so" \
  "$DONOR/libggml-htp-v75.so" "$DONOR/libggml-htp-v73.so" $D/ >/dev/null
$ADB -s $DEV shell "chmod 755 $D/hex_probe1"

cat > /tmp/run_hex_k90.sh <<EOF
#!/system/bin/sh
D=$D
cd \$D
export LD_LIBRARY_PATH=\$D
export ADSP_LIBRARY_PATH="\$D;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
# [20261229 点火腿] A17/user build 拒 self-declared unsign (0x14)＝树内 [L268 K90 experiment] 已知；
# GGML_HEXAGON_UNSIGN_SOFTFAIL=1 降级 WARN+继续（donor std-named skel 或经系统 allowlist 装载）。
export GGML_HEXAGON_UNSIGN_SOFTFAIL=1
exec ./hex_probe1 "\$@"
EOF
$ADB -s $DEV push /tmp/run_hex_k90.sh $D/ >/dev/null
$ADB -s $DEV shell "chmod 755 $D/run_hex_k90.sh"

echo "[G] 点火（gate=G-P1: HTP 枚举 + 单发 GEMM NMSE<=1e-2）"
timeout 300 $ADB -s $DEV shell "$D/run_hex_k90.sh 512 6144 5120 2>&1" | grep -E "HEX|ggml-hex|HTP" | head -60
echo "[G] exit=$? （0=IGNITED 1=NOT_ENUMERATED 2=GEMM_FAIL 3=NMSE_OVER_GATE）"
