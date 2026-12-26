#!/system/bin/sh
# K90 对家全库探针（候用户放行后跑；≤15min 腿）
# 目的：对家全源码编译版 llama-bench 直跑 = 25.3 t/s 声明在我方环境的独立复核（P5 对拆靶）
# 主机侧推送（K90 放行后执行）：
#   adb -s <redacted-serial> shell mkdir -p /data/local/tmp/mobi_full
#   adb -s <redacted-serial> push _probe/mobiinfer-src/build-host-r1/bin/. /data/local/tmp/mobi_full/
#   adb -s <redacted-serial> push _probe/mobi_apk_so/lib/arm64-v8a/. /data/local/tmp/mobi_full/
#   adb -s <redacted-serial> shell sh /data/local/tmp/mobi_full/k90_mobi_full_r1.sh
# 模型：K90 上应已有 /data/local/tmp/models/MiniCPM5-15B gguf（若无，需先推）
set -x
cd /data/local/tmp/mobi_full || exit 9
chmod 755 llama-bench llama-cli 2>/dev/null
export ADSP_LIBRARY_PATH="/data/local/tmp/mobi_full;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
export LD_LIBRARY_PATH=/data/local/tmp/mobi_full
# 对家环境钮（mobi_env_knobs.txt 提取项，全开 MoE DSP 路）
export MOBIFORCE_HEXAGON=1
export GGML_HEXAGON=1
MODEL=$(ls /data/local/tmp/models/*15B*.gguf /data/local/tmp/models/*minicpm5*.gguf 2>/dev/null | head -1)
[ -z "$MODEL" ] && { echo "NO_MODEL_ON_DEVICE"; exit 8; }
echo "== model: $MODEL"
echo "== skel 枚举:"
ls -la /data/local/tmp/mobi_full/libggml-htp-v*.so 2>/dev/null
echo "== 后端自检:"
./llama-bench -m "$MODEL" -ngl 99 -n 0 -o jsonl 2>&1 | head -2
echo "== P2 探针主跑：pg 512 / ng 128 三轮（对家默认 MoE slots）"
./llama-bench -m "$MODEL" -ngl 99 -p 512 -n 128 -r 3 -o jsonl 2>&1 | tee /data/local/tmp/mobi_full/bench_mobi_full.jsonl
echo "== A/B：MoE slots 关（若支持钮）"
MOBI_MOE_SLOTS=0 ./llama-bench -m "$MODEL" -ngl 99 -p 512 -n 128 -r 2 -o jsonl 2>&1 | tee /data/local/tmp/mobi_full/bench_mobi_noslot.jsonl
echo "DONE mobi_full r1"
