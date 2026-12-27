#!/system/bin/sh
# K90 对家全库探针 r2（忠实形态；候放行后跑）
# r1 判死原因：拿 MiniCPM5-15B 普通 gguf 喂对家引擎＝DEPLOY §3 必拒载（专家必须配套 experts-htp-tiled 整包）
# r2 形态：对家 ModelScope 整包（MiniCPM-V 4.7 35B-A3B hexagon-tiled，49 件 18GiB）
#
# 主机侧（K90 放行后，按 runbook 腿2）：
#   [0] 机上现查（对家 APK 装过的包免推）：
#       adb -s <K90> shell "su 0 ls /data/data/<mobi pkg>/files/models/minicpm-v-4_7/ 2>/dev/null" \
#         或用户侧确认 APK 内下载已完成 → 存在则该目录直接用，跳过 [1]
#   [1] 推引擎+推包（主机已预下载 _probe/mobi_model_r1/，见 mobi_model_pull_r1.sh）：
#       adb -s <K90> push _probe/mobiinfer-src/build-host-r1/bin/. /data/local/tmp/mobi_full/
#       adb -s <K90> push _probe/mobi_apk_so/lib/arm64-v8a/. /data/local/tmp/mobi_full/
#       adb -s <K90> push _probe/mobi_model_r1/. /data/local/tmp/mobi_full/models/
#       （L255 防呆：bin/ 已含 libopencl_stub.so——libggml-opencl DT_NEEDED 它，缺件＝llama-bench
#        CANNOT LINK 白跑；hexagon DT_NEEDED 仅系统库，skel 走 ADSP_LIBRARY_PATH=apk_so 推送件）
#   [2] adb -s <K90> shell sh /data/local/tmp/mobi_full/k90_mobi_full_r1.sh
set -x
cd /data/local/tmp/mobi_full || exit 9
chmod 755 llama-bench llama-cli 2>/dev/null
export ADSP_LIBRARY_PATH="/data/local/tmp/mobi_full;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
export LD_LIBRARY_PATH=/data/local/tmp/mobi_full

MD=/data/local/tmp/mobi_full/models
MODEL=$MD/${P_MODEL_GGUF:-minicpm5-15b-hexagon.gguf}  # [L272] 靶正＝15B 档（对家官方 11.79-11.85/我方 11.8 锚同靶）；USB 到货后 P_MODEL_GGUF 指真名
[ -f "$MODEL" ] || { echo "NO_MODEL_PACK：先跑主机侧 push（见脚本头注）"; exit 8; }
[ -f "$MD/experts-htp-tiled/manifest.json" ] || { echo "NO_EXPERTS_MANIFEST：整包不齐=对家必拒载"; exit 8; }
N_LAYER_BIN=$(ls "$MD/experts-htp-tiled"/layer_*.bin 2>/dev/null | wc -l)  # 35B=40；15B 档 tile 数候包实测不预判
echo "== pack 自检: experts bins=$N_LAYER_BIN (期望40) dspark=$([ -f "$MD/dspark-MiniCPM-V-4_7-q8_0.gguf" ] && echo Y || echo N)"

# skel 实查：代码 auto-detect 锁 v79，K90 系统 skel 最高 v75（r1 定性）＝arch 覆盖是命门
echo "== skel 库存: $(ls /vendor/lib/rfsa/adsp/ /data/local/tmp/mobi_full/ 2>/dev/null | grep -o 'libggml-htp-v[0-9]*' | sort -u | tr '\n' ' ')"
for A in 79 75 73; do
  export GGML_HEXAGON_ARCH=$A
  ./llama-bench -m "$MODEL" -ngl 99 -n 0 -o jsonl 2>&1 | grep -qE "hexagon|Hexagon" && { echo "== ARCH=$A hexagon 现身"; break; }
  echo "== ARCH=$A 无 hexagon 行，降档重试"
done

echo "== P2 主跑：pg512/ng128×3（对家默认 MoE slots；专家流式=UFS 带宽敏感，跑前 cat /proc/pressure/memory）"
cat /proc/pressure/memory | head -1
./llama-bench -m "$MODEL" -ngl 99 -p 512 -n 128 -r 3 -o jsonl 2>&1 | tee /data/local/tmp/mobi_full/bench_mobi_full.jsonl
echo "== A/B：BASELESS_PREFETCH 关（对家真钮，见 mobi_env_knobs.txt；臆造钮 GGML_HEXAGON/MOBIFORCE_* 已删）"
LLAMA_MOE_BASELESS_PREFETCH=0 ./llama-bench -m "$MODEL" -ngl 99 -p 512 -n 128 -r 2 -o jsonl 2>&1 | tee /data/local/tmp/mobi_full/bench_mobi_noprefetch.jsonl
echo "DONE mobi_full r2"
