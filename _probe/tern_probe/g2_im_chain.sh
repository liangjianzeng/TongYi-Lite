#!/usr/bin/env bash
# g2_im_chain.sh — WP-A 判卷链（2026-11-29）：P1 质量钥匙的校准→资产→三臂判卷全链。
# 对应 docs/超大MoE质量性能平衡_090主线后的规划调整_2026-11-06.md §3 枪序 P1。
#
# 链路：host CPU 构建 llama-imatrix → 35B 校准（512 chunks×512 tok，分专家统计，
#       上游 MUL_MAT_ID 原生分桶）→ requant_experts --imatrix 出 q2_K+im 专家资产
#       → minicpm_e2e 三臂 fresh（orig/noise/q2_K_im）×3 prompt → kl_judge 判卷。
#
# 预注册门（不许放水，与 11-04 案同门）：
#   q2_K+im 三 prompt 的 KL_prediverge_med ≤ 0.021（AtomicChat 锚点 0.014×1.5）
#   且生成文本无崩坏（无复读/答非所问——stdout 并排落盘供人工复看）。
#   注：本机 CPU 管线 ubatch 扰动位精确（11-04 实测 KL=0），工具的 noise×1.5
#   自动门会失真，故门线用锚点常量，noise 臂仅作对照记录。
#
# 用法: nohup bash g2_im_chain.sh > g2_im_chain.log 2>&1 &
set -uo pipefail
B=/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite/_probe/tern_probe
M=/home/jianzengliang/MyWork/TongYi-Lite/models-minicpm35b
LLAMA=/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite/third_party/llama.cpp
GGUF_MIX="$M/MiniCPM-V-4_7-35B-A3B-mix_q3gud_im-les.gguf"
GGUF="$M/MiniCPM-V-4_7-35B-A3B-standard_q3k.gguf"   # merge_standard_experts.py 产物（上游工具链可直读）
IMX="$M/imatrix_experts.gguf"
N_PRED=${N_PRED:-24}
BANK=${BANK:-32}
OUT=$B/g2_im_out
mkdir -p "$OUT"

# 单实例锁：同锁存在（进程仍活）即拒绝第二实例——本日判例：pkill 自杀式清场
# 半途而废时两个实例共享 calib/chain 日志互踩（12:43-12:49 现场）。
LOCK=/tmp/g2_im_chain.lock
if [ -e "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
  echo "另一实例在跑（pid $(cat "$LOCK")），拒绝重复启动"; exit 3
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

step() { echo; echo "=== [$(date '+%F %T')] $1 ==="; }

# ---- 1) host CPU 构建 llama-imatrix（独立 build 目录，零碰 tern_probe/build）----
if [ ! -x "$B/build-imatrix/bin/llama-imatrix" ]; then
  step "1/5 构建 llama-imatrix（host CPU，Release）"
  cmake -S "$LLAMA" -B "$B/build-imatrix" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENCL=OFF -DGGML_VULKAN=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF > "$B/g2_im_cmake.log" 2>&1
  # 注：fork 的 libllama.so 引用 fork 私有 OpenCL 符号（ggml_cl_moe_q3k_*），纯 CPU
  # 构建链不开 OPENCL 即缺符号——imatrix 只用 CPU 路，--allow-shlib-undefined 放行
  # （2026-11-29 首跑判例，g2_im_cmake.log: undefined reference to ggml_cl_moe_q3k_stage_pack_async）。
  cmake --build "$B/build-imatrix" --target llama-imatrix -j10 >> "$B/g2_im_cmake.log" 2>&1 \
    || { echo "✗ llama-imatrix 构建失败（$B/g2_im_cmake.log）"; exit 1; }
  echo "  构建完成"
else
  step "1/5 llama-imatrix 已在，跳过构建"
fi

# ---- 2) 标准全量 GGUF（trunk+专家合并）——上游 llama-imatrix 需要 ffn_*_exps 标准张量
if [ ! -s "$GGUF" ]; then
  step "2/5 merge_standard_experts.py：trunk + manifest 专家 bins → 标准全量 GGUF（~15GB，一次烧录长期复用）"
  python3 "$B/merge_standard_experts.py" "$GGUF_MIX" "$M/experts" "$GGUF" > "$B/g2_im_merge.log" 2>&1 \
    || { echo "✗ 合并失败（$B/g2_im_merge.log 尾部：）"; tail -5 "$B/g2_im_merge.log"; exit 1; }
fi
ls -la "$GGUF"

# ---- 2b) 校准：分专家 imatrix（上游 MUL_MAT_ID 原生分桶收集）----
if [ ! -s "$IMX" ]; then
  step "2b/5 llama-imatrix 校准（512 chunks × 512 tok，中文技术语料，避开判卷 prompt 主题）"
  "$B/build-imatrix/bin/llama-imatrix" -m "$GGUF" -f "$B/imatrix_calib_zh.txt" \
    -c 512 -b 512 --chunks 512 -o "$IMX" > "$B/g2_im_calib.log" 2>&1 \
    || { echo "✗ 校准失败（$B/g2_im_calib.log 尾部：）"; tail -5 "$B/g2_im_calib.log"; exit 1; }
fi
ls -la "$IMX"
grep -c "has partial data" "$B/g2_im_calib.log" 2>/dev/null | sed 's/^/  零路由桶告警条数: /'

# ---- 3) q2_K + 分专家 imatrix 专家资产 ----
step "3/5 requant q2_K + 分专家 imatrix（--verify NMSE 应显著低于裸版 0.107）"
"$B/build/requant_experts" --experts "$M/experts" --out "$M/experts-q2_K_im" \
  --type q2_K --imatrix "$IMX" --verify 2>&1 | tee "$B/g2_im_requant.log" | tail -3
python3 "$B/build_manifest_arm.py" "$M/experts" "$M/experts-q2_K_im" >> "$B/g2_im_requant.log" 2>&1 \
  || { echo "✗ manifest 重建失败"; exit 1; }
echo "  manifest 重建完成"

# ---- 4) 三臂 fresh ×3 prompt（orig / noise / q2_K_im）----
step "4/5 三臂判卷腿（minicpm_e2e，ngl=0 纯 CPU）"
# 判卷腿用 mix trunk + manifest（fork slot 运行时合同，判例 2026-11-29：喂标准件
# 秒拒 wrong number of tensors expected 733 got 613——manifest 模式的模型张量账
# 只认 trunk 613，专家走 manifest bins 不走文件）。标准件只喂上游 llama-imatrix。
cmake --build "$B/build" --target minicpm_e2e -j8 >> "$B/g2_im_requant.log" 2>&1 \
  || { echo "✗ minicpm_e2e 构建失败"; exit 1; }
P0="请用两三句话解释一下什么是MoE混合专家模型，以及它为什么能在大模型里省算力。"
P1="用一句话解释什么是闭包。"
P2="3.5 公斤是多少盎司？另外帮我算 127 乘 46 等于多少，一起回答。"
run_leg() { # run_leg <tag> <experts_dir> [env...]
  local tag=$1 dir=$2; shift 2
  echo "--- leg $tag（$(date '+%T')）"
  env "$@" GGML_E2E_PROMPT="$PROMPT" \
    E2E_LOGITDUMP=1 E2E_LOGITDUMP_PATH="$OUT/logits_$tag.bin" \
    "$B/build/minicpm_e2e" "$GGUF_MIX" "$dir/manifest.json" 0 "$N_PRED" "$BANK" \
    > "$OUT/stdout_$tag.log" 2> "$OUT/stderr_$tag.log"
  echo "    rc=$? $(grep -o 'tok_s=[0-9.]*' "$OUT/stdout_$tag.log" | tail -1)"
}
for pi in 0 1 2; do
  case $pi in 0) PROMPT="$P0";; 1) PROMPT="$P1";; 2) PROMPT="$P2";; esac
  run_leg "p$pi-orig"    "$M/experts"
  run_leg "p$pi-noise"   "$M/experts" GGML_E2E_UBATCH=16
  run_leg "p$pi-q2_K_im" "$M/experts-q2_K_im"
done

# ---- 5) 判卷：预注册门 KL_prediverge_med ≤ 0.021 + 文本并排供人工复看 ----
step "5/5 判卷（预注册门 0.021 = AtomicChat 锚点 0.014×1.5；noise 臂仅对照）"
PASS_N=0; TOTAL=0
for pi in 0 1 2; do
  python3 "$B/kl_judge.py" "$OUT/logits_p$pi-orig.bin" "$OUT/logits_p$pi-q2_K_im.bin" \
    --label "p$pi Q2K+im" --noise "$OUT/logits_p$pi-noise.bin" | tee -a "$OUT/judge_summary.txt"
  PRE=$(python3 "$B/kl_judge.py" "$OUT/logits_p$pi-orig.bin" "$OUT/logits_p$pi-q2_K_im.bin" 2>/dev/null \
        | grep -o 'KL_prediverge_med=[0-9.]*' | cut -d= -f2)
  TOTAL=$((TOTAL+1))
  [ -n "$PRE" ] && python3 -c "import sys; sys.exit(0 if float('$PRE') <= 0.021 else 1)" \
    && { echo "  p$pi: pre_med=$PRE ≤ 0.021 ✓"; PASS_N=$((PASS_N+1)); } \
    || echo "  p$pi: pre_med=${PRE:-NA} > 0.021 ✗"
done
echo; echo "=== 文本并排（崩坏人工复看）==="
for pi in 0 1 2; do
  echo "--- p$pi orig:";    tail -3 "$OUT/stdout_p$pi-orig.log"
  echo "--- p$pi q2_K+im:"; tail -3 "$OUT/stdout_p$pi-q2_K_im.log"
done
echo; echo "=== VERDICT: $PASS_N/$TOTAL 过预注册门（≥2/3 且无文本崩坏 = G2IM_PASS，转 P2 立项评审）==="
echo "done [$(date '+%F %T')]"
