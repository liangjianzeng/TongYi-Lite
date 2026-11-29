#!/usr/bin/env bash
# g2_im_arms_only.sh — 只重跑三臂判卷腿（校准/requant 资产已就绪；判例：判卷腿
# 必须 mix trunk + manifest，标准件秒拒）。2026-11-29。
set -uo pipefail
B=/home/jianzengliang/MyWork/TongYi-Lite/TongYi-Lite/_probe/tern_probe
M=/home/jianzengliang/MyWork/TongYi-Lite/models-minicpm35b
GGUF_MIX="$M/MiniCPM-V-4_7-35B-A3B-mix_q3gud_im-les.gguf"
N_PRED=${N_PRED:-24}
BANK=${BANK:-32}
OUT=$B/g2_im_out
P0="请用两三句话解释一下什么是MoE混合专家模型，以及它为什么能在大模型里省算力。"
P1="用一句话解释什么是闭包。"
P2="3.5 公斤是多少盎司？另外帮我算 127 乘 46 等于多少，一起回答。"

mkdir -p "$OUT"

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
