#!/bin/bash
# tool/k90_precheck.sh — K90 腿前机检五件套（L319 原版遗失，2026-12-29 按 L319/L321/L325 判例重建）
# 五件套：①在架 ②存储权限＋Uid mode ③屏幕/stayon ④内存阶梯 ⑤模型尺寸＋前台/对家驻留
# 用法：tool/k90_precheck.sh <adb-target>     退出 0＝全绿可开工；2＝有红项禁开工
# 判例锚：L319 首战抓三红（权限 ignore / avail 6GB / LCO 失踪）；L321 枪三检并轨；
#         L325 每次 install 后必重跑（install -r 重置运行态权限）。
# 环境：ADB 可被 env ADB 覆盖（默认 PATH 里的 adb）；Git Bash 下设备路径全部包在
#       复合命令串内（避免 MSYS 对 /storage 前缀参数的路径转换）。
set -uo pipefail
K90="${1:?need adb target}"
ADB="${ADB:-adb}"
APK=com.dgxspark.tongyilite
MDIR=/storage/emulated/0/TongYiLite
IQ3_SIZE_EXPECT=6847722784
LCO_SIZE_EXPECT=6819614720
RED=0
ok()   { echo "  GREEN  $*"; }
warn() { echo "  YELLOW $*"; }
red()  { echo "  RED    $*"; RED=1; }

echo "== k90_precheck 五件套 @ $K90 =="

# ① 在架
st=$("$ADB" -s "$K90" get-state 2>/dev/null | tr -d '\r')
if [ "$st" = "device" ]; then ok "在架（state=device）"; else
  red "不在架/离线（state=${st:-none}）"
  echo "== precheck RED → 禁开工"; exit 2
fi

# ② 存储权限＋Uid mode（L319 红案：MIUI 收权限 ignore；L325：install -r 后必重验）
perm_mgr=$("$ADB" -s "$K90" shell "appops get $APK MANAGE_EXTERNAL_STORAGE" 2>/dev/null | tr -d '\r')
perm_ext=$("$ADB" -s "$K90" shell "appops get $APK READ_EXTERNAL_STORAGE" 2>/dev/null | tr -d '\r')
echo "  appops MANAGE_EXTERNAL_STORAGE: ${perm_mgr:-<空>}"
echo "  appops READ_EXTERNAL_STORAGE:   ${perm_ext:-<空>}"
if echo "$perm_mgr$perm_ext" | grep -qi 'allow'; then
  ok "存储权限至少一路 allow"
else
  red "存储权限红（两路皆非 allow＝L319 ignore 案；MIUI 可能已收——UI 重新『始终允许』）"
fi
mode=$("$ADB" -s "$K90" shell "ls -ld $MDIR $MDIR/models" 2>/dev/null | tr -d '\r')
echo "  Uid mode: $mode"
echo "$mode" | grep -q 'u0_a' || warn "目录属主非 app uid 系（异常形态，人工核对）"

# ③ 屏幕/stayon（运行期由 wrapper/脚本置 stayon=1；此处报状态，不判红）
wf=$("$ADB" -s "$K90" shell "dumpsys power | grep -m1 'mWakefulness='" 2>/dev/null | tr -d '\r')
stayon=$("$ADB" -s "$K90" shell "settings get global stay_on_while_plugged_in" 2>/dev/null | tr -d '\r')
echo "  屏幕: ${wf:-<未知>}   stayon=$stayon"
[ "$stayon" = "0" ] && warn "stayon=0（跑前脚本/wrapper 会置 1；腿间静默期属正常）"

# ④ 内存阶梯（判例锚 L308/L309：整数门 ≥9GB；L204/206/208 先例 8.49-9.64）
mem_kb=$("$ADB" -s "$K90" shell "grep MemAvailable /proc/meminfo" 2>/dev/null | tr -d '\r' | grep -o '[0-9]*')
mem_kb=${mem_kb:-0}
mem_gb=$((mem_kb / 1048576))
echo "  MemAvailable: ${mem_kb} kB = ${mem_gb} GB（整数门 ≥9）"
if [ "$mem_gb" -ge 9 ]; then ok "内存阶梯过（${mem_gb} GB）"; else
  red "内存阶梯红（${mem_gb} GB < 9）——清微信/QQ 复活进程后重测（回收滞后 ~+0.1-0.2GB/轮）"
fi

# ⑤ 模型尺寸＋前台/对家驻留
sz_iq3=$("$ADB" -s "$K90" shell "stat -c %s $MDIR/models/MiniCPM5-15B-A2.5B-IQ3_XXS.gguf 2>/dev/null" | tr -d '\r')
if [ "$sz_iq3" = "$IQ3_SIZE_EXPECT" ]; then ok "IQ3_XXS 尺寸对（$sz_iq3 B）"; else
  red "IQ3_XXS 尺寸红（实=$sz_iq3 期望=$IQ3_SIZE_EXPECT；缺件/截断＝空枪源）"
fi
if [ "${SKIP_LCO_CHECK:-0}" = "1" ]; then
  warn "LCO 尺寸检查按 SKIP_LCO_CHECK=1 跳过"
else
  sz_lco=$("$ADB" -s "$K90" shell "stat -c %s $MDIR/models/minicpm5-15b-a2.5b-q3gud-std.gguf 2>/dev/null" | tr -d '\r')
  if [ "$sz_lco" = "$LCO_SIZE_EXPECT" ]; then ok "LCO 尺寸对（$sz_lco B，sha 1c1092d0 重打包件已验；原包备份 .eaf2ebe8.orig）"; else
    red "LCO 尺寸红（实=$sz_lco 期望=$LCO_SIZE_EXPECT；L319 失踪案同款——app 模型管理清理嫌疑）"
  fi
fi
top=$("$ADB" -s "$K90" shell "ps -eo pid,user,rss,cmd --sort=-rss 2>/dev/null | head -6" | tr -d '\r')
echo "  前台/驻留 top RSS:"; echo "$top" | sed 's/^/    /'
if echo "$top" | grep -qE 'com\.tencent\.(mm|mobileqq)'; then
  warn "微信/QQ 驻留中（复活惯例——跑前 wrapper 会 force-stop；MemAvailable 若紧再杀一轮）"
fi

echo
if [ "$RED" = "1" ]; then echo "== precheck RED → 禁开工"; exit 2; else echo "== precheck 全绿"; exit 0; fi
