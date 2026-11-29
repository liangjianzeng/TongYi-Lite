#!/bin/bash
# G1 App 回归闸 v2（2026-11-29，测量通道版）—— GPU发射税减税专项 §3-G1 的落地件。
# v1（g1_app_gate.sh，uiautomator 选择子 TODO(device) 死路）就此废弃，留档勿用。
#
# 业主口径：只测不回退。本脚本把 GPU / CPU 两腿整轮墙钟（send_ms）写进 G1RESULT
# jsonl，不改任何产品配置、不做 PASS/FAIL 裁决；「GPU 须快过 CPU」的裁决属人工/专项。
#
# v2 变化：改走 measure_cmd.json 免点击测量口（lib/services/measure_cmd.dart，
# 仅 debug 包起表），用新增的 backend 覆盖字段由 App 侧强制卸载重载生效
# （loadModel 同模型短路会绕过切后端）。gpu 腿发 backend="gpu"（=auto，产品默认
# GPU 路）；cpu 腿发 backend="cpu"。
#
# 已知副作用（测量机可接受）：带 backend 的腿各走一次 unloadModel ⇒ 清
# lastLoadedModelId（启动自动恢复被清）；跑完想恢复，在 App 里手动加载一次即可。
#
# 用法:
#   g1_app_gate_v2.sh <adb地址:port> <modelId> [rounds=1] [prompt文本]
#   例: g1_app_gate_v2.sh <redacted-tailscale>:5555 nanbeige4.2-3b-iq2_m 1
# 依赖: adb、python3；设备上须装含 backend 字段的 debug 包（≥ 本提交）。
# 纪律: 超时必带、灭屏收尾(223)、禁 uninstall（保模型缓存）、诊断行固定打
#       装机 banner + vk flags applied 条数（M-R1 取证教训的固定动作）。
set -u
ADDR=${1:?用法: $0 <adb地址:port> <modelId> [rounds] [prompt]}
MODEL=${2:?缺 modelId}
ROUNDS=${3:-1}
PROMPT=${4:-用一句话介绍北京。}
TIMEOUT_MS=${TIMEOUT_MS:-600000}
OUT=${OUT:-/tmp/g1_gate_v2_$(date +%Y%m%d_%H%M%S).jsonl}
ADB="adb -s $ADDR"
CMD_REMOTE=/storage/emulated/0/TongYiLite/measure_cmd.json
ACK_REMOTE=/storage/emulated/0/TongYiLite/measure_ack.json
LOCAL_TMP=$(mktemp -d /tmp/g1v2.XXXXXX)

fail() { echo "G1 ABORT: $*" >&2; $ADB shell input keyevent 223 >/dev/null 2>&1; exit 1; }

$ADB get-state >/dev/null 2>&1 || $ADB connect "$ADDR" >/dev/null 2>&1
$ADB get-state >/dev/null 2>&1 || fail "设备 $ADDR 不在线"

# 后台可运行性三件（跑完回收）：亮屏（铁律姿势：用完即关）+ appops 后台豁免 +
# doze 白名单。缺这两条时灭屏 1 分钟后 MIUI 会「app idle」停掉 InferenceService，
# 加载被腰斩 → load_timeout（2026-11-29 K40 首跑判例）。
$ADB shell input keyevent 224 >/dev/null 2>&1                       # WAKEUP
$ADB shell cmd appops set com.dgxspark.tongyilite RUN_ANY_IN_BACKGROUND allow >/dev/null 2>&1
$ADB shell dumpsys deviceidle whitelist +com.dgxspark.tongyilite >/dev/null 2>&1

# 诊断行（取证第一步：装机包 banner + vk flags applied 清单——M-R1 教训的固定动作）
$ADB logcat -c 2>/dev/null
# 强杀判例（2026-11-29 K40/MIUI）：am force-stop 杀不死活进程（实测存活），
# debug 包用 am crash（shell 域可触发、进程必死）；release 包上此闸自动退化为普通强停。
$ADB shell am force-stop com.dgxspark.tongyilite >/dev/null 2>&1
$ADB shell am crash com.dgxspark.tongyilite >/dev/null 2>&1
sleep 1
$ADB shell monkey -p com.dgxspark.tongyilite -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1 || fail "App 启动失败"
sleep 6
$ADB logcat -d -v time > "$LOCAL_TMP/boot.log" 2>/dev/null
grep -m1 "BUILD [0-9]" "$LOCAL_TMP/boot.log" | sed 's/^/  [banner] /' || echo "  [banner] WARN: 未见 BUILD 行，装机包版本待人工核（_my_opencl_lesson 纪律）"
echo "  [vkflags] applied 条数: $(grep -c 'vk flag applied' "$LOCAL_TMP/boot.log")"

run_leg() { # run_leg <backend> <tag> <round>
  local backend=$1 tag=$2 rnd=$3 ack acktag acknonce
  local nonce="n$(date +%s)$RANDOM"
  printf '{"modelId":"%s","prompt":"%s","tag":"%s","timeoutMs":%s,"backend":"%s","nonce":"%s"}' \
    "$MODEL" "$PROMPT" "$tag" "$TIMEOUT_MS" "$backend" "$nonce" > "$LOCAL_TMP/cmd.json"
  $ADB shell "rm -f $ACK_REMOTE $CMD_REMOTE" >/dev/null 2>&1
  # nonce 抗重放（判例 2026-11-29 K40：App 读到手即删命令文件 + ack 回填 nonce；
  # sdcardfs 对 adb push 与 App 读是两个缓存视图，宿主回读看到新内容 ≠ App 读到
  # 新内容——App 若消费到陈旧命令，其 ack nonce 不匹配 → 本脚本忽略并删 ack 重等）。
  $ADB push "$LOCAL_TMP/cmd.json" "$CMD_REMOTE" >/dev/null || fail "push 命令文件失败"
  echo "--- leg $tag (backend=$backend nonce=$nonce round=$rnd) 等待 ack（上限 $((TIMEOUT_MS/1000+30))s）..."
  local waited=0
  while [ $waited -le $((TIMEOUT_MS/1000 + 30)) ]; do
    $ADB shell "test -f $ACK_REMOTE" >/dev/null 2>&1 || { sleep 5; waited=$((waited+5)); continue; }
    $ADB pull "$ACK_REMOTE" "$LOCAL_TMP/ack.json" >/dev/null 2>&1 || { sleep 5; waited=$((waited+5)); continue; }
    # ack 必须是本腿的（nonce 唯一匹配，防陈旧/他腿 ack 张冠李戴）
    acknonce=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('nonce',''))" "$LOCAL_TMP/ack.json" 2>/dev/null)
    if [ "$acknonce" != "$nonce" ]; then
      echo "    （收到 nonce 不匹配的陈旧 ack，忽略并清掉：$acknonce）"
      $ADB shell "rm -f $ACK_REMOTE" >/dev/null 2>&1
      sleep 3; waited=$((waited+8)); continue
    fi
    ack=$(python3 - "$LOCAL_TMP/ack.json" <<'PYEOF'
import json,sys
d=json.load(open(sys.argv[1]))
ok=d.get('ok'); err=d.get('error')
seen=d.get('tCmdSeen'); load=d.get('tLoadDone'); send=d.get('tSendReturn')
load_ms=load-seen if (load and seen) else -1
send_ms=send-load if (send and load) else -1
print(f"{ok}|{err}|{load_ms}|{send_ms}|{d.get('backend')}")
PYEOF
) || { sleep 5; waited=$((waited+5)); continue; }
    IFS='|' read -r okerr errmsg loadms sendms usedbackend <<< "$ack"
    $ADB shell "rm -f $CMD_REMOTE" >/dev/null 2>&1
    printf '{"line":"G1","leg":"%s","round":%s,"ok":"%s","error":"%s","backend":"%s","load_ms":%s,"send_ms":%s,"ts":"%s"}\n' \
      "$tag" "$rnd" "$okerr" "$errmsg" "$usedbackend" "$loadms" "$sendms" "$(date +%FT%T)" >> "$OUT"
    echo "    ok=$okerr err=$errmsg backend=$usedbackend load_ms=$loadms send_ms=${sendms}ms"
    return 0
  done
  printf '{"line":"G1","leg":"%s","round":%s,"ok":"TIMEOUT","error":"ack_timeout","ts":"%s"}\n' \
    "$tag" "$rnd" "$(date +%FT%T)" >> "$OUT"
  echo "    TIMEOUT：${waited}s 内未见 ack（App isolate 被爬行生成阻塞时 ack 无法中途触发——判例 2026-11-29 K40）"
  # 超时腿收尾：am crash 强杀（force-stop 在 K40/MIUI 实测杀不死，判例见脚本头），
  # 否则爬行生成继续阻塞 isolate，下一腿的 cmd 永远轮不到
  $ADB shell "am force-stop com.dgxspark.tongyilite" >/dev/null 2>&1
  $ADB shell "am crash com.dgxspark.tongyilite" >/dev/null 2>&1
  $ADB shell "rm -f $CMD_REMOTE $ACK_REMOTE" >/dev/null 2>&1
  sleep 2
  $ADB shell monkey -p com.dgxspark.tongyilite -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1
  sleep 8
  return 1
}

for r in $(seq 1 "$ROUNDS"); do
  run_leg gpu "g1_gpu_r$r" "$r"
  sleep 10   # 两腿间隔：热状态对齐 + ack/cmd 文件落地余量
  run_leg cpu "g1_cpu_r$r" "$r"
  [ "$r" -lt "$ROUNDS" ] && sleep 10
done

# 汇总（N≥2 出中位；N=1 给原始对。判读：只落账，不裁决）
python3 - "$OUT" <<'PYEOF'
import json,sys,statistics
legs={}
for l in open(sys.argv[1]):
    try: d=json.loads(l)
    except: continue
    if d.get('line')!='G1': continue
    b=d['leg'].rsplit('_r',1)[0]
    if d.get('ok')=='True' and d.get('send_ms',-1)>0: legs.setdefault(b,[]).append(d['send_ms'])
if {'gpu','cpu'} <= legs.keys():
    g=statistics.median(legs['gpu']); c=statistics.median(legs['cpu'])
    print(f"\nG1RESULT: gpu send_ms median={g:.0f} (n={len(legs['gpu'])})  cpu={c:.0f} (n={len(legs['cpu'])})  cpu/gpu={c/g:.2f}x  gpu快={'是' if g<c else '否'}")
else:
    print(f"\nG1RESULT: 腿不全 gpu={legs.get('gpu')} cpu={legs.get('cpu')}——看上方 error 字段")
PYEOF
echo "结果 jsonl: $OUT"
# 收尾回收：doze 白名单/appops 豁免撤销 + 灭屏（AMOLED 禁常亮）
$ADB shell dumpsys deviceidle whitelist -com.dgxspark.tongyilite >/dev/null 2>&1
$ADB shell cmd appops set com.dgxspark.tongyilite RUN_ANY_IN_BACKGROUND default >/dev/null 2>&1
$ADB shell input keyevent 223 >/dev/null 2>&1   # SLEEP
