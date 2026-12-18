#!/usr/bin/env python3
# [tongyi R9 2026-12-18 v2] app A/B 测量模板 —— 两条血泪纪律内建：
#   ① conf 防残留：脚本开头/结尾/异常路径全量 rm 两处 vk_flags.conf
#      （K90 判例：脚本被 kill 留下 conf 把开关摁死一整轮，全部数据作废）；
#   ② send_ms 口径：等模型加载里程碑（logcat KV checkpoint / loading done）
#      再 push cmd，tSendReturn−tLoadDone 不再混入加载等待
#      （判例：mG1b 128.8s = load 等待污染假数）。
#   ③ 同机同时段背靠背成对（mG0/mG1 交替 ×2 轮），禁跨时段对照。
import subprocess, json, time, random, sys, atexit

import os
DEV = os.environ.get("TYL_ADB_DEV", "")   # 必填：adb 目标（IP 不落公开仓，闸门纪律）
PKG = "com.dgxspark.tongyilite"
DIR = "/storage/emulated/0/TongYiLite"
MODEL = "minicpm5-15b-a2.5b-iq3_xxs"

def sh(c, t=30):
    try:
        return subprocess.run(["adb", "-s", DEV, "shell", c],
                              capture_output=True, text=True, timeout=t).stdout
    except Exception:
        return ""

def clean_conf():
    sh(f"rm -f {DIR}/vk_flags.conf /sdcard/TongYiLite/vk_flags.conf "
       f"{DIR}/measure_cmd.json {DIR}/measure_ack.json")

atexit.register(clean_conf)   # 被 kill 也清（上轮事故根因）

def rnd(tag, gemm, prompt, timeout_s=420):
    # 本轮 conf（先全清再写唯一份 = 不留旧文件）
    clean_conf()
    open(f"/tmp/conf_{tag}.conf", "w").write(f"GGML_OPENCL_MOE_GEMM={gemm}\n")
    subprocess.run(["adb", "-s", DEV, "push", f"/tmp/conf_{tag}.conf",
                    f"{DIR}/vk_flags.conf"], capture_output=True, timeout=60)
    sh(f"am force-stop {PKG}"); time.sleep(2)
    sh(f"dumpsys deviceidle whitelist +{PKG}")
    sh(f"am start -n {PKG}/.MainActivity")
    # 等模型加载完成再发命令（send_ms 纯净口径）
    t0 = time.time(); loaded = False
    while time.time() - t0 < 240:
        g = sh("logcat -d -v time -t 400 2>/dev/null | "
               "grep -a 'KV checkpoint\\|loaded.*weights\\|已选择 OpenCL' | tail -1", t=25)
        if g.strip():
            loaded = True; break
        time.sleep(3)
    nonce = f"{tag}-{random.randint(10000,99999)}"
    cmd = {"modelId": MODEL, "prompt": prompt, "tag": tag,
           "timeoutMs": timeout_s * 1000, "backend": "opencl", "nonce": nonce}
    open(f"/tmp/cmd_{tag}.json", "w").write(json.dumps(cmd, ensure_ascii=False))
    subprocess.run(["adb", "-s", DEV, "push", f"/tmp/cmd_{tag}.json",
                    f"{DIR}/measure_cmd.json"], capture_output=True, timeout=60)
    ack = None; t0 = time.time()
    while time.time() - t0 < timeout_s + 60:
        r = sh(f"cat {DIR}/measure_ack.json 2>/dev/null", t=20)
        if nonce in r:
            try:
                ack = json.loads(r); break
            except Exception:
                pass
        time.sleep(3)
    print(json.dumps({"tag": tag, "gemm": gemm, "load_gated": loaded,
                      "ok": ack and ack["ok"],
                      "send_ms": ack and ack["tSendReturn"] - ack["tLoadDone"],
                      "load_ms": ack and ack["tLoadDone"] - ack["tCmdSeen"]},
                     ensure_ascii=False))
    sys.stdout.flush()
    sh(f"rm -f {DIR}/measure_cmd.json")

if __name__ == "__main__":
    prompt_file = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pp_prompt.txt"
    pr = open(prompt_file).read().strip()
    plan = [("G0", "0"), ("G1", "1"), ("G0b", "0"), ("G1b", "1")]
    for tag, g in plan:
        rnd(tag, g, pr)
    clean_conf()
    print("AB_V2_DONE")
