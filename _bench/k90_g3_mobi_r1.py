#!/usr/bin/env python3
"""G3 取证腿：对家 APK（mobiinfer v0.5.12-debug）在 K90 跑我方同款 GGUF，钉其真实配置。
目的＝把 L217 官方 DEPLOY 表的「n_max=3/bank256/batch128/threads4」钉到**我方同款件+同机**实值，
终结 25 锚【未钉】状态的一半（对家在我方靶上的真实 decode t/s）。
前置（用户放行窗后逐条）：
  1) adb 目标自探（P_DEV/P_PORT；K90=<redacted-serial>；双 server 都查）
  2) sha256 复核官方件：fe653b4c21e470ad4571b9b3e1833e91d9ae716c607d411f097ab4e06e0692d0
  3) 我方 15B GGUF 已在 /storage/emulated/0/TongYiLite/models/（L221 已推，勿重推）
  4) 机检 stayon=0；WAKEUP 即用即 SLEEP；微信等焦点劫持者 force-stop（L224 判例）
手动段（脚本会暂停等操作员，≈5-8min）：对家 App 导入/指向 MiniCPM5-15B-A2.5B-IQ3_XXS.gguf，
  设置页逐项**截图＋口述**（ctx/threads/bank/batch/dspark 开关/n_max/量化件），然后发
  同款水池题 prompt（与 B 腿 PROMPT 同文，输出对齐口径）×3，每题完成即回车。
自动段（脚本干）：装包→起 App→logcat 全量落盘→grep 取证键→对家官方同法 decode 计时
  【L270 主判据升格】首要＝对家 APK 在 K90 A17 的 **App 域 hexagon viability**：logcat 里
  HTP session 建立/`remote_session_control` 无 0x14/模型加载成功行——L269 已证 drop 编译版
  shell 域 100% Segfault，故 APK 若活＝对家有 drop 外私货（signed skel/debug policy/私改），
  「对家 25/11.79」坐标系才有 K90 落点；APK 也死＝K90 hexagon 坐标系整体重估（G3 双案并此判定）。
  （从其对 [LlamaEngine] 行取 tok 时间戳；ctx2048/greedy/输出128 口径以设置页钉值为准）。
止损：装包失败=签名冲突（与自家共存，理论不撞，撞了即停上报）；装载失败=对家 loader
  不认我方件（记「对家侧件级不兼容」即停，不硬修对家）。
  【Plan B（L256 补）】装载失败≠G3 半关闭：改走对家官方整包路——App 模型管理内下载
  MiniCPM-V-4.7 35B-A3B (Q3, NPU)（ModelScope fengerhu1 整包 ~17GB，Wi-Fi，预留 25min；
  或主机 push _probe/mobi_model_r1/ 到 App 可导入位），同款水池题×3 重跑＝
  钉「对家官方整包+K90」decode 真值（25 锚的另一半）。两案皆废才记 G3 关闭。
  注：对家 APK 含 libggml-cpu-v86.so/img skels 系其 App 私有层（libmobiinfer
  moe_hmx_pipeline）专用，drop 源树无此件（L256 对账）——G3 全程走 App 形态不受影响。
"""
import hashlib, os, re, subprocess, sys, time

DEV  = os.environ.get("P_DEV", "<redacted-serial>")
PORT = os.environ.get("P_PORT", "5037")
APK  = os.environ.get("P_APK", "/home/jianzengliang/MyWork/TongYi-Lite/_probe/mobi-v0.5.12-debug.apk")  # [L277] 容器级 _probe 正位
SHA  = "fe653b4c21e470ad4571b9b3e1833e91d9ae716c607d411f097ab4e06e0692d0"
PKG  = "com.mobiinfer.demo"
ACT  = None  # 起包后从 dumpsys 自取
MODEL = "MiniCPM5-15B-A2.5B-IQ3_XXS.gguf"
PROMPT = ("计算：一个水池有进水管和出水管。进水管单独注满需6小时，出水管单独放空需8小时。"
          "两管同开，注满空池需几小时？请给出完整推导与最终分数结果。再列出前 12 个质数。")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "g3_mobi_r1")
os.makedirs(OUT, exist_ok=True)

def sh(cmd, timeout=120):
    return subprocess.run(["adb", "-P", PORT, "-s", DEV, "shell", cmd],
                          capture_output=True, text=True, timeout=timeout).stdout.replace("\r", "")

def main():
    # 0) 隐私/设备自检
    h = hashlib.sha256(open(APK, "rb").read()).hexdigest()
    assert h == SHA, f"APK sha256 不符: {h[:16]}… 拒跑（隐私/正品闸）"
    model = sh("getprop ro.product.model").strip()
    assert model == "M332BF", f"G3 只准 K90（跨代禁抄铁律）：实机={model}"  # [L277] 机型硬核验替代序列号串比（USB/tailscale 双通道通用）
    assert sh("settings get global stay_on_while_plugged_in").strip() == "0", "常亮闸未关，拒跑"
    sh("am force-stop com.tencent.mm")

    # 1) 装包（共存不卸载；失败即停上报，见止损行）
    r = subprocess.run(["adb", "-P", PORT, "-s", DEV, "install", "-r", "-t", APK],
                       capture_output=True, text=True, timeout=300)
    print("[install]", (r.stdout + r.stderr).strip().splitlines()[-1])
    if "Success" not in r.stdout:
        sys.exit("装包失败——按止损行：上报签名冲突，勿硬来")

    # 2) 起对家 App + 开 logcat 全量落盘
    sh("logcat -c")
    dump = subprocess.Popen(["adb", "-P", PORT, "-s", DEV, "logcat", "-v", "threadtime"],
                            stdout=open(os.path.join(OUT, "logcat_full.txt"), "w"),
                            stderr=subprocess.DEVNULL)
    act = sh(f"cmd package resolve-activity --brief {PKG}").strip().splitlines()[-1]
    sh(f"am start -n {act}")
    print(f"[start] {act}")

    # 3) 手动段（操作员）
    print("\n== 手动段（脚本等待，完成按回车）==")
    print(f"  a. 对家 App 导入/指向 models/{MODEL}（15B iq3_xxs，在机勿重推）")
    print("  b. 设置页逐项钉值并截图到 "+OUT+"/settings_*.png：ctx/threads/bank/batch/")
    print("     dspark 开关+n_max+量化档（这页=本腿核心交付：DEPLOY 表钉配置）")
    print("  c. 发同款 prompt ×3（水池题，输出长度尽量自然，别手动截断）")
    input("  完成后回车 >>> ")

    # 4) 收 logcat + 取证 grep
    time.sleep(3)
    dump.terminate(); dump.wait()
    txt = open(os.path.join(OUT, "logcat_full.txt"), encoding="utf-8", errors="replace").read()
    marks = {
        "load_jni":  r"LlamaEngine_load|loadModel|llama_model_load",
        "cfg":       r"use_gpu|n_gpu_layers|bank|batch[_ ]?size|n_ctx|threads|n_max|dspark|spec",
        "knobs185":  r"LLAMA_MOE_[A-Z_]+|GGML_[A-Z_]+|HTP_[A-Z_]+",
        "les_gate":  r"LES|les_|expert.*(load|evict|bank)",
        "decode_ts": r"decode|t/s|tok/s|tps|tokens per",
    }
    rep = {}
    for k, pat in marks.items():
        hits = [l for l in txt.splitlines() if re.search(pat, l, re.I)]
        rep[k] = hits[:80]
        fn = os.path.join(OUT, f"grep_{k}.txt")
        open(fn, "w", encoding="utf-8").write("\n".join(hits))
        print(f"[grep] {k}: {len(hits)} 行 → {os.path.basename(fn)}")
    # 对家官方同法 decode 计时（其 JNI 时间戳行；拿不到=按设置页钉值＋我方复测口径补）
    print("\n[done] 判卷要点：decode 中位 t/s（对齐 L155 11.8 同靶）＋设置页钉值 vs DEPLOY 表")
    print("       若其 t/s≈11.8 → 25 锚宣传口径坐实（L217 官方表为真）；")
    print("       若其 t/s 明显>14 → 用户 L193 一手所见需重估，G3 加时二刷。")
    sh("input keyevent KEYCODE_SLEEP")

if __name__ == "__main__":
    main()
