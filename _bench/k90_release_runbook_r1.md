# K90 放行窗总装 runbook（r1，2026-12-26 夜备齐）

> 用途：用户一句「K90 放行」＝本文件从上到下顺序执行，不再临场拼凑。
> 机检（每条腿前，AGENTS 铁律）：`settings get global stay_on_while_plugged_in`＝0（非 0 归零＋入账）；
> `ps -A | grep -E "llama|test-backend"`＋loadavg 判共享；WAKEUP 即用即 SLEEP；绝不 kill-server（双端口 15037/5037 都查）。
> 冷却：腿间 ≥150s；同轮交错＝A/B 交替计数；数字照权威链，跨代禁抄。

## 连机
```bash
adb -s <redacted-serial> get-state || adb connect <redacted-tailscale>:5555 || adb connect <redacted-tailscale>:5555
adb -s <目标> shell input keyevent KEYCODE_WAKEUP   # 干活完立刻 KEYCODE_SLEEP
```

## 腿序（预算合计 ≤60min，可拆窗）

| # | 腿 | 脚本 | 判据（预注册在册） | 预算 |
|---|---|---|---|---|
| 1 | P1 点火 G-P1 | `_probe/hex_probe/k90_hex_ignite_r1.sh` | 单发 GEMM NMSE≤1e-2＋skel 装载日志 | ≤10min |
| 2 | 对家全库真值（弹药 push 用 `_bench/mobi_pack_push_r1.sh`＝幂等续传＋大件 .part 原子化＋收尾三查 READY 闸） | `_probe/hex_probe/k90_mobi_full_r1.sh` **r2 忠实形态**（对家 ModelScope 整包 MiniCPM-V4.7 35B-A3B；主机预下载 `_probe/mobi_model_r1/`；skel arch 79→75→73 阶梯钮；臆造 env 已删） | p512/n128×3 decode 中位＝P5 对拆靶（对家官方 11.79-11.85 无草稿档，DEPLOY §5；「25」系宣传口径【未钉】）；**r1 形态判死：普通 gguf 喂对家引擎必拒载** | ≤15min（push 18G 另计 ~5min，机上已有包则免） |
| 3 | replay A/B 续跑 | `_bench/k90_replay_ab_r1.py`（容器级；r1arm0 09:20 冻结前已起＝从 ack 续，禁重跑已完成臂） | 同轮交错 decode Δ（verify 图 capture-replay，设计档②） | ≤15min |
| 4 | P13 三态计时 | 容器级 `_bench/k90_p13_timing_r1.py`（G2 12/12 全零已闭＝对错免跑；三臂 A/B/C，n1ctrl 环境闸±5% 超差全废，G1 门 ≥15% 不许改） | 三态分别报不合并；plane 态指令账 ~24%<30% 线在册【未钉】 | ≤10min（冒烟 P_X=1 P_RIN=1） |
| 5 | G3 钉配置（候用户批） | `_bench/k90_g3_mobi_r1.py` | 对家声明 25 t/s 档配置钉死（L217 口径） | ≤10min |

## 出包顺路观察（非独立腿；亮屏窗内 5min，随腿 3/4 的亮屏时段并做）

带 hexagon＋防抖闸＋probe 降级闸的 debug APK（L260-L263 链）在 K90 装一次、measure 口
（**必须亮屏跑**——Dozing 下 Flutter Timer 冻结轮询，L263 判例）发一发同款水池题：
  - [ ] `TongYiLite: hexagon dev init probe failed` **不许出现**（K90 成功路＝probe 过→钉 HTP0）
  - [ ] `model_params.devices pinned to HTP0` 在场
  - [ ] `[ModelManager] Loaded:` 且无「加载形态漂移」连环（L262 闸的 K90 面；hex init 成功本就不该漂）
  - [ ] decode 正常出 token（ack ok:true＋responsePreview 非空）
任一异常＝产品面 P1 语义存疑，上报后再谈点打包；全过＝出包材料 App 面补齐。

## 产物归置
- 每腿输出落 `/data/local/tmp/<腿名>_r1/`，跑完 `adb pull` 到容器级 `_bench/<腿名>_r1/`（replay 已占此规）。
- 日志先全量落盘拉回再 grep（在线翻 buffer 必扑空，AGENTS 取证固定动作）。

## 落账
每腿完：L24x 一行（判决 verbatim＋四件套 MemAvailable/PSS/moe-ssd/pgmajflt）＋docs 状态行随动＋commit。
四腿齐后＝P2/P5 决策呈报（merge 路线用真值钉，不再推算）。

## 跑姿口径（L249 验货补记）
- 对家 APK 实测 11.79-11.85 t/s 的 so 全家＝base/cpu/**hexagon**/vulkan＋llama（**无 opencl**）＝其官方数为 hexagon 主导路；对拆臂若挂 opencl 属我方加戏，判卷只认同形对照。
- 编译版 hexagon 导出面＝APK 1974/1974 全覆盖（唯一差 is_CDSP(int) 内部 helper 无接口意义）＝「编译版≡二进制版」三脚架齐（同源＋同 skel 供体＋导出面 superset）。

## 冻结纪律
K90＝用户冻结候放行；本 runbook 只是备勤文档，**放行令前任何一条不许动**。
