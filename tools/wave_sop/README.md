# wave_sop — 波次测量 SOP + 非简并基线工具（M0.4）

根治两条历史事故（复盘评估_Strata_OpenCL多轮优化_20261215 / 性能计划 §1 纪律 R1-R3）：

| 事故 | 制度化工具 |
|---|---|
| 波4.5：单次 run 判回归，未改核波动 +21%~+95% 被当结论 | `wave_verdict.py`：3-run **中位** ＋ **未改核漂移仲裁**（>±15% ⇒ `ENV_POLLUTED` 退出码 2 拒裁）＋ 环境三阈入 `wave_run.sh` 自动核验 |
| 两天把简并复读环 `414 735 220 735 220 735 220 735` 当"位同硬闸"，速度赛道跑在坏输出上 | **简并永久作废为闸**；token 闸三件 = 非简并检查 ＋ 同配置复现 hash 对拍 ＋ `token_gate.json` hash 集；`smoke_check.py` 多 prompt 连贯性冒烟 |

预注册（R2）：每波 `preregistration.md`（判据 + 不许事后改声明 + `PREREG-SHA256:` 自锁），
verdict/发起前双重校验，缺/篡改 ⇒ 裁决无效（退出码 3）。

## 文件

```
tools/wave_sop/
  wave_run.sh            波次标准 runner（环境闸/md5 双端核验/N-run/证据落 repo/result.json）
  wave_verdict.py        裁决器（中位/漂移/简并/预注册/token 闸；也是唯一解析实现）
  smoke_check.py         非简并/连贯性冒烟（live 复用 wave_run.sh 调用面；--from-wave 离线评）
  smoke_prompts/prompts_smoke.txt   4 条中文 prompt（天气/故事/翻译/算术，强制长输出）
  ts_stamp.py            host 镜像加单调毫秒戳（timeline 数据源）
  selftest.sh            自验（语法 + 干跑夹具证三条闸；bash selftest.sh）
  fixtures/make_fixtures.py         夹具生成（仿真 DONE/CLDBG + 历史真件 w45norm 引用）
```

## 一次波次的完整流程（清单）

1. **预注册**（跑前，不许事后改）
   ```bash
   tools/wave_sop/wave_run.sh --init-prereg <波名>        # 生成模板并自锁
   $EDITOR evidence/waves/<波名>/preregistration.md        # 填：唯一变量/基线波/判据带/改动核清单/回退线
   python3 tools/wave_sop/wave_verdict.py --seal evidence/waves/<波名>/preregistration.md   # 重锁
   ```
2. **跑**（环境闸＋md5 双端核验＋连跑 3 次；binary 从 host push，或已在设备只校在位）
   ```bash
   WAVE_HOST_BIN=build/android-opencl/strata-q4-lite \
   WAVE_CL_DIR_HOST=third_party/strata/engine/src/q4lite/opencl \
   tools/wave_sop/wave_run.sh strata-q4-lite.w47foo <波名> [STRATA_X=1 ...]
   ```
   缺省协议＝设备在位 `verify_gen8_cmds.lines`（GEN 8 temp0 seed42）；换协议用 `WAVE_CMDS=<host文件>`。
   证据全量落 `evidence/waves/<波名>/<UTC>_run<N>/`（raw/err/timeline/env.json/result.json）——R5 禁 /tmp 单链。
3. **裁决**
   ```bash
   python3 tools/wave_sop/wave_verdict.py evidence/waves/<波名> \
       --baseline evidence/waves/<基线波> --changed-kernels <本波改动核csv> \
       [--band-low 0.95 --band-high 1.05] [--drift-threshold 0.15] [--out verdict.json]
   ```
   退出码：`0` OK / `1` SPEED_FAIL（decode 劣化超带）/ `2` ENV_POLLUTED（未改核漂移，作废重跑）/
   `3` PREREG 缺或篡改 / `4` DEGENERATE / `5` TOKEN_GATE（跨 run 不可复现或同配置 hash 漂移）。
   首条非简并基线波建立 hash 闸：`wave_verdict.py <波目录> --set-gate`（须先过复现+非简并闸）。
4. **冒烟**（token 闸之外的"人眼面"，每次非简并基线变更必跑）
   ```bash
   python3 tools/wave_sop/smoke_check.py strata-q4-lite.w47foo   # live（4 prompt × GEN16 贪心）
   python3 tools/wave_sop/smoke_check.py --from-wave evidence/waves/<波名>   # 离线评
   ```
   判据：非全同字符（chat_tokens 解码文面）／非单 token 循环（含周期≤4 复读、简并环）／跨 prompt 互异／≥8 tok；
   报告 `smoke_report.json`；退出码 6 = 冒烟不过。
5. **回退**（照波4.5 先例，两步都要"复原物证"对拍）
   - **核回退**：`kFiles` 单行重指（先例：`kFiles[26]` norm_rot `par→scalar`，`.cl` 双版留盘
     `q4_hc_norm_rot_scalar.cl bdce84d7 ／ q4_hc_norm_rot_par.cl d3cfba0b`）＋重编；
   - **binary 回退**：换指存档基名（先例：`.w45norm`=**527db69c**（run4 同值）／par 版归档 `.w45norm-par5`=633d0792）
     用 `WAVE_EXPECT_BIN_MD5=<md5> wave_run.sh …` 复原对拍——md5 不符即 fail-loud；
   - 回退后同 SOP 重跑 3-run 裁决确认回到基线带内，回退条目记入台账（lead 落账）。

## wave_run.sh 环境闸（fail-loud，逐 run 前置复跑）

adb 可达（connect×3）／`mWakefulness=Awake`／无锁屏面（mDreamingLockscreen/mShowingLockscreen/mKeyguardShowing）／
前台非 incallui／电量 > `WAVE_MIN_LEVEL`(30)／`dumpsys battery` 温度行记录（超 `WAVE_MAX_TEMP_C`(45°C) 退出）／
无竞争 `strata-q4-lite` 进程（静置窗）。快照 JSON 逐 run 落 `env.json`。

## 引擎调用面实况（本工具的事实基准，实证 2026-12-15）

- **入口**：`<bin> --serve --model /data/local/tmp/Qwen4-35B-A3B-Compact.strata --chunk 32
  --max-context 2048 --threads 8 --embed-host on --elastic off --vram-budget 3.0`，stdin=命令文件（mkfifo 被
  SELinux shell 域拒——regular-file 通道先例），`QUIT`/EOF 自退。`--threads 8` 实收即弃（引擎 note）。
- **协议**（`engine/src/q4lite/q4_serve.hpp:6-15` + 设备 `verify_gen8_cmds.lines`/`g6_cmds.lines` 实证）：
  stdin `GEN <max_new> temperature=0 seed=42 <id,id,...>` ×N + `QUIT`；
  stdout `INFO…` / `READY 2048 stop` / `PP <done> <T0> <ms> <tps>` / `T <id>`… /
  `STAT prefetch_hit= h2d_mb_per_tok= ssd_mb_per_tok= decode_tps= prefill_tps=` /
  `DONE <made> <prompt_tokens> <prefill_ms> <decode_ms> <stop|length|…> <acc> <off> <reused> 0 0`。
  **h2d/ssd/prefetch_hit 三位仍是硬编码 0**（M0.2 待修真计量）——本工具不消费它们，speed 只用 DONE 自报。
- **CLDBG**（stderr，`STRATA_CL_DEBUG=1`）：`CLDBG enter|done <kernel>` 配对（无戳！逐核时长靠
  host `tail -f` + `ts_stamp.py` 镜像），另有 `reg_ok/wb_*/no_reg/arg_fail/stat/batch` 等 ~17 种行。
  逐核表两口径：全窗 `kernels` ＋ decode 尾窗 `kernels_decode_window`（w2par 同启发式）；
  timeline 时钟源＝host 镜像（非设备钟），漂移仲裁只用比值不夺绝对值。
- **tokenize**：引擎本体无文本 CLI（ids in/out，`q4_serve.hpp:3-4` 注记在案）。文本→ids 唯一在案通路 =
  host 侧 `third_party/strata/engine/metal/tools/chat_tokens.py <strata/engine> <tokenizer目录> "文本"`
  （`--decode` 反向），tokenizer 三件在 `/home/jianzengliang/MyWork/strata_models/tokenizer`；
  `smoke_check.py` 走此链，缺件 fail-loud 给重建接线点（`probes/tokenizer/convert_hf_to_strata.py`）。
- **设备现状（<redacted-tailscale-830>:5555 只读核过）**：`.w45norm/.w45norm-par5/.w4mix` 在位，`strata_cl/` 87 件，
  `verify_gen8_cmds.lines`（1 GEN 8 + QUIT）、`g6_cmds.lines`（36×GEN160+QUIT）、`g6_subset_cmds.lines`（3×GEN24+QUIT）。

## 自验（交付时全绿，复验直接跑）

```bash
bash tools/wave_sop/selftest.sh
```
覆盖：`bash -n`×2／`py_compile`×4；三条闸各自触发（中位离群 30000ms 免疫·中位=1001.0；未改核 k_router
×1.30 ⇒ exit 2；简并环仿真件 + **历史真件 w45norm（DONE 8 23 23291.6 15447.5 + 环 tokens）** ⇒ exit 4）；
预注册缺/篡改 ⇒ exit 3；跨 run 不可复现/同配置 hash 漂移 ⇒ exit 5；smoke 健康/坏例 ⇒ 0/6。

## 已知边界（如实，不装完成）

- 多请求波（如 G6 36-prompt）逐请求窗不可从 timeline 切分（T 流不在 stderr 镜像内）——逐核表给全窗+尾窗两表，
  漂移仲裁同波同协议下比值口径成立；逐请求归因需引擎侧带戳 CLDBG（M0.2 loud 面顺手机会）。
- 基线波 `.cl` manifest 若当时未钉（meta 缺 `cl_manifest_md5`），同配置硬闸自动降级为观察位（不假造相等）。
- smoke 判据是"人眼面近似"（非语义正确性）；语义质量分母仍归 G6（`g6_score.py`/oracle 链，本工具与它正交）。
- `--set-gate` 只闸 hash 复现面；G6 子集分数（预注册判据 ②「>1/72 显著」）由 lead 在台账侧裁决。
