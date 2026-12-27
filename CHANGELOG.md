# 更新日志

所有重要变更将记录在此文件中。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

---

## [Unreleased]

### Changed

- **对话区消息指标换口径（2026-12-27）**：气泡页脚「首Tok …ms」→「Prefill N tok/s」，
  原裸「N tok/s」加 `Decode` 前缀，「耗时」整项删除（＝prefill+decode+媒体编码之和，
  与同排两项同源、不指认瓶颈）。Prefill 分子取**本轮真正灌进 KV 的 token**
  （`n_prompt − lcp_prefix`，B5 复用红利不计入速度，见 `InferenceService.prefillTokPerSec`），
  分母原生 `t_prompt_ms`（与 logcat `prompt ..ms` 同源）；视觉路径补回写
  `n_prompt/lcp_prefix`（此前留着上一轮文本回合的残值）。缺数据留 0 → 界面省略，不编数。
  落库字段 `InferenceStats.prefillTokPerSec`（旧消息无此项＝只显示 Decode）。
  回归：`test/widgets/chat_bubble_stats_test.dart`。

- **OpenCL MoE：R9 iq3_xxs gemm 正确性定罪与手术降级（2026-12-18 深夜～19）**：app QA
  背靠背定罪（1.4K tok 故事理解题：gemm 开=答非所问 `"the"`/空、关=正解「老管理员」），
  "UI 12s"战绩作废＝垃圾态提速；`GGML_OPENCL_MOE_GEMM` 撤回默认关（`ecf37d73`）后加
  **手术形门 `i3_K >= i3_M`**（`53ad428c`）＝gemm 只收已验证宽 K 形（gate/up，审计
  NMSE 3e-7），down 形 K512/M2048 u16（44/44 全崩，NMSE 2.5~9.8）落 gemv 保正确。
  双驱动（830/E031.47 + 740/E031.41）probe 19 形合成金标全绿（含 u16-down 真形）→
  嫌疑收窄真权重数据唯一未测轴，核修在册（tile/emap/s1 窄 K 面，解禁须过同形审计）。

### Added

- **消息 / 会话批量选择补齐「一键全选 + 反选」（2026-12-27 用户需求）**：
  ①**会话面板**（本来就有 批量选择→删除选中，缺的正是这两个键）操作条加「全选 /
  反选」，作用域 = **当前可见**（搜索过滤后）的会话，范围外的勾选不动；
  ②**对话区消息**新增多选删除：顶栏 `☑` 或**长按任一条**进多选，底部条给
  「全选 / 反选 / 删除选中(N) / 取消」，返回键先退多选。消息侧选择粒度是
  **展示单元**（一个用户气泡 / 一整个智能体回合）而非存储行——一个回合在库里是
  十几行（🔧/💭/步答/🔔/☑/📋/媒体卡/回答），按行勾会删出孤儿行、下次
  `groupMessages` 把它们挂到邻居回合上＝"删了一半还删错了"。取数单口径
  = `unitMessageIds`（`TurnUnit.memberIds` 补齐全回合行）；单元级纯函数在
  agent_workflow（`selectAllUnits`/`invertUnitSelection`，**整组翻转**），
  一比一场景（会话）用 `lib/widgets/selection_ops.dart`，两边刻意不共用一个
  函数（形状不同，共用只会互相将就）。删除走新公开 API
  `ChatNotifier.deleteMessagesByIds`（storage 广播 → 列表自动重查 + 刷会话条数），
  本会话生成中拒绝删（流式行删了会原地复活）。回归：
  `test/widgets/message_selection_test.dart`（11 例）、
  `test/widgets/conversation_selection_test.dart`（6 例）。

- **OpenCL MoE：app 内双跑审计器 + 定罪三连（2026-12-19）**：①`GGML_OPENCL_MOE_GEMM_AUDIT=1`
  gemm 结果同队列 clone→fallthrough gemv→出口对拍，`[GEMM-AUDIT] name/shape/NMSE/bad/poison`
  逐节点定罪（本轮定罪 ffn_down 44/44 的武器）；毒区实验（gemm 前目标区填 `0xDEADbeef`，
  clone 毒残留率区分"写错地方/真算术错"）。②probe 真权重上机器：`MOE_PROBE_WGGUF`/
  `MOE_PROBE_WTENSOR` 标准 gguf 读取器直读设备模型抽真量化字节灌入金标（合成数据三隐形面
  补最后一面）。③`GGML_OPENCL_MOE_GEMM_SHAPE=any` 追凶调试键（默认=手术态）。④新金标形
  `I3X-U16-down-tok64`（复刻 app down 真形，参考阵 4.3GB 可行域）。

- **测量口升级（2026-12-19）**：measure ack 新增 `tFirstToken`（prefill 正式判据
  tFirstToken−tLoadDone，1K tok ≤10s 可直测）+ 请求侧 `maxTokens` 截断（QA 轮不再全量
  生成）。判例配套：conf 单行多 env=整行一键（applied 日志可验尸）、install 必见 Success。

- **OpenCL dense q4_K 分支路标（门 0.5 前置，2026-12-19）**：`R8-DENSE-Q4K-TOK4`
  （out-like q4K K2048/N8192/tok4 GPU NMSE=20.03，dspark spec-verify 前置雷）四候选路
  （coopmat/bin_ila/coopk_dp4a_narrow/generic）一次性 WARN 路标落地（`e8096ec7`），
  probe 重跑即点名凶手核。

- **R5 双机金标（2211133C/Adreno740/E031.41.03.64）首启（2026-12-19）**：probe 七件套
  建台（libomp NDK 补件 + vendor `libOpenCL.so.1` 软链判例），REAL/I3X/I4XS/BIG/U16 族
  19 形 GPU NMSE=0；fused-topk 金标行欠账在册。

- **OpenCL MoE：q6_K/iq2_xs gemm 双臂转正默认开（R11c 转正轮，2026-12-18）**：
  真机金标全绿（q6_K 双路六形 0×6 + i2x gemm 首真跑）后，两开关由"默认关显式开"
  转正为"默认开 + `=0` 急刹"（`GGML_OPENCL_MOE_GEMM_Q6K`/`_IQ2XS`，同 ixxs R9
  判例形 `!e || e[0]!='0'`）。probe 类型开关分流与 SO 真源同步。注意：现模型
  （iq3_xxs 版）实测无 iq2_xs 专家（GGUF 张量普查实锤，9.5% 旧说法已修正），
  iq2_xs gemm/gemv = 含 iq2_xs 专家模型版本的能力储备；q6_K 双路同属**能力储备**
  （当晚 GGUF 权威普查修正：现模型 81 专家张量 = iq3_xxs 79% + iq4_xs 13% +
  iq3_s + q5_K，**无 q6_K/iq2_xs 专家**，早期"q6_K×2=2.4% 真实收益"说法系自写
  parser enum 错位产物，判例入册=GGUF 普查必用官方 gguf-py）。debug APK buft-probe 真机定罪 = 全专家
  0 CPU 行 + GATE-FAIL 0 + 11.2 t/s 带内。

- **OpenCL 质量审计轮（R11d，2026-12-18）**：五项欠账审计四闭。①get_tensor 8 处
  SoA 回读补 3D 守卫（IQ2_S×2/IQ2_XXS×2/IQ1_M/IQ1_S/Q1_0/Q2_0，2D 短路恒真零
  扰动）+ 全类型 set/init/free/realloc 维度分支普查零漏；②新核族四臂注册
  `CL_CHECK_SOFT_ADRENO` 与 dispatch 判 null 对称审计通过；④iq3_s GPU 位提取对
  CPU `dequantize_row_iq3_s` 逐点一致（块偏移/shift 律/kmask/grid 字节序）；
  ⑤env 开关注册/派发全走 `tongyi::*_gemm_on()` 唯一真源，契约错位族免疫。
  ③崩科扫描战果：CLBUILD 设备编译探针上线（附校准法：活核 err=0 对照必做），
  **拦截 R12 预置 `gemm_moe_iq3_s_f32.cl` 出生即坏**（克隆漏抄 dotx8/REGC/TILESIZE
  三连环，接线即 app 崩）；残病 = float32 隔离必崩 vs 绿核同语句绿的编译器行为
  对峙，正式挂起（R12 非关键路径，down×3 已由 R1 batched raw 清零）。探针自伤
  判例入册（build log 的 device 参数误传 plat）+ 分段二分纪律（括号平衡 +
  语句边界断点）。

- **OpenCL MoE：app 定罪收官 + buft-probe 盲区判例升级（R11c 定罪轮，2026-12-18）**：
  debug APK（GGML_LOG_INFO→logcat `llama` tag）真机定罪 = 现模型全专家 MUL_MAT_ID
  **0 条 CPU 行**（iq3_xxs 276+132 / q6_K 108 / iq4_xs 48 / iq3_s 18 / q5_K 在册），
  GATE-FAIL=0，decode 11.2 t/s（R9 基线 11.9 持平带内）。**新判例：buft-probe
  "0 CPU 行" 的前提是该张量被 GPU buft 查询过（加载窗合成 op `src1.ne[2]==512`）——
  层级/张量级缺席不打任何行**，定罪必须配 GGUF 张量普查交叉验证（本案 `exps=81=27×3`
  实锤 blk.0 为 dense 首层无专家，**现模型无 iq2_xs 专家**；R11c 转正行的 iq2_xs 9.5%
  权重说法据实修正——iq2_xs gemm/gemv 金标为含该型专家模型版本的储备能力）。
- **OpenCL MoE：q6_K 双路真机打通 + 双假绿破案（R11c，2026-12-18）**：
  q6_K gemm（`gemm_moe_q6k_f32.cl`）+ gemv（`gemv_moe_q6k_batched.cl`，scalar-l
  安全形绕 E031.47 `Custom lowering 90` 崩科）六形真机金标 **GPU NMSE=0.000000×6**；
  i2x gemm 三形首次真跑 `0/0/1e-6`。**双假绿判例（金标纪律级）**：① R10 时代
  autogen `gemm_moe_iq2_xs_f32.cl.h` 为 8 行 stub（生成器对 210KB 内嵌表大文件静默
  失败）= i2x gemm kernel 从未注册 = "金标 0" 实为 generic mul_mat_id 慢路背锅
  （buft-probe 盲区判例的 probe 侧同构）——新纪律：**quant gemm 金标必须带核存在性
  反证**（`[R?-GEMM] ACTIVE` 日志 + cl.h 行数闸）；② `dotx8_reduce4` 宏在 i2x/q6k 核
  拷贝时被截为 4/32 行（缺 s4-s7 三象限 + `c_reg += convert_float8(acc8)` 收尾）=
  gemm 核出生即输出 0，靠 ①的 stub 掩盖未暴露——新纪律：**新核与参考核做整文件
  difflib 对质（非仅 kernel 体），宏/表/辅助函数全覆盖**。**E031.47 崩科判例集**：
  `int8_t` 不存在（用 `char`）；half16 双位组件 `r.s10` 被解析为 s1+s0 重复（拆
  lo/hi half8）；同 l-迭代 ≥2 个独立 shift-mask-or 值装配 ×4 展开触发无诊断
  `Custom lowering code ... instruction 90`（scalar-l 形绕行，`MOE_PROBE_CLBUILD`
  设备端秒级编译器探针二分定位）；vload_half 大 offset 换 `as_half` 字节组装。
  **q6_K k16 判例**：`k16 = sub*2` 必须 `(sub&7)*2` 块内掩码（i2x `ib=sub&7` 同判例，
  单 sb 形 K256 掩盖、多 sb K512/K2048 崩 = 金标形须含 ≥2 sb）。probe 组过滤补全：
  run_shape/run_bench 类型开关分流（iq2_xs/q6_K 形在 env 关时跳过，防顶层契约 ABORT
  = B 轮 46049 / C 轮 45998 案）。五闸：A 六形 0×6 / i2x 0×3 / B 默认关 28 形零扰动
  （除在册 DENSE tok4 雷）/ C UNI finite 全绿 / CLBUILD 工具链在册。
- **OpenCL MoE：iq2_xs gemv batched 双臂 + q6_K gemm（R10b/R11，2026-12-18）**：
  R10b `kernel_mul_mat_id_iq2_xs_f32_batched`（与 gemm 核同文件共享内嵌表，decode/
  小图 gather 臂，R6 sort-perm/identity-perm + 2D 显式 lws 族判例）+ 路由表 tok 门
  放开 = iq2_xs 8 张 prefill+decode 双路 GPU 化真机全绿（10 形金标 NMSE≤0.000001，
  `[R10-GEMV] ACTIVE` 实跑；half 累加尾差 ≤1e-6 判过判例：NMSE 线与量化噪声间
  两量级，ixxs 绝对 0 是值域全落 half-exact 的运气，追 0 需弃 half dot = 倒挂）。
  UNI `-nan` 悬案破案 = quantize_row_iq2_xs 对 UNI 靶专家（e3）偶发非有限 d 块
  （CPU/GPU 双侧同步 nan = 逐块语义一致反证）→ probe finite 重采样。
  R11 `gemm_moe_q6k_f32.cl`（down×1+up×1 = 2 张 ≈2.4% 权重，家族收尾件；210B/块
  ql[128]+qh[64]+int8 scales+d@208 恒偶 vload_half——与 iq2_xs 74B 奇数 stride
  字节组装成"同族两形态"判例；Q6_K=14 ggml.h 实锤免试错；q6_k SoA set/get_tensor
  预加 3D 守卫 = 上轮 dev=0 案提前排雷；route-test pin 16 行 0 fail；判例：route-test
  假绿危险 = g++ 失败跑旧 binary，rm -f 前置）。R11b `gemv_moe_q6k_batched.cl`
  （decode/小图 gather 臂，母本 q5_K gemv 核三判例全继承：vload4 offset 语义雷/
  禁 &vector_elem/零 helper；表 tok 门放开 = q6_K prefill+decode 双臂 GPU 化就绪，
  六形金标待 K90 收网；topk 族测试 2660009/0 首跑 = 表变更不伤 R2 fused topk）。
  判例：heredoc 报错时脚本可能已部分执行——落盘必须复查（R11 曾双插 Q6K 组夹坏
  Q5K 组，已去重）。R12 `gemm_moe_iq3_s_f32.cl` 预置
  （image 表法复用 backend 常驻 iq3_s_grid_image，prefill 提速项——iq3_s×3 自 R1
  gemv batched 已在 GPU，账面"欠账"系 gemm 未覆盖之误记，已在台账澄清）。

  - **OpenCL MoE prefill GEMM：iq3_s gemm 臂接线（R12，2026-12-18）**：
   `kernel_gemm_moe_iq3_s_f32`（8dbb6f84 出生即坏案破案核，= down×3 ≈4% 权重）
   派发四件套落地：RouteContext.`iq3s_on` + 注册段（`tongyi::iq3s_gemm_on()`
   唯一真源，新核纪律 = **默认关** `GGML_OPENCL_MOE_GEMM_IQ3S=1` 显式开）+
   is_iq3s 双臂 gate（gemm: tok≥MIN_TOK(64) & M%64==0 & 核+i3x 三件套；否则
   静默落 R1 gemv batched = 正确性路径不变）+ gemm 臂（q6k 臂克隆，差异 =
   raw_nb 110B/块 + 11 参含第 2 参 grid_img 复用常驻 `iq3_s_grid_image`）。
   **K90 金标双证同轮**（i3sg4）：`[R12-GEMM] ACTIVE K=2048 M=512 E=160 tok=512
   cols=8192` 派发铁证 + 三形 tok64 GPU NMSE=0.000000/0.000000/0.000001（K256
   边界形，低于 CPU 参考噪声 0.000025）。判例三条入册：①patchelf
   `--replace-needed` 源名精确匹配（`libOpenCL.so` vs `.so.1` 差一字符静默不替换，
   改后必 `--print-needed` 复核）；②设备调试目录禁盲 cp——`cp stub libOpenCL.so.1`
   覆盖 device kit 真件致 "platform IDs not available"（主机 kit 副本恢复）；
   ③probe 分流钩子插入后 `grep -c` 验落点（apply_patch 短锚撞 run_bench/run_shape
   同名串 = 分流全进 run_bench，I2X 组漏网 quantize 内存压死，shell RC=0 假绿）。
   route-test 42620/0、topk 2660009/0 回归绿；**app 上机三判据过**（debug APK
   真 prompt）：`[R12-GEMM] ACTIVE K=512 M=2048 E=160 tok=69 cols=1104`（down 形状
   app 首跑）+ GATE-FAIL 0 + ack `ok=true error=none`。判例追加：日常机装包前必核
   现装 variant——误装 release 覆盖 debug = measure/buft-probe 全 debug-only 静默
   失效（同版 install -r 恢复）；measure_cmd 真路径 `/storage/emulated/0/TongYiLite/`
   （2s 轮询消费，am start extras 对常驻进程无效）。转正待测量窗数据（同 R11 纪律）。

  - **OpenCL MoE prefill GEMM：iq2_xs token-tile 核（R10，2026-12-18）**：
  `kernels/gemm_moe_iq2_xs_f32.cl` raw 直读 74B 块（d/qs 全字节组装 = 奇数
  stride 对齐雷；qs u16 = 10bit 码查 iq2xs_grid 512×8 表 + 7bit 索引 ksigns
  符号掩码 + scales nibble 双 db），设备表内嵌 const（WebGPU wgsl 权威同源
  dump），dotx8/TILE/emap/ragged/WR 骨架与 R9 核逐行同构（half16 半块）。
  **战役最大发现**：路由表从无 iq2_xs/q6_k 行 → MiniCPM5 的 8+2 张专家权重
  一直在 **CPU** 上跑；OpenCL buft-probe 看不见非本后端节点，"0 CPU 行"判据
  存在盲区（判例入册）。三层门全接（路由表准入行 `mmid_iq2_xs_gemm` + 顶层
  q3_K 家族契约入口 + batched gemm-only 分流），初版默认关，R11c 已转正默认开 +
  `=0` 急刹（见上方转正条目；现模型无 iq2_xs 专家 = 能力储备定位），decode 臂
  batched gemv 已注册在册。破四连环雷入册：注册误挂 q6_k program 段
  （SOFT_ADRENO 吞 -46 = kernel 静默 null）→ 独立 program 段；env 注册/派发
  双 static 各自缓存错位 → `tongyi::iq2xs_gemm_on()` 唯一真源；set_tensor
  五处缺 3D 守卫（dense SoA planes 劫走 3D 专家 extra，`dev=0` 案，ixxs
  判例镜像）；probe 侧 `ggml_quantize_chunk(iq2_xs)` 断言 imatrix（全 1 阵
  满足，金标自洽不依赖量化质量）。真机金标：`[R10-GEMM] ACTIVE K=512
  M=2048 E=160 tok=64` + GPU NMSE=0.000000×2 形 + 0.000001×1 形（down；
  iq2xs_grid 值域 8/25/43 较 ixxs 大 3 倍的 half 取整尾差，数值无害级，
  WORSTIDX 追 0 在途）。route-test pin 15 行 0 fail。

  - **OpenCL MoE prefill GEMM：iq3_xxs token-tile 核（R9，2026-12-18）**：新核
  `kernel_gemm_moe_iq3_xxs_f32`（`kernels/gemm_moe_iq3_xxs_f32.cl`）移植
  `gemm_moe_q4_k_f32_ns` 家族骨架（TILE M64×N32tok×K16 + `__local half4 shared_b` +
  dotx8_reduce4 + float32 reg_c 四象限 + ragged skip + out_idx scatter），权重 **raw
  块直读**（98B=d+qs+sas 块行主序，gemv 核寻址镜像，**零额外内存**）。打包链复用
  R6 perm：`kernel_moe_i3x_tilebase`（分桶计数 align32）+ `kernel_moe_i3x_scatter`
  （post_router/emap）+ `kernel_moe_reorder_b`（激活聚簇，quant-agnostic 复用）。
  开关 `GGML_OPENCL_MOE_GEMM=1`（**默认关**，`GGML_OPENCL_MOE_GEMM_MIN_TOK=64`）；
  dst 洞列走 host zero-fill（= gemv 核零填语义等价）。**K90 真机
  `I3X-prefill/down-tok512-u16` 154ms→36.3/39.7ms（4.2×）、K256 19→6.5ms、
  decode tok1 544µs 零扰动；金标 tok64×3 形 `worst over 512 slots` GPU NMSE=0.000000
  （含 UNI 双审）**；真机 app 终证（被动 logcat 收网，用户自然使用抓到）：
  `ggml_cl_mul_mat_id_batched: [R9-GEMM] ACTIVE K=2048 M=512 E=160 tok=512
  cols=8192`（app topk=16）+ 同窗 buft-probe 1450 行 **CPU 行 = 0** + 解码窗
  **pool-8 jiffies = 0**（推理线程仅 3.7% CPU）+ 用户 UI prefill 体感
  **22.5s→~12s（≈1.9×）**。测量判例入册：A/B 脚本被 kill 遗留 vk_flags.conf
  会把开关摁死制造整轮假数据（模板 `tool/r9_ab_v2.py` 内建 atexit 必清/
  load 里程碑后再发命令/同机背靠背三纪律）。战役判例两条：①R8 定罪 gemv 式核 tok512 dequant/FMA-bound
  （K 比例实验严格线性，42% ALU 峰值），token 维 tile 复用是唯一解；②**平面版判死
  （R9-RAW-DIRECT）**：`{qs,sas,d}` SoA 平面 = 权重全量副本，整模 68 专家张量 ≈
  +6.4GB → K90 app OOM 崩（probe 少张量金标测不出 = 验收盲区）——新纪律：**上机前
  必须过整模内存预算闸**；q4_K 家族本就 raw 直读，平面系 dense 家族错搬的伪前提。
- **OpenCL tiled MoE 核四轮全灭与 gemm 定向（R8，2026-12-17）**：原创 token-tile
  核四轮迭代（v1 local 协作 604ms / v3 wave-local 914ms / v4 寄存器复用 spill
  6857ms / v5 grid 对调 203ms vs gemv 基线 154ms）全部败于 E031 调度墙（local-
  barrier 流水线与大寄存器 TILE 形态毒杀），tiled 资产 `GGML_OPENCL_MOE_TILED`
  默认关休眠；**K 比例实验定罪 dequant/FMA-bound**（K256 形 18.97ms≈154/8.1 严格
  线性 → gemv 已在 42% ALU 峰值，y/权重流量模型被 v5 否决）→ 正解定向 = 移植
  q4_K gemm 家族（R9 落地）。遗产：sort perm 8 对齐洞填 0（gemv 零扰动）、probe
  bench 通道（`MOE_PROBE_BENCH_ONLY`/`MOE_PROBE_UNI`）、暗雷在册 **R8-DENSE-Q4K-
  TOK4**（q4_K dense tok4 NMSE=20.03 既有漏计，app logits-last-only 不触发，MTP
  启用前必修）。
- **OpenCL prefill chunk 32→512（R7，2026-12-17）**：MoE 批图 chunk 上限经 JNI
  `g_prefill_chunk_cap` 参数化并提至 512（`TONGYI_UBATCH=512` 通道），prefill
  **20.7→30 t/s（+45%）**、decode 9.5→10.3 t/s 无回退；release v8 装机实测过
  GATE-FAIL 0 / buft-probe 0 CPU 行闸。tok512 大形无 CPU 金标（34GB 不可行）=
  以 tok64 金标 + UNI 双审 + 真机文本对账担保（R7 判例口径）。
- **OpenCL batched MoE prefill L2 复用 perm（R6，2026-12-17）**：raw batched 三型
  （iq3_xxs/iq3_s/q5_K）prefill 图接 q3_K P3 同款专家分桶排序（`tyl_moe_sort_build`：
  hist/scan/scatter 三件套，每图列序按专家聚簇 → 同专家权重块 L2 复用）；decode 臂传
  backend 常驻恒等表——**核侧 perm 永不为 NULL**（E031.47 perm-miscompile 判例绕行，
  对照 q4_0/q4_K 撤参数旧案）；A/B 开关 `GGML_OPENCL_MOE_PERM=0`=恒等（逐字节旧行为）。
  K90 金标 39 形状 0 FAIL，3 个新 tok64 大 batch 形状 `worst over 512 slots` **GPU
  NMSE=0.000000**；同 app A/B：prefill 37.5s vs 35.5s（噪声级，8-token 实际批上排序无肉），
  **perm 保留**（decode 零扰动 + 真大 batch 白赚）。战役翻案入册（R6-OVERTURN）：用户
  "prefill 才 20"体感 = **UI t/s 口径（输出÷总耗时，prefill 计入）+ 首 Tok 50-66s 空窗**，
  prefill 批图吞吐与 decode 11.4-11.7 tok/s 均无灾难；后续战场 = 首 Token 体验专项。
- **OpenCL batched MoE 收 IQ3_S + Q5_K 量化（R1/R3 全 GPU 收官，2026-12-17）**：新内核
  `kernel_mul_mat_id_iq3_s_f32_batched`（`[E][M][K/256×110B]`）与
  `kernel_mul_mat_id_q5_k_f32_batched`（`[E][M][K/256×176B]`，SoA 平面免装填、raw 块直读）入列
  batched 家族（独立 program + soft-adreno 注册，E031 纪律；iq3_s 复用 grid 表，q5_K
  d/dmin 走 `vload_half(0/1)` 直读——`&vector_elem` Adreno 编译拒判例绕行）；路由表
  `mmid_iq5k` 行 + 刹车门 `GGML_OPENCL_MOE_Q5K=0`（默认 GPU，平反案 Q5K-EXONERATED：
  K90 五轮"挂 GPU"实为 HyperOS system_server 级联崩溃，守望 logcat 铁证，非内核之罪）；
  `set_tensor` Q5_K SoA 3D raw 放行。真雷判例两条入册：OpenCL `vload4(offset,p)` 读
  `p[4*offset]` 语义越界（host harness guard-page 实锤，修 `vload4(l>>2)`）、`&vector_elem`
  取址编译拒。主机对拍 **42618 例 0 fail**（表规模 pin +2）；K90（Adreno 830 / E031.47）
  金标：I3S 4 形状 + Q5K 5 形状（含 TINY 引信）× `MOE_PROBE_UNI` 同征双审
  **GPU NMSE=0.000000**；装机 buft-probe 747 行（MUL_MAT 504 + MUL_MAT_ID 243）**CPU 回退
  0 行 / GATE-FAIL 0**——`blk.27.ffn_up/down_exps` q5_K 全落 GPU，MiniCPM5-15B-A2.5B 专家
  **100% GPU**；App 实测纯解码 **7.7 → 11.4–12.0 tok/s**（+48~55%，超 10–11 预判）。
  `GGML_FUSED_MOE_TOPK=1` A/B 同文对照：首 Tok 8.4→8.1s、decode 11.4→11.7 tok/s（双正向）。
  欠账在册：pool-8 纯解码窗差分、launch-tax 打点静默、740（E031.41）iq3_xxs/q5_K 双机补验。
- **OpenCL batched MoE 收 IQ3_XXS 量化（S1 归因③，2026-12-17）**：新内核
  `kernel_mul_mat_id_iq3_xxs_f32_batched`（独立 program + soft-adreno 注册，E031 纪律）直读
  `[E][M][K/256×98B]` 原始块布局（零 repack），grid 表走 backend 常驻 `iq3_xxs_grid_image`
  （规避 Adreno `__constant` 热区误编前科）；`set_tensor` IQ3_XXS SoA 分支加 3D 专家 raw 放行
  2D 门（活分支 + 死孪生逐字同步，防指针错读）；路由表 `mmid_iq3_xxs_batched` 行 +
  admission/resolve 双镜像 + `RTYPE_IQ3_XXS` 编译期数值钉，主机对拍 **283500 例 0 fail**
  （表规模 pin 11→12）。K90（Adreno 830 / E031.47）金标：`moe_probe4` IQ3_XXS 4 形状
  （MiniCPM5 真形状 gateup/down + K256 边界 + tok4 预填充）**GPU NMSE=0.000000** ×
  `MOE_PROBE_UNI` 同征双审；App 实测 MiniCPM5-15B-A2.5B-IQ3_XXS（160 专家）纯解码
  **1.7 → 7.7 t/s**（549 tok/70.6s 去停顿口径，App 表显 8.3，秒内 burst 7–9；
  buft-probe 专家张量全量落 GPU，GATE-FAIL 0）。
  740（E031.41）同金标补验在册未销。
- **媒体生成智能体（图 / 音乐 / 视频）**：三层结构 —— 语义工具
  `generate_image`/`generate_music`/`generate_video`（模型只见意图，不接触节点图）→
  具名工作流 `argBindings`/`fallbackBindings`/`presets`（绑到 `节点id.输入名`，
  **不做单位换算**）→ 后端 `comfyui`（节点图真提交 `/prompt`）/ `acestep`（X-THEATER）/
  `unsloth`·`generic`（请求体预设型）。图与视频走 ComfyUI、音乐走 ACE-Step。
  入口：聊天页左栏「媒体后端（图/乐/视频）」图标（「会话」下方，唯一入口，设置页无对应 Tab）；
  斜杠命令 `/图`·`/图片`·`/image`、`/乐`·`/音乐`·`/music`、`/视`·`/视频`·`/video`
  直连品类并支持 `--flag`（按 token 长度降序匹配，避免 `/图片` 被 `/图` 抢走首字；
  光杆 `/图` 不劫持）。装机可用 `Download/TongYi-Lite/tongyilite_media_config.json`
  预配（按内容摘要去重，同一份只应用一次）。
- **视频像素预算**（`lib/models/video_budget.dart`）：单卡 16G 上等待时间基本由像素量
  决定（5060 Ti 实测 768×512 ≈ 246 s、1216×832 ≈ 812 s），默认预算 ≈0.42MP，超预算
  **只向下**吸附到档位、尺寸对齐 16 倍数、`width`/`height` **必须成对收**（只收一个会
  把宽图压扁），且**改过必须告知**（原值/新值/原因/调整出口），预算内不多嘴；
  哨兵 0 = 关闭（大显存机器）。真机验证：模型要 1216×832 → 实际写入 384×256 并如实回执。
- **应用内视频播放**（`lib/widgets/video_preview.dart`）：卡片内联播放 + 全屏；
  `initialize()` 可能永久挂起 ⇒ `kVideoInitBudget` 超时降级到系统播放器，重复挂载去重。
- **装机带图把手 `sendOnStartImage`**：MIUI 相册在无障碍树里是空 `content-desc`、
  输入法吃 Enter，"上传图问模型"此前只能肉眼点；预配校验路径存在后替用户附图，
  走的仍是用户那条 `_sendMessage`（含视觉门禁与消息投影）。
- **后端 / 工作流各自可停用（默认开启）**：`MediaWorkflow.enabled` 补齐与
  `MediaBackend.enabled` 对称的另一半。面板里每条配方的 ⋮ 多一项「停用这条 / 启用这条」，
  编辑对话框多一个「启用该工作流」开关；停用的条目整行压暗、摘要写「已停用」、星标不亮，
  而节点图与参数绑定**一个字都不动** —— 想临时绕开一条配方不该靠删除（节点图十几万字符，
  删了要重贴）。选型口径：自动选型**只在启用的池子里挑**，其中**该介质设为默认的那条第一优先**；
  于是把出厂播种的「出图 / 配乐 / 短片 · 默认」空壳停掉，用户自己配的真配方立刻顶上，
  哪天开回来它还是默认。显式点名一条被停用的配方或后端时，报错明说「已被停用」并给出
  ⋮ 里的开回路径，不许回「找不到」（配方又没删，报找不到等于说用户把配置弄丢了）；
  该介质配方全停用 → 点名是哪几条；支持该介质的后端全停用 → 说「都被停用了」而不是
  「没有后端支持」（后者会让人去翻能力勾选）。工具 description 里的「可选工作流」与
  输入框的图/乐/视快捷键同样只认启用的 —— 列出来就是怂恿模型去点一条注定报错的路。
- **Nanbeige 4.3 3B 上架（官方 Q4_K_M，目录 43 → 44 条）**：南北阁 2026-12-09 开源
  （Artificial Analysis 20B 以下开源第一），Nanbeige 官方 GGUF 仓
  `nanbeige/Nanbeige4.3-3B-GGUF`，modelscope / hf-mirror / huggingface 三镜像；sha256
  13e6af49… 自算（字节数 2793675360 与 HF/ModelScope 两镜像 API 实测一致）；
  2.60 GB / minRam 3840 MB，族内推荐档，tags「512K 上下文」「官方量化」；
  test 计数断言 43→44 与 nanbeige4.3-3b 新族断言同步，model_catalog_test 全过。

### Fixed

- **「上传图片提示当前模型不支持视觉」**：端点实测支持视觉（vLLM 回包
  `multimodal_tokens.image=988`），真因是 `visionCapable` 声明位默认 false 且用户无从
  从此处纠正。三处修：① `apiModel` 合并原先**无条件覆盖** `incoming.visionCapable`
  （`fromJson` 对缺失键取 false）⇒ 推一份没写该键的装机文件会**静默关掉用户勾过的
  「支持视觉」**（`thinkingEffort`/`thinkingFamily` 同病），改 `containsKey` 才覆盖；
  ② 只读警告改为就地 `SnackBarAction('开启视觉')`（与设置页同一份数据、同一写者）；
  ③ 措辞如实化：「未声明「<名字>」支持视觉…（只是没勾开关，不代表模型不行）」。
- **视频时长帧数换算错误**：`MiniMaxH3ImageToVideo.length` 官方 `min=5 step=17`，
  5 秒应填 **124 帧**，原先教的 125 不在 17k+5 网格上、会被节点向上吸成 141
  （实测播成 5.875 s）。现按官方网格给出 124 与「精确 5.0 s ⇒ `length=124` +
  `CreateVideo.fps=24.8`」。**规矩**：任何"教模型怎么填数"的文案必须从 `/prompt`
  校验回包或节点定义抄，不许自己推公式。
- **新建配方时勾「设为该介质的默认」不生效**：`upsertMediaWorkflow` 里"清同介质旧默认"
  的循环按 `j != i` 排除自己，可新增条目的 `i == -1`、实际落在列表末尾 ⇒ 条件对**它自己**
  也成立，于是新建即默认的那条被自己 demote 成普通配方（装机文件里带 `default` 的配方同理
  中招），表现为"存完了它并不是默认、跑的还是旧那条"。改为按真实下标排除；这条是补
  工作流停用开关时新写的 provider 测试顺手逮出来的，钉子见
  [`test/providers/settings_provider_media_test.dart`](test/providers/settings_provider_media_test.dart)。
- **`SettingsNotifier` 两份首帧加载并跑**：构造里调一次 `_load()`，`late final _loadedFuture`
  被首次访问时又触发一次，两份加载赛跑、谁的 `await` 后落地谁盖 `state` ⇒ 刚写进去的配置
  可能被后完成的那次 load 抹回出厂值（媒体面板的 widget 测试就是这么静默变成空列表的），
  并且加载里 `migrateSshSecrets` 这个**带写副作用**的步骤被并发跑了两遍。构造现在只触发
  `_loadedFuture` 那一次，`ensureLoaded()` 从此真的等价于"设置已就绪"。

### Changed

- **媒体后端面板重排（简约化）**：一屏说完一件事，重复字段与常驻废话一起砍。
  ① **去重复**：后端名里已写物种就不再补后缀（截图里的 `ComfyUI · ComfyUI`、
  `ACE-Step · ACE-Step` 消失，物种改由左侧图标承担）、配方标题去掉「· 图片」与
  「★默认」字样（介质看图标、默认看实心星）、探测结论**只在不通时**出现；
  ② **一行一件事**：`ListTile` 换成紧凑行，地址（去 `http://`）· 能力（单字
  `图/乐/视`）· 探测时间收进同一条摘要，异常才多一行橙色告警 —— 尾部三个
  `IconButton`（≈144dp）换成一个 ⋮ 溢出菜单（探测 / 启停 / 复制地址 / 删除），
  地址不再折成三行；③ **废话折叠**：口令说明书、旗标清单、批量装机、旧图像通道
  状态四段灰字收进底部「说明」折叠区（默认收起），旧通道**只在真开着时**才报，
  「新增后端/新增工作流」两整行按钮上移到段落头右侧。对话框同步瘦身：类型说明
  一人一句话、三个「默认模型名」折进「默认模型名（可空）」、介质与使用后端并排。
  钉子：`test/screens/media_gen_panel_layout_test.dart`（7 例，含空态）。

### Removed

- **NPU 线（三 U 混合架构实验线）收线归档**：App 域 QNN/HTP `deviceCreate` 判死（SELinux 0x36b1，
  targetSdk 34→27 逃生门已试并回滚）、NPU prefill 带宽墙（4K 140.7s / 8K 604s TTFT）、NPU decode
  结构死（0.009 t/s @64K）与功耗/token 未测——项目预注册 gate 未过 ⇒ 降档观察档，GPU 为主。
  摘干净：`hybrid_bridge.dart`、`hyb_jni.cpp`/`hyb_feeds.*`/`hyb_kv_bridge.*`/`tongyilite_engine.h`、
  `NpuAssets.kt`、`assets/npu_libs/`、QNN 五 jniLibs（APK −16.5MB）、设置开关
  `hybridPrefillEnabled`/`hybridViaShell`（旧 settings.json 键静默忽略）与「NPU 混合调度」设置卡
  全部删除；`npu-line/` 冻结脚本与私有 docs 实录保留（判卷、relight 配方、`qnn_gqa_patch.py` 归档
  在 `E:\_archive\TongYi-Lite-NPU线_2026-11-24\`）。

---

## [0.4.1] — 2026-12-13（versionCode 38）

### Changed

- **Strata 第二引擎 OpenCL 移植入主干**：third_party/strata 引擎拷贝入库＋opencl-stub
  补 clGetContextInfo（android 交叉编 undefined symbol）；GDN 缓冲注册批 RUN H 生效
  （state miss 全灭、gdn_step 66 核上腿）＋o.pos clreg＋SIGSEGV 三修归零＋F1 写同步
  （Adreno 拷贝语义）。口径：任务范围 82 sites 46.3%／运行时加权 55.9%（1160/2074）；
  交付 54%；三闸待（RUN I 新面／id=0+G6／首读归因）；APK 在制。
- **版本号三处同步 0.4.0+37 → 0.4.1+38**：pubspec 单一真源（发版时已落）＋ About 页
  `_appVersion` ＋插件宿主 `kPluginHostAppVersion`——发版时漏掉的两处此处补上
  （version_consistency 钉住，漏同步=红）；JNI 横幅 `BUILD 20261209 V0.4.0` →
  `BUILD 20261213 V0.4.1`（同为陈旧串，纯日志，0.4.0 批同判例）。

---

## [0.4.0] — 2026-12-09（versionCode 37）

### Changed

- **llama.cpp fork 基线升级 v0.9.0 → v1.1.1**（`third_party/llama.cpp`，上游锚点
  `cd959bae9` → `1579b02545`；P1 树级换基 3243 文件 + P2 三方合并（`git merge-file --diff3`）
  116 文件 + P3/P4 适配）：
  - **API 漂移适配（P4 编译门）**：`build_moe_ffn` 双重载对齐 v1.1.1（21→18 / 26→23 参，删
    `up/gate/down_exps_s` 死参数——全树 94 个模型调用点中 argc 16-18 者均按 v1.1.1 语义在这
    三位传 `selected_experts_in/post_exp_norm/post_exp_norm_eps`，无一调用方传 `_s`）；fork
    `build_lora_mm_id` 保留实现（plain `ggml_mul_mat_id` + 手动 w_s 缩放路径，shipping 恒
    nullptr 行为不变），签名恢复 `w_s/slots` 默认值——纯上游 3 参调用点（granite-switch /
    k2-horizon）直通过；minicpm5-moe `build_ffn` ×2 调用点 14→11 参（v1.1.1 删 up/gate/down_s，
    原实参均 nullptr，语义等价）；minicpm5-moe `build_attn` 12→11 参（v1.1.1 attn_kv 重载删
    `wo_s`）；clover-moe k/v 头数不匹配 repeat 块随上游迁移**整块删除**——`fused_gdn_ar/ch`
    机制 v1.1.1 已整体移除（cparams 成员 + probe resolve 均消失），上游自己的 clover-moe /
    qwen35 / clef 同区域全部删块，`build_recurrent_attn`（delta-net-base）在 v1.1.1 GDN op 层
    原生处理头数不匹配（P5 对拍验证点：clover/qwen35 prefill × num_k_heads≠num_v_heads；
    回退方案 = qwen3next 无门控条件 repeat 模式）。
  - **Vulkan 构建链修复（P4）**：v1.1.1 `ggml-vulkan` 真链 `SPIRV-Headers::SPIRV-Headers`
    （v0.9.0 未链该 imported target，路径检查从未触发），Generate 期
    `Imported target ... includes non-existent path` 命中组装脚本大写 `Include/` 与上游 config
    声明 `${prefix}/include` 的小写错位——按 v1.1.1 官方出口在 app CMakeLists 设
    `GGML_VULKAN_SPIRV_INCLUDE_DIR`，`tool/setup_vulkan_sdk.sh` 增补 `ln -sfn Include` 小写 symlink。
  - **KleidiAI**：vendor v1.32.0 恰为 v1.1.1 要求版本，`FETCHCONTENT_SOURCE_DIR_KLEIDIAI`
    覆盖机制不变。
- **版本号 0.3.9+36 → 0.4.0+37**：三处同步（pubspec 单一真源 / About 页 `_appVersion` /
  插件宿主 `kPluginHostAppVersion`），gradle 构建期派生不变，`test/meta/version_consistency_test.dart`
  钉住（README 徽章 / 本文件最新节 / 版本表同批跟进）。

### Fixed

- **About 页「推理引擎」显示陈旧版本串 `llama.cpp b11267`**：该串为硬编码，换树
  v1.1.1 后未同步——用户在设置页看见假版本（v1.1.1 升级轮用户当场发现）。现改
  `llama.cpp v1.1.1 (b12977)`（上游锚点 `1579b02545` 双 tag `v1.1.1`/`b12977`），并新增
  测试把 About 页引擎串钉到 `third_party/llama.cpp/CMakeLists.txt` 的 `LLAMA_VERSION`
  （`version_consistency_test.dart` 新节——换树漏同步直接红）；JNI 日志横幅
  `BUILD 20261016 V0.3.3` 同批更新为 `BUILD 20261209 V0.4.0`（同为陈旧串，纯日志）。
- **幽灵模型防御（2026-12-09 小米13 事故，用户当场发现）**：设备设置里
  `defaultModelId` 为历史残留（测试时代 `minicpm5-2b-q4k`——模型目录从未有过此
  id，磁盘孤儿文件却存在）→ 启动自动加载只查文件存在性、不查目录成员，孤儿模型
  每次开屏被静默加载占住内存；切换确认框显示裸 id（用户在模型列表找不到它，
  误认为「加载了列表里没有的模型」），而确认框取消路径静默中止零日志，只能靠
  「日志缺席」反推。四处最小防御：① auto-load 前校验 `defaultModelId` 目录成员
  身份，孤儿 id 跳过 + 留痕日志（`home_screen`）；② `currentModelName` 目录查
  不到时显示「未知目录模型（id）」而非裸 id（`model_provider`）；③ `loadModel`
  引擎忙拒绝路径补日志；④ 切换确认框取消路径补日志（`model_management`）。
  设备侧同步清理：小米13 孤儿文件删除（sha256 `4e8c75df…` 与目录任何档位不
  匹配，无法改名挽救，释放 1.5GB）+ 默认模型改由用户 UI 星标重设。

### 验证（四门收口——2026-12-09 单轮实机测试，全门通过）

- **编译门 ✅**：P4 五轮 ninja fail-fast → #5 BUILD SUCCESSFUL（GRADLE_EXIT=0 实取）；
  libtongyilite_jni.so 链接成功 = app JNI 对 v1.1.1 零缺失（P3 编译期终验）；740 TU
  `-O3 -DNDEBUG` 零不合格；KleidiAI vendored v1.32.0 双 FetchContent 变量实证；11 件 .so
  产物齐。构建日志归档：`docs/fork升级v1.1.1_P4日志/round1-5`。
- **内核门 ✅**：主机 route-test 合并树复跑双绿——`tongyi-route-test` **42611 pass / 0 fail**
  （一致性 252000 cases 全对拍 + 指纹 golden 含 known_bad/E17 + 普查 fixture + 小算子策略）；
  `moe-topk-route-test` **2660009 pass / 0 fail**（CPU 参考 == 图路径逐字节 × 1e5 随机
  logits）。真机侧 Adreno .cl 编译门：K40（E031.37）qwen35 OpenCL 腿全编译零 kernel
  compile error、小米13（E031.41）split-MoE OpenCL GPU 腿加载成功。
- **参数门 ✅**：双机 `[handleLoadModel]` 全参记录 + `LLAMA_MOE_BANK override -> 32` conf
  消费证明；n_batch/n_ubatch=512（split-MoE 小米13 收敛 512→4，bank=32）；
  flash_attn=disabled；KV F16 forced (OpenCL)；K40 MoE cap gate → 纯 CPU 标准图 =
  2026-12-07 设计行为（A6x 前代际 admission OFF），小米13（A7x）admission 通过 →
  GPU MoE 对照成立。
- **基准门 ✅（单轮口径）**：可执行腿 6/6 全绿——K40×3（minicpm5 CPU-gate 冷/热 1.1/1.6
  t/s、qwen35 CPU 5.2 / OpenCL 0.4 t/s、ling bailingmoe3 2.6 t/s）+ 小米13×3（nanbeige
  8.3 t/s、split-MoE qwen35moe GPU 1.3 t/s = 专家 I/O bound 84% 归因完整、ornith MTP
  3.9 t/s accept_rate 1.000）；内容锚点 6/6 完整（"1, …, 20" 全模式）。性能全条带机制
  归因（swap 压力 / 专家 I/O / 已知 GPU 慢族 / MTP），无未归因回归；旧树参考缺口 →
  绝对值 + 内部交叉口径记录。K90 安装/归零/机检完成，Clover 模型腿因用户通话中延期
  记录在案（hook #1 qwen35 侧已在小米13 实证）。
- **fork shipping 配置保持**：LLAMA_MOE_BANK=32 / LOOKAHEAD_PREFETCH=8 / TONGYI_NO_PREFILL_WARMUP=1 /
  GPU_SLOTMAP=0 / LOG_EVERY_STEP=1 / LAYER_ISOLATED=1；env 面零删减（P2 判例：env 开关必须原样存活）。
- 数据与判例：`docs/fork升级v1.1.1执行记录_2026-12-09.md` P5/P6 节 + `docs/fork升级v1.1.1_P5台账_2026-12-09.md`。

---

## [0.3.9] — 2026-11-09（versionCode 32）

### 🖥️ 智能体对话区重构（UI 三期：C 快赢 / A 治本 / B 交互）

用户反馈「布局乱、步骤到处乱跳、执行过程渲染丢失、执行中漏一堆原始字符」——评估定位到
**六个真相源并存**（SessionLog 事件流 / 500ms SQLite 轮询 / 单行覆写回答 / `+1000+n` 未来戳
🔧 行 / `T-(3+i)` 偏移 💭 行 / turnTrace 信封），逐源收口。完整评估与偏差记录见
[`智能体UI重构_落地记录_2026-11-09.md`](https://github.com/liangjianzeng/TongYi-Lite-docs/blob/main/智能体UI重构_落地记录_2026-11-09.md)。

- **A1 思考进唯一真相源**：主循环每步结束把非空思考快照落成 log-only 的 `agent/thinking`
  事件（`kEventAgentThinking`，不进模型上下文）——回合收尾未写完就崩溃不再整回合蒸发，
  下回合启动按事件补档成 💭 行（`thinkrec_$seq`，内容去重、时间戳取事件真实时刻）。
- **A2/A3 中间步文本不再被下一步覆写**：每步推进把上一步可见文本定格成 `MessageKind.stepText`
  独立行（文本取未节流快照，绕开 150ms 节流丢尾段），最终步天然不定格 = 回答行只留最终答案；
  live 走 `UiTimelineStepText` 时间线定位、历史走 turnTrace `step` 项定位（崩溃缺行渲染侧跳过）。
- **A4 杀 500ms 全表轮询**：`StorageService.messageChanges` 写路径广播 + 120ms 去抖重查，
  轮询降为 2s 兜底心跳（只防事件漏失，不再是刷新来源）。
- **B3 失败可见**：历史过程区渲染补 `error`/`notice` case（原 switch 只写 tool/think 的死分支）；
  `assistant/attempt` 失败尝试按发生位置落 error 项；回合级错误文案带失败码
  （`本轮执行失败（code）：msg`）。
- **B4 notice 槽位**：`TurnUnit` 加 `notices/todoCard/planCard`——内部信封
  （turnTrace/agentTrace/compactSummary）不再当通知重复渲染，🔔 子代理完成行进过程区；
  `todo_$convId`/`plan_$convId` 活卡按 id 前缀分流（kind 仍 text 保模型可见），回合尾清单
  upsert 不再把真回答挤出 answer 位。
- **信封改事件序重建**：turnTrace 按 `agent/thinking`/`tool/call`/`assistant/attempt` 的日志
  seq 走一遍即真实交错序（UI timeline 仅作 A1 事件缺失时回退）。
- **折叠条摘要与展开区同源**（发版后追加）：「执行过程 · N 工具 · M 思考」过去另取 DB 🔧/💭 行族
  长度，而展开区取事件投影信封——步答块/失败尝试/通知行不进数字、解析失败的 🔧 行被 `whereType`
  静默丢掉（卡片照出）、崩溃残留的 executing 行白计一笔，折叠条上必然"数不上"。改为
  `children` 与计数**同一趟遍历**产出（`_ProcessContent`），摘要按 `步/工具/思考/失败/通知`
  只报真正渲染出来的块。同批修掉两处：① live 刚收尾（无信封）那条回退把 timeline 的思考卡/步答块
  与 💭/stepText 行族**各渲染两遍**；② `steps.map(...).toList()` 的运行时元素类型是
  `ToolActivityCard`，往同列表 `.add` 步答块直接 `_TypeError`（列表字面量才带 `Widget` 元素类型）。
  行为锁：`test/widgets/turn_process_section_test.dart`（刻意让行族口径与信封口径互相矛盾，并逐个
  类型数展开后的块数与头部数字对齐）。
- **附带修复两个真 bug**：① 增量导入会把 🔧/notice/stepText 行当 assistant 文本灌进模型上下文
  （补 kind≠text 过滤，🔧TRACE 信封唯一放行）；② `kSubagentDepth` 原为全局 push/pop，fan-out
  并发兄弟子代理互抬深度、第 3 个后台任务被误拒（HEAD 靠时序侥幸通过）——改 **Zone 作用域**
  委派链深度（`runChild` 包回合、send_message 续轮跑在子代理自身深度），回归 DSH Part 11.10 本意。
- **泄漏与卫生清账**：settings/home 全部对话框局部 `TextEditingController` 关闭即 dispose
  （原 7+ 处每次弹窗泄漏）、规划面板 FocusNode 改字段复用、`_pendingVoiceEnd` 离页 cancel、
  TurnClock 监听三连抽 mixin、`settings_provider._persist` 400ms 防抖 + 三兜底落盘时机
  （dispose/退后台/窗口到期，107 个 setter 一处收口）。

### 🧭 Harness 对标 DSH（P0+P1 九项 + P2 五项）

- **A1 事件落盘**：`JsonlSessionStore` 经 `SessionPersistor`（Future 链保序）异步写盘；回合启动
  JSONL 优先恢复（`load` + `closeOpenTurns` 崩溃修复）、首迁 rewrite、SQLite 增量导入
  （游标 + 内容级去重）、影子区 `shadowsStartSeq` 跨回合重建、`compactFile` 物理清淤。
- **A2 guards 真生效**：生产构造传入 `modelCacheGuard` + `dangerousCommandShellGuard`
  （此前 `rm model_cache` 防护实际不生效）；**A3 压缩预算**取 `min(agentNctx, 原生 kv_ctx)×3/4`
  （oom-guard 裁剪后的真实窗口此前不被感知）；**A4 计量统一** `estimateTextTokens` 全仓唯一实现。
- **B1 统一压缩**三约束（工具对不拆分 / 摘要必须比原文小 / 前进性不变）+ 旧摘要链式折叠不断链 +
  回合后 90% 自动压缩接通；**B2 结构化摘要** `<compacted-summary>` 骨架，本地走主模型真前缀摘要。
- **B3 多工具调用**：全块解析一次提取全部调用（id 防撞 / 块外残差保留 / 坏块回落），local 档并行
  默认放开；**B4 调用入历史** `ToolProtocol.replayToolCalls` seam 修「turn 间失忆」。
- **B5 LCP 遥测**：JNI GenStats 透传 `lcp_prefix/n_prompt`，回合后打「KV 复用 | LCP x/y(z%)」；
  顺手修引擎真 bug——`LCP<16` full-clear 分支唯一不清 `prefix_len`，空 KV 从 LCP 起步必被一致性
  检查打回重灌。
- **C 批**：MCP 客户端按连接要素跨回合缓存 + 404 会话自愈 + 端点级失败重试 + 每 server
  `toolTimeoutMs`；子代理 `allowed_tools` 最小权限委派 + 前台进度流；`TurnMetricsStore` 最近 200
  回合磁盘聚合 + 设置「📊 执行质量」卡；本地看门狗（流式无增量 >120s 止损）+ 本地 usage 回传；
  重复提醒带参数 canonical 摘录（治"同工具不同参数"型误重复）。

### 🌊 LLM 流骨架统一与取消隔离

- **三份收敛**：generate 的流消费骨架（守卫 + `_finishStream` + Completer + 令牌 + race + thinking
  守卫 + finally 清理）在 local / openai-native / openai-text 逐字复制，收敛为
  `BaseEngineAdapter.runStreamWithGuards<T>`，差异点回调注入，新增 `onStreamSettled` 钩子保本地
  看门狗不误停他人生成；`thinkingOverflowFailure` 文案三份收敛为单源（字节等价）。
- **取消令牌隔离**（并发缺陷）：`currentSub` 实例级单槽 + `cancel()` 无条件取消，父子回合共用
  adapter 时互相误杀流。新增 `CancelToken`（归属凭证 + sub）+ `beginGeneration/bindGenerationStream`
  /`endGeneration`/`cancelOwnedGenerations`，`cancel()` 只中止「信号已触发或无信号」的令牌流；
  公开签名不变，`adapter_test` +4 条用例锁口径。
- **3 条存量红转绿**（测试即规格）：思考失控守卫改**跨块累计**（`_totalThinkingChars`，治"每块
  闭合后总量仍续涨"型漏检，`kMinUsefulChars=80` 防寒暄误判）；孤立 ` response` 闭合记号判为隐式
  opener 整体丢弃（英文词 "API response" 由 `_isAsciiWord` 语法层守卫不误吞）。
- 顺带修文本协议 catch 链缺 `on LlmFailure` rethrow → 失败被重包成 transport 丢分档信息。

### 🛡️ 兜底契约与可观测性

- **spill 兜底**（违反"绝不丢内容"自家契约）：`decide()` 旧 catch 只接 `FormatException`，真实文件
  写入的 `FileSystemException`（磁盘满/路径非法）会穿透把已成功的工具结果判成"流水线异常"→ 模型
  误判失败重试。改兜全部异常 + `quietFail` 留痕；顺带修字节语义（`bytesOmitted` 原用 UTF-16 码元
  冒充字节，CJK 虚高约 3 倍 → 真 UTF-8 长度）。
- **quiet-fail 统一通道**：新增 `lib/agent/observability/quiet_fail.dart`，best-effort 角落
  "吞而不默"、`[quiet-fail]` 前缀可检索；接入此前零遥测的五个吞点（spill.store、
  compaction.summary.{timeout,model}、agent.env-note、tool.workspace-resolver、
  local.restore-thinking）。
- **turn_metrics 双形状容错**：`fromLog` 的 `endReason` 对崩溃修复合成的 `{kind: cause}` Map 抛
  TypeError 致整条指标静默消失 → 补 `_reasonKind`（String | Map['kind']）双形状。

### 🧹 仓库健康门禁恢复

- **`analysis_options.yaml` 新增**：历史无此文件，`flutter analyze` 把根下所有 .dart（`_probe` 探针
  /build 产物/worktree/examples 独立包）按主包上下文分析，报 **3015** 条假阳性无法当门禁；现排除
  scratch/产物/独立包目录，真实基线 26 条 → 同批**清零至 0**（机械项：冗余 import、死字段/死读取、
  多余 `!`/`?.`、可简 catch）。刻意不 include `flutter_lints`（历史从未启用，突启新增数百条淹没真信号，
  另案决定）。
- **`.gitignore` scratch 收口**（last-match wins）终结 `_probe/*` 历史拉锯；根 dev_dependencies 补
  `test:^1.25.0` 消 plugin 包 ~2400 条 `undefined_function` 假阳性。
- **flake 加固**：`plugin_host_dispose_test` tearDown 在 Windows 并发全量跑撞 errno 32 文件锁
  （单跑恒绿/全量偶红）→ 6 次退避重试、终删不掉按通过（与被测 seam 无关）。

### 📦 版本号真源收口（发版事故复盘）

`flutter build apk` 出来的 0.3.9 包 `aapt dump badging` 自报 **0.3.8 / versionCode 31**——四个版本号
真相源各自飘了很久：

- **`android/app/build.gradle.kts` 硬编 `versionCode = 31 / versionName = "0.3.8"`**，构建期把
  pubspec 的 `0.3.9+32` 整个盖掉（这是进包的那个数）；
- About 页常量 `_appVersion` 停在 **0.3.7**（0.3.8、0.3.9 两次发版都没跟上）；
- 插件宿主握手 `kPluginHostAppVersion` 停在 **0.2.8**，插件侧 `minAppVersion` 判定一直拿 7 个版本
  前的旧号比。

改法与 UI 那六套真相源同一路子：**pubspec 的 `version:` 定为唯一真源**，gradle 取构建期注入的
`flutter.versionName` / `flutter.versionCode`（不再硬编）；Dart 侧因离线沙箱拿不到 `package_info_plus`
只能留常量，于是加 **`test/meta/version_consistency_test.dart`** 把 About 页常量、插件握手常量、
gradle 不得再硬编、README 徽章、CHANGELOG 最新节一起钉到 pubspec——发版漏改任何一处即红（负向验证
已做：把 About 页改回 0.3.8 立即红）。本 versionCode 32 为 badging 实测值；重出包前入库的
`TongYi-Lite-v0.3.9.apk`（SHA-256 `59dd43d6…2186c`）功能代码一致但版本标签错，README 下载块已注明。

> 全量验证：**1195 过 / 6 跳 / 0 红**，`flutter analyze` **0 issue**。

---

## [0.3.8] — 2026-11-06~08（versionCode 31）

> 本节为 2026-11-09 补记：0.3.8 发版时只更新了 README 版本更新表，CHANGELOG 一直缺这一节，
> 于是 `[0.3.9]` 直接接 `[0.3.7]`。内容按 `281e505b`→`595b668a` 区间的提交与 README
> [版本更新](README.md#版本更新) 行还原。

### 🔁 llama.cpp 换树 v0.9.0 基座

- `aline-p1-swap` 分支合入 main：fork 资产全量回贴 + B 线 backport 8/8 PR 量化内核并入。
- KleidiAI vendor v1.31.0 → **v1.32.0**；PTQ1_0 三元专家窗口打包保守待遇；prefill ≤32-token
  分块停止响应；`op_softplus` ULP 恢复 fork 原式。

### 🩺 换树遗留缺陷定谳（一个月乱码史的根）

- **`prism.hadamard` 两套存储同步**（`99d8b15d`）：换树合并后加载侧填 `hadamard_*`（llama_model
  成员，401 条）而图侧消费 `model.hdmd`（恒空）→ 图参数 `hdmd=nullptr` → prism.hadamard 正反
  变换在整图**静默缺席** → 残差流基错排 → bonsai-2-27b 全栈（CPU/GPU/混合）确定性乱码。五段
  铁证链（文件 round-trip 逐位同 / DGX CPU 锚点同乱 / 内核数值门全绿 / NODEDUMP 无 FWHT 节点 /
  修复后中文连贯）后由 `load_tensors_hadamard()` 后单向同步七字段收口——10-09 起的 bomb·aix·junk
  乱码史同此一根。
- **q4_K 通用 GEMM 换树错抄修复**（`c15a3c60`）；**ling-3.0-tiny 三重乱码修复**（`5aede229`：
  Bailing V3 jinja 模板落地 / MLA 自动 F16 KV / 遗留融合路由试验旗标清除）。
- **找回被版本号提交卷掉的 K40 / ling 修复**（`427da872` 一路）：四文件重建 + hunks 字面量验齐。

### 📱 K40 / Adreno 650 车队扩入

E031.37 老编译器硬闸 + `CL_CHECK_SOFT_ADRENO` 软注册 + A77 CPU 架构回退防 SIGILL。

### 🚀 Adreno OpenCL PTQ1_0 内核（11-08）

- **decode GEMV 重写**（`89ee8fb1`）：逐字节标量读 + 每 value 分支解包 → per-lane 恒量外提 +
  相邻值对合一次对齐 ushort 读 + K 循环展开 ×2；**0.71 → 6.42 GB/s**，端到端 decode
  **8 s → 0.887 s/tok**（830 纯 CPU 1.27 s/tok，反超 1.4×）。两枚数学陷阱自纠：无符号 `-1U`
  下溢（改 float 域 `-1.0f`）、整数除法误写浮点分数（还原全整数移位）。
- **prefill GEMM**（`3264a41b` / `6542ea1f`）：`GGML_OPENCL_PTQ10_MM_N` 缺省 32→1（830 真机
  prefill **8.5×**：7.44 → 0.877 s/tok）；原「数值静默错」是 prism.hadamard 整图缺席年代的冤案。
  A 侧装载向量化（每线程 8 个连续值一次 4B 对齐读）。双缓冲流水线重构实测数值损坏 → 回滚。
- `cpy_f32_f32_packflat` 补 4-D 守卫（`bf2c8151`）：`ne02/ne03 == 1` 才走快路。

### 🧠 MTP（投机解码）

- JNI 透传 `enable_mtp → model_params.load_mtp`（`3f568385`）——根治开 MTP 加载 NextN 模型必崩；
  `n_draft_max` 2→1（`942ad889`，手机端 GPU 解码 compute-bound，verify 批 (1+n) 成本近线性，
  n=2 实测净亏）；MTP 头上下文显式跟随主上下文 FA 配置（`099963b2`）——除掉加载后 ~10 s 必崩的
  KV-rows 断言。

### 🗂 模型目录 23 → 38 条

- **模型族量化选择器**（`c1dfcf63`）：同基础模型多量化折叠一行，默认最小档、选择即时持久化；
  存量三组同源对（minicpm5-2b / lfm2.5-8b-a1b / ling-3.0-tiny）归族。
- **Ornith 1.5 9B（GSQ-RCO MTP）上架**：IQ2_XS~IQ3_M 六档，全 `-mtp` 包自带 NextN，标准 GGUF。
- **Nanbeige 4.2 3B 上架**：bartowski imatrix 九档 Q2_K~Q4_K_L（`LLM_ARCH_NANBEIGE` 已内置）。

### 🔒 工程闸门

- **pre-push 私有记忆闸门入库随仓分发**（`8a538cdc`）：此前钩子只存在于本机，新 clone 无闸；
  拦 AGENTS.md/BUILD.md/android_AGENTS.md/两篇 thinking 笔记/.workbuddy 回流公开仓 + 内网
  100.64/10、192.168 地址出现在 md/json/jsonl。
- **闸门三处致死缺陷修复**（`4888f13d`）：`read -l_ref` 误写致循环体从不执行（闸门静默空转）、
  单提交跑 `rev-list --objects` 把整条历史拉进 IP 扫描（正常推送被历史里已公开的文件误拦）、
  逐提交 × 范围扫描 N 次叠乘（2 个提交即 >60 s 卡死）。改增量推送 `remote..local` 单次扫描。

> 📎 **版本标签事故本版本已踩过一次**：`d4194fee`（11-07）——`build.gradle.kts` 硬编
> `versionCode=30/versionName="0.3.7"` 把 pubspec 的 `0.3.8+31` 盖掉，**此前所有打包产物都带
> 0.3.7 号**。当时的修法是手动把 gradle 数字抬到 31/0.3.8，于是 0.3.9 复发（见
> [0.3.9] 的 📦 节）；现改由 pubspec 派生，这条路彻底断掉。

---

## [0.3.7] — 2026-11-01（versionCode 30；26/28 被 dense4b-drainfix 现场包占用，跳号）

### 🧩 扩散 LLM 推理能力支持（dLLM 实验线 · Clover-35B-A3B 上机）

块扩散 dLLM 试验线（独立 fork 方案 `docs/试验线方案_块扩散dLLM独立fork_2026-10-29.md`）首个产品化里程碑：

- **llama 层并入 `clover_moe` 架构**：Clover-35B-A3B（GDN recurrent ×30 + full attention ×10，
  interval=4；256 专家 top-8 MoE + `moe_block_coreset`(top_p 0.9) + `block_size=32`）模型类与
  arch/KV/tensor 全表接线（`llama-arch` ×2 / `llama-hparams` / `llama-model` ×2 / `llama-context` /
  `llama-model-saver` / `models.h` / `models/clover-moe.cpp`），与上游 PR #31306 同源移植。
- **split-MoE 热专家同源复用**：in-place GGUF 整包直读（免剥离，Q3_K 专家 13.2 GiB 不驻留），
  slot bank 分组基座 + prefill/decode 双视图（3 组 family×quant / 866.25 MiB 常驻 /
  120 prefill + 120 decode 窗口，per-slot 450,560 B 与张量表精算分毫不差）。
- **OpenCL q3_K batched MoE**：批量路由表纳入 q3_K（设备派发 + 数值双验通过），Q3_K 专家可进
  batched gather 内核。
- **catalog 实验条目**：`Clover-35B-A3B-Preview-Q3Kexp`（Q3_K 专家整包 14.44 GB，
  `inplaceFullGguf` 热专家形态，本地预置直读）。
- **真机证据（830）**：纯 CPU 自回归端到端语义正确（greedy/seed42 完整答案，thinking 链 8 事实点
  零幻觉）；App 侧块扩散窗口解码联调中（A/B 判卷矩阵推进，详见交接文档「当前问题」）。
- 状态：**实验级**（catalog `recommended:false`），性能结论待 830 静默窗终测（平台铁律：手机端定 GO/NO-GO）。

---

## [0.3.6] — 2026-10-28（versionCode 24）

### 📱 远程控制（ADB）：App 内纯 Dart ADB 客户端，直接控制另一台手机

用户诉求：「增加 adb 这个命令工具能力，在需要的时候可以直接控制其他手机」——并明确要求
**在 app 里直接集成实现**（不是调 Termux 的 adb、不是 SSH 到 PC 借 adb、不打包 adb 二进制）。

- **零依赖协议栈**（`lib/agent/adb/`）：`adb_protocol.dart`（24B 小端帧 + CNXN/AUTH/OPEN/OKAY/WRTE/CLSE +
  shell_v2 子帧 + sync 变长记录）、`adb_rsa.dart`（自研 PKCS#1 v1.5 签名 + AOSP 524B 公钥 blob，
  与真 `adb` 的 `adbkey` 字节级同构，可直接导入 `~/.android/adbkey`）、`adb_connection.dart`
  （握手状态机 + 流多路复用）、`adb_client.dart`（shell/execOut/push/pull/ls/stat/install/logcat/screenshot）、
  `adb_targets.dart`（目标机白名单 + 密钥托管）、`adb_tool.dart`（**单工具 + `action` 枚举**，16 个动作）。
- **传输 = Wi-Fi TCP + RSA 经典模式**：目标机 `adb tcpip 5555` 或开启无线调试即可；首连上送公钥，
  目标机弹「允许 USB 调试」一次即长期有效。不做 TLS-PSK/SPAKE2、不做 USB-OTG、不做 scrcpy 镜像。
- **门禁 = 设置页开关**（用户定案：开启即免审批，不设逐次确认框）：目标机只能来自
  「设置 → 开发者 → 远程控制（ADB）」白名单（模型无法现编 IP）；`uninstall` / `pm clear` /
  `reboot` / 系统目录 `rm -rf` / `dd` / `mkfs` 在 `execute` 体内直接拒绝（护住已下载端侧模型缓存，
  安装固定 `install -r -t` 覆盖安装）；`adb` **不属于 Dev 工具组**，由自己的 `adbEnabled` 注册。
- **测试即验收**：`test/agent/adb_protocol_test.dart`（真机抓到的字节作向量）、`adb_rsa_test.dart`
  （签名/公钥 blob 与 AOSP 逐字段对齐）、`test/agent/fake_adbd.dart` + `adb_client_test.dart`
  （**进程内假 adbd 全链路**：复现"入站帧 data_check=0""子进程已退出时不再 ack 最后一次 WRTE"
  "STAT 回复 16 字节 mode 在头部字""sync 请求 a0 含义随 id 变"等真机取证结论）、`adb_tool_test.dart`
  （门禁 / 黑名单 / 输入转义 / 端到端打假 adbd）。共 56 项，全量回归 **882 通过 + 4 skip**。
- **测试反过来抓到两个真 bug**（都是真机上会偶发/致命的）：
  ① `AdbConnection.sendRaw` 里 `await flush()` 与另一路 `add()` 并发 → dart:io 抛
  `Bad state: StreamSink is bound to a stream`（`flush()` 内部就是 `addStream(空流)`，会把 sink 绑住；
  我们的 OKAY 是在收包回调里 unawaited 发的）→ 出站改为**单条串行链**；
  ② 命令黑名单 `pm clear` 的正则误写成 `\npm\s+clear\b`（`\n` 是**字面换行**不是 `\b`）→
  行首 `pm clear 包名` 一条都不拦，正是会清掉模型缓存的那条 → 改 `\b`，并留测试钉死。
- **验收状态**：真机侧此前已对小米13（2211133C / Adreno 740）逐帧取证并复验握手/shell/截图；
  push-pull/ls/stat/logcat/install 的真机跑测受设备离线阻塞（`<redacted-tailscale>` Tailscale 离线），
  复跑入口：`TONGYI_LIVE_ADB=1 dart run tool/adb_probe.dart <ip>:5555 --selftest`
  （失败现在给可读结论而非未捕获异常）。

### 🖥️ Dev Agent：远程电脑密码登录 + 工作区激活/目录自愈 + dartssh2 错误收口

- **远程电脑密码登录 + 工作区激活（A/B/C/D）**：SSH 配置支持密码认证；连接成功后的引导
  （建远端目录 / 建并激活工作区 / 浏览远端目录）从设置页私有方法抽成共享动作层
  `dev_workspace_actions.dart`——设置页向导、聊天页工作区面板、目录浏览对话框三处复用同一套，
  不再各抄一份漂移；激活态落 `active_workspace.json` 唯一真源，文件损坏回落默认、绝不因坏文件起不来。
- **工作区目录「有就用、没有就建」**：远端路径一律 `mkdir -p` 幂等创建（ensureRemoteProjectDir /
  ensureWorkspaceRemoteDir / remoteCdPrefix / write_file 父目录四处），消灭「未配置远端路径」硬抛；
  家目录读不到时明确报因（不再指向 Termux 话术）。
- **dartssh2 错误收口（修「发送失败: SftpStatusError: No such file(code 2)」整条消息被打死）**：
  dartssh2 的 `SSHError`/`SftpError` **不实现 Exception**，本模块所有 `on Exception` 兜底对其一条不生效——
  现在只有 `SshEnvironmentService` 可碰 dartssh2，出口统一换型 `SshServiceException implements Exception`
  （SFTP code 2/3/4/7/8 各有中文指引，类名不进气泡、原始对象进 `cause`）；直接触 SFTP 的 `sync_tools`
  改**裸 catch**；哨兵测试 `ssh_error_surface_test` 钉死该类型学，上游若修复用例会红并提醒删包装层。
- **SSH 诊断分流话术**（`ssh_diagnostics.dart`）：按**目标类型（手机 Termux / 远程电脑）× 认证方式
  （密钥 / 密码）**分流失败话术与修复动作——密钥失败不讲密码，电脑失败不讲 Termux；
  根治旧版只有一套 Termux 话术、连"远程电脑"失败也教人"打开 Termux 重装"的跑偏。
- **测试**：新增 `ssh_password_auth_test` / `dev_workspace_active_test` / `dev_workspace_dir_test` /
  `ssh_error_surface_test`（四套 53 项）连同 ADB 56 项，全量回归 **882 通过 + 4 skip**。

---

## [0.3.5] — 2026-10-25

### 🚀 GPU 全卸载产品化第一轮（740 主线）+ 仓库单主线收敛

- **双线合流出包**：`feature/rail-harness`（UI 线）与 `main`（GPU-offload 线）merge 进同一
  构建树，debug/release 双包验收装机（签名 CN=TongYiLite，字符串级验收 native 符号
  `moe_topk_fused` / `mmid_q4_1_batched` / `GGML_BUFT_PROBE_BATCH` 全命中）。**此后仓库单主线
  （main）**：`temp-appbuild-gpuoffload` / `spike` / `tongyi-r2` 分支删除；spike 线独有的
  OpenCL 显存硬上限守卫（未合入 JNI）以 tag `archive/spike-opencl-clmem-guard` 归档。
- **KV 精度开关新增 F16 档（JNI + 设置页三档）**：混合架构（GDN+注意力，如 Ling）上 Q4 K 会把
  注意力链踢回 CPU 岛（decode splits 暴涨、CPU compute 313MB）；ling 的 Q4/Q8 KV 更因 V 尺寸
  不齐直接建不了 ctx（JNI 已有自动回退 F16 重试）。选 F16 恢复 decode 3-split 结构
  （CPU-embed 头 + GPU 整网 + CPU-lm_head 尾，GGML_SCHED_DEBUG dump 实证）。
- **offload 线成果并入产品**：M-R1 融合路由算子（`GGML_FUSED_MOE_TOPK`，CLI 实测 kernel
  1498→1199、host 提交 -24%、+6~20% tok/s，App 侧 env 门默认关待验收开启）；BUFT placement
  探针默认批量 512→1（CLI splits 31→6）；q4_1 batched MoE 路由行（splits 6→2，CLI decode
  2.97→8.38 tok/s = 2.8×）；K-quant flat GEMV 数值门通过。
- **App 侧实测基线（740 · ling-3.0-tiny · OpenCL 全 GPU）**：decode **5.3 tok/s**（f16 KV 直载，
  UI 统计条权威）；回合 wall 大头 = 智能体系统提示词 prefill（12k 字符，pp 图 63-split 中 37 个
  dense q5_0 MUL_MAT 按 Adreno `ne[1]>=512` GEMV 门设计内回退 CPU）——UBATCH 收敛与 M-R1 开启
  两腿 A/B 待续。测量装备：`tool/measure_toks.sh` + `vk_flags.conf` 任意 env 注入通道
  （HOST_TIMING / SCHED_DEBUG / UBATCH，免重编免 root）。
- worktree 三坑入档：`local.properties` 与 `GeneratedPluginRegistrant.java`（必须 `flutter pub
  get`，缺失 = 全插件不注册且症状静默）gitignored 不随 worktree；Dart 设置白名单会洗掉 JSON
  注入值。

### 🧠 智能体思考治理：失控根治 + API「思考强度」档位 + token 读数 + 停止按钮修复

- **思考失控根治（思考动辄几万字不收口）**：旧守卫只量当前思考块，块一闭合清零 → think/response
  反复横跳时累计无上限（机检实测 4 万字畅通无阻）。新口径唯一真源
  `AgentStreamProcessor.thinkingRunaway`：**跨块累计** + `producedAnything` 门槛（有工具调用或
  可见文本 ≥80 字才豁免，"开头两句寒暄"不豁免）；止损后**先抢救再判死**——已产出工具调用/够长
  答案照常交付，`thinkingOverflow` 允许重试**一次**且强制 `forceNoThinking`；工具决策步默认不下发
  思考（设置 → 智能体 → 执行参数可回退）。机检：`dart run tool/measure_thinking_guard.dart`。
- **API「思考强度」档位**：每条 API 模型配置独立 `thinkingEffort`（null = 请求体与改动前逐字节
  相同，不做全局开关）。一族一字段，唯一真源 `lib/agent/llm/thinking_effort.dart`：OpenAI/grok/
  MiniMax 顶层 `reasoning_effort`；Claude `thinking.budget_tokens`（必须 < max_tokens）；Gemini
  `thinking_config.thinking_budget`；DeepSeek/Kimi `thinking.type`；GLM `thinking.enabled`；Qwen
  云端 `enable_thinking`；vLLM/SGLang `chat_template_kwargs.enable_thinking`。字段被严格端点拒绝
  → 自动去字段重发（丢档位可以，丢请求不行）。
- **状态条实时 token 读数**：生成中的「生成中 + 停止」行改为实时计量（中日韩按字、其余 4 字符折 1，
  **含工具调用参数**）；思考 ≥600 tok 且产出 <5% 显 `⚠️只想不写`。
- **停止按钮「没反应」三洞修复**：① 取消以 transport 形态到达而 transport 可重试 → 停止后循环自己
  再发一次；② `cancel()` 旧版仅在 generate 中置位 → 步间隙按了无效；③ 停止以 `agent.isRunning` 当
  门槛 → 工具执行相位只停一次。取消为**回合级**、幂等。
- 验收：`flutter test test/agent test/providers test/services` = **714 passed + 2 skip**；
  `dart analyze lib` 0 error。新增测试：`thinking_runaway_test`（12 项）、`thinking_effort_test`、
  `turn_meter_test`、`stop_generation_test`、`openai_service_thinking_test`。

### 🔬 Mesa 全 GPU 卸载线：测量接管 + L3 临时裁决（引擎侧，真机 K40）

- **10-19「整线重估」作废**：三重测量污染（`830env.sh` 写死逐 op clFlush、逐提交 printf 调试版
  Mesa、CPU 对照腿漂移 2.2×），24 份旧 e2e 日志全部不作数。重建纪律：BUILD_INFO + env 指纹强制
  前置（`verify_mesa_bundle.sh`，缺失 exit 4 拒跑）、trace-off 构建、交错 A/B + 90s 冷却 + ≥3 轮。
- **L3 裁决级 A/B（K40，安静态）**：Mesa 全 GPU decode ≈ CPU bank 的 **17.5–20%**（CPU 3.14 /
  Mesa async 0.55 / flush1 0.63 t/s）；提交层封死（P5 整图单提交永久降级）；专家 I/O 排除出关键
  路径（读量 ÷5.6 只 +6%，采纳 `DECODE_WINDOW=64+ROUTE_KEEP=1`）；**头号嫌疑 = CPU 回落往返**：
  真实 decode 图 207 形状中 87 个（42%）每 token 落 CPU，其中 80 个是 fork 自己的
  `MAP_CUSTOM1 ffn_moe_slots`（ggml-opencl 无 OpenCL 实现）。
- **App/OpenCL 侧同批定案**：G-769 SSM 判 CPU 使图 30→138 段是真因（修复后 Ling 6.72→19.90 t/s，
  2.96×）；A7X batched MoE 默认放行（+46%）；a6xx 四个内核补 `cl_khr_3d_image_writes`（K40 加载
  失败定案）；`opencl_stub` 自证防"假 GPU 腿"；`run_mesa_matrix.sh` 证据闸改数提交证据。
- 状态快照与解锁即动手清单：`docs/全GPU卸载_Mesa线_状态快照_2026-10-24.md`。

### 📱 其他

- 调试机型分级定案（2026-10-22）：小米13/Adreno 740 = 调试主力与支持底线、K90(830) = 高端参考、
  K40/Adreno 650 = 最低档冒烟；任何真机结论必须标机型档位，跨档结论不许互抄。
- 打包验收抽出 `tool/verify_apk.sh`（唯一真源），`tool/build_apk.sh --verify-only` 只验产物不重编。
- Dev Agent 安全面加固（`lib/agent/dev/safety.dart`）+ 插件平台契约冻结（`docs/插件平台_契约冻结清单_2026-10-23.md`）、
  英语听写插件与离线朗读（sherpa-onnx OfflineTts，零新依赖）。

## [Unreleased] — 2026-10-20

### 🔊 TTS 播报修复：微软强制 Sec-MS-GEC v2（内置 edge_tts 已移植）+ 失败不再静默

- **症状**：回答气泡点 🔊、设置页「试听」全都不出声，音色列表却正常（HTTP 200 / 322 音色）。
- **根因**：微软免费 readaloud 端点自 2026-10-10 起**强制 Sec-MS-GEC v2** token，
  旧的 v1（纯 SHA-256，64 hex）一律 **403** —— 合成 WebSocket 握手即被拒，全音色无解。
  与网络、时钟偏差（实测 0 秒）、Edge 版本号声明、Origin/Cookie 均无关。
- **修复**：vendored `third_party/edge_tts` 新增 `lib/src/gec_v2.dart`（上游 python
  edge-tts PR #492 的机械移植：魔改 SHA-256 + CS64，输出 `<16hex>-<64hex>`），
  `Sec-MS-GEC-Version` 前缀同步 `1-`→`2-`（两者必须成对切换，只改一边仍 403）。
- **验证**：14 组 golden 值与上游抓包/参考实现逐字节一致；探针实测恢复出音
  （mp3 48kbps/24kHz mono），36 音色矩阵全出音；`flutter test test/tts test/providers
  test/services test/websearch` = 168 通过 + 2 skip。
- **顺手堵雷**：合成/播放失败不再只写 debugPrint。新增 `EdgeTtsService.lastFailure`
  与分类器 `classifyTtsError`（鉴权失败/网络/空音频/播放），**手动点 🔊 或试听失败
  会上 SnackBar**（自动播报仍保持静默、不打断聊天）。
- **手机侧第二层坑（同日追加）**：手机到 `speech.platform.bing.com` 的 **IPv6 通道半死**
  （TCP 连上、TLS 被 RST；`curl -6` = 000、`curl -4` = 200），而 dart:io 只在 TCP 连接失败时
  才换地址、TLS 阶段失败不回退 → 连接层静默哑掉。TTS 的三个 HttpClient 改为
  **IPv4 优先、IPv6 兜底**（`createTtsHttpClient()`，不是只走 IPv4）。
- **排障工具（新）**：`tool/tts_diag_probe.dart`（全链路分层定位，TTS 不出声首选）、
  `tool/tts_conn_probe.dart`（连接层：HTTP/WS 双模式，专抓 connectionFactory 的 TLS/端口坑）、
  `tool/tts_gec_matrix.dart`、`tool/tts_gec_golden.dart`、`tool/tts_raw_upgrade.dart`。

---

## [0.3.3] — 2026-10-16（当前版本 · versionCode 21）

### 🚀 LFM2.5-24B-A2B 官方整包 in-place split-MoE 真机验收

- **官方整包直下直读**：catalog 新增 `lfm2.5-24b-a2b-q4_0`（`splitMoe.inplaceFullGguf`），
  端侧只下载 **官方单文件 gguf**（12.65GB，ModelScope/hf-mirror，sha256 校验），
  **免 PC 打包、免分片传输**。引擎（`llama-moe-experts.cpp`）扫描 gguf header 后为
  114 个 `blk.N.*_exps.weight` 条目按 `entry->offset + e×expert_stride` 原地绑定，
  slot 引擎（seg 模式）per-entry `readv` 直读专家——真机日志
  `init pack=seg pack_layers=38/38 bank=16 experts=64`。
- **实测（小米13 / OpenCL / n_ctx=4096）**：decode **1.6 t/s**（旧 split-bins 路 0.9，
  **+78%**）；专家 I/O **1902 MiB/s**、456 preadv/token、**zerocopy 100%**；
  PSS 913MB 无 lmkd；12.6GB 整包加载 ~70s；回答正确自识。
- **修复 ① JNI 漏传参**：`nativeLoadModel→g_engine.load(...)` 漏传 `moe_experts_bytes`
  → in-place 整包被 oom-guard 按 24.9GB 全量误拒；补传后按 dense+bank 常驻估重 3.88GB 放行。
- **修复 ② bank 通配覆写泄漏**：`moeBankOverrideByModel['*']`（MiniCPM slot~1.3MB 时代
  遗留）套到 in-place slot 192.38MB 会要求 12.9GB 常驻；in-place 现忽略手动覆写，
  走内存自适应 autoBank。
- **回归**：MiniCPM-V 4.7 packed-bins 生产路径同 session 自动加载成功，行为零变化；
  seg 模式仅在 strict pack 失败时启用。
- 真机操作通道沉淀：触屏注入失效期经 **VM Service evaluate**（`_probe/vm_eval.py`，
  裸 websocket JSON-RPC）直达 Riverpod 完成全部驱动，等效 UI 操作。
- versionCode 20 → 21。详细验收记录：
  `docs/lfm25-24b-a2b-q40-moe-smart-loading-eval-2026-10-15.md`「方案 C 真机验收」节。

---

## [0.3.2] — 2026-10-15~16（versionCode 19+，主干未单独发布）

### 🧠 智能 MoE 拆分加载（split-MoE）+ LES 前瞻调度 + GPU 路线双机定案

- **split-MoE 双形态**：权重剥离 `.experts/`（40 分片 + manifest）或 in-place GGUF 直读
  （seg fallback，按 expert-stride 分段 preadv，免剥离）；slot bank 流式供给专家
  （热度表 + per-layer 填充 + 超集异步预读 + LES 下一层 router 预测）。
- CPU slot bank 热稳态小米13（830）MiniCPM-V 4.7 35B-A3B **8.07 t/s**、740（Adreno 825）
  3.0–3.4 t/s；GPU bank 全套（FGSVM / route0 直写 drain 归零 / `pack_async` / uploads race fix，
  bank23–32 共 14 腿零崩）默认关。
- **GPU decode 路线双机定案**：SCHED_STATS 插桩 + probe9 提交税探针（OpenCL 9µs/op vs
  CPU 0.34µs，Adreno 不暴露 `cl_khr_command_buffer`）→ decode CPU 混合守擂；CPU 岛收编
  （小权重豁免 + `GGML_OPENCL_SSM_A8X`，splits 203→83）；Mesa 整图单提交路线立项。

---

## [0.3.1] — 2026-10-14（versionCode 19）

### ⚡ q4_K batched MoE 修复上线（预计算 scale dodge）

- **q4_K batched MoE 由禁用转启用**：v0.3.0 时因 Adreno 830 (E031.47) 确定性乱码
  （探针 NMSE 1.27/23.5/2.6，7 种代码形状改写位级不变、内核内同地址跨子群读出
  不同字节）临时禁用、走 dense-loop。本轮定位为 E031 在线编译器对
  `get_scale_min_k4` + 三平面 6-bit mask 重组代码形状的损坏后实施修复：
  **host 一次性预计算有效 scale 平面** `seff=d·sc` / `meff=dm·mn`（fp16、half2
  行对打包、per 32-block，见 `ggml_tensor_extra_cl_q4_K`），内核 scale 读取
  退化为与已验证 q4_0 batched 内核结构相同的纯 half2 加载。
- 真机探针（`_probe/moe_probe`）：**11/11 形状 NMSE=0~1e-6，重跑位级一致**，
  含 Ling-3.0-tiny 实际层形状与 5 个二分退化形状；GPU bench 与 q4_0 batched
  同档（gateup 199 vs 198 µs）。seff/meff 缺失时自动回退 dense-loop（fallback 保留）。
- 其它：KDBG 逐块对撞基建简化回 6-float 格式；opencl-stub 补
  `clCreateProgramWithIL` 转发（实测 Adreno Android `CL_DEVICE_IL_VERSION` 为空，
  SPIR-V 交付不可行，留档）；探针新增 `MOE_PROBE_ONLY=Q4K|Q40` 缓存隔离开关。
- versionCode 18 → 19。

---

## [0.3.0] — 2026-10-14（versionCode 18）

### ⚡ OpenCL batched MoE（q4_0 单 dispatch）

- **batched MUL_MAT_ID**：新增 `kernel_mul_mat_id_q4_0_f32_batched`——一次 dispatch 计算
  全部 (slot, token) GEMV 列，ids 张量驻留设备端直读，免去逐专家 launch 与 ids 回读同步；
  权重按专家层 SoA 转置布局（q image + d 平面），q4_0 真机（Adreno 830）probe NMSE=0，
  App 实测 **prefill 149 t/s、decode 14–22 t/s**。
- **P3 专家桶排序**（prefill）：设备端 hist/scan/scatter 三小内核把同专家列聚邻
  （`perm` 排序由主内核读取），同专家权重命中 L2 而非反复流式重读；
  scratch 布局 `[hist | perm]` 的 perm 起点 256B 对齐（修复 clCreateSubBuffer -13 崩溃）。
- **P4 激活缓存**：激活 sub-buffer + image 8 槽 direct-mapped 缓存（key = buffer/origin/size），
  decode 每步免重建（修复 image 宽度 `b_size/16` 误写 `/4` 导致的 -38 崩溃）；
  权重 q image 缓存于张量 extra。
- **P0 KV checkpoint/restore**：长对话多轮不再整段重 prefill——边界 checkpoint，
  恢复后仅对增量 token prefill，**多轮对话二次 TTFT 34s → 4.4s**；
  短对话（<512 单 chunk）自动 full clear，代价 <1s。

### 🧯 修复

- CL 内核写 `nullptr`（OpenCL C 非 C++）→ err=-11 加载即崩，改为 `(global uint *)0`。
- MoE 激活 image1d_buffer 宽度按字节/16 计算（原 /4 宽 4 倍）→ clCreateImage -38 崩溃。
- P3 sort scratch perm 区起点按 CL_DEVICE_MEM_BASE_ADDR_ALIGN 对齐 → clCreateSubBuffer -13。

### 🔒 q4_K batched MoE 定案禁用（正确性优先）

- q4_K 版 batched 内核在 Adreno 830 输出确定性乱码：真机探针 NMSE 1.27 / 23.5 / 2.6，
  **5 种代码形状改写（VSB 宏变体 / mad 开关 / dequant-once / 直线化 scale 解码）NMSE 位级不变**，
  同程序 dense 内核对同一份平面数据位精确；UNI 探针（全 slot 同专家）各 slot 输出彼此一致但皆错
  ⇒ 排除跨 slot 泄漏与专家基址偏移，根因未定（疑 Adreno E031 编译器对该内核代码形状的误编，
  但改写未躲开）。**发布版禁用 q4_K batched（入口直接回退 dense-loop），q4_0 不受影响。**
- 新增 `_probe/moe_probe` 真机探针工具（本版起入库维护）：`moe_probe*.cpp` 真机 NMSE 对照，
  支持 `MOE_PROBE_UNI`（跨 slot 泄漏检查）/ `MOE_PROBE_SAME`（专家基址隔离）/
  `MOE_PROBE_DUMP`（数值形态）诊断 env；配套 adb 工作流（cl-cache 清理、推库、运行）。

### 其它

- `GGML_OPENCL_MOE_DEBUG=1` 打印 batched MoE 全部标量参数；
  `GGML_OPENCL_BATCHED_MOE=0` 强制 dense-loop（A/B 基准）。

---

## [0.2.9+] — 2026-10-06 ~ 2026-10-08（同 versionName 复用 · 主干合批，随 v0.3.0 发布线交付）

> 本次为 0.2.9 后不升 versionName 的主干合批（commit `695746b` 起），全部功能已合入 main 并
> 双真机（小米 13 / 8 Elite）验证。此前仅在 README「版本更新」一句话带过，CHANGELOG 缺记，现补录。

### 🎙️ 端侧流式 ASR（sherpa-onnx）——语音输入整体重做

- **弃用旧方案**：原「录音文件喂给带音频编码器的模型」覆盖面窄且慢，整体弃用；改为与模型无关的
  **sherpa-onnx 流式 ASR**，任何对话场景可用。
- **引擎**：sherpa-onnx 流式 Zipformer 中文 int8（`sherpa-onnx-streaming-zipformer-*-zh-int8`，
  ~160MB），FFI 进程内推理（`lib/asr/sherpa_streaming_asr.dart`），**完全离线零网络依赖**
  （飞行模式可验证）。模型不入 APK：首次长按触发下载（hf-mirror 主源 + huggingface 兜底，
  断点续传）；`asr_model_manager.dart` 管理下载/删除（释放 160MB）。
- **交互**：微信式按住说话——长按 🎤 → 浮层「准备中」（首次约 5s 引擎加载）→ 实时回显 partial
  识别结果 → 上滑取消 → 松手终稿**直接发送**（自动附加输入框已有文字）。
- **热词偏置**：9 个内置分类约 290 词（智能体开发 / 端侧推理 / 本项目 / 开发调试 / 日常指令 /
  常用应用 / 手机操作 / 生活服务 / 办公学习，全部纯中文），ContextGraph 偏置 +
  `hotword_corrector.dart` 同音后校正；设置页可查看/编辑分类词表（**差量存储**：默认词表改版
  不顶掉用户编辑）、添加自定义热词、开启增强识别模式（beam search）。
- **单载复用**：加载统一收口 `start()` 按最终形态一次加载，杜绝每会话双载 ~9.5s。

### 其它合批项（同一主干演进）

- **多会话并发**：并发会话槽位 1~4，API 会话可真正并行执行回合，会话抽屉「● 执行中」徽标。
- **Dev Agent 全链路**：工作区四级后端（App 沙箱 / 内嵌 dev_shell+busybox+JGit / Termux
  RUN_COMMAND 免 SSH / 远程 PC SSH）+ 任务与规划管理 + `workspace_sync` 双向同步 +
  远端 `AGENTS.md` 自动叠加。
- **端侧直连搜索**：`lib/websearch/` 纯 Dart 六引擎（必应/百度/搜狗/360/夸克/中国搜索），
  零配置默认可用；每引擎窗口请求预算 + 指数熔断 + UA 池；`web_search` 并发多关键词一次调用 +
  每回合上限（`max_uses`，默认 5）。
- **智能体人格系统**：标准 + 自定义人格（人设独立注入，切换自动重置 KV）；技能库扩充至 17 个
  （含用户技能导入 / `save_skill` 自主沉淀）。
- **计划模式与无人值守**：`/plan` 只读规划 → 审批 → 结构化计划落库自动续跑
  （`agentGoalMaxRounds` 默认 8）；todo 清单按会话隔离（v3，旧全局清单一次性迁移）。
- **执行质量九件套 + eval**：步数上限收敛注入与自动收尾续跑、【任务执行纪律】段、回合内插话
  steer、`run_code` PTC、重复调用守护等；`eval/` 12 个基线任务 + 六维离线评分，
  `turn_metrics.jsonl` 回合指标纯派生自事件日志。
- **输入区 composer 重构**：标准智能体 composer（四态主键 / 附件 chips / 模式图标 chips /
  会话草稿 / 上下文占用圈）；上下文占用圈详情面板 + 存储级手动压缩（详见 [0.2.9] 条目）。

## [0.2.9] — 2026-10-06（versionCode 17）

### 🔊 Edge 在线 TTS 语音播报

- **免费无 key**：微软 Edge neural 语音端点（`speech.platform.bing.com`），`Sec-MS-GEC`
  本地 token 鉴权（SHA256(5min 窗口 ticks + token)，时钟偏差自动校正）；合成端纯 Dart
  （`edge_tts` 0.1.5 vendored 进 `third_party/edge_tts`，放宽 SDK 约束适配 Dart 3.6），
  播放 `audioplayers` 6.6.0。
- **入口**：回答气泡 🔊 按钮（播报中变停止，再点即停）；设置可开「回复后自动播报」；
  新消息发送 / 手动停止时自动停播，不与旧声音交叠。
- **设置卡**（智能体 Tab ⑧「语音播报」）：总开关、自动播报、音色（在线拉取 300+、
  zh 系置顶、失败回退 8 个内置常用音色、可刷新）、语速（-50%~+100%）、音调（±50Hz）、
  音量（±50%）、试听按钮。
- **管线**：markdown 清洗（代码块/图片/裸 URL 剔除、链接保留文字、标题/表格/表情清理）
  → 按句分段（≤600 字，超长硬切）→ 逐段合成（mp3 按 SHA-256 落 `tts_cache/` 复用）
  → 逐段播放（代次计数防旧任务回写）；任何失败静默降级不打断聊天。

### 上下文占用圈 + 详情面板 + 存储级手动压缩

- **占用圈**：输入框 chips 行最左圆形进度环（阈值配色蓝/橙/红 + 环心百分比），
  点开底部详情面板：占用数字/来源（实测/配置/原生）、其它会话快照、最近压缩记录、
  阈值图例、「手动压缩」按钮。
- **快照回填**：占用快照原本只在回合结束时更新（内存态），重启即灰——启动/切会话
  按本地历史重估（中文加权 token 估算器），窗口按首页同款路由规则（API 实测 n_ctx
  优先 → 配置 contextWindow；本地 → contextSize），且**直读持久层设置**规避
  provider 异步加载竞态（此前 API 256k 被误显示为本地 4096「估算」）。
- **手动压缩（存储级持久）**：把较早轮次的 🔧TRACE 工具结果信封从 SQLite 清出
  （保留最近一条 = 最近一轮工具上下文，短对话也能生效），最早一条**原位改写**为
  摘要信封（TRACE 前缀 + user/message 摘要事件，下一轮导入投影为 user 摘要，
  模型仍记得做过什么），其余删除；可见对话文本不动、UI 历史不受影响；与回合内
  内存压缩（重建即失效）互补；压缩后占用快照即时回落。

### 任务清单按会话隔离（todo v3）

- `todo_write`/`todo_list`/计划面板清单从全局单文件 `agent_todo.json` 改为按会话
  落盘 `agent_todo_<convId>.json`——不同会话各看各的清单；旧全局文件首次被某会话
  读取时一次性迁移（迁移即删，只归第一个打开的会话）。

### 其它修复与增强

- SSE 停摆看门狗（120s 无数据 → 可重试失败档，UI 重试横幅）+ `[AgentStep]` 步级
  观测日志；API 上下文占用全链路修复（`stream_options.include_usage` + usage 末块
  yield + lastUsage 兜底 + 细条阈值变色）。
- git 能力闭环：git_clone 浅克隆（JGit setDepth）、目标目录语义（`<workspace>/<name>`）、
  陈旧目录自动备份、git 工具支持子目录仓库 `path` 参数、计划模式副作用工具声明。
- 用户消息复制按钮；任务清单卡片可视化（✓/▶/○）；计划文案精简 + 面板统一渲染
  （✓/▶/○ 状态徽标共用 TodoChecklistCard）；KV/压缩观测（中文加权估算器、
  CompactionStats、推理日志压缩记录）。

**回归**：test/tts+agent+providers+services+websearch 全量 594 项 + 4 skip 全绿；
analyze lib+test 0 error。


---

## [0.2.8] — 2026-09-29（versionCode 16）

### 智能体：执行顺序渲染 + 思考流式自动展开 + 空响应重试 + 思考泄漏修复

- **① 执行顺序渲染（timeline markers）**：`AgentUiState` 新增 `timeline: List<UiTimelineMarker>`，
  归约器在事件到达时追加标记（思考落档 → `UiTimelineThinking(i)`；工具卡加入 → `UiTimelineTool(i)`），
  `AgentTurnBlock._timelineWidgets()` 依序交错渲染——不再"思考一律在前、工具一律在后"。
  历史回合 timeline 恒空，仍走存储 🔧 消息顺序。
- **② 思考流式自动展开**：`ThinkingStreamCard` 展开条件改为 `_override ?? (running && !answerVisible)`——
  流式中自动展开跟随滚动（每次重建 `_followStream` animateTo 底部），答案开始/回合结束自动闭合。
- **③ 空响应重试（web_search"不行"主因）**：4B 模型思考中途直接 EOS（思考块未闭合被丢弃 → 空响应），
  本地路线 `emptyResponse` 原本不可重试 → 瀑布直接 giveUp。修复：loop 里 `retryEmptyResponse: true`
  （两条路线都计入可重试档，maxRetries 有界）。
- **④ 思考泄漏修复**：`AgentStreamProcessor` 新增"孤立闭合记号"处理——模型偶发在回答中途再输出
  ` response`（无前置 think），当作**隐式 opener** 重新进入思考态、续写一并丢弃；带保护：
  ` response` 紧跟英文/数字（如 "API response"）不吞，避免误伤英文词。
- **⑤ 工具卡 / 思考流滚动**：ToolActivityCard 单行紧凑行；思考流式长内容 150px 滚动区
  `jumpTo(maxScrollExtent)` 跟随底部，用户上滑暂停。

### Vulkan 全败定案：turnip dlopen 缺 libhardware.so（jniLibs stub 复活）

- **根因**：JNI 把 `GGML_VK_TURNIP` 指向 APK 内置 turnip（libturnip_freedreno.so），dlopen 失败：
  `library "libhardware.so" not found`——turnip 的 DT_NEEDED 含 `libhardware.so`（Android HAL 库），
  **App 进程 classloader 命名空间不能 dlopen 系统 HAL 库** → ggml-vulkan init 失败 → Vulkan 回落 CPU。
  v0.2.6 时代 turnip 验证全在 CLI 测试基建，从没在 App 进程内验证过——入库即埋雷。
- **修复**：`jniLibs/arm64-v8a/libhardware.so` 极简 stub（源码 `stub_hardware.c`，NDK clang 编译，
  仅导出 turnip 实际 import 的 `hw_get_module` 返回 -ENOENT）。dlopen turnip 依赖解析在 app 自己的
  lib 目录命中 stub → 成功。LLM 推理不走 gralloc/AHardwareBuffer 导入路径，-ENOENT 安全。
  SONAME 必须与系统库同名（`-Wl,-soname,libhardware.so`）。
- **验收铁证**：logcat `using Vulkan HAL GetInstanceProcAddr from .../libturnip_freedreno.so`
  + `Found 1 Vulkan devices: Adreno (TM) 825 (turnip Mesa driver)` + `backend_ptrs.size()=2`
  + `loadModel result: true`。
- **坑**：NDK 裸 `clang --target=aarch64-linux-android` 缺 crt 文件，须用带 sysroot 的 wrapper
  （`aarch64-linux-androidXX-clang.cmd`）编译。

### web_search：并发多关键词 + 每回合搜索上限（max_uses 语义）

- **并发搜索**：`web_search` 加可选 `additional_queries: string[]`（最多 3 个），`Future.wait` 并行
  搜索全部关键词，合并返回（每关键词一小节 `[搜索：xxx]`，均分 1500 字预算）。描述教模型
  "一个问题的多个角度一次提交，不必多次调用"。
- **每回合搜索上限**：每次调用消耗 1 次（含重复）；达上限拒绝联网返回
  `ToolResult.error('本轮搜索次数已达上限（N 次）…请直接回答，不要再调用 web_search')`。
- **同内容去重**：主查询归一化（小写/去空白标点）相同 → 直接回缓存结果（`已搜索过，结果同上，
  未重复联网`），重复同样消耗预算尽快逼模型收敛。
- **设置项** `agentMaxSearchesPerTurn`（1~10，默认 5）；系统提示加规则：已有足够结果直接回答；
  收到"已达上限"立即停止调用。

### 智能体回答 tok/s 指标 + 思考流滚动

- agent 路径保存 answer 时补原生 `getInferenceStats()`（末步口径 = 答案步，与普通聊天同公式）；
  API 路线无原生 stats 不显示；首Tok 对多步回合无单步语义 → `firstTokenMs=0` 时整段省略。
- ThinkingStreamCard 内部 150px 滚动区 ScrollController + didUpdateWidget 跟随底部。

**验收**：test/agent + test/providers 全绿（259+ 项）；analyze 无新增告警（既有 4 项为旧代码）。
APK：debug `app-debug.apk` / release `app-release.apk`，字符串级验收过（libhardware.so +
libturnip_freedreno.so 均在 APK）。

---

## [0.2.7] — 2026-09-29（分支停维护 · 主干统一）

### 分支停维护（用户指令）

- `spike/opencl-bonsai2-ptq1-gemm` 快进合并进 main（含 v0.2.6 + PTQ1_0 GEMM + FWHT hadamard +
  Turnip 驱动 + agent 内嵌工作流重构），此后所有开发只在 main 做。
- **主仓 `third_party/llama.cpp` 树 = spike 完整树（fe8156f 基线）；此前「b11028 半升级 +
  PTQ graft」方向废弃**，别再按那条线排查编译错误。

### API 视觉接通

- kick 把 imagePath 写进 user/message 事件，`deriveModelMessages` 投影，OpenAiAdapter
  `attachWireImages` 转 image_url part（visionCapable 门控，每 step 重发；
  OpenAiService.encodeImageFile 带 8 张 FIFO 缓存）。

### 思考流单独展示

- adapter.generate 新增 `onThinking` 通道（全量快照推送）；API 原生路线解析
  `delta.reasoning_content` / `reasoning` + content 内嵌 ` think` 剥离
  （OpenAiNativeStreamAssembler 字符状态机，跨分片安全）；本地/文本协议路线走
  `AgentStreamProcessor.thinking`。chat_provider 节流 120ms 落 `agentUiStateProvider.thinking`；
  UI = agent_workflow.dart ThinkingStreamCard（live 回合内嵌，自动展开跟随滚动，点按头可手动收起）。

### 工具卡压缩

- ToolActivityCard 从 ExpansionTile 卡改为单行紧凑行（~22px：图标+名+参数摘要+执行中），
  点按行内展开参数/结果。

**回归**：test/agent 全绿（phase6_test 点按目标同步更新）；新增 test/agent/vision_thinking_test.dart。

---

## [0.2.6] — 2026-09-28

### Bonsai-2 双后端补齐 + Turnip 错编双定案

**OpenCL：PTQ1_0 prefill GEMM 内核**（此前 decode 有专用内核、prefill 掉进逐行 matvec 反复发射）

- 新增 `mul_mm_ptq1_0_f32_l4_lm.cl`：BM64/BN64/BK32 分块 GEMM，raw `block_ptq1_0` 布局逐元素
  staged 三进制解码（pow3 三元选择规避 Adreno `__constant` 误编），BK=32 整除 QK=128 故
  K-tile 永不跨量化块；host 门控 ne00%128==0 + ne11≥32（与 q1_0 同门槛）。
- 桌面 Arc 140T（OpenCL 3.0 NEO）实测：pp128 **1.14 → 18.89 t/s（16.5×）**，tbo 174/174，
  e2e 答案正确。

**Vulkan：FWHT subgroup 门控 + Turnip 错编双定案**

- FWHT（tied-output 头每 token 必经）的 subgroup 变体判定并入三药门控；新增
  `GGML_VK_FWHT_SUBGROUP=1`（vk_flags.conf 可控）供 A/B。真机实锤：**Turnip shuffle 错编**
  （开启后 MUL_MAT_HADAMARD 8/27），原厂 0800.71 无罪（27/27）——门控默认关，恰好兜住。
- **Turnip e2e 乱码根因定案**：GEMM **大 n（≥48）编译器错编**——PTQ1_0 MMQ 二分
  n=16/24/32 全对、n=48/64/512 全错（ERR≈1.0）；f16 GEMM n=64/512 同错；原厂同 shader
  16/16 全绿；App 的 shader 集（shaderc v2026.3）同错 → 驱动端问题，与 glslc 版本无关。
- **0.2.3 时代 e2e 连贯之谜解开**：App JNI 的 `n_ubatch=16` 限制使 prefill 恒走安全区。
  CLI 复现（默认 ub512 乱码）与闭环（`-ub 16` 连贯）双双落地。
- **生产口径**：App n_ubatch 上限保持 ≤32（现值 16）为 Turnip 正确性必要条件；
  CLI/服务端用 Turnip 跑 Bonsai-2 必须 `-ub ≤32`。

**测试与文档**

- tbo 增补：hadamard 4096/8192 宽度（此前盲区）、PTQ1_0 二分/大 batch（n=64/128/512）、
  f16 大 n——本次定位主力，防回归。
- 新增验证记录 [`docs/vulkan_bonsai2_turnip_verify_2026-09-28.md`](docs/vulkan_bonsai2_turnip_verify_2026-09-28.md)
  （双驱动全矩阵：原厂 0800.71 / fork Turnip × 三药）与 `scripts/cl_enum.cs`（免编译器
  OpenCL 平台枚举探针）。

---

## [0.2.5] — 2026-09-27

### OpenCL 后端支持 PTQ1_0 三元量化（Bonsai-2 27B）

- Bonsai-2 27B 全模型 402 个 PTQ1_0 张量（GGML `type 143`，-1/0/1 三元，28 B/128 值）；上游 OpenCL
  后端只有 Q4/Q5/Q8 系列 mul_mv 内核 → 此前全部回退 CPU、decode 极慢。
- 新增 `mul_mv_ptq1_0_f32.cl`（Adreno 64-wide subgroup、2 trit/lane、subgroup 归约）实现全 GPU decode。
- **根治 Adreno OpenCL 编译器对 `__constant` 数组变址的误编**（`pow3[4]` 恒读 0 → 每块 16 trit 全解成
  -1，数据正确但内积系统性偏差）：弃用 `__constant` 数组索引，改三元表达式。
- 真机 `test-backend-ops` MUL_MAT PTQ1_0 套件 **174/174 通过**（含 67 个奇数尾行与 Bonsai 形状）。

> 块结构 / 编码 / 解码 / 内核并行 / Adreno 陷阱定位过程：
> [`docs/ptq1_0_opencl_bonsai2_2026-09-27.md`](docs/ptq1_0_opencl_bonsai2_2026-09-27.md)。

---

## [0.2.4] — 2026-09-27（智能体卡死路径根治 · v0.2.4-agent-stall-fix）

### 根因 1：工具调用块被 token 预算截断 → 静默降级成普通回答（主因）

- 模型输出 `{"name":"file_write","arguments":{"content":"……`（写到一半被 `maxTokensPerRound=512`
  拦断），`prompt_json_protocol` 括号不平衡 → **整段当普通文本返回** → 主循环判定"无工具调用 →
  本轮完成"，任务没做还显示得像成功。**这是"迭代一两下就停、没结果"的头号元凶。**
- 修复（`prompt_json_protocol.dart` `_parseText` 第 0 步三分类）：先 `_truncatedToolCall` 判定——
  ① 断在字符串/参数内容内部 → 抛 `LlmFailureCode.toolCallTruncated`（不可伪造执行）；
  ② 仅缺收尾括号且能补全 → 自动补括号照常执行（参数无损）；③ 补完仍非法 = 模型自身语法错误 →
  优雅降级为文本，**不误报截断**误导用户去调设置。`failure.dart` 的 `LlmRetry` 把 toolCallTruncated
  纳入有限重试预算。

### 根因 2：失败轮回溯历史旧答案冒充本轮回复（"重复问候 bug"）

- 第二轮起 turn 内失败 → UI 又显示第一轮的问候，像"模型只会这一句"。
- 修复：`ReactLoopAgent._turnAnswer` **只取本轮 append 的 assistant**，失败置空串绝不穿透历史；
  失败原因走 `_turnError` → chat_provider 明确报「⚠️ 本轮执行失败：…」，不再拿旧回复顶包。

### 根因 3：每轮重建 log 时 system 落在消息中段 → OpenAI 兼容服务端 400 拒收

- 新引擎每轮 importFromMessages 先导入历史，构造 agent 时才 append system → system 不在队首 →
  API 路线 400、本地 chatml 被中段 system 污染 → 表现为"执行不下去"。
- 修复：`SessionLog.deriveModelMessages` **system 恒置队首**（纯投影重排，不破坏事件序不变量）。

### 顺带：思考失控守卫 + 天气工具路径形态

- 思考块超长未闭合到阈值即主动止损（`agentThinkingMaxChars`，默认 6000，可调）。
- `get_weather` 改用 `https://wttr.in/<url-encoded-city>?format=…` 路径形态（`/?q=城市` 返回
  HTTP 500，路径形态 200）。

**回归防线**：test/agent 全绿 241 项（含截断三分类、toolCallTruncated 有界重试后终态 error、
lastTurnAnswer 不回溯、system 晚 append 仍恒队首）。

---

## [0.2.3] — 2026-09-27

### Vulkan 在 Adreno 825 重新可用（Turnip 直载）

- 原厂 0800.71 驱动 OTA 回归实锤后（2026-08-05 HyperOS OS3.0.305 OTA 后 7 月原味代码 + 新驱动同样
  拒建管线），切换 Mesa out-of-tree gen8 Turnip **App 内直载**：免 root、不碰系统分区。该驱动不导出
  任何 `vk_*` 符号，入口是 Android Vulkan HAL 模块（`hw_module_t → vulkan_device_t`，PFN 表偏移
  +0x70、GetInstanceProcAddr +0x88，逆向确认）；ggml-vulkan 4 处直接 C 符号调用全部改走 dispatcher，
  `GGML_VK_TURNIP=<驱动.so>` 指定直载。
- 数值损坏三根因逐一修复：
  - ① Turnip gen8 **错编 subgroup 算术归约（subgroupAdd）**——一切含归约的算子数值错 → 设备能力
    初始化处直接置 `subgroup_arithmetic=false`（一处覆盖全部 op 级选择），tbo f32 MUL_MAT 203/203；
  - ② 我方 `NO_SUBGROUP` 门控漏网——ssm_scan / gated_delta_net 管线选择直查 `device->subgroup_arithmetic`
    不走 use_subgroups 门控 → 直置 false 覆盖；
  - ③ GDN shmem butterfly 的 **S_V=128 lanes 配置错编**（clustered LANES=8 / 全宽 128 均坏）→
    `!subgroup_arithmetic` 时 lanes 钳 64（与已验证的 S_V=64 布局同构）。
- 验收：tbo GDN 36/36 + SSM_SCAN 12/12，LFM2.5-2.6B 短生成 5/5 连贯（6~10.6 t/s）、Qwen3.5-4B
  连贯（5.0 t/s）。

---

## [0.2.2] — 2026-09-26

### Vulkan / Adreno 825（8 Elite2）乱码与崩溃根治

- 驱动 0800.71 错编 `unpack8()`（Int8 capability）→ 量化模型输出乱码，另存在 subgroup matvec 管线
  创建失败、图融合 kernel 输出全零、dp4a 数值错误、decode 部分管线建不出共 5 个独立问题。
- 修复：shader 层用纯 32 位位操作替换 `unpack8()`（21 处调用点 + q8_0 反量化重写，位模式逐位等价），
  运行时默认注入 `GGML_VK_NO_SUBGROUP / GGML_VK_DISABLE_FUSION / GGML_VK_NO_MMV /
  GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`（JNI 层注入，可用 `/storage/emulated/0/TongYiLite/vk_flags.conf`
  覆盖做 A/B）。

---

## [0.2.1] — 2026-09-26

### 变更：联网搜索改为「用户自配 SearXNG 实例」

- **不再预置任何搜索实例**：`SearXNGSearchProvider.kDefaultBaseUrl` 与设置项默认值全部中立（留空 =
  未配置）。未配置时 `available()` 直接回「未配置 SearXNG 地址：请在 设置 → API 接入 → 联网搜索 填写」，
  而不是拿 `127.0.0.1` 去连手机自己再报一句误导性的"不可达"。
- **设置页「API 接入」新增 🌐 联网搜索配置卡**（`_WebSearchCard`）：启用开关、实例地址、API Key
  （可切换明文显示；http 明文传密钥到非回环地址时告警）、引擎白名单、搜索语言、最多条数、超时，
  以及「测试连接」——用输入框里的**草稿值**直接发一次真实搜索，回显条数 / 耗时 / 具体失败原因，
  不必先保存。数字项保存后回显真正生效的值（`SettingsNotifier` 会夹紧到合法区间）。
- **新增设置项与 setter**（`InferenceSettings` + `SettingsNotifier`）：
  `webSearchSearXngBaseUrl` / `ApiKey` / `Engines` / `Language` / `MaxResults` / `TimeoutMs`，
  全部随 settings JSON 持久化；每项 setter 保存后热更新到 `WebSearchSeam`，改地址无需重启应用。
- **provider 复用不打断连接池**：`applySearXNGProviderFromSettings` 先比 `configSignature`
  （由配置内容计算，非实例身份），内容未变直接复用现有实例；`WebSearchSeam.registerProvider`
  同签名也复用，避免每轮对话重建 Dio / 释放 HttpClient。

### 修复：搜索链路 4 处「静默失效」（不报错，只是搜不到或必超时）

- **URL 构造**：旧实现 `Uri.replace(query: …)` 生成 `host:8080?q=…`（空 path），依赖实例 308 跳到
  `/search` 才勉强能用，换成不跳转的实例就彻底失效。现在 `buildRequestUri` 自行补齐 `/search`
  （尾斜杠 / 已写 `/search` 均不会重复拼），并把查询参数合并进 `Uri.queryParameters`
  （`q` / `format=json` / `language` / `categories` / `engines`）。
- **HTTP 状态判定是死代码**：Dio 默认 `validateStatus` 只放过 2xx，`statusCode >= 400` 分支永远进不去。
  现在请求带 `validateStatus: (_) => true` 自行判定，并按状态码给出原因（401 未授权 / 403 被拒 /
  404 baseURL 多写路径 / 429 限流 / 400·422 引擎不被接受 / 5xx 实例内部错误）。
- **HTML 被误报成"不可达"**：Dio 只在 Content-Type 是 JSON 时才解码，实例未开 `format=json` 时
  `assureResponse<String>` 抛类型错，界面显示「SearXNG 不可达」把排查指向网络。现在按
  `ResponseType.plain` 收响应、自行 `jsonDecode`，明确提示「需在实例 settings.yml 的 `search.formats`
  加 json」；坏 JSON 单独报「响应不是合法 JSON」。
- **工具超时从未生效**：`ToolDefinition.timeout` 没有任何地方消费，且 `WebSearchSeam.search` 写死
  15s 默认值会覆盖设置项里的超时 → 慢实例上搜索必然超时。现在接缝的 `timeout` 默认为 null
  （null = 用 provider 自身配置），`ToolExecutor` 与旧 `agent_loop` 均改为 `tool.timeout ?? timeout`，
  `web_search` 声明 30s、provider 默认 30s、`connectTimeout` 6s。

### 优化：搜索质量、上下文预算与诊断

- **结果去重与排序**：URL 规范化（去 `utm_*` / `from` / fragment / 尾斜杠、scheme+host 小写）后去重，
  按 SearXNG `score` 降序，`take(maxResults)`；原始条数 > 映射条数时置 `WebSearchResult.truncated`，
  提示模型"换更具体关键词"。
- **回填文本预算**：单条摘要截到 200 字、整体截到 1500 字（`kSnippetMaxChars` / `kResultMaxChars`），
  够了就停 —— 端侧 `n_ctx` 常见 8k，8 条长摘要既挤占上下文也拖慢手机 prefill。
- **引擎白名单被拒自愈**：白名单里有该实例不认识的引擎时 SearXNG 返回 400/422，provider 去掉
  `engines` 参数自动重试一次（`kWebEngineRejected`），不会一错到底。
- **诊断挖到根**：`_describeDioError` 区分连接超时 / 接收超时 / 发送超时 / 取消 / 连接错误，并把被
  Dio 塞进 `DioException.error` 的真实 `SocketException`（含 `osError` 错误码）挖出来展示，附带
  `host:port` 与已耗时（实测不可达地址 2.0s 报「远程计算机拒绝网络连接。(1225)」）。
- **延迟来自引擎**：SearXNG 会等待实例上每一个引擎，存在访问不到的引擎时整次搜索被拖到超时
  （一台自建实例实测全引擎 21s，只留可达引擎 2.2s）。引擎白名单因此做成设置项并在界面上写明。

### 测试

- 新增 `test/agent/web_search_provider_test.dart` **21 项**（注入可编程 `HttpClientAdapter`，
  覆盖 URL 构造 3 类 base 变体、5 类错误分类、引擎被拒重试、URL 去重、score 排序 + truncated、
  摘要/总量预算、接缝不遮蔽 provider 超时、`ToolDefinition.timeout` 生效与全局超时兜底、
  provider 复用/重建、设置项 toJson/fromJson 往返、默认值中立）。
- 新增 `test/agent/web_search_live_test.dart`：真实实例连通性验收（打印条数/耗时/引擎/摘要长度）+
  不可达地址快速失败，**默认跳过**（需设 `SEARX_LIVE_URL`），不污染常规测试与 CI。
- 与本改动相关的用例全绿；改动涉及文件 `dart analyze` 无 error。

### 已知无关问题

- 全量 `flutter test` 另有 3 个测试文件（`loop_test` / `pipeline_test` / `subagents_test`）编译失败，
  根因是 `lib/agent/skills/*`、`lib/agent/agents_md/*`、`lib/agent/loop/agent.dart` 中尚未完成的
  WIP 语法/类型错误，与本次联网搜索改动无关。

---

## [0.2.0] — 2026-09-04

### 新增：端侧 Agent Lite 智能体

- **Agent 循环（参照 agent-loop step() 简化）**：模型 ↔ 工具多轮交互，轮次上限可配置（默认 5），
  工具结果以 user 角色消息回填后再生成，直到无工具调用返回最终回答。
- **协议可插拔**：`ToolProtocol` 抽象 + 按 `EngineCapabilities` 自动选协议；本地/API 首版统一走
  prompt-JSON/XML 文本协议（`PromptJsonProtocol` 双格式解析），原生 tools 留待能力探测后新增 adapter。
- **工具注册表**：分层（全局/按模型/用户）动态注册/注销、按模型可见性渲染清单；内置
  get_time/calculator/todo_write/todo_list/web_search/note/memory/shell/file/unit/weather 等工具。
- **设置页「智能体」Tab**：驱动模型选择（本地/API/跟随默认）、总开关、循环轮次/每轮预算/工具超时/
  智能体上下文/并行工具/联网搜索全部可调并持久化（按模型 `agentToolsByModel`）。
- **流式处理 `AgentStreamProcessor`**：思考块过滤（HTML/Qwen 双风格，含 Qwen3.5 不带 ing 的 ` think`）
  + XML/JSON 工具调用块增量隐藏。
- **llama.cpp fork 升级**：`third_party/llama.cpp` 换为 XHToken 官方 fork（`spark2_5` 架构 +
  function-calling），NDK 全量重建成功；旧版 b10176 仅本地备份不入库。
- **根治工具调用"缺参数"**（对照 `defineTool/validateArgs` 落地）：工具执行前统一必填校验，
  错误信息明确列出缺失参数名与用途并回填"补全后重试"；工具清单渲染带必填参数提示
  （如 `shell_exec（必填: command）`），让模型知道带参数工具必须给出哪些参数。
- 修复真机工具遵循率问题：提示语规则段与 XML 协议口径一致、强调必填参数、XML 数组参数解码、
  todo_write 兼容 JSON 字符串形态。**101 项单测全绿。**

### 新增：端侧 Python 执行（python_exec，Chaquopy 17.0.0 / CPython 3.11）

- **嵌入式 CPython 3.11**：Chaquopy 17.0.0 集成，APK 内嵌 `libpython3.11.so` + 标准库（stdlib .imy），
  `agent_runner.py` 经 MethodChannel（`com.dgxspark.tongyilite/python`）执行脚本，
  15s 超时 / 4KB 输出截断；无运行时优雅降级为明确错误，不影响其他工具。
- **沙箱授权体系（对照 escalation）**：严格更宽阶梯 `workspace-write` →
  `danger-full-access`；模型带 `sandbox_permissions` + `justification` 请求升级，
  agent 循环执行前经**用户确认框逐次批准**（allowed-once）；拒绝/升级标记与平台同文案
  （`[sandbox: file access denied under ...]` / `[sandbox: escalation available ...]`）。
- **设置页新增开关**：「Python 执行（python_exec）」与「完整文件访问授权」
  （danger-full-access 前置，依赖 MANAGE_EXTERNAL_STORAGE / All-Files-Access）。
- **123 项单测全绿**（新增 sandbox 阶梯/审批/字段声明/降级 22 项）；debug APK 已含 Python 运行时。

### 修复（代码质量评估 P0 隐患加固）

- **消息 role 反序列化崩溃**：`MessageRole.values...first` 三处直接抛 `StateError`——历史脏数据
  或将来新增 role（如 system）会让整个会话列表/消息读取崩溃。新增 `messageRoleFromName()`
  安全解析（未知 role 回落 user），`ChatMessage.fromMap` 与 SQLite 行映射统一替换。
- **语音消息 audioPath 持久化**：模型字段存在但 messages 表无该列，语音消息重进会话后
  「语音」标记全部丢失。数据库 **v2→v3** 迁移补列（`ALTER TABLE messages ADD COLUMN audioPath`），
  `saveMessage` 写入、行映射读取；顺带把 getMessages/getAllMessages 两份重复行映射收敛为
  `_mapMessageRow`。
- **原生消息 JSON 解析器重写**：`parseMessagesJson` 原用 `find('}')` 截取对象——内容含
  `{`/`}`（贴代码/JSON）被截成空内容、`\n`/`\"` 不解码（多行提问以字面量 `\n` 喂给模型）、
  结尾转义反斜杠的内容丢失。重写为结构化解析 + 完整 JSON 字符串解码（`\uXXXX` 含代理对
  → UTF-8）；宿主机编译 + 11 个行为用例全过（覆盖三个旧失效场景）。
- **设置写入原子化**：`SettingsService.save` / `ModelDisplayNameService.save` 改为
  先写 `.tmp` 再 rename——崩溃/断电不再留半截 JSON 导致用户配置静默回默认。
- **假数据 stub 移除**：`getAvailableSpace`（恒 64GB）、`hasEnoughMemory`（恒 true）、
  `checkAllModels`（假 5120MB 空闲）均无消费者，删除；「清空日志」按钮空实现改为真实清空
  （`ModelManagerNotifier.clearLogs()`）。
- **日志页「刷新」按钮移除**：原实现 `ref.invalidate(modelManagerProvider)` 会重建 notifier
  并把状态复位为 idle，让已加载的模型在 UI 上显示「未加载」。
- **死代码/过期注释清理**：`g_callback_obj`（从未赋值 + 两处无效 DeleteGlobalRef）、
  `reportLoadingLog` 重复前置声明、`ModelStateExtension`（调用即抛 UnimplementedError）、
  `_migrateLegacyMtp` 同分支冗余、model_provider 过期 vision 注释。

## [0.1.6] — 2026-08-19

### 引擎升级

- **llama.cpp 升级到上游 master**：vendored 从 `f5b9bd3`（b10173，2026-07-29）升级到
  `fe8156f`（2026-08-19，含 333 个上游 commit）。API 适配：`llama_sampler_init_penalties`
  新签名（增加 `n_vocab` 参数，JNI 两处调用点已同步）；`LLAMA_INSTALL_VERSION` →
  `LLAMA_VERSION_BASE`（上游 CMake 变量改名，项目 CMake mtmd 段已适配）。

### 天玑 / Mali Vulkan 崩溃根治（真机验证）

**症状**：天玑（MediaTek Mali-G68）上选 Vulkan 后端，加载模型或首次推理即 SIGSEGV
（`vulkan::api::QueueSubmit+0`，fault addr 0x0）。Adreno 正常。

**排查过程（逐项排除）**：验证层（APK 内 13MB `libVkLayer_khronos_validation.so`，
Flutter debug 打包带入，已从打包排除）→ `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT/F16/ASYNC`
→ `internallySynchronizedQueues` 特性 → 均非根因。

**最终根因**：Mali 驱动的 `vkGetDeviceQueue2`（Vulkan 1.2）返回 dispatch 表为 NULL 的坏
queue → 首次 `vkQueueSubmit` 崩在 loader trampoline。**改用 Vulkan 1.0 的 `vkGetDeviceQueue`
修复**（Impeller 同款路径）。

**最终 patch（3 处，仅 ARM vendor 0x13B5 生效，ggml-vulkan.cpp）**：
1. `ggml_vk_create_queue`：Mali 用 `device.getQueue(family, index)` 替代 `getQueue2`；
2. `has_internally_synchronized_queues` 在 Mali 强制 false；
3. `buffer_device_address` 在 Mali 强制 false（驱动上报 true 但 `getBufferAddress` 崩）。

> 注意：**不要**调用 `VULKAN_HPP_DEFAULT_DISPATCHER.init(device)`——Mali 上会把
> `vkQueueSubmit` 等 loader trampoline 覆盖为 NULL，引入新崩溃（已验证）。

### 其他修复与优化

- **mmproj 视觉编码后端跟随主后端**：原来写死 `MTMD_BACKEND_DEVICE=OpenCL`（Adreno 时代
  遗留），选 Vulkan 时显示矛盾、天玑上 OpenCL 不可用。现按 `enable_gpu` + `backend` 选择
  CPU/OpenCL/Vulkan，天玑上正确显示「图像理解 (Vulkan GPU 编码)」。
- **天玑 OpenCL 设置置灰**：检测到 MediaTek SoC 时，GPU 后端 OpenCL 选项禁用并提示
  「天玑芯片不支持 OpenCL，优先 Vulkan」（真机实证：天玑 `libOpenCL.so` 仅为 72KB
  Khronos ICD 加载器空壳，`/vendor/etc/OpenCL/vendors/` 无驱动注册 → 枚举 0 平台）。
- **标题栏字体调小**：`TongYi-Lite` 标题从默认 AppBar 大字号改为标准大小。
- **Gradle 16 核并行构建**：`-Xmx8g` + `workers.max=16` + `parallel=true`，NDK 全量重编
  从 20+ 分钟降到 ~2 分钟。
- **设备信息通道**：新增 `getDeviceInfo` MethodChannel（暴露 SoC 硬件信息），供设置页
  按芯片判断 OpenCL 可用性。

### 性能说明（天玑）

- 天玑 900（Mali-G68）Vulkan 解码实测 ~5.7 tok/s（0.8B），约为 CPU 的 1/3——这是
  **Mali-G68 无矩阵加速单元的硬件天花板**（社区 PR #18493/#27163 佐证，均未合入主线），
  非软件 bug。大模型（4B+）上 GPU 卸载仍可省内存。
- 恢复 `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` 等临时排查开关（非崩溃根因，纯性能杀手）；
  保留 Mali 实测较稳的路径（BDA / internal-sync 禁用由 vendor 判断自动生效）。

## [0.1.3] — 2026-08-04

### 体验优化

- **助手消息复制**：气泡右下角新增小号复制图标，点击即复制全文并提示「已复制回复内容」。
- **性能指标标签精简**：消息底部统计由「首Token / 总耗时」改为紧凑的「首Tok / 耗时」
  （如 `首Tok 1.2s · 耗时 5.3s · 14.5 tok/s`）。
- **Bonsai27B 等大模型下载断点续传修复**：旧逻辑每次失败都删除 `.tmp` 残留、且探测用
  `GET` 把整个多 GB 文件拉进内存，大文件网络抖动即反复失败/断开。改为最多 8 次自动重试
  + 失败保留 `.tmp` + 按 HTTP `Range` 断点续传（`hf-mirror`/`huggingface` 均支持 206），
  探测改为 `Range: bytes=0-0` 仅取 1 字节；错误文案不再误导「CDN 不支持续传」。
- **自定义模型名称**：设置页每个模型卡片底部新增可编辑名称框（持久化到
  `model_display_names.json`）；聊天页右上角加载后优先显示自定义名，未设置则回落「模型就绪」。
- **切换模型不再红屏（友好提示 + 安全切换）**：推理中点击切换模型先弹友好确认框
  （橙色信息图标「已有模型正在运行」），确认后先 `stopGeneration()` 停止生成，再卸载旧模型、
  加载新模型，避免卸载正在推理的模型导致原生引擎崩溃红屏。
- **大模型加载实时进度弹窗**：点击「加载到内存」后弹出不可取消的「正在加载模型…」对话框，
  实时展示原生层最新加载日志；加载完成走原成功/失败提示路径。

### 修复（2026-08-04 晚 · 真机验证）

- **tok/s 口径对齐真实值**：聊天气泡的 tok/s 此前数的是「字符数」且分母含 prefill，与 logcat
  对不上。现由 JNI 回传真实 `n_gen`（decode token 数）与 `t_gen_ms`（纯生成耗时），UI 与
  logcat 完全一致（实测 10.2 / 8.7 / 8.5 tok/s 三档全对齐）。
- **n_ubatch 按后端动态分设**：GPU 路径 `n_ubatch=512`（prefill 走 GPU kernel，规避 CPU 量化
  GEMM bug 并显著提速 prefill，实测 4B 多轮 prefill 1.4s）；CPU 路径保留 `16` 保正确。
- **聊天顺序改为标准「上旧下新」**：去掉 `ListView reverse`（此前导致最旧的显示在底部、最新的
  在顶部），最新消息固定在下；流式输出期间自动滚到底部保持可见，用户上滑读历史后暂停跟随。

## [0.1.2] — 2026-08-03

### 补充修复（2026-08-04 · 真机验证）

- **量化 GEMM 路径计算出错（根因 5）**：`n_ubatch=512` 时，prompt ≥32 tokens 的 prefill
  进入 ggml-cpu 量化 GEMM 路径产生垃圾 logits（第一轮 15 tokens 走 vec_dot 正常，第二轮
  37+ tokens 乱码 `oother民nedbish枉叶`）。`n_ubatch` 调回 `16` 强制走正确的 vec_dot 路径
  （首 token 延迟略增，GEMM bug 待 ggml-cpu 侧修复后恢复）。
- **重复惩罚失效（根因 6）**：采样循环缺 `llama_sampler_accept()`，penalties 的 token
  历史永不更新 → repeat penalty 永不生效 → 退化循环（9841/57699 反复、无 EOS）。采样后
  补 `llama_sampler_accept(smpl_chain, new_token)`。
- **flash attention CPU 陷阱**：`LLAMA_FLASH_ATTN_TYPE_AUTO` 在 CPU 后端会实际启用
  （ggml-cpu 实现了 FLASH_ATTN_EXT op），seq_rm 清空 KV 后第二轮 prefill 乱码。当前
  `DISABLED`，待状态重置验证后恢复。
- **流式输出块化**：`on_token` 回调批处理从 64 字节（≈21 个 CJK 字符）改为 8 字节
  （≈2 字），恢复逐字流式观感。

### 修复（多轮对话正确性 · 重大）

彻底修复「第一轮正常、第二轮起输出乱码 / 死循环（"魔魔魔…"）/ 空回复 / 只出两个字」的问题。
真机（Xiaomi onyx，Qwen3-0.6B Q4_K_M）连续三轮对话已验证正常。

- **KV 缓存跨轮残留（根因 1）**：`llama_memory_clear()` 在本版 llama.cpp 上对
  hybrid/unified 后端是**空操作**，不重置每序列长度计数器；从位置 0 重新解码只是
  「叠加」在上一轮的陈旧 KV 之上，注意力被污染 → 从第二轮起坍缩为退化循环。
  改用 `llama_memory_seq_rm(mem, 0, 0, n_ctx)` 真正清空序列 0。
- **`kv_unified = true` 强制走 hybrid memory（根因 2）**：该路径的 `seq_rm` 只要
  recurrent 部分不支持就整体返回 `false`，注意力 KV 长度计数清不掉。Qwen3 是纯
  Transformer，无需 unified，改回 `kv_unified = false`（llama.cpp 官方默认值），
  经典 KV 的 `seq_rm` 可靠生效。
- **`decode_pos` off-by-one（根因 3）**：`n_gen++` 原本在计算 `decode_pos` 之前执行，
  导致每轮生成位置跳格、KV 出现空洞，表现为"每轮只出两个字"。`n_gen++` 挪到
  `llama_decode()` 之后，保证 `decode_pos = kv_position + n_gen` 连续。
- **prompt 多 token 批量解码写坏 KV（根因 4）**：13 token 的短 prompt 侥幸正常、
  33 token 的第二轮 prompt 解码后 logits 被压平（top5 全部落在 12.0~12.6 一条直线，
  对比正常轮的 42.18 / 38.60 / 35.47）。改为**逐 token 解码 prompt**，与已验证可用的
  生成循环走同一条单 token 路径。
- **`llama_batch_get_one()` 返回 pos=nullptr 导致 SIGSEGV**：本版该函数只借用 token
  指针，`pos / n_seq_id / seq_id / logits` 全为 `nullptr`，手动填充即崩溃。改用
  `llama_batch_init(n, 0, 1)` 分配真实批次并自行填写各字段。
- **`llama_get_logits_ith()` 下标越界导致 SIGABRT**：该下标是**相对最近一次 decode 的
  batch**，不是全局 token 位置。改为逐 token 解码后最后一批只有 1 行，旧代码仍用
  `n_prompt-1` 取值 → `ggml_abort` 整个进程挂掉（debug 构建下 `GGML_ABORT` 而非
  `return nullptr`，兜底判断永不生效）。统一改用 `-1`（源码明确支持负下标 =
  最后一个输出行），与 batch 大小解耦。
- **消息重复注入**：Dart 侧已把当前消息一并存入历史再整体下发，JNI 侧又 append 了一次
  → 移除 JNI 的重复拼接。

### 新增

- **`resetContext()` 全链路**：Dart `InferenceService.resetContext()` → MethodChannel →
  Kotlin `InferenceEngine.nativeResetContext()` → JNI `g_engine.resetContext()`。
  `ChatNotifier` 记录 `_currentKvConvId`，检测到切换会话时主动清空 KV，避免跨会话污染。

### 变更

- 设置页「GPU 层数」滑块在 GPU 开启时置灰不可调，并说明：本设备（Adreno 825）**部分卸载
  会输出崩坏**，故 GPU 模式固定为全量卸载。

---

## [0.1.1] — 2026-08-03

### 新增

- **Vulkan GPU 加速**（端侧 LLM 上 GPU）：arm64-v8a 启用 ggml-vulkan 后端
  - `CMakeLists.txt` 在 `ANDROID_ABI == arm64-v8a` 时强制 `GGML_VULKAN=ON`，构建主机用
    LunarG Vulkan SDK（glslc + SPIRV-Headers + `<vulkan/vulkan.hpp>`）预编译着色器
  - 新增 `host-toolchain-mingw.cmake`：在 Windows 构建主机用 MinGW-w64 (GCC) 编译
    `vulkan-shaders-gen` 主机工具（完全静态链接，零 DLL 依赖）
  - `tongyilite_jni.cpp` 新增 `detect_gpu_layers()`：**运行时**探测 ggml 后端注册表，
    发现 GPU 设备才启用卸载，否则回落 `0`（纯 CPU），同一 APK 可在无 Vulkan 驱动的设备上安全运行
  - **推理引擎设置 UI**：设置页「推理引擎」标签页新增「启用 GPU 加速」开关（默认开启）
    与「GPU 层数」滑块（默认 20）。关闭开关即纯 CPU 推理；开启时把用户设定的层数传给原生层
    （`enableGpu` / `gpuLayers` 经 MethodChannel → Kotlin → JNI 透传），实现运行时可控的 GPU offload
  - 依赖链 `libggml.so → libggml-vulkan.so → libvulkan.so`（系统运行时提供）
  - CPU 优化（KleidiAI + SME2）作为 Vulkan 不可用时的备选方案
- **模型下载系统**：完整的模型选择、下载和缓存管理
  - 多镜像源优先（hf-mirror → ModelScope → HuggingFace），HTTP Range 断点续传
  - Riverpod 状态管理 + UI 实时进度，SHA256 完整性校验，磁盘空间检测
- **设置页 UI**：模型管理界面（卡片展示、下载进度、状态芯片、存储信息）
- **对话持久化**：SQLite (sqflite) 存储对话和消息历史

### 修复

- **Android 构建环境**：Gradle plugin 通过 `includeBuild` 复合构建解析，阿里云 Maven 镜像解决 dl.google.com 超时
- **NDK + CMake**：安装 NDK r27.0.12077973 + CMake 3.31.6，修正 CMakeLists.txt 路径（5 级 `../`）与 Vulkan 编译依赖（SPIRV-Headers / Vulkan include / NDK Vulkan 桩库按 minSdk API 级别）
- **C++ JNI bridge**：适配 llama.cpp b1017+ 新 API（`llama_model*` → `llama_vocab*`、`llama_init_from_model`、`llama_token_eos(vocab)` 等），手动实现 temperature + top-p 采样
- **Dart 编译错误**：修复 `ConsumerStateNotifier`、`const DateTime(0)`、`as int? == 1` 运算符优先级、重复 `ModelConfig` 类冲突等约 50 个错误
- **Android 资源缺失**：创建 ic_launcher mipmap + Theme.TongYiLite style + colors.xml
- **Kotlin import**：修复 MainActivity.kt / InferenceService.kt 缺少 Intent/Context import

### 修复（运行时稳定性 · 重大）

- **推理正确性**：彻底修复大模型"答非所问 / 乱码 / 一直转圈"
  - 每次生成前 `llama_memory_clear` 清空 KV cache，避免多轮后上下文污染导致 padding token（151935）无限循环
  - 修复 `parseMessagesJson` 悬垂指针（`llama_chat_message` 只存 `const char*`，改用 `deque<string>` 持有字符串）
  - 修复 `llama_batch.n_tokens` 漏设（首 token 后 decode 失败）与 `llama_get_logits_ith` 越界（SIGABRT）
  - 修复 Qwen3 思考模式空思考块注入 off-by-one（`"assistant\n"` 长度 10 误写 11），并新增「思考模式」开关（默认关=直接作答）
  - 修复 top-p nucleus 采样退化成贪心（cumsum 早停）
- **GPU 加速默认关闭**：ggml-vulkan 在小米 onyx（Adreno 825）上卸载层数后第 2 个 token 起数值崩坏（已知 GPU 后端数值 bug），故「启用 GPU 加速」默认改为关闭，回退稳定纯 CPU 推理；开关变更需重新加载模型生效
- **CPU 推理提速**：采样改用 `partial_sort` top-K(K=128) + top-K softmax（替代全词表 sort），显式设置线程数 `min(硬件并发, 8)`

---

## [0.1.0] — 2025-07-29

### 新增

- **端侧 LLM 推理引擎**：基于 llama.cpp b1017+，支持 KleidiAI + SME2 优化
- **Flutter 前端**：Material3 设计，聊天界面、设置页面、模型管理
- **Plugin 插件架构**：支持视觉/语音/文本/文件任务的热插拔 Plugin 系统
- **荒野求生游戏化任务**：远程指令推送 + Plugin 离线执行 + 结果回传
- **架构设计文档 v2**：完整的系统架构与技术选型说明
- **编译与调试指南**：BUILD_AND_DEBUG_GUIDE.md

### 技术栈

- Flutter 3.x + Riverpod 状态管理
- Android NDK r29 + CMake 3.31
- JNI 直调通信（无 HTTP Server）
- Qwen3-1.7B-Instruct Q4_K_M 默认模型

### 文档

- 架构设计 v2
- Plugin 架构设计
- 实施方案
- 移动端 LLM 基准报告 v2
- 编译与调试指南
