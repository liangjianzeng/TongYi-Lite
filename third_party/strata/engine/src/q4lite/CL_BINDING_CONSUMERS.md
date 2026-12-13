# CL 绑定面消费枚举表（路线 B 制度化交付物）

> 产出 2026-12-13（agent-41，lead 施工令 gap2/gap3 绑定面收口；设计依据 = scout /tmp/agent_gap23_binding_design.md §2.2）。
> 用途：对注册表逐核列指针实参 → 分配点 → 注册状态。新 .cl 注册时按此表核对消费面，防"注册了但
> buffer 漏注册 → arg_fail 静默 replay"。运行时视角 = STRATA_CL_DEBUG per-name 计数器
> （strata_cl_dispatch.hpp，hit/miss 汇总，退出打印）；本表 = 编译期/分配期视角。两视角互补。

## 〇、注册机制摘要

- 注册表：strata_cl_dispatch.hpp `strata_cl_register_defaults`（现 25 件 = 20 + gap8 moe 三核 + gap2b gamma/fill_pos）。
- 分配面注册：`cl_reg_host_buf(ptr, bytes)`（USE_HOST_PTR）只能落**尺寸已知处**（launch 点 cl_set_arg 只拿裸指针）。
- find_mem = **exact 指针查表**：arena base 注册对偏移子指针无效 → arena carve 面必须逐子指针注册。
- dalloc 收编（agent-41）：q4_engine.cu `dalloc` 模板内 STRATA_BACKEND_OPENCL 守卫自动注册 → 该文件全部
  dalloc 点（I.h/hn/u/x/y/t/raw/xr/rlog/rw/ridx/sh_a/sh_y/sg/lg/xlast/rot/trot/shr、gu/act/ye 非 alias 路、
  moe.ctr、rctr、d_ids、iota、h_bf16、hc_rstd、loop_*、d_taps* 等）分配时点自动注册，无需手工清单。
- 时序契约：注册块在 ClRuntime.init 之后（q4_main.cpp:655-665）；init 前分配 rt.ready=false → 跳过（同语义）。
- 一致性方向（R1，未测）：CASE_B 驱动拷贝语义下 host 写在注册后的可见性未探针实证；现有实例（gu/act memset
  在注册后、rctr 保留 memset 后显式再注册）按现状维持，K40/小米13 方向探针是 K90 全跑前置闸（scout §5.2-3）。

## 一、注册核 × 消费面 × 注册状态（25 件）

| # | 注册名 | .cl kernel | 指针实参（launch 面） | buffer 分配点 | 注册点 | 状态 |
|---|---|---|---|---|---|---|
| 0 | k_fwht128 | k_fwht128_scalar | x,y（ling32 fwht128，ling32_kernels.cu:505） | I.xr/I.rot 等（q4_engine.cu dalloc） | dalloc 收编 | ✅ |
| 1 | k_quant_q8 | k_quant_q8_scalar | 量化 in/out | I.* scratch（dalloc） | dalloc 收编 | ✅ |
| 2 | k_swiglu_mul | k_swiglu_mul_scalar | gu,act | I.gu/I.act（dalloc 非 alias / scratch_union carve alias） | dalloc 收编 + clreg_su（alias 子指针） | ✅ |
| 3 | k_sum_z | k_sum_z_scalar | z 面 | I.*（dalloc） | dalloc 收编 | ✅ |
| 4 | k_halo_finite97 | k_halo_finite97_scalar | halo 有限性面 | halo 路径 buffer | 既有面 | ✅（halo=0 档不发射） |
| 5 | k_halo_ple_seed_dequant | k_halo_ple_seed_dequant_scalar | ple seed 面 | I.d_ple_seed_idx 等 | dalloc 收编（halo=2 路） | ✅ |
| 6 | split_idx_kernel | k_split_idx_scalar | idx_qk, sc.qi, sc.raw | pj_ix_（mixer arena take）/ I.pix（MTP arena）；sc.qi/sc.raw（attn scratch carve） | **agent-41**：q4_mixers_fn.cu pj_ix_ + q4_mtp.cu I.pix + q4_attn.cu attn_scratch_assign | ✅ |
| 7 | fwht128_kernel | k_fwht128_scalar | x,y（ling32 L::fwht128） | I.*（dalloc） | dalloc 收编 | ✅ |
| 8 | k_s8f_split | k_s8f_split_scalar | W（262B superblock）, x, out | W=DevMat.p；x/out=I.* | reg_mat（全层权重）+ dalloc 收编 | ✅ |
| 9 | gemv2_swiglu_kernel | k_gemv2_swiglu_scalar | Wg,Wu,act,out | W=DevMat.p；act/out=I.* | reg_mat + dalloc 收编 + clreg_su | ✅ |
| 10 | gdn_step_norm_multi_kernel | k_gdn_step_norm_multi_scalar | gdn 状态/投影/norm | gdn S/hist（mixer take）、pj_qkv 等 | **漏点**（见 §二） | ⚠️ replay |
| 11 | ssm_a_kernel | k_ssm_a_scalar | ssm_a、A_log | ssm_a=mixer take；A_log=gap5 注册 | A_log ✅ / ssm_a **漏点** | ⚠️ 部分 |
| 12 | gates_kernel | k_gates_scalar | gates 面 | mixer take | **漏点** | ⚠️ replay |
| 13 | conv_l2_kernel | k_conv_l2_scalar | conv 权重/状态 | ly.gdn.conv（gap5 ✅）/ 状态 mixer take | 权重 ✅ / 状态 **漏点** | ⚠️ 部分 |
| 14 | conv_hist_kernel | k_conv_hist_scalar | hist 面 | mixer take（gdn_hist_bytes） | **漏点**（st.hist 同族） | ⚠️ replay |
| 15 | norm_rope_kernel | k_norm_rope_scalar | x,gamma,pos,out,rope 面（native_rope 16 参） | x=pj_q_/pj_k_/sc.qi；gamma=gam 子指针；pos/out=sc.* | **agent-41**：mixer pj_q_/pj_k_ + gam×4 + attn scratch | ✅（mrope_table 非 null 时另计） |
| 16 | gemv_sk_kernel | k_gemv_sk_scalar | c(权重),act,out | W=DevMat.p；act/out=I.* | reg_mat + dalloc 收编 | ✅ |
| 17 | k_argmax_par | k_argmax_par_scalar | logits,ids | I.rlog/I.rw（dalloc） | dalloc 收编 | ✅ |
| 18 | k_bw_block_topk_256k | k_bw_block_topk_256k_scalar | bw topk 面 | bw 路径 buffer | 既有面 | ✅ |
| 19 | k_router | k_router_scalar | ridx, gate 权重, ctr | I.ridx/I.rctr（dalloc+显式）、moe.gate/sh_gate_w per-layer | dalloc 收编 + gap4/gap5 块 | ✅ |
| 20 | k_moe_gu_scalar | k_moe_gu_scalar | pool/pair_tab 面（agent-40 gap8） | sec4_/ring/pair_tab arena | **待 pair_tab 基础设施**（agent-40 注记） | ⚠️ 设计内 replay |
| 21 | k_moe_dn_scalar | k_moe_dn_scalar | 同上 | 同上 | 同上 | ⚠️ 设计内 replay |
| 22 | k_moe_act_scalar | k_moe_act_scalar | gu/act/ye 面 | I.gu/act/ye | 已注册（clreg_su/dalloc）但实参序不同构 → replay | ⚠️ 设计内 |
| 23 | gamma_kernel | k_gamma_scalar | w（q/k/ix_ln 权重）, out=gam 子指针, n | 权重=gap5 块；gam=mixer arena take | gap5 ✅ + **agent-41** gam×4（q4_mixers_fn.cu 层循环） | ✅（gap2b 本批） |
| 24 | fill_pos_kernel | k_fill_pos_scalar | sc.pos, rows/per/pos0 | attn scratch carve（mixer 主/worker + MTP） | **agent-41** q4_attn.cu attn_scratch_assign 单点 | ✅（gap2b 本批） |

## 二、已知漏点清单（未注册消费面，按优先级）

1. **gdn 状态族（最高优先，scout 同判）**：st.S/st.S_bf16/st.hist（q4_mixers_fn.cu assign_gdn_s + take）、
   ssm_a 临时、gdn verify buffer——tier-2 gdn 六核（#10-14）消费面。落点 = mixer 层循环 take 处逐子指针
   注册（模式照抄 agent-41 gam 块）；尺寸源 gdn_state_bytes/gdn_hist_bytes。
2. **GDN 投影 arena**：pj_qkv_/pj_z_/pj_a_/pj_b_/pj_y_/pj_r_（mixer take/take_g）——gdn 核消费面，同上批处理。
3. **PLE 非 alias 路专用 buffer**：ple_emb/ple_gvn/ple_hist/ple_tmp/ple_snap（q4_engine.cu:751-763 分配）——
   clreg_su 只覆盖 alias 路子指针；halo_ple_seed_dequant（#5）消费面需核对后落注册。
4. **moe.q8x/q8a**（halo 快路，q4_engine.cu:786-790 区）——Adreno 档 halo 开启判据核对后决定。
5. **d_sec4/d_experts/d_slab_ptrs**（路由专家池）——F1 grouped .cl 落地时转必注册面；slab_ptrs 指针数组
   不得直接注册，须整数间接化（scout §3.1-3，与 pairtab scout 接口对齐；agent-40 pair_tab 设计即此面）。
6. **GroupWork 六件**（perm/tile_e/tile_j/exp_start/exp_cnt/ntiles，grouped_alloc q4_moe.cu:1442-1456）——
   同上 F1 面；grouped_free 配 unregister（ClRuntime 现无 unregister，scout §2.4）。
7. **KV 池/page_table**——无已注册核消费，暂不注册。
8. **mrope_table()/rope rt 指针**——纯文本模型 = null（NULL cl_mem 面已通，cl-null-arg 批次）；多模态档
   rope table 非 null 时未注册 → arg_fail replay。
9. **MTP arena 余面**：I.po/I.gu/I.act/I.ye/I.lg 等（q4_mtp.cu fl[] 表）——MTP moe/attn 输出面，MTP 路
   分发启用前按本表模式补。
10. **dalloc 收编的过度注册面**（无害注记）：d_ids/iota/h_bf16/hc_rstd/loop_*/d_taps* 等无已注册核消费
    buffer 现随 dalloc 自动注册——init 期一次性 clCreateBuffer 税，量级可忽略；若足迹敏感（scout R2 内存
    倍乘实测）再收敛。

## 三、运行时核对工具（STRATA_CL_DEBUG）

- `STRATA_CL_DEBUG=1` → 逐发 stderr（no_reg/prog_fail/arg_fail/launch_fail/readback_ab）+ 退出时全名表
  `CLDBG stat <name> hit=N miss=M`。
- 判读：miss>0 ∧ hit=0 = 该核全量 replay（注册缺失或消费面漏注册，对照 §一/§二）；hit>0 ∧ miss>0 =
  部分发射漏（典型 = 某参数指针未注册或某层权重 null）；表内无某注册核 = 该档运行路径不发射它。
- 热路验收基线（scout §5.2-5）：decode 一轮后 k_fwht128/k_s8f_split/k_gemv_sk/k_router/k_split_idx/
  gamma_kernel/fill_pos_kernel 系 hit>0、热路 miss≈0；grouped/moe codec 族 miss = 预期（F1/pair_tab 前）。