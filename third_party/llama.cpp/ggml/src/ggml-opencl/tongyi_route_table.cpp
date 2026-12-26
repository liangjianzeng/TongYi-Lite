// tongyi_route_table.cpp —— MoE MUL_MAT_ID 路由表本体（R1）
// [tongyi R1 2026-10-25] 行为零变化承诺：本表 R1 只做查表决策镜像 + 记账；
// 等价性由 tongyi_route_table_test.cpp 的 legacy 参照实现钉死（断言逐 case 对拍）。
// 镜像源码（git=41ae9a72 + G-725 插桩 865f75cd）：
//   use_adreno_moe_kernels      ggml-opencl.cpp:9662
//   moe_use_dense_loop          ggml-opencl.cpp:9728
//   supports_op MUL_MAT_ID      ggml-opencl.cpp:10338-10423
//   派发器 ggml_cl_mul_mat_id   ggml-opencl.cpp:29586-29705
//   batched 静态门（G-725 后）   ggml-opencl.cpp:25046-25200
#include "tongyi_route_table.h"

#include <string.h>

namespace tongyi {

// ---- 表本体：一行一路线。改行先看 owner。 ----

// batched 行的静态门 = legacy batched gate 0/1/4/5/6/7/8（平面/extras/对齐是运行时门，
// R1 留给旧门，R2 并入 plane 需求检查）。
static const RouteSpec kSpecs[] = {
    {   // q4_0 batched：K%32 + M%128 + 名字/代际/E17 门；view 见 ctx.moe_view_slot
        //（[TYL-UNLOCK-R4] 默认禁入 = G-740 原判据；解锁 env 下要求槽位对齐）
        "mmid_q4_0_batched", BATCHED_MOE, RTYPE_Q4_0,
        { /*k_mult*/ 32, /*m_mult*/ 128, /*n_mult_dense*/ 0, /*need_e_gt1*/ false,
          NAME_FFN_EXPS_OR_AS, /*moe_gen_policy*/ true, /*reject_e17*/ true,
          /*forbid_view*/ false, /*view_slot_align*/ true, /*max_cols*/ 1LL << 20 },
        "mmid_q4_0_dense", "dspark",
    },
    {   // [tongyi 2026-10-25] q4_1 batched：故意扩展（非 legacy 等价）。executor 内核
        // gemv/gemm_moe_q4_1_f32_ns 与 q4_0 ns 同族在树，set_tensor extra_q4_1 三平面
        // （d/m/q）在（:11718）；legacy 类型白名单从未放行 q4_1，混合量化模型
        // （Ling-3.0-tiny：blk.1/2 ffn_down_exps q4_1）被迫落 CPU。门集镜像 q4_0。
        "mmid_q4_1_batched", BATCHED_MOE, RTYPE_Q4_1,
        { /*k_mult*/ 32, /*m_mult*/ 128, /*n_mult_dense*/ 0, /*need_e_gt1*/ false,
          NAME_FFN_EXPS_OR_AS, /*moe_gen_policy*/ true, /*reject_e17*/ true,
          /*forbid_view*/ true, /*view_slot_align*/ false, /*max_cols*/ 1LL << 20 },
        "cpu",  // 无 q4_1 dense 行（dense GEMV 家族无 q4_1 内核，勿猜）
        "tongyi-q41",
    },
    {   // q4_K batched：多一道 K%256（superblock scales）；seff/meff 平面是运行时门
        "mmid_q4_k_batched", BATCHED_MOE, RTYPE_Q4_K,
        // [TYL-UNLOCK-R4] view: 默认禁入（G-740）；GGML_OPENCL_MOE_VIEW_SLOT=1 下要求对齐
        { 256, 128, 0, false, NAME_FFN_EXPS_OR_AS, true, true, /*forbid_view*/ false, /*view_slot_align*/ true, 1LL << 20 },
        "mmid_q4_k_dense", "dspark",
    },
    {   // q3_K batched-only：K%256 + M%128 + E>1（supports_op:10398 显式门）；
        // view 允许但必须槽位对齐（M2 GPU slot bank 的 es_base 路径）
        "mmid_q3_k_batched", BATCHED_MOE, RTYPE_Q3_K,
        { 256, 128, 0, true, NAME_FFN_EXPS_OR_AS, true, true, false, true, 1LL << 20 },
        "cpu",  // supports_op 同门拒 → 不该被派发进来（派发器 GGML_ABORT 契约）
        "dspark",
    },
    {   // [tongyi M1 2026-10-25] iq4_xs batched-only（G-733 路线① 首个 sub-3bpw 行）：
        // 直读原始块布局（无平面）；view 禁入（无偏移处理）；门集镜像 q3_K
        "mmid_iq4_xs_batched", BATCHED_MOE, RTYPE_IQ4_XS,
        { 256, 128, 0, true, NAME_FFN_EXPS_OR_AS, true, true, true, false, 1LL << 20 },
        "cpu",
        "tongyi-m1",
    },
    {   // [tongyi 2026-12-17] iq3_xxs batched-only（S1 归因③：MiniCPM5-15B 84% 专家此前
        // 三条 GPU 路全无行 → no_route → CPU 去量化，K90 实测 1.7 t/s）：
        // 直读原始块布局 [E][M][K/256×98B]（无平面，骨架=iq4_xs raw 分支）；
        // view 禁入（无 es_base，M1 领地同）；门集镜像 iq4_xs（K%256/M%128/E>1）
        "mmid_iq3_xxs_batched", BATCHED_MOE, RTYPE_IQ3_XXS,
        { 256, 128, 0, true, NAME_FFN_EXPS_OR_AS, true, true, true, false, 1LL << 20 },
        "cpu",
        "tongyi-iq3",
    },
    {   // [tongyi 2026-12-17] R1 全GPU: iq3_s batched-only（MiniCPM5-15B blk.2/3/4.ffn_down_exps
        // 1.35GB 此前 no_route → CPU 去量化 + 每 token GPU↔CPU 同步泡，buft-probe 08:51 实证）。
        // 直读原始块布局 [E][M][K/256×110B]（骨架=iq3_xxs 同日核）；
        // view 禁入；门集镜像 iq4_xs/iq3_xxs（K%256/M%128/E>1）
        "mmid_iq3_s_batched", BATCHED_MOE, RTYPE_IQ3_S,
        { 256, 128, 0, true, NAME_FFN_EXPS_OR_AS, true, true, true, false, 1LL << 20 },
        "cpu",
        "tongyi-iq3",
    },
    {   // [tongyi 2026-12-17] R3 全GPU: q5_K batched-only（MiniCPM5-15B blk.27.ffn_up/down_exps
        // ~1.45GB 此前 no_route → CPU；RTYPE_Q5_K 枚举预置无行）。raw [E][M][K/256×176B]
        // 直读（骨架=同日 iq3_xxs/iq3_s 核，无 grid 表）；门集镜像（K%256/M%128/E>1）
        "mmid_q5_k_batched", BATCHED_MOE, RTYPE_Q5_K,
        { 256, 128, 0, true, NAME_FFN_EXPS_OR_AS, true, true, true, false, 1LL << 20 },
        "cpu",
        "tongyi-iq3",
    },
    {   // [tongyi R10 2026-12-18] iq2_xs gemm-only batched（MiniCPM5 8 张 ≈9.5% 权重，
        // 此前无 OpenCL 实现 = scheduler CPU 回落，buft-probe 盲区判例）。raw
        // [E][M][K/256×74B] 直读（gemm_moe_iq2_xs_f32.cl，表核内 const）；仅 tok≥64
        // 的 prefill 臂准入（gemv batched 缺席 = decode 继续 CPU，无回归）。
        "mmid_iq2_xs_gemm", BATCHED_MOE, RTYPE_IQ2_XS,
        { 256, 64, 0, true, NAME_FFN_EXPS_OR_AS, true, true, true, false, 1LL << 20 },
        "cpu",
        "tongyi-iq3",
    },
    {   // [tongyi R11 2026-12-18] q6_K gemm-only batched（MiniCPM5 down×1+up×1 = 2 张
        // ≈2.4% 权重，OpenCL 此前 no_route = CPU 静默回落，判例同 iq2_xs/buft-probe
        // 盲区）。raw [E][M][K/256×210B] 直读（gemm_moe_q6k_f32.cl，骨架=同日 iq2_xs
        // 核换 dequant 三乘层）；仅 tok≥min_tok 的 prefill 臂准入（Q6K gemv batched
        // 未落地 = decode 继续 CPU 现状，无回归，欠账在册）。
        "mmid_q6k_gemm", BATCHED_MOE, RTYPE_Q6_K,
        { 256, 64, 0, true, NAME_FFN_EXPS_OR_AS, true, true, true, false, 1LL << 20 },
        "cpu",
        "tongyi-iq3",
    },
    // [tongyi R12 2026-12-18] iq3_s gemm（MiniCPM5 down×3 blk.2/3/4 ≈4%）不加新行：
    // 准入由 :73 mmid_iq3_s_batched 行覆盖（find_spec 同 type+kind 首行命中，双行 =
    // 后者永 dead，抢线判例入册）；gemm/gemv 分流在 SO dispatch 层（q6k 同款 =
    // 表行只做准入/审计载体），iq3s_gemm_on 开关走唯一真源。
    {   // [tongyi tern 2026-11-04] PTQ1_0 batched-only（决策档 F-1，三元超大 MoE 专家）：
        // 直读原始块布局（无平面，骨架= iq4_xs raw 分支 + mul_mv_ptq1_0 的 trit 解码）；
        // K%128（group-128 三元块，无 superblock scale）；view 允许但必须槽位对齐
        //（split-MoE GPU bank 的 es_base 语义，母本 q3_K——分支自带 view_offs 处理）
        // ★ 状态：保留休眠（DORMANT）——G2 判卷直接后置三元质量死刑（11-04 落地档 §3）；
        //   激活条件 = 原厂 QAT 三元 MoE checkpoint；catalog 无 PTQ1_0 专家 ⇒ 行不命中。
        "mmid_ptq1_0_batched", BATCHED_MOE, RTYPE_PTQ1_0,
        { 128, 128, 0, true, NAME_FFN_EXPS_OR_AS, true, true, false, true, 1LL << 20 },
        "cpu",
        "tongyi-tern",
    },
    {   // q4_0 dense-loop：supports_op dense 分支原公式（名字/代际不查 —— G-740 漂移点，
        // 由测试族 C 显式 pin，R2 决定是否收紧）
        "mmid_q4_0_dense", DENSE_LOOP, RTYPE_Q4_0,
        { 32, 0, 4, false, NAME_ANY, false, false, false, false, 0 },
        "cpu", "dspark",
    },
    {   // q4_K dense-loop：K%256 + N%4 + 子缓冲对齐（s_dm/s_s 也参与）
        "mmid_q4_k_dense", DENSE_LOOP, RTYPE_Q4_K,
        { 256, 0, 4, false, NAME_ANY, false, false, false, false, 0 },
        "cpu", "dspark",
    },
    {   // vendor 诊断行：仅 GGML_OPENCL_MUL_MAT_ID=1；E031.47 损坏证据见 known_bad
        "mmid_vendor_q4_0_diag", VENDOR_KERNEL, RTYPE_Q4_0,
        { 0, 0, 0, false, NAME_ANY, false, false, false, false, 0 },
        "cpu", "dspark",
    },
    {
        "mmid_vendor_q8_0_diag", VENDOR_KERNEL, RTYPE_Q8_0,
        { 0, 0, 0, false, NAME_ANY, false, false, false, false, 0 },
        "cpu", "dspark",
    },
    {
        "mmid_vendor_mxfp4_diag", VENDOR_KERNEL, RTYPE_MXFP4,
        { 0, 0, 0, false, NAME_ANY, false, false, false, false, 0 },
        "cpu", "dspark",
    },
};

static const KnownBadKernel kKnownBad[] = {
    { RCOMP_E031, "E031.47.* (Adreno 830 vendor, OpenCL 0800.71)",
      "gemv_moe_", "_f32_ns",
      "G-739: 真名真形状 NMSE 0.4-2.4（dense-loop 同形状 bit-exact）→ vendor MoE 降级仅诊断" },
    { RCOMP_E031, "E031.47.* (Adreno 830 vendor, OpenCL 0800.71)",
      "gemm_moe_", "_f32_ns",
      "G-739: 同上（gemm 族）" },
    { RCOMP_E031, "E031.47.* (Adreno 830 vendor, OpenCL 0800.71)",
      "mul_mat_id_q4_k_", "_batched",
      "G-759 §20.21 考古: raw 3-plane 形态 in-kernel 载荷不相干（v2 seff/meff dodge 已绕）——留档防回退" },
    { RCOMP_E031, "E031.41 (usually A7x)",
      "mul_mv_", "_K_f32_flat",
      "G-772: A7X lm_head 默认 CPU 的依据（E031.41 误编译 flat K-quant GEMV）" },
    { RCOMP_E031, "E031.37/E031.41 (A6X/A7x vendor)",
      "kernel_convert_", "_trans4_ns",
      "G-773: vendor *_trans4_ns repack 在部分 A6x/A7x 误编译（batched 自打包不走它，dense 路径规避）" },
    { RCOMP_E17,  "E17 (rare vendor builds)",
      "gemv_moe_", "",
      "G-747: E17 quirks 档默认拒 batched MoE（adreno_e17_compiler_quirks 门）" },
    { RCOMP_E031, "E031.41 (usually A7x, Xiaomi 13 build 0676.76.1)",
      "mul_mat_id_q4_k_", "_batched",
      "aline-P1 真机四道门 2026-11-06: 740 上 fork golden 控制臂同二进制 8/8 案 NMSE 1.5-2.6（同二进制 q4_0/IQ4_XS batched 全 0；dense-loop 同 plane bit-exact；MOE_PROBE_UNI 同征）——驱动级 codegen 腐化，与 G-759 830 案同指纹。派发端（ggml_cl_mul_mat_id_batched known_bad 门，版本钉 .41）拒 batched → dense-loop。" },
    { RCOMP_E031, "E031.41.03.64 (Adreno 740, Xiaomi 13 OS3.0.310 build 0676.76.1)",
      "kernel_repack_", "_for_wmm",
      "L234 2026-12-26 取证定罪: app 装载 0.5B/2B（与 MoE 无关）init 编 flash_attn_repack.cl 即 vendor "
      "libllvm-qcom **UniformityAnalysisPass::analyzeCFGUniformity SIGSEGV**（crash buffer 三份同签名 "
      "tombstone＋[clbuild-begin] 场景自证：最后编译者=本 program，1.4s 后崩）。segfault≠build fail 返回码， "
      "CL_CHECK_SOFT 拦不住＝必须 gate 前拒编（k40fix wavepair 案同款姿势）。K90/E031.47 无恙（830 同族 "
      "program 全绿在册），版本钉死 .41。派发端 :30597/:30638 补 null 守卫＝回落非 wmm 路。" },
    { RCOMP_E031, "E031.41.03.64 (Adreno 740, Xiaomi 13 OS3.0.310 build 0676.76.1)",
      "flash_attn_f32_f16", "_wmm",
      "L234 连坐 2026-12-26: 拒编 repack 后同帧复崩，最后汇流=FA bin（QC 预编译 IL wmm 族，"
      "build_program_from_binary 无源码可探，[clbuild-begin-bin] 补插）。同源 vendor wmm 内建腐化，"
      "gate 连坐拒载；kernel_flash_attn_f32_f16_bin=null → use_fa_bin_kernels_prefill 既有 null "
      "回退（E031.37 K40 拒 bin 族同姿势）。" },
    { RCOMP_E031, "E031.41.03.64 (Adreno 740, Xiaomi 13 OS3.0.310 build 0676.76.1)",
      "kernel_mul_mv_id_mxfp4_f32_flat", nullptr,
      "L234 真凶钉 2026-12-26: 单 init 线程顺序**同步** clBuildProgram（begin 同 tid 连打=其前各 build "
      "均已返回），每轮崩溃的『最后一条 begin』之后无下一条＝该 build 未返回＝毒 program。全刹车 conf "
      "（Q6K/IQ2XS/COOPK_DP4A/COOPK_Q4_K_BIN/NO_ADRENO_MM 全 0）下末条 begin=本 kernel（mxfp4 flat，"
      "fork 新核，generic builder fatal=true），1.3s 后 driver worker UniformityAnalysisPass SIGSEGV。"
      "K90/E031.47 同核 G2 全绿在册＝驱动特异（G-772/G-773 A7x flat 族 codegen 腐化同谱系）。"
      "build gate＋派发硬断言（SOA_Q 支路无现成回退，mxfp4×E031.41 属未出货组合，断言响亮优于崩）。" },
    { RCOMP_E031, "E031.41.03.64 (Adreno 740, Xiaomi 13 OS3.0.310 build 0676.76.1)",
      "flash_attn_f32_f16", nullptr,
      "L234 剥洋葱终层 2026-12-26: 族闸+bin 闸+mxfp4 flat 闸后 init 全过，崩移到**运行时 lazy FA**"
      "（[tag] fa f32_f16 首派发编译，build_program_from_source_ex fatal=false；15:48 实崩，帧 "
      "UniformityAnalysisPass＋QGPUPreamblePreload::runOnModule）。源版 wmm 族同毒（bin 行只钉 "
      "_wmm 名，源版 lookup 不中＝补此行）。lazy 汇流 gate 拒编→调用方 return false 优雅回落非 FA "
      "注意力（fatal=false 语义原生）。E031.47 零变化。" },
    { RCOMP_E031, "E031.37.* (Adreno 650 vendor, K40/Redmi alioth build 031.37.12.07)",
      "mul_mat_adreno_wavepair", nullptr,
      "K40 app-face 崩溃 A 同款 2026-11-07: E031.37.12.07 老编译器编不了 wavepair/dp4a 全族（QC 内建 dot_acc_sat_4x8packed_ss_int 缺失；legF 铁证=fork 0.3.7 同崩，wavepair 族 program err=-11 → build_program_from_source_ex(fatal=true) abort）→ load_cl_kernels ADRENO 段软注册 null（不 abort），mul_mat 门（use_adreno_kernels，版本钉 major==37）拒入 → generic GEMM/GEMV 兜底（K40 已证数值正确：四腿全过、ARGMAX id=271 金标）。E031.41/47（740/830）零变化——本行仅 major==37 命中。" },
    { RCOMP_E031, "E031.41.03.64 (Adreno 740, Xiaomi 13 OS3.0.310 build 0676.76.1)",
      "mul_mat_adreno_wavepair", nullptr,
      "L234 2026-12-26 族级扩闸: mi13 app 装载 0.5B/2B 100% 崩（vendor UniformityAnalysisPass SIGSEGV，crash buffer 同签名×5）；init 编译异步＋崩于 driver worker 线程＝单核归因不可靠（begin burst 4ms，Fatal tid≠init tid；repack 首判伪归因作废，gemm/q6k/brake 三试全非）。照抄 E031.37 姿势整族拒编（闸=build_program_from_source_adreno 版本钉 37||41）；mi13 app 面降 generic（临时态，decode 主导的 replay 腿可用），K90/830 E031.47 零变化。回退=驱动升级或按核 gate 解禁。" },
};

// ---- legacy 等价函数（表内唯一「逻辑」，其余全是数据）----

// 镜像 use_adreno_moe_kernels（:9662）。名字/代际/E17 三合一。
bool moe_admission_gate(const RouteQuery & q, const RouteContext & ctx, const char ** why) {
    if (ctx.gen == RGEN_UNKNOWN) { if (why) *why = "gen_unknown"; return false; }
    if (ctx.gen == RGEN_A7X && ctx.moe_a7x_mode == 0) { if (why) *why = "gen_a7x_env_off"; return false; }
    if (ctx.gen == RGEN_A6X && ctx.moe_a7x_mode != 1) { if (why) *why = "gen_a6x_default_off"; return false; }
    if (ctx.compiler == RCOMP_E17 && !ctx.e17_quirks_off) { if (why) *why = "e17_quirks"; return false; }
    const char * n = q.name ? q.name : "";
    const bool name_ok = (strstr(n, "ffn") && strstr(n, "exps")) || strstr(n, "as");
    if (!name_ok) { if (why) *why = "name_not_moe_expert"; return false; }
    if (q.M % 32 != 0) { if (why) *why = "ne01_not_mult32"; return false; }
    if (why) *why = nullptr;
    return true;
}

// 镜像 moe_use_dense_loop（:9728）：env 折算在 ctx。
bool dense_loop_type(RType t, const RouteContext & ctx) {
// [R2 2026-10-25] 公有导出：ggml-opencl 侧 moe_use_dense_loop 薄包装委托到这里。
    if (ctx.dense_off)   return false;
    if (ctx.dense_force) return true;
    if (ctx.vendor_diag) return false;
    return t == RTYPE_Q4_K || t == RTYPE_Q4_0;
}

// 镜像 supports_op dense 分支的切片尺寸公式（:10362-10374）。M 即 dense 门里的 N。
void dense_slice_sizes(RType t, int K, int M, size_t * s_q, size_t * s_d, size_t * s_dm, size_t * s_s) {
    *s_q = *s_d = *s_dm = *s_s = 0;
    if (t == RTYPE_Q4_0) {
        *s_q = (size_t)M * (K / 4)  * 2;
        *s_d = (size_t)M * (K / 32) * 2;
    } else if (t == RTYPE_Q4_K) {
        *s_q  = (size_t)M * (K / 4)   * 2;
        *s_d  = (size_t)M * (K / 256) * 2;
        *s_dm = (size_t)M * (K / 256) * 2;
        *s_s  = (size_t)M * (K / 256) * 12;
    }
}

static bool aligned(size_t v, size_t a) { return a == 0 || v == 0 || v % a == 0; }

// 镜像 supports_op dense 分支（:10354-10383）的形状/对齐门。
static bool dense_static_ok(RType t, const RouteQuery & q, const char ** why) {
    if (!q.src1_f32 || !q.src2_i32)            { if (why) *why = "src_types"; return false; }
    if (!q.contiguous0 || !q.contiguous1)      { if (why) *why = "contiguity"; return false; }
    const bool shape_ok = (t == RTYPE_Q4_0) ? (q.K % 32 == 0) : (q.K % 256 == 0);
    if (!shape_ok)                             { if (why) *why = "k_mult"; return false; }
    if (q.M % 4 != 0)                          { if (why) *why = "n_mult_dense"; return false; }
    size_t s_q = 0, s_d = 0, s_dm = 0, s_s = 0;
    dense_slice_sizes(t, q.K, q.M, &s_q, &s_d, &s_dm, &s_s);
    if (!aligned(s_q, q.align_bytes) || !aligned(s_d, q.align_bytes) ||
        !aligned(s_dm, q.align_bytes) || !aligned(s_s, q.align_bytes)) {
        if (why) *why = "subbuf_align"; return false;
    }
    if (why) *why = nullptr;
    return true;
}

// 镜像 batched 静态门（gate 0/1/4/5/6/7/8；gate 2/3/9 是运行时门）。
static bool batched_static_ok(RType t, const RouteQuery & q, const RouteContext & ctx, const char ** why) {
    if (!q.src1_f32 || !q.src2_i32) { if (why) *why = "src_types"; return false; }
    // q4_1：2026-10-25 故意扩展（见 kSpecs mmid_q4_1_batched 行注），非 legacy 等价；
    // ptq1_0：2026-11-04 三元 batched-only 行（同族语义，见 mmid_ptq1_0_batched 行注）
    if (t != RTYPE_Q4_0 && t != RTYPE_Q4_1 && t != RTYPE_Q4_K && t != RTYPE_Q3_K &&
        t != RTYPE_IQ4_XS && t != RTYPE_IQ3_XXS && t != RTYPE_IQ3_S && t != RTYPE_Q5_K && t != RTYPE_PTQ1_0 && t != RTYPE_IQ2_XS) { if (why) *why = "quant_type"; return false; }
    const char * gwhy = nullptr;
    if (!moe_admission_gate(q, ctx, &gwhy)) { if (why) *why = gwhy; return false; }
    if (!q.contiguous0 || !q.contiguous1) { if (why) *why = "contiguity"; return false; }
    if (q.is_view) {
        if (t == RTYPE_Q3_K || t == RTYPE_PTQ1_0) {
            if (!q.view_slot_aligned) { if (why) *why = "view_slot_q3k"; return false; }
        } else if ((t == RTYPE_Q4_0 || t == RTYPE_Q4_K) && ctx.moe_view_slot) {
            // [tongyi TYL-UNLOCK-R4 2026-10-28] A 路（父批 15:2x）：q4_0/q4_K 的 view 由
            // 派发侧子缓冲 origin 平移承担 es_base ⇒ 与 q3_K 同门，只卡槽位对齐。
            // 生死前置已由 740 镜像生死枪射毕（IMAGE_MAX_BUFFER_SIZE=134 217 727 px，
            // 子缓冲之上 clCreateImage rc=0；非对齐 origin rc=-13 ⇒ 本门是真门）。
            if (!q.view_slot_aligned) { if (why) *why = "view_slot_align"; return false; }
        } else {
            // G-740 原判据：未解锁（默认 ctx）逐字节保留。q4_1（环2 挂起）与
            // iq4_xs（M1 领地，其 m1 分支自带 src0_off 不走族平面）恒拒，勿顺带解冻。
            if (why) *why = "view_slot (q4_0/q4_K lack es_base, G-740)";
            return false;
        }
    }
    if (q.K % 32 != 0 || q.M % 128 != 0) { if (why) *why = "shape_align K%32/M%128"; return false; }
    if ((t == RTYPE_Q4_K || t == RTYPE_Q3_K || t == RTYPE_IQ4_XS || t == RTYPE_IQ3_XXS || t == RTYPE_IQ3_S || t == RTYPE_Q5_K || t == RTYPE_IQ2_XS) && q.K % 256 != 0) { if (why) *why = "shape_align K%256"; return false; }
    if (t == RTYPE_PTQ1_0 && q.K % 128 != 0) { if (why) *why = "shape_align K%128 (ptq1_0 group)"; return false; }
    if ((t == RTYPE_Q3_K || t == RTYPE_IQ4_XS || t == RTYPE_IQ3_XXS || t == RTYPE_IQ3_S || t == RTYPE_Q5_K || t == RTYPE_PTQ1_0) && q.E <= 1) { if (why) *why = "e_le_1 (batched-only 家族)"; return false; }
    const long long n_cols = (long long)q.n_used * (long long)q.n_tok;
    if (q.n_used < 1 || q.n_tok < 1 || n_cols > (1LL << 20)) { if (why) *why = "cols_range"; return false; }
    if (why) *why = nullptr;
    return true;
}

static const RouteSpec * find_spec(RType t, RouteKind kind) {
    for (int i = 0; i < spec_count(); ++i) {
        if (kSpecs[i].type == t && kSpecs[i].kind == kind) return &kSpecs[i];
    }
    return nullptr;
}

static RouteResult make_cpu(const RouteSpec * attempted, const char * gate, const char * detail) {
    RouteResult r;
    r.spec = nullptr;
    r.attempted = attempted;
    r.refuse_gate = gate;
    r.refuse_detail = detail;
    return r;
}

// ---- 两个入口 ----

RouteResult resolve_admission(const RouteQuery & q, const RouteContext & ctx) {
    // 1) dense 分支：moe_use_dense_loop(type) && type∈{Q4_0,Q4_K}（:10354-10355）
    if ((q.type == RTYPE_Q4_0 || q.type == RTYPE_Q4_K) && dense_loop_type(q.type, ctx)) {
        const RouteSpec * s = find_spec(q.type, DENSE_LOOP);
        const char * why = nullptr;
        if (dense_static_ok(q.type, q, &why)) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        // legacy：dense 分支 shape 失败直接 return false，不落 vendor（:10383）
        return make_cpu(s, why, "dense branch refused -> supports_op false");
    }
    // 2) q3_K batched 分支（:10396-10405）——准入门集与 legacy 逐字对齐：
    //    srcs + contig + E>1 + 名字/代际 + K%256/M%128。**不含 view/cols**（那是派发
    //    侧 gate 6/8 的检查；准入放行 view 未对齐张量时派发侧再拒 ⇒ q3_K 无 dense
    //    兜底 = GGML_ABORT 契约风险，由测试族 A 的 hazard pin 显式记录）。
    if (q.type == RTYPE_IQ4_XS && !ctx.batched_off) {
        // [tongyi M1] iq4_xs 准入：镜像 q3_K（batched-only 家族）
        const RouteSpec * s = find_spec(RTYPE_IQ4_XS, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 256 == 0 && q.M % 128 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "iq4_xs branch refused");
    }
    if (q.type == RTYPE_IQ3_XXS && !ctx.batched_off) {
        // [tongyi 2026-12-17] S1 归因③: iq3_xxs 准入——镜像 iq4_xs 支（batched-only 家族）。
        // 故意不查 view/cols（派发侧 gate 6/8）；hazard 窗由测试族 A pin 记录。
        const RouteSpec * s = find_spec(RTYPE_IQ3_XXS, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 256 == 0 && q.M % 128 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "iq3_xxs branch refused");
    }
    if (q.type == RTYPE_IQ3_S && !ctx.batched_off) {
        // [tongyi 2026-12-17] R1 全GPU: iq3_s 准入——镜像 iq4_xs/iq3_xxs 支（batched-only 家族）。
        // 故意不查 view/cols（派发侧 gate）；hazard 窗由测试族 A pin 记录。
        const RouteSpec * s = find_spec(RTYPE_IQ3_S, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 256 == 0 && q.M % 128 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "iq3_s branch refused");
    }
    if (q.type == RTYPE_Q5_K && !ctx.batched_off && ctx.q5k_on) {
        // [tongyi 2026-12-17] R3 全GPU: q5_K 准入——镜像 iq4_xs/iq3_xxs/iq3_s 支（batched-only 家族）。
        // 金标未过 = ctx.q5k_on 默认 false（GGML_OPENCL_MOE_Q5K=1 opt-in；K90 挂 GPU 判例在册）。
        const RouteSpec * s = find_spec(RTYPE_Q5_K, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 256 == 0 && q.M % 128 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "q5_K branch refused");
    }
    if (q.type == RTYPE_IQ2_XS && ctx.iq2xs_on && !ctx.batched_off) {
        // [tongyi R10b] iq2_xs 双臂准入：K%256（block_iq2_xs 256 值/块）+ M%64（gemm
        // TILESIZE_M；gemv 臂本身无此要求，表侧保留 = 比 dispatch 严， ⊆ 关系不毁契约，
        // app 模型 M∈{512,2048} 恒满足）。n_tok 门已放开——decode/小图臂（R10b gemv
        // batched gather）落地，不再落 CPU（本型 decode 欠账清零的表侧一步）。
        const RouteSpec * s = find_spec(RTYPE_IQ2_XS, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 256 == 0 && q.M % 64 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "iq2_xs gemm branch refused");
    }
    if (q.type == RTYPE_Q6_K && ctx.q6k_on && !ctx.batched_off) {
        // [tongyi R11] q6_K gemm-only 准入：K%256（block_q6_K 256 值/块）+ M%64（gemm
        // TILESIZE_M，app 模型 M∈{512,2048} 恒满足；表侧比 dispatch 严 = ⊆ 关系不毁
        // 契约）+ n_tok≥min_tok（gemm-only：Q6K gemv batched 未落地，decode 臂 no_route
        // 落 CPU 现状零扰动，欠账在册）。
        const RouteSpec * s = find_spec(RTYPE_Q6_K, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 256 == 0 && q.M % 64 == 0;   // [tongyi R11b] tok 门放开：gemv batched gather 臂落地 = decode 上 GPU（iq2_xs R10b 判例同构）
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "q6k gemm branch refused");
    }
    if (q.type == RTYPE_PTQ1_0 && !ctx.batched_off) {
        // [tongyi tern 2026-11-04] PTQ1_0 准入：镜像 q3_K（batched-only 家族），
        // 块门换 K%128（group-128 三元，无 superblock scale）
        const RouteSpec * s = find_spec(RTYPE_PTQ1_0, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 128 == 0 && q.M % 128 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "ptq1_0 branch refused");
    }
    if (q.type == RTYPE_Q3_K && !ctx.batched_off) {
        const RouteSpec * s = find_spec(RTYPE_Q3_K, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        q.E > 1 && moe_admission_gate(q, ctx, &why) &&
                        q.K % 256 == 0 && q.M % 128 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : (q.E <= 1 ? "e_le_1" : "shape/srcs"), "q3_K branch refused");
    }
    // [tongyi 2026-10-25] q4_1 batched 分支（故意扩展，非 legacy 等价——见 kSpecs
    // mmid_q4_1_batched 行注）：形状语义镜像 q4_0（K%32/M%128，无 E>1、无 K%256）。
    // executor = 派发器通用 switch 的 Q4_1 case（gemv/gemm_moe_q4_1_f32_ns），
    // set_tensor extra_q4_1 d/m/q 三平面在（:11718）。view 禁入（batched_static_ok
    // 的 else 分支拒）。
    if (q.type == RTYPE_Q4_1 && !ctx.batched_off) {
        const RouteSpec * s = find_spec(RTYPE_Q4_1, BATCHED_MOE);
        const char * why = nullptr;
        const bool ok = q.src1_f32 && q.src2_i32 && q.contiguous0 && q.contiguous1 &&
                        !q.is_view && moe_admission_gate(q, ctx, &why) &&
                        q.K % 32 == 0 && q.M % 128 == 0;
        if (ok) {
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(s, why ? why : "shape/srcs/view", "q4_1 branch refused");
    }
    // 3) vendor 诊断分支（:10409-10421）：仅 GGML_OPENCL_MUL_MAT_ID=1
    if (ctx.vendor_diag &&
        (q.type == RTYPE_Q4_0 || q.type == RTYPE_Q8_0 || q.type == RTYPE_MXFP4) &&
        q.src1_f32 && q.contiguous0 && q.contiguous1) {
        const RouteSpec * s = find_spec(q.type, VENDOR_KERNEL);
        RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
        return r;
    }
    return make_cpu(nullptr, "no_route", "type/env 不在任何行");
}

RouteResult resolve(const RouteQuery & q, const RouteContext & ctx) {
    if (q.op != ROUTE_MUL_MAT_ID) {
        return make_cpu(nullptr, "op", "R1 只接管 MUL_MAT_ID");
    }
    if (q.type == RTYPE_Q4_0 || q.type == RTYPE_Q4_K) {
        if (dense_loop_type(q.type, ctx)) {
            // 派发器序：batched 先试（BATCHED_MOE env 门），静态拒 → dense-loop（:29685-29690）
            const RouteSpec * bs = find_spec(q.type, BATCHED_MOE);
            if (!ctx.batched_off && bs) {
                const char * why = nullptr;
                if (batched_static_ok(q.type, q, ctx, &why)) {
                    RouteResult r; r.spec = bs; r.attempted = bs; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                    return r;
                }
                const RouteSpec * ds = find_spec(q.type, DENSE_LOOP);
                const char * dwhy = nullptr;
                if (dense_static_ok(q.type, q, &dwhy)) {
                    RouteResult r; r.spec = ds; r.attempted = bs; r.refuse_gate = nullptr;
                    r.refuse_detail = "batched refused (runtime planes门仍可能拒)";
                    return r;
                }
                return make_cpu(bs, why, dwhy ? "dense also refused" : nullptr);
            }
            const RouteSpec * ds = find_spec(q.type, DENSE_LOOP);
            const char * dwhy = nullptr;
            if (dense_static_ok(q.type, q, &dwhy)) {
                RouteResult r; r.spec = ds; r.attempted = ds; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(ds, dwhy, "dense refused");
        }
        // dense_loop type 关（dense_off 或 vendor_diag）：Q4_0 且 vendor_diag → vendor 路径
        if (ctx.vendor_diag && q.type == RTYPE_Q4_0 && q.src1_f32 && q.contiguous0 && q.contiguous1) {
            const RouteSpec * s = find_spec(RTYPE_Q4_0, VENDOR_KERNEL);
            RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
            return r;
        }
        return make_cpu(nullptr, "dense_loop_disabled", "dense_off 且非 vendor 诊断");
    }
    if (q.type == RTYPE_IQ4_XS) {
        const RouteSpec * s = find_spec(RTYPE_IQ4_XS, BATCHED_MOE);
        if (!ctx.batched_off && s) {
            const char * why = nullptr;
            if (batched_static_ok(RTYPE_IQ4_XS, q, ctx, &why)) {
                RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(s, why, "iq4_xs batched refused");
        }
        return make_cpu(s, "batched_off", "iq4_xs 无 dense 路线");
    }
    if (q.type == RTYPE_IQ3_XXS) {
        // [tongyi 2026-12-17] S1 归因③ 记账分支（batched-only 家族成员，同 iq4_xs 构）
        const RouteSpec * s = find_spec(RTYPE_IQ3_XXS, BATCHED_MOE);
        if (!ctx.batched_off && s) {
            const char * why = nullptr;
            if (batched_static_ok(RTYPE_IQ3_XXS, q, ctx, &why)) {
                RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(s, why, "iq3_xxs batched refused");
        }
        return make_cpu(s, "batched_off", "iq3_xxs 无 dense 路线");
    }
    if (q.type == RTYPE_IQ3_S) {
        // [tongyi 2026-12-17] R1 记账分支（batched-only 家族成员，同 iq4_xs/iq3_xxs 构）
        const RouteSpec * s = find_spec(RTYPE_IQ3_S, BATCHED_MOE);
        if (!ctx.batched_off && s) {
            const char * why = nullptr;
            if (batched_static_ok(RTYPE_IQ3_S, q, ctx, &why)) {
                RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(s, why, "iq3_s batched refused");
        }
        return make_cpu(s, "batched_off", "iq3_s 无 dense 路线");
    }
    if (q.type == RTYPE_Q5_K) {
        // [tongyi 2026-12-17] R3 记账分支（batched-only 家族成员，同构）
        const RouteSpec * s = find_spec(RTYPE_Q5_K, BATCHED_MOE);
        if (!ctx.batched_off && ctx.q5k_on && s) {
            const char * why = nullptr;
            if (batched_static_ok(RTYPE_Q5_K, q, ctx, &why)) {
                RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(s, why, "q5_K batched refused");
        }
        return make_cpu(s, ctx.q5k_on ? "batched_off" : "q5k_gated_off (金标未过)", "q5_K 无 dense 路线");
    }
    if (q.type == RTYPE_Q3_K) {
        const RouteSpec * s = find_spec(RTYPE_Q3_K, BATCHED_MOE);
        if (!ctx.batched_off && s) {
            const char * why = nullptr;
            if (batched_static_ok(RTYPE_Q3_K, q, ctx, &why)) {
                RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(s, why, "q3_K batched refused");
        }
        return make_cpu(s, "batched_off", "BATCHED_MOE=0 且 q3_K 无 dense 路线");
    }
    if (q.type == RTYPE_PTQ1_0) {
        // [tongyi tern 2026-11-04] 记账分支：batched-only 家族成员（同 q3_K 构）
        const RouteSpec * s = find_spec(RTYPE_PTQ1_0, BATCHED_MOE);
        if (!ctx.batched_off && s) {
            const char * why = nullptr;
            if (batched_static_ok(RTYPE_PTQ1_0, q, ctx, &why)) {
                RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(s, why, "ptq1_0 batched refused");
        }
        return make_cpu(s, "batched_off", "BATCHED_MOE=0 且 ptq1_0 无 dense 路线");
    }
    // [tongyi 2026-10-25] q4_1 记账分支（故意扩展）：batched-only 家族成员，
    // 派发器实际控制流 = 通用 switch 的 Q4_1 case（非 ggml_cl_mul_mat_id_batched），
    // 与 q3_K 同构记为 batched。
    if (q.type == RTYPE_Q4_1) {
        const RouteSpec * s = find_spec(RTYPE_Q4_1, BATCHED_MOE);
        if (!ctx.batched_off && s) {
            const char * why = nullptr;
            if (batched_static_ok(RTYPE_Q4_1, q, ctx, &why)) {
                RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
                return r;
            }
            return make_cpu(s, why, "q4_1 batched refused");
        }
        return make_cpu(s, "batched_off", "BATCHED_MOE=0 且 q4_1 无 dense 路线");
    }
    if (ctx.vendor_diag &&
        (q.type == RTYPE_Q8_0 || q.type == RTYPE_MXFP4) &&
        q.src1_f32 && q.contiguous0 && q.contiguous1) {
        const RouteSpec * s = find_spec(q.type, VENDOR_KERNEL);
        RouteResult r; r.spec = s; r.attempted = s; r.refuse_gate = nullptr; r.refuse_detail = nullptr;
        return r;
    }
    return make_cpu(nullptr, "no_route", "类型不在任何路线");
}

// ---- 表访问器 ----

const RouteSpec * specs() { return kSpecs; }
int spec_count() { return (int)(sizeof(kSpecs) / sizeof(kSpecs[0])); }
const KnownBadKernel * known_bad() { return kKnownBad; }
int known_bad_count() { return (int)(sizeof(kKnownBad) / sizeof(kKnownBad[0])); }

bool known_bad_lookup(RCompiler c, const char * kernel_name) {
    if (!kernel_name) return false;
    for (int i = 0; i < known_bad_count(); ++i) {
        const bool prefix_hit = strncmp(kernel_name, kKnownBad[i].kernel_prefix, strlen(kKnownBad[i].kernel_prefix)) == 0;
        const bool contains_hit = kKnownBad[i].kernel_contains == nullptr ||
                                  strstr(kernel_name, kKnownBad[i].kernel_contains) != nullptr;
        if (kKnownBad[i].compiler == c && prefix_hit && contains_hit) {
            return true;
        }
    }
    return false;
}

// ---- G-782 尺寸开关：小算子 CPU 路由策略表（改判定 = 改表行，不改逻辑） ----
// [2026-10-25 02:2x 真机判伪定案（740/Ling/贪心短腿）] enabled 全部改 false：
// 政策真开启时 splits 31->215（每 split 边界一次 GPU 排空/同步），tok_s 7.5->2.84
//（-62%）——边界同步税 >> 发射税节省。与 G-769（SSM 判 CPU 138 splits 2.96x 慢）
// 同向实证：本架构下 CPU 岛是毒药；740 launch-bound 出路 = 融合/megakernel 减少
// GPU 算子数，不是搬 CPU。行数据保留（换设备代际/架构后可重开）。
static const SmallOpPolicy kSmallOps[] = {
    { 256, SOP_ARGSORT,  false },
    { 256, SOP_TOP_K,    false },
    { 256, SOP_SET_ROWS, false },
    { 256, SOP_FILL,     false },
    { 256, SOP_SUM_ROWS, false },
    { 256, SOP_SIGMOID,  false },
};

const SmallOpPolicy * small_op_policies(int * count) {
    if (count) *count = (int)(sizeof(kSmallOps) / sizeof(kSmallOps[0]));
    return kSmallOps;
}

bool small_op_to_cpu(SmallOpId op, const int64_t * ne, bool any_buffered) {
    if (op == SOP_NONE || ne == nullptr) return false;
    // 豁免优先：预分配张量搬 CPU = ggml-backend.cpp:1089 abort（G-782 判负教训）
    if (any_buffered) return false;
    // 尺寸门：一维小数组（ne[1..3] 全 1，ne[0] <= 上限）
    if (ne[1] != 1 || ne[2] != 1 || ne[3] != 1) return false;
    for (int i = 0; i < (int)(sizeof(kSmallOps) / sizeof(kSmallOps[0])); ++i) {
        if (kSmallOps[i].op == op && kSmallOps[i].enabled && ne[0] <= kSmallOps[i].max_ne0) {
            return true;
        }
    }
    return false;
}

const char * route_kind_name(RouteKind k) {
    switch (k) {
        case BATCHED_MOE:   return "BATCHED_MOE";
        case DENSE_LOOP:    return "DENSE_LOOP";
        case VENDOR_KERNEL: return "VENDOR_KERNEL";
        case GPU_GENERIC:   return "GPU_GENERIC";
        case CPU_ISLAND:    return "CPU_ISLAND";
    }
    return "?";
}

} // namespace tongyi
