// moe_probe13: [tongyi P13 2026-12-26] iq3_xxs 专家权重 GPU 友好布局（bit-plane repack）验收探针。
//
// 判决链（先读再改）：
//   L155/L157  decode 85ms/tok 里 GPU 真算 55%，真算里 MoE gemv 94%；u 轴 α_us=0.87-0.92
//              超线性崩塌 = expert gather 的 u 扩散（逐行重读＋现拉 dequant）。
//   L164       dequant/FMA 计算项占测量点 86-92%（P3 GO）。
//   L165       perm/ragfix NO（墙不是空转 lane）；判例⑤「轮号进 label」。
//   L215       n1 面 GEMV 已最优（误入 tile 反而 3.2-4.6× 慢）＋「S1 对照构造失真」判例
//              ⇒ **对照不许拿「全撞同专家」构造**，本案环境闸改为「现路自对拍双臂」。
//   L216       批内 dedup-once NO（字节账判死）——**本案字节总量不变（+padding 6.12%），
//              赌的是 unpack 指令数**；同轮判例的池化纪律被本案吸收：暂存形按形状键、
//              **权重派生物按身份键（src ptr/ne/type）＋失效协议**。
//   立项       docs/立项_iq3xxs_gpu_repack探针_20261226.md —— G1（n1 面 ≥15%）**预注册不许改**；
//              G2 逐位对拍（NMSE>1e-3 打 FAIL 禁进计时）；G3 装载墙钟/内存。
//
// 被测改动 = ggml-opencl vendor MoE gemv 路的 **GGML_OPENCL_MOE_REPACK** 三态闸
//   （kernels/gemv_moe_iq3_xxs_plane.cl 四核 + moe_iq3_xxs_repack.h 格式单源 +
//     ggml-opencl.cpp 分流/身份键池）：装载期把 block_iq3_xxs 的字段去交错进自然对齐平面
//   （gi 码本索引 / sg 7bit 符号码 / sc 4bit 子块 scale / d fp16），并把码本反打包成
//   256×8B ⇒ 稳态 gather 免 aux32 拼装、免 14 条码本拆位、免逐字节 LD.U8。
//   **只接管 tok==1 的 gather 面**（n1 是本案攻击面，与 L216 批面互补；tok>1 走原路）。
//
// 两腿（互斥进程，X3 纪律由宿主 runner 起进程交错，150s 冷却）：
//   MOE_PROBE_REPACK=1          计时 A/B 腿：臂 = 进程级 env
//                               GGML_OPENCL_MOE_REPACK（0/1）＋可选 _TILED=1，宿主每臂每轮
//                               一进程、轮内配置交错；[BENCH] 行契约与 probe4/12 逐字同。
//   MOE_PROBE_REPACK_CHECK=1    对拍腿（**先行门 G2**）：同进程同输入先后跑
//                               REPACK=0（现路参考）/ =1（plane）/ =1+TILED（plane+tiled），
//                               借 SO 侧 GGML_OPENCL_MOE_REPACK_AB=1 的每-call 现读键；
//                               打印 maxdiff + NMSE，NMSE>1e-3 打 FAIL。**禁 tok-md5**。
//
// 判据（测前锁定，随本刀预注册）：
//   ① 对拍（G2）：全配置 maxdiff==0 期望（构造性逐位：同 dequant 式、同 ksigns 恒等式、
//      同幅值字节来源、同乘加序，只换存储布局）；任何 NMSE>1e-3 = FAIL，不得进计时。
//      自证要求：第二/三臂必须在 log 里出现 [P13-REPACK] ACTIVE + BUILT(bytecheck=0)，
//      否则「maxdiff=0」是两臂都走原路的空转 PASS，判卷作废。
//   ② n1ctrl（环境闸）：本案 n1 面正是攻击面，**不能**用「两臂同路」当环境闸 ⇒ 改用
//      「现路自对拍双臂」= tok>1 配置（repack 闸外，两臂必同走原路），双臂比值应
//      ≈1.00（±5%）。偏离 = 环境在晃，本轮全部读数作废（L215 判例）。
//   ③ 计时（G1）：n1main / n1hot 两组的**中位+IQR** 双臂比值，≥15% 才谈晋级；
//      三态（现路 / plane-only / plane+tiled）分别报，**G1 在哪个态兑现就报哪个**——
//      这是 unpack-ALU vs 访存散射的双因子归因设计，不许合并成一个数。
//   ④ 采信前置：SO 侧 [P13-REPACK]BUILT 行的 `bytecheck=0`（设备重排核 ≠ 宿主权威参考实现
//      即弃用落回原路）＋ `fall=` 不涨（涨 = 闸开了却没走新路）。
//
// 权重/激活/ids 全合成（frand，与 probe4 同源同 seed），timing 与权重值无关；对拍腿
// 同 seed 保证各臂输入逐字节同。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

static uint32_t rng_state = 4242;                    // probe4 同源 seed（各臂/各轮可复现）
static float frand() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}
static void die(const char * msg) { fprintf(stderr, "FATAL: %s\n", msg); exit(1); }

// a = 新路（REPACK=1 的 plane / plane+tiled），b = 现路（REPACK=0，参考）
static double nmse_vs(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return num / (den > 1e-12 ? den : 1);
}

// ids 生成器（配置集见文件头）。mode:
//   0 = probe4 自然 spread（(j+3t)*7%E，7 与 160 互素 → distinct=|{j+3t}|；t=0 即 u16 自然 ids）
//   1 = 高集中（**16 ids 里 12 个热专家重复**：(j%12)*13%E 12 个互异 + 后 4 个复述前 4 个，
//       distinct=12、RPE=1.33 —— tiled 行布局的局部性收益面就看这组）
//   2 = 环境闸专用（tok>1 自然 spread：repack 闸外，双臂必同走现路）
static void gen_ids(std::vector<int32_t> & ids, int n_used, int n_tok, int E, int mode) {
    if (mode == 1) {
        for (int t = 0; t < n_tok; ++t)
            for (int j = 0; j < n_used; ++j)
                ids[(size_t)t * n_used + j] = (int)((j % 12) * 13 % E);
        return;
    }
    for (int t = 0; t < n_tok; ++t)
        for (int j = 0; j < n_used; ++j)
            ids[(size_t)t * n_used + j] = (int)((j + t * 3) * 7 % E);
}
static int expect_distinct(int n_used, int n_tok, int E, int mode) {
    std::vector<int32_t> ids((size_t)n_used * n_tok, 0);
    gen_ids(ids, n_used, n_tok, E, mode);
    int d = 0;
    std::vector<char> seen(E, 0);
    for (int32_t v : ids) { if (!seen[v]) { seen[v] = 1; ++d; } }
    return d;
}

// vendor-path MUL_MAT_ID（probe4/12 同源骨架）：3D 权重 [K,N,E] + src1 [K,ne11,n_tok] +
// ids [n_used,n_tok]；名字含 ffn+exps 才命中 use_adreno_moe_kernels 表闸（与 app 同）。
static std::vector<float> vendor_moe(ggml_backend_dev_t dev, ggml_type qt,
                                     int K, int N, int E, int n_used, int n_tok,
                                     const std::vector<uint8_t> & qdata,
                                     const std::vector<float> & x,
                                     const std::vector<int32_t> & ids,
                                     const char * name, bool broadcast) {
    ggml_init_params ip = { 1024ULL * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) die("ggml_init");
    ggml_tensor * wq = ggml_new_tensor_3d(ctx, qt, K, N, E);
    ggml_set_name(wq, name);
    ggml_tensor * xs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, broadcast ? 1 : n_used, n_tok);
    ggml_tensor * idt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * moe = ggml_mul_mat_id(ctx, wq, xs, idt);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, moe);
    ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
    if (!buf) die("alloc");
    ggml_backend_tensor_set(wq, qdata.data(), 0, ggml_nbytes(wq));
    if (broadcast) {
        std::vector<float> x2((size_t)K * n_tok);
        for (int t = 0; t < n_tok; ++t) memcpy(x2.data() + (size_t)t * K, x.data(), K * sizeof(float));
        ggml_backend_tensor_set(xs, x2.data(), 0, x2.size() * sizeof(float));
    } else {
        std::vector<float> x2((size_t)K * n_used * n_tok);
        for (int t = 0; t < n_tok; ++t)
            for (int j = 0; j < n_used; ++j)
                memcpy(x2.data() + ((size_t)t * n_used + j) * K, x.data(), K * sizeof(float));
        ggml_backend_tensor_set(xs, x2.data(), 0, x2.size() * sizeof(float));
    }
    ggml_backend_tensor_set(idt, ids.data(), 0, ids.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(b, gf) != GGML_STATUS_SUCCESS) die("compute");
    std::vector<float> o((size_t)N * n_used * n_tok);
    ggml_backend_tensor_get(moe, o.data(), 0, o.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_backend_free(b);
    ggml_free(ctx);
    return o;
}

// steady-state per-op latency（probe4 同契约：build once、warmup 3、loop graph_compute）
// 注：repack 是**装载期一次**成本（身份键池驻留），落在 warmup 里，不进稳态计时环——
//     这正是产品语义；装载墙钟/内存由 SO 侧 [P13-REPACK]BUILT 行单独取证（G3）。
static double bench_moe(ggml_backend_dev_t dev, ggml_type qt,
                        int K, int N, int E, int n_used, int n_tok,
                        const std::vector<uint8_t> & qdata,
                        const std::vector<float> & x,
                        const std::vector<int32_t> & ids,
                        const char * name, bool broadcast, int iters) {
    ggml_init_params ip = { 1024ULL * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) die("ggml_init");
    ggml_tensor * wq = ggml_new_tensor_3d(ctx, qt, K, N, E);
    ggml_set_name(wq, name);
    ggml_tensor * xs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, broadcast ? 1 : n_used, n_tok);
    ggml_tensor * idt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * moe = ggml_mul_mat_id(ctx, wq, xs, idt);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, moe);
    ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
    if (!buf) die("alloc");
    ggml_backend_tensor_set(wq, qdata.data(), 0, ggml_nbytes(wq));
    if (broadcast) {
        std::vector<float> x2((size_t)K * n_tok);
        for (int t = 0; t < n_tok; ++t) memcpy(x2.data() + (size_t)t * K, x.data(), K * sizeof(float));
        ggml_backend_tensor_set(xs, x2.data(), 0, x2.size() * sizeof(float));
    } else {
        std::vector<float> x2((size_t)K * n_used * n_tok);
        for (int t = 0; t < n_tok; ++t)
            for (int j = 0; j < n_used; ++j)
                memcpy(x2.data() + ((size_t)t * n_used + j) * K, x.data(), K * sizeof(float));
        ggml_backend_tensor_set(xs, x2.data(), 0, x2.size() * sizeof(float));
    }
    ggml_backend_tensor_set(idt, ids.data(), 0, ids.size() * sizeof(int32_t));
    for (int i = 0; i < 3; ++i) {
        if (ggml_backend_graph_compute(b, gf) != GGML_STATUS_SUCCESS) die("warmup");
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (ggml_backend_graph_compute(b, gf) != GGML_STATUS_SUCCESS) die("bench");
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    ggml_backend_buffer_free(buf);
    ggml_backend_free(b);
    ggml_free(ctx);
    return us;
}

// 合成数据（同 seed ⇒ 各臂/各进程逐字节同）：权重 frand→量化、激活 frand、ids 按 mode
struct CaseData {
    std::vector<uint8_t> qdata;
    std::vector<float>   x;
    std::vector<int32_t> ids;
};
static CaseData make_case(int K, int N, int E, int n_used, int n_tok, int mode) {
    CaseData c;
    std::vector<float> w((size_t)K * N * E);
    for (auto & v : w) v = frand();
    c.qdata.assign((size_t)N * E * K * ggml_type_size(GGML_TYPE_IQ3_XXS) / ggml_blck_size(GGML_TYPE_IQ3_XXS), 0);
    ggml_quantize_chunk(GGML_TYPE_IQ3_XXS, w.data(), c.qdata.data(), 0, (int64_t)N * E, K, nullptr);
    c.x.assign((size_t)K, 0.0f);
    for (auto & v : c.x) v = frand();
    c.ids.assign((size_t)n_used * n_tok, 0);
    gen_ids(c.ids, n_used, n_tok, E, mode);
    return c;
}

// [BENCH] 行契约 = probe4 run_bench 逐字同格式（分析器复用）
static void run_bench(ggml_backend_dev_t ocl, int K, int N, int E, int n_used, int n_tok,
                      int mode, const char * label) {
    CaseData c = make_case(K, N, E, n_used, n_tok, mode);
    const int iters = n_tok >= 64 ? 20 : 200;      // probe4 同规则
    double us = bench_moe(ocl, GGML_TYPE_IQ3_XXS, K, N, E, n_used, n_tok, c.qdata, c.x, c.ids,
                          "blk.0.ffn_gate_exps.weight", true, iters);
    const double bytes = (double)N * E * K * ggml_type_size(GGML_TYPE_IQ3_XXS) / ggml_blck_size(GGML_TYPE_IQ3_XXS);
    printf("[BENCH] %-28s tok=%-4d used=%-3d %10.0f us/iter  (weights=%.0fMB, %.1f GB/s eff)\n",
           label, n_tok, n_used, us, bytes / 1e6, bytes / (us * 1e-6) / 1e9);
    fflush(stdout);
}

// 设臂：rep==0 现路 / rep==1 plane-only / rep==2 plane+tiled（SO 侧 AB 键 → 每-call 现读）
static void set_arm(int rep) {
    if (rep == 0) {
        setenv("GGML_OPENCL_MOE_REPACK", "0", 1);
        unsetenv("GGML_OPENCL_MOE_REPACK_TILED");
    } else if (rep == 1) {
        setenv("GGML_OPENCL_MOE_REPACK", "1", 1);
        unsetenv("GGML_OPENCL_MOE_REPACK_TILED");
    } else {
        setenv("GGML_OPENCL_MOE_REPACK", "1", 1);
        setenv("GGML_OPENCL_MOE_REPACK_TILED", "1", 1);
    }
}

// 三臂对拍：同 CaseData 先现路（参考）后 plane、plane+tiled，各打一行 maxdiff+NMSE。
// G2 先行门：NMSE>1e-3 ⇒ FAIL（该配置禁进计时）。n1ctrl（tok>1）＝双臂同路的自证臂。
static bool run_check(ggml_backend_dev_t ocl, int K, int N, int E, int n_used, int n_tok,
                      int mode, const char * label) {
    CaseData c = make_case(K, N, E, n_used, n_tok, mode);
    const int distinct = expect_distinct(n_used, n_tok, E, mode);
    const double rpe = (double)n_used * n_tok / (distinct > 0 ? distinct : 1);
    set_arm(0);
    std::vector<float> o0 = vendor_moe(ocl, GGML_TYPE_IQ3_XXS, K, N, E, n_used, n_tok,
                                       c.qdata, c.x, c.ids, "blk.0.ffn_gate_exps.weight", true);
    bool all_ok = true;
    for (int rep = 1; rep <= 2; ++rep) {
        set_arm(rep);
        std::vector<float> o1 = vendor_moe(ocl, GGML_TYPE_IQ3_XXS, K, N, E, n_used, n_tok,
                                           c.qdata, c.x, c.ids, "blk.0.ffn_gate_exps.weight", true);
        if (o0.size() != o1.size()) die("check: output size mismatch");
        double maxdiff = 0; size_t bad = 0, nfin = 0;
        for (size_t i = 0; i < o1.size(); ++i) {
            if (!std::isfinite(o1[i]) || !std::isfinite(o0[i])) { ++nfin; continue; }
            const double d = fabs((double)o1[i] - (double)o0[i]);
            if (d > maxdiff) maxdiff = d;
            if (d != 0.0) ++bad;
        }
        const double nm = nmse_vs(o1, o0);
        const bool fail = !(nm <= 1e-3) || nfin > 0;
        if (fail) all_ok = false;
        printf("[P13-CHECK] %-24s tok=%-4d used=%-3d distinct=%-4d rpe=%-5.2f arm=%-13s "
               "maxdiff=%.3e ndiff=%zu/%zu nmse=%.3e %s%s\n",
               label, n_tok, n_used, distinct, rpe,
               rep == 1 ? "plane-vs-cur" : "tiled-vs-cur",
               maxdiff, bad, o1.size(), nm, fail ? "FAIL" : "ok", nfin ? " NONFINITE" : "");
        fflush(stdout);
    }
    set_arm(0);
    return all_ok;
}

// 配置集（预注册）。**本案 n1 面就是攻击面** ⇒ 环境闸不能是「两臂同路」的 n1，改用
// 「现路自对拍双臂」：n1ctrl 取 tok=4（repack 只接管 tok==1 ⇒ 闸外，两臂必同走现路），
// 双臂比值 = 纯环境噪声读数，应 ≈1.00（±5%）；超差 = 本轮所有读数作废（L215 判例）。
struct Cfg { const char * tag; int tok; int mode; };
static const Cfg CFGS[3] = {
    { "n1ctrl",  4, 0 },   // 环境闸：repack 闸外 → 双臂同路（现路自对拍）
    { "n1main",  1, 0 },   // 真形状主组：used=16 u16 自然 ids，tok==1
    { "n1hot",   1, 1 },   // 高集中组：16 ids 里 12 个热专家重复（tiled 局部性收益面）
};
// 双形（MiniCPM5-15B 真形，同 L215/L216/probe12 配置面）：gateup K2048×M512 / down K512×M2048
struct Shape { const char * tag; int K; int M; };
static const Shape SHAPES[2] = {
    { "gateup", 2048, 512  },
    { "down",    512, 2048 },
};
static const int E_USED = 160, N_USED = 16;

int main() {
    setbuf(stdout, NULL);   // probe4 判例：GPU 挂死时日志尾部 = 肇事形状
    const bool leg_check = getenv("MOE_PROBE_REPACK_CHECK") != nullptr;
    const bool leg_ab    = getenv("MOE_PROBE_REPACK") != nullptr;
    if (!leg_check && !leg_ab) {
        printf("usage: MOE_PROBE_REPACK=1 moe_probe13                  # 计时 A/B 腿（臂=进程级 GGML_OPENCL_MOE_REPACK[+_TILED]）\n"
               "       MOE_PROBE_REPACK_CHECK=1 moe_probe13            # 三臂对拍腿（同进程 现路/plane/plane+tiled，maxdiff+NMSE，G2 先行门）\n"
               "臂设定：GGML_OPENCL_MOE_REPACK=0|1 ＋ GGML_OPENCL_MOE_REPACK_TILED=1（宿主 runner 每臂每轮一进程，轮内配置交错）\n"
               "可选：MOE_PROBE_P13_ROUNDS=<n>（默认 5，X3 轮内交错由宿主 runner 负责）\n"
               "池/装载取证：GGML_OPENCL_MOE_REPACK_DBG=1 → [P13-REPACK]BUILT 行给 build 墙钟+字节账+池态（G3）\n"
               "      池上限：GGML_OPENCL_MOE_REPACK_POOL_MIB=<8..4096>（缺省 1024；R9 平面版 OOM 判例在册）\n"
               "      兜底臂：GGML_OPENCL_MOE_REPACK_DEV=0 → 走宿主权威参考实现上传（设备核不可用/同源对拍用，慢）\n");
        return 2;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t ocl = nullptr, cpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(d);
        printf("dev[%zu] = %s (%s)\n", i, name, ggml_backend_dev_description(d));
        if (strstr(name, "OpenCL") || strstr(name, "GPUOpenCL")) ocl = d;
        if (strcmp(name, "CPU") == 0) cpu = d;
    }
    if (!ocl || !cpu) die("backend missing");

    const char * arm  = getenv("GGML_OPENCL_MOE_REPACK");
    const char * tl   = getenv("GGML_OPENCL_MOE_REPACK_TILED");
    char hdr[256];
    snprintf(hdr, sizeof(hdr), "shapes={gateup2048x512,down512x2048} E=%d used=%d cfg={n1ctrl(tok4),n1main,n1hot} pool=%sMB dev=%s",
             E_USED, N_USED,
             getenv("GGML_OPENCL_MOE_REPACK_POOL_MIB") ? getenv("GGML_OPENCL_MOE_REPACK_POOL_MIB") : "1024(default)",
             (getenv("GGML_OPENCL_MOE_REPACK_DEV") && getenv("GGML_OPENCL_MOE_REPACK_DEV")[0] == '0') ? "0(host-ref)" : "1");

    if (leg_check) {
        // 对拍腿：SO 每-call 现读闸值（否则进程级 static 闩把后两臂冻在首值上，判卷作废）
        setenv("GGML_OPENCL_MOE_REPACK_AB", "1", 1);
        set_arm(0);
        // 自证要求（判例 L165⑤：探针侧看不见 SO 内部 → 证据腿必须在 log）：新路臂必须打出
        // [P13-REPACK] ACTIVE + BUILT(bytecheck=0)，且 fall= 不涨。缺 ACTIVE = 新路根本没上，
        // maxdiff=0 属两臂同走现路的空转 PASS，判卷作废。
        printf("[P13-CHECK] %s arms=current,plane,tiled ref=current gate=nmse<=1e-3+maxdiff==0_expected "
               "evidence_required=log:[P13-REPACK]ACTIVE+BUILT(bytecheck=0)\n", hdr);
        fflush(stdout);
        char lb[80];
        bool all_ok = true;
        for (int si = 0; si < 2; ++si) {
            for (int ci = 0; ci < 3; ++ci) {
                const Cfg & c = CFGS[ci];
                snprintf(lb, sizeof(lb), "chk-%s-%s", SHAPES[si].tag, c.tag);
                if (!run_check(ocl, SHAPES[si].K, SHAPES[si].M, E_USED, N_USED, c.tok, c.mode, lb)) {
                    all_ok = false;
                }
            }
        }
        printf("[P13-CHECK] SUMMARY %s verdict=%s\n", hdr, all_ok ? "PASS" : "FAIL");
        fflush(stdout);
        return all_ok ? 0 : 1;
    }

    // 计时 A/B 腿：臂 = 进程级 env（宿主 runner 每臂每轮起一进程，轮内配置交错）
    const int rounds = getenv("MOE_PROBE_P13_ROUNDS") ? atoi(getenv("MOE_PROBE_P13_ROUNDS")) : 5;
    printf("[P13] REPACK=%s TILED=%s rounds=%d %s "
           "evidence_required=log:[P13-REPACK]ACTIVE+BUILT(bytecheck=0)+fall_not_growing "
           "gate=n1ctrl_ratio=1.00+-5%%+median+iqr_N>=5+G1_benefit>=15%%\n",
           arm ? arm : "0", tl ? tl : "0", rounds, hdr);
    fflush(stdout);
    for (int r = 0; r < rounds; ++r) {
        for (int ci = 0; ci < 3; ++ci) {
            for (int si = 0; si < 2; ++si) {
                const Cfg & c = CFGS[ci];
                const int d = expect_distinct(N_USED, c.tok, E_USED, c.mode);
                char lbl[80];
                snprintf(lbl, sizeof(lbl), "P13-r%d-%s-%s", r, SHAPES[si].tag, c.tag);   // 轮号进 label（L165 判例⑤）
                printf("[P13] %s tok=%d mode=%d distinct=%d rpe=%.2f\n",
                       lbl, c.tok, c.mode, d, (double)N_USED * c.tok / (d > 0 ? d : 1));
                fflush(stdout);
                run_bench(ocl, SHAPES[si].K, SHAPES[si].M, E_USED, N_USED, c.tok, c.mode, lbl);
            }
        }
    }
    return 0;
}
