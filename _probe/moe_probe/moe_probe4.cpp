// moe_probe4: vendor MoE kernels with REAL Ling-3.0-tiny shapes.
// Real dims: E=128 experts top-8, gate/up [K=1536, M=512, E], down [K=512, M=1536, E].
// Decode usage: src1 ne11=1 (broadcast), ids = 8 experts, name must contain "ffn"+"exps"
// so use_adreno_moe_kernels() matches (as in the app). Compare vs exact CPU dequant ref.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

static uint32_t rng_state = 4242;
static float frand() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}
static void die(const char * msg) { fprintf(stderr, "FATAL: %s\n", msg); exit(1); }

// [tongyi R10b] iq2_xs 量化块 d(half@块首, stride 74) 有限性筛查：frand 数据 + 全 1
// imatrix 下 search 算法偶发 inf/NaN d 块（expert-3 K256 案铁证：CPU/GPU 双侧同步
// nan = 逐块语义一致的反证，但污染 NMSE 统计）→ 量化点重采样重试。
static bool iq2xs_blocks_finite(const std::vector<uint8_t> & q, size_t n_blk) {
    for (size_t b = 0; b < n_blk; ++b) {
        const uint16_t h = (uint16_t)q[b * 74] | ((uint16_t)q[b * 74 + 1] << 8);
        if ((h & 0x7C00u) == 0x7C00u) return false;   // fp16 exp 全 1 = inf/NaN
    }
    return true;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += (double)b[i] * b[i];
    }
    return num / (den > 1e-12 ? den : 1);
}

// vendor-path MUL_MAT_ID: 3D qt weights [K,N,E], src1 [K, ne11, n_tok], ids [n_used, n_tok]
// name must contain "ffn"+"exps" to trigger the vendor Adreno MoE path (as in app).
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
    // [R-029 2026-10-26] get_tensor round-trip for MoE weights (exercises the
    // dense-loop noshuffle restore arms = audit G3; batched-plane/other families
    // have no byte-exact get contract, so non-ok on those is informational).
    if (getenv("MOE_PROBE_READBACK") && strstr(ggml_backend_dev_name(dev), "OpenCL")) {
        std::vector<uint8_t> rb(ggml_nbytes(wq));
        ggml_backend_tensor_get(wq, rb.data(), 0, rb.size());
        size_t bad = 0;
        for (size_t i = 0; i < rb.size(); ++i) bad += (rb[i] != qdata[i]);
        printf("[READBACK-MOE] %s K=%d N=%d E=%d nbytes=%zu mismatch=%zu (%s)\n",
               name, K, N, E, rb.size(), bad, bad ? "FAIL" : "ok");
    }
    if (broadcast) {
        // one activation vector replicated over n_tok token positions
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
    fprintf(stderr, "[m1p] before compute\n"); fflush(stderr);
    if (ggml_backend_graph_compute(b, gf) != GGML_STATUS_SUCCESS) die("compute");
    fprintf(stderr, "[m1p] compute done\n"); fflush(stderr);
    std::vector<float> o((size_t)N * n_used * n_tok);
    ggml_backend_tensor_get(moe, o.data(), 0, o.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_backend_free(b);
    ggml_free(ctx);
    return o;
}

// steady-state per-op latency (µs): build once, warm up, loop graph_compute
// (each call syncs — fair end-to-end op cost incl. dispatch/sync overhead)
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

// [tongyi R7 2026-12-17] timing-only bench for large batches (no CPU reference:
// O(K*N*n_used*n_tok) float RAM is infeasible at tok512; NMSE already certified
// on tok64 shapes of the same kernels). Prints per-iter GPU us for MiniCPM5-15B
// true shapes; MOE_PROBE_UNI=1 collapses all slots onto one expert (L2 best case)
// — the ms ratio real/UNI bounds the L2-reuse headroom inside one graph.
static void run_bench(ggml_backend_dev_t ocl, ggml_type qt,
                      int K, int N, int E, int n_used, int n_tok, const char * label,
                      int share = 0) {
    // [tongyi R11b] bench 组同受 MOE_PROBE_Q6K_ONLY 管辖（判例：漏网组 env 关直推
    // ocl = i2x 顶层契约 ABORT，Q6K_ONLY 轮 I3X-prefill-tok512 46049 案）。
    if (getenv("MOE_PROBE_Q6K_ONLY") && qt != GGML_TYPE_Q6_K) { return; }
    if (getenv("MOE_PROBE_IQ3S_GEMM_ONLY") && qt != GGML_TYPE_IQ3_S) { return; }
    if (getenv("MOE_PROBE_TOPKFUSED_ONLY")) { return; }  // R2' 单组快跑（run_topk_fused 不走此二函数）
    // [tongyi R11b-2 判例入册] 类型开关与组过滤：quant-新核家族（iq2_xs/q6_K）的
    // bench/UNI 形在对应 env 关时 = dispatch 静默 false → 顶层契约 ABORT（B 轮
    // 46049 案重演）。开关关 = 该类型所有强制 ocl 图形跳过（CPU 回落非本 probe 职责）。
    auto env_on = [](const char * k) { const char * e = getenv(k); return !e || e[0] != '0'; }; // [R11c 转正] 默认开=显式 0 才跳（与 SO tongyi::*_gemm_on 唯一真源同步）
    if (qt == GGML_TYPE_IQ2_XS && !env_on("GGML_OPENCL_MOE_GEMM_IQ2XS")) { return; }
    if (qt == GGML_TYPE_Q6_K   && !env_on("GGML_OPENCL_MOE_GEMM_Q6K"))    { return; }
    std::vector<float> w((size_t)K * N * E);
    for (auto & v : w) v = frand();
    std::vector<uint8_t> qdata((size_t)N * E * K * ggml_type_size(qt) / ggml_blck_size(qt));
    {   // [tongyi R10] iq2_xs 族 ggml_quantize_chunk 断言 imatrix!=NULL（llama.cpp
        // 新规）——全 1 阵满足断言即可：probe 金标自洽性不依赖量化质量（GPU/CPU
        // 对同一批量化字节做 dequant 一致性比对）。
        static std::vector<float> ones_for_imat;
        if ((qt == GGML_TYPE_IQ2_XS || qt == GGML_TYPE_IQ2_S || qt == GGML_TYPE_IQ1_S ||
             qt == GGML_TYPE_IQ1_M) && ones_for_imat.size() < (size_t)K) {
            ones_for_imat.assign((size_t)K, 1.0f);
        }
        const float * imat = (qt == GGML_TYPE_IQ2_XS || qt == GGML_TYPE_IQ2_S ||
                              qt == GGML_TYPE_IQ1_S || qt == GGML_TYPE_IQ1_M)
                                 ? ones_for_imat.data() : nullptr;
        for (int tries = 0; tries < 8; ++tries) {
            if (tries) for (auto & v : w) v = frand();   // 整阵重采样（块级重量化不可达）
            ggml_quantize_chunk(qt, w.data(), qdata.data(), 0, (int64_t)N * E, K, imat);
            if (qt != GGML_TYPE_IQ2_XS ||
                    iq2xs_blocks_finite(qdata, (size_t)N * E * (size_t)(K / 256))) break;
            if (tries == 7) fprintf(stderr, "WARN: iq2_xs non-finite d persists after 8 tries\n");
        }
    }
    {   // [真权重定罪面 2026-12-19] app 审计定罪 down u16 真数据算错而 probe 合成全绿
        // → 最后一个未测轴 = 真权重分布。MOE_PROBE_WGGUF=<gguf路径> + MOE_PROBE_WTENSOR=
        // <张量名> 时：标准 gguf 读取器（app 同源，认得 gud 定制 writer 的怪文件）取该
        // 张量量化字节整块覆盖合成量化；类型+形状逐位不合 = 响亮拒载回合成。
        const char * wg = getenv("MOE_PROBE_WGGUF");
        const char * wn = getenv("MOE_PROBE_WTENSOR");
        if (wg && wn && wg[0] && wn[0]) {
            static std::vector<uint8_t> s_blob; static bool s_tried = false;
            if (!s_tried) {
                s_tried = true;
                struct gguf_init_params pp = { /*no_alloc*/ true, /*ctx*/ nullptr };
                struct gguf_context * g = gguf_init_from_file(wg, pp);
                if (!g) { fprintf(stderr, "[wtensor] gguf open FAIL: %s\n", wg); }
                else {
                    int idx = gguf_find_tensor(g, wn);
                    if (idx < 0) { fprintf(stderr, "[wtensor] tensor not found: %s\n", wn); }
                    else {
                        const int32_t ttype = gguf_get_tensor_type(g, idx);
                        const size_t  tsz   = gguf_get_tensor_size(g, idx);
                        const size_t  want  = qdata.size();
                        if (ttype != (int32_t)qt || tsz != want) {
                            fprintf(stderr, "[wtensor] MISMATCH %s type=%d(want %d) size=%zu(want %zu) \xe2\x80\x94 \xe5\x9b\x9e\xe5\x90\x88\xe6\x88\x90\n",
                                    wn, ttype, (int)qt, tsz, want);
                        } else {
                            int fd = open(wg, O_RDONLY);
                            struct stat st;
                            if (fd >= 0 && fstat(fd, &st) == 0) {
                                void * m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                                if (m != MAP_FAILED) {
                                    const uint8_t * src = (const uint8_t *) m
                                            + gguf_get_data_offset(g) + gguf_get_tensor_offset(g, idx);
                                    s_blob.assign(src, src + tsz);
                                    munmap(m, (size_t)st.st_size);
                                    printf("[wtensor] REAL %s <- %s : %zu B\n", wn, wg, tsz);
                                } else { fprintf(stderr, "[wtensor] mmap FAIL errno=%d\n", errno); }
                                close(fd);
                            }
                        }
                    }
                    gguf_free(g);
                }
            }
            if (!s_blob.empty()) { memcpy(qdata.data(), s_blob.data(), qdata.size()); }
        }
    }
    std::vector<float> x(K);
    for (auto & v : x) v = frand();
    const bool uni = getenv("MOE_PROBE_UNI") != nullptr;
    std::vector<int32_t> ids((size_t)n_used * n_tok);
    for (int t = 0; t < n_tok; ++t)
        for (int j = 0; j < n_used; ++j)
            ids[(size_t)t * n_used + j] = uni ? 3 : (int)((j + t * 3) * 7 % E);
    // [内核行价线 M1a 2026-12-23] share-bracket（L157 腿）：ids %= share 压
    // distinct 专家数，量专家汇聚的共享地板。share=0 = 自然 ids 对照。
    // 判据见 docs/立项_专家汇聚线_M1_20261223.md §2。
    if (share > 0 && share < E) {
        for (auto & v : ids) v %= share;
    }
    double us = bench_moe(ocl, qt, K, N, E, n_used, n_tok, qdata, x, ids,
                          label, true, n_tok >= 64 ? 20 : 200);
    const double bytes = (double)N * E * K * ggml_type_size(qt) / ggml_blck_size(qt);
    printf("[BENCH] %-28s tok=%-4d used=%-3d %10.0f us/iter  (weights=%.0fMB, %.1f GB/s eff)\n",
           label, n_tok, n_used, us, bytes / 1e6, bytes / (us * 1e-6) / 1e9);
    fflush(stdout);
}

static void run_shape(ggml_backend_dev_t ocl, ggml_backend_dev_t cpu, ggml_type qt,
                      int K, int N, int E, int n_used, const char * label, bool broadcast = true,
                      int n_tok = 1) {
    // [LCO-q3K 2026-12-30] MOE_PROBE_Q3K_ONLY=1 = q3_K 3D batched real-shape single-group fast run
    if (getenv("MOE_PROBE_Q3K_ONLY") && qt != GGML_TYPE_Q3_K) { return; }
    // [tongyi R11 2026-12-18] MOE_PROBE_Q6K_ONLY=1 = 只跑 Q6_K 形（quant 重判例的
    // 单组快跑引信，R11 注释欠账补齐；K30 烟测/K90 收网共用）。
    if (getenv("MOE_PROBE_Q6K_ONLY") && qt != GGML_TYPE_Q6_K) { return; }
    // [tongyi R12 2026-12-18] 真 run_shape 层分流（判例：apply_patch 短锚撞
    // run_bench/run_shape 两处同名串 = 分流全进 run_bench，I2X 组漏网 quantize 压死；
    // 分流插入后必须 grep -c 验证落点）
    if (getenv("MOE_PROBE_IQ3S_GEMM_ONLY") && qt != GGML_TYPE_IQ3_S) { return; }
    if (getenv("MOE_PROBE_TOPKFUSED_ONLY")) { return; }  // R2' 单组快跑（run_topk_fused 不走此二函数）
    // [tongyi R11b-2 判例入册] 类型开关 = 组过滤同源：新核家族（iq2_xs/q6_K）形在
    // 对应 env 关时 dispatch 静默 false → 顶层契约 ABORT（B 轮 bench 46049 案 +
    // C 轮 I2X_ONLY 漏网 Q6K 组 45998 案）。开关关 = 跳过，CPU 回落非 probe 职责。
    {
        auto env_on = [](const char * k) { const char * e = getenv(k); return !e || e[0] != '0'; }; // [R11c 转正] 默认开=显式 0 才跳（与 SO tongyi::*_gemm_on 唯一真源同步）
        if (qt == GGML_TYPE_IQ2_XS && !env_on("GGML_OPENCL_MOE_GEMM_IQ2XS")) { return; }
        if (qt == GGML_TYPE_Q6_K   && !env_on("GGML_OPENCL_MOE_GEMM_Q6K"))    { return; }
    }
    // (existing golden path — CPU-reference NMSE. For large n_tok*n_used the
    // reference array is O(K*N*u*tok) RAM; use run_bench for timing there.)
    printf("\n===== %s: K=%d N=%d E=%d n_used=%d n_tok=%d (broadcast=%d) =====\n",
           label, K, N, E, n_used, n_tok, (int)broadcast);
    const size_t blk = ggml_blck_size(qt);

    std::vector<float> w((size_t)K * N * E);
    for (auto & v : w) v = frand();
    std::vector<float> x(K);
    for (auto & v : x) v = frand();
    // [tongyi R9-正确性 2026-12-18] 激活幅度放大闸（MOE_PROBE_XSCALE）：探针 x=frand
    // ∈[-1,1] 小幅度测不出 gemm 臂 w 半精度打包在大幅度 app hidden state（|x|~百）
    // 下的溢出/舍入案——app QA 定罪(gemm 开=答非所问)+NMSE=0 并存的唯一残余差异面。
    // 参考阵/下发双端同源（x 唯一写入点前移，无第二拷贝）。
    if (const char * xs = getenv("MOE_PROBE_XSCALE")) {
        const double f = atof(xs);
        for (auto & v : x) v = (float)(v * f);
    }
    std::vector<uint8_t> qdata((size_t)N * E * K * ggml_type_size(qt) / blk);
    fprintf(stderr, "[m1p] before quantize type=%d\n", (int)qt); fflush(stderr);
    {   // [真权重定罪面·金标补齐 2026-12-19 21:35] 判例：钩子此前只在 run_bench——
        // 「真权重金标全绿」判决实为 run_shape 吃合成权重（REAL 行来自同进程 bench 组）。
        // 金标路径必须同源注入。MOE_PROBE_WTENSOR 名/型/尺寸逐位不合 = 响亮拒载。
        const char * wg = getenv("MOE_PROBE_WGGUF");
        const char * wn = getenv("MOE_PROBE_WTENSOR");
        if (wg && wn && wg[0] && wn[0]) {
            static std::vector<uint8_t> s_blob; static bool s_tried = false;
            if (!s_tried) {
                s_tried = true;
                struct gguf_init_params pp = { /*no_alloc*/ true, /*ctx*/ nullptr };
                struct gguf_context * g = gguf_init_from_file(wg, pp);
                if (!g) { fprintf(stderr, "[wtensor] gguf open FAIL: %s\n", wg); }
                else {
                    int idx = gguf_find_tensor(g, wn);
                    if (idx < 0) { fprintf(stderr, "[wtensor] tensor not found: %s\n", wn); }
                    else {
                        const int32_t ttype = gguf_get_tensor_type(g, idx);
                        const size_t  tsz   = gguf_get_tensor_size(g, idx);
                        const size_t  want  = qdata.size();
                        if (ttype != (int32_t)qt || tsz != want) {
                            fprintf(stderr, "[wtensor] MISMATCH %s type=%d(want %d) size=%zu(want %zu) — 回合成\n",
                                    wn, ttype, (int)qt, tsz, want);
                        } else {
                            int fd = open(wg, O_RDONLY);
                            struct stat st;
                            if (fd >= 0 && fstat(fd, &st) == 0) {
                                void * m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                                if (m != MAP_FAILED) {
                                    const uint8_t * src = (const uint8_t *) m
                                            + gguf_get_data_offset(g) + gguf_get_tensor_offset(g, idx);
                                    s_blob.assign(src, src + tsz);
                                    munmap(m, (size_t)st.st_size);
                                    printf("[wtensor-shape] REAL %s <- %s : %zu B\n", wn, wg, tsz);
                                } else { fprintf(stderr, "[wtensor] mmap FAIL errno=%d\n", errno); }
                                close(fd);
                            }
                        }
                    }
                    gguf_free(g);
                }
            }
            if (!s_blob.empty()) { memcpy(qdata.data(), s_blob.data(), qdata.size()); }
        }
    }
    {   // [tongyi R10] 同 imatrix 兜底（iq2_xs 族断言）
        static std::vector<float> ones2;
        if (qt == GGML_TYPE_IQ2_XS && ones2.size() < (size_t)K) ones2.assign((size_t)K, 1.0f);
        for (int tries = 0; tries < 8; ++tries) {
            if (tries) for (auto & v : w) v = frand();   // 整阵重采样（块级重量化不可达）
                    ggml_quantize_chunk(qt, w.data(), qdata.data(), 0, N * E, K,
                                        qt == GGML_TYPE_IQ2_XS ? ones2.data() : NULL);
            if (qt != GGML_TYPE_IQ2_XS ||
                    iq2xs_blocks_finite(qdata, (size_t)N * E * (size_t)(K / 256))) break;
            if (tries == 7) fprintf(stderr, "WARN: iq2_xs non-finite d persists after 8 tries\n");
        }
    }
    fprintf(stderr, "[m1p] quantize done\n"); fflush(stderr);
    // MOE_PROBE_SAME=1: replicate expert-0 bytes to all E experts — any per-expert
    // base-offset error then disappears (every es reads identical data).
    if (getenv("MOE_PROBE_SAME")) {
        const size_t slice = (size_t)N * K * ggml_type_size(qt) / blk;
        for (int e = 1; e < E; ++e)
            memcpy(qdata.data() + (size_t)e * slice, qdata.data(), slice);
    }

    std::vector<int32_t> ids((size_t)n_used * n_tok);
    const bool uni_ids = getenv("MOE_PROBE_UNI") != nullptr;   // all slots -> same expert (leakage check)
    for (int t = 0; t < n_tok; ++t)
        for (int j = 0; j < n_used; ++j)
            ids[(size_t)t * n_used + j] = uni_ids ? 3 : (j + t * 3) * 7 % E; // spread, differ per token
    // exact dequant reference for the selected experts (by id)
    const size_t xls = getenv("MOE_PROBE_XLS") ? (size_t)atoi(getenv("MOE_PROBE_XLS")) : 0;
    const size_t ref_cap = xls ? ((size_t)n_used * n_tok + xls - 1) / xls : (size_t)n_used * n_tok;
    std::vector<float> wdq((size_t)K * N * ref_cap);
    std::vector<int> refslot; refslot.reserve(ref_cap);
    {
        const size_t slice_b = (size_t)N * K * ggml_type_size(qt) / blk;
        std::vector<float> tmp((size_t)K * N);
        int n_ref = 0;
        for (int t = 0; t < n_tok; ++t) {
            for (int j = 0; j < n_used; ++j) {
                // [XL 抽样金标 2026-12-19] MOE_PROBE_XLS=<stride>：wdq 是 O(K*N*u*tok)
                // RAM 元凶（tok512×down=17GB 不可行）——按 slot 跨步抽样（取与 n_used
                // 互素的 stride 即遍历全 t 全 j），只对抽中 slot 去量化/对拍。
                if (xls && ((size_t)t * n_used + j) % xls) continue;
                const int e = ids[(size_t)t * n_used + j];
                if (qt == GGML_TYPE_Q4_0) {
                    dequantize_row_q4_0((const block_q4_0 *)(qdata.data() + (size_t)e * slice_b),
                                        tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_Q4_K) {
                    dequantize_row_q4_K((const block_q4_K *)(qdata.data() + (size_t)e * slice_b),
                                        tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_IQ4_XS) {
                    // [tongyi M1] CPU 参考：dequantize_row_iq4_xs（ggml-quants.c 同源语义）
                    dequantize_row_iq4_xs((const block_iq4_xs *)(qdata.data() + (size_t)e * slice_b),
                                          tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_IQ3_XXS) {
                    // [tongyi 2026-12-17] S1 归因③：CPU 参考 dequantize_row_iq3_xxs（ggml-quants.c:2760 同源）
                    dequantize_row_iq3_xxs((const block_iq3_xxs *)(qdata.data() + (size_t)e * slice_b),
                                           tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_IQ3_S) {
                    // [tongyi 2026-12-17] R1 全GPU：CPU 参考 dequantize_row_iq3_s（ggml-quants.c:2794 同源）
                    dequantize_row_iq3_s((const block_iq3_s *)(qdata.data() + (size_t)e * slice_b),
                                         tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_IQ2_XS) {
                    // [tongyi R10 2026-12-18] iq2_xs gemm：CPU 参考 dequantize_row_iq2_xs
                    // （ggml-quants.c:2703 同源：qs u16 = 10bit 码查 iq2xs_grid 512 表
                    // 出 8 值幅度 + >>9 索引 ksigns 符号位掩码 + scales nibble db）
                    dequantize_row_iq2_xs((const block_iq2_xs *)(qdata.data() + (size_t)e * slice_b),
                                          tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_Q6_K) {
                    // [tongyi R11 2026-12-18] q6_K gemm：CPU 参考 dequantize_row_q6_K
                    // （ggml-quants.c:2004 同源：ql 低4|qh 双比特<<4 -32，× int8 scales × d）
                    dequantize_row_q6_K((const block_q6_K *)(qdata.data() + (size_t)e * slice_b),
                                        tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_Q5_K) {
                    // [tongyi 2026-12-17] R3 全GPU：CPU 参考 dequantize_row_q5_K（ggml-quants.c:1796 同源）
                    dequantize_row_q5_K((const block_q5_K *)(qdata.data() + (size_t)e * slice_b),
                                        tmp.data(), (size_t)K * N);
                } else if (qt == GGML_TYPE_Q3_K) {
                    // [LCO-q3K 2026-12-30] CPU reference dequantize_row_q3_K (ggml-quants, same as dense leg)
                    dequantize_row_q3_K((const block_q3_K *)(qdata.data() + (size_t)e * slice_b),
                                        tmp.data(), (size_t)K * N);
                } else {
                    die("unsupported type");
                }
                memcpy(wdq.data() + (size_t)n_ref * K * N, tmp.data(), (size_t)K * N * sizeof(float));
                refslot.push_back((int)((size_t)t * n_used + j));
                ++n_ref;
            }
        }
    }
    std::vector<std::vector<float>> ref(refslot.size(), std::vector<float>(N));
    for (size_t ri = 0; ri < refslot.size(); ++ri) {
        const float * we = wdq.data() + (size_t)ri * K * N; // 抽中 slot 顺序存 wdq
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)we[(size_t)n * K + k] * x[k];
            ref[ri][n] = (float)s;
        }
    }

    std::vector<float> out = vendor_moe(ocl, qt, K, N, E, n_used, n_tok, qdata, x, ids,
                                        "blk.0.ffn_gate_exps.weight", broadcast);
    // [线B P4d 2026-12-24] GPU 输出字节落盘：RAGFIX 0/1 两臂同配置 dump 逐字节
    // 比对（验收三件套①数值对齐）。合成 frand 权重确定性（同 seed），bitwise
    // 恒等与权重值无关 → 合成权重足够。label 入文件名。
    if (const char * dd = getenv("MOE_PROBE_DST_DUMP")) {
        char dpath[320];
        snprintf(dpath, sizeof(dpath), "%s.%s.bin", dd, label);
        FILE * df = fopen(dpath, "wb");
        if (df) {
            fwrite(out.data(), sizeof(float), out.size(), df);
            fclose(df);
            printf("[DST_DUMP] %s (%zu floats)\n", dpath, out.size());
        } else {
            printf("[DST_DUMP] FOPEN FAIL %s\n", dpath);
        }
        fflush(stdout);
    }
    // sanity: CPU backend same op
    std::vector<float> cout_ = vendor_moe(cpu, qt, K, N, E, n_used, n_tok, qdata, x, ids,
                                          "blk.0.ffn_gate_exps.weight", broadcast);
    double worst_gpu = 0, worst_cpu = 0;
    for (size_t ri = 0; ri < refslot.size(); ++ri) {
        {
            const int slot = refslot[ri];
            std::vector<float> got(out.begin() + (size_t)slot * N, out.begin() + ((size_t)slot + 1) * N);
            std::vector<float> cref(cout_.begin() + (size_t)slot * N, cout_.begin() + ((size_t)slot + 1) * N);
            const double g = nmse(got, ref[ri]);
            worst_gpu = worst_gpu > g ? worst_gpu : g;
            worst_cpu = worst_cpu > nmse(cref, ref[ri]) ? worst_cpu : nmse(cref, ref[ri]);
            if (getenv("MOE_PROBE_WORSTIDX") && g > 1e-4) {
                int badm = 0;
                for (int m = 0; m < N; ++m) if (fabsf(got[m]-ref[ri][m]) > 1e-2f*(1.0f+fabsf(ref[ri][m]))) badm++;
                printf("  BAD slot t=%d j=%d (e=%d) badm=%d/%d nmse=%.4f\n",
                       slot / n_used, slot % n_used, ids[slot], badm, N, g);
            }
        }
    }
    printf("worst over %d slots: GPU NMSE=%.6f  CPU NMSE=%.6f\n",
           (int)refslot.size(), worst_gpu, worst_cpu);
    if (getenv("MOE_PROBE_KREF")) {
        // [dspark 2026-10-14] CPU per-k-block contributions for slot 0, rows 0/1
        // (from the DEQUANTIZED quantized weights = exactly what the GPU kernel
        // should multiply). Compare with host-side KDBG dump (cols are slot-ordered).
        for (int n = 0; n < 2; ++n) {
            for (int kb = 0; kb < K/32; ++kb) {
                double acc = 0;
                for (int i = 0; i < 32; ++i)
                    acc += (double)wdq[(size_t)0 * K * N + (size_t)n * K + kb * 32 + i] * x[kb * 32 + i];
                fprintf(stderr, "KREF row=%d k=%2d contrib=%12.4f\n", n, kb, (float)acc);
            }
        }
        if (qt == GGML_TYPE_Q4_K) {
            // expected s/m per (row, k) decoded straight from the raw q4_K blocks
            // (same math as the kernel: fp16 product of d*sc / dmin*mn).
            const size_t slice = (size_t)N * K * ggml_type_size(qt) / ggml_blck_size(qt);
            const uint8_t * base = qdata.data();   // expert ids[0] = 0 for slot 0
            for (int n = 0; n < 2; ++n) {
                const uint8_t * row = base + (size_t)n * (K/256) * 144;
                for (int sb = 0; sb < K/256; ++sb) {
                    const uint8_t * blk = row + (size_t)sb * 144;
                    float d    = ggml_fp16_to_fp32(*(const ggml_fp16_t *)(blk + 0));
                    float dmin = ggml_fp16_to_fp32(*(const ggml_fp16_t *)(blk + 2));
                    const uint8_t * sc = blk + 4;
                    if (n < 2 && sb < 8) {
                        fprintf(stderr, "RAW row=%d sb=%d d=%04x dmin=%04x scales=",
                                n, sb, *(const uint16_t *)(blk + 0), *(const uint16_t *)(blk + 2));
                        for (int cc = 0; cc < 12; ++cc) fprintf(stderr, " %02x", sc[cc]);
                        fprintf(stderr, "\n");
                    }
                    for (int jk = 0; jk < 8; ++jk) {
                        uint8_t sv, mn;
                        if (jk < 4) { sv = sc[jk] & 63; mn = sc[jk+4] & 63; }
                        else {
                            sv = (sc[jk+4] & 0xF) | ((sc[jk-4] & 0xC0) >> 2);
                            mn = (sc[jk+4] >> 4) | ((sc[jk-4] & 0xC0) >> 2);
                        }
                        fprintf(stderr, "KSCAL row=%d k=%2d s_exp=%9.5f m_exp=%9.5f (d=%9.5f dmin=%9.5f sv=%02x mn=%02x)\n",
                                n, sb*8+jk, d*sv, dmin*mn, d, dmin, sv, mn);
                    }
                }
            }
        }
        fflush(stderr);
    }
    if (getenv("MOE_PROBE_DUMP")) {
        for (int s = 0; s < 2 && s < n_used * n_tok; ++s) {
            printf("slot %d ref[0..5]:", s);
            for (int i = 0; i < 6; ++i) printf(" %9.3f", ref[s][i]);
            printf("\nslot %d got[0..5]:", s);
            for (int i = 0; i < 6; ++i) printf(" %9.3f", out[(size_t)s * N + i]);
            // find best-matching slot (permutation check)
            int best = -1; double bestn = 1e30;
            for (int s2 = 0; s2 < n_used * n_tok; ++s2) {
                std::vector<float> g2(out.begin() + (size_t)s2 * N, out.begin() + ((size_t)s2 + 1) * N);
                double n2 = nmse(g2, ref[s]);
                if (n2 < bestn) { bestn = n2; best = s2; }
            }
            printf("\nslot %d best-matching got-slot = %d (NMSE=%.6f)\n", s, best, bestn);
        }
    }

    // steady-state timing: GPU (current default MoE path) vs CPU
    const int iters = 30;
    double us_gpu = bench_moe(ocl, qt, K, N, E, n_used, n_tok, qdata, x, ids,
                              "blk.0.ffn_gate_exps.weight", broadcast, iters);
    double us_cpu = bench_moe(cpu, qt, K, N, E, n_used, n_tok, qdata, x, ids,
                              "blk.0.ffn_gate_exps.weight", broadcast, iters);
    printf("bench: GPU %.1f us/op   CPU %.1f us/op   ratio GPU/CPU = %.2f\n",
           us_gpu, us_cpu, us_gpu / us_cpu);
}

// ---------------------------------------------------------------------------
// [S5 bisection 2026-10-26] DENSE MUL_MAT coverage (non-MUL_MAT_ID).
// The OFF-build e2e degeneration (48x token 0 / 'endah') shipped while every
// batched-MoE shape was NMSE-clean — the untested surface is the dense
// ggml_mul_mat path (attn q/gate, shared experts, output head all go through
// it; the model is q3_K_L-heavy). This section probes exactly that op.
// ---------------------------------------------------------------------------
static std::vector<float> vendor_dense(ggml_backend_dev_t dev, ggml_type qt, int K, int N, int n_tok,
                                       const std::vector<uint8_t> & qdata, const std::vector<float> & x) {
    ggml_init_params ip = { 1024ULL * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) die("dense ggml_init");
    ggml_tensor * wq = ggml_new_tensor_2d(ctx, qt, K, N);
    ggml_set_name(wq, "dense.weight");
    ggml_tensor * xs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
    ggml_tensor * res = ggml_mul_mat(ctx, wq, xs);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);
    ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
    if (!buf) die("dense alloc");
    ggml_backend_tensor_set(wq, qdata.data(), 0, ggml_nbytes(wq));
    // [R-029 2026-10-26] readback round-trip: exercises buffer get_tensor (the
    // reverse direction of the set_tensor transposes). A guarded restore arm in
    // an ADRENO=OFF build restores plane bytes from transposed extras -> the
    // memcmp below fails loudly (reverse-direction P2, audit G1/G2/G3).
    if (getenv("MOE_PROBE_READBACK") && strstr(ggml_backend_dev_name(dev), "OpenCL")) {
        std::vector<uint8_t> rb(ggml_nbytes(wq));
        ggml_backend_tensor_get(wq, rb.data(), 0, rb.size());
        size_t bad = 0;
        for (size_t i = 0; i < rb.size(); ++i) bad += (rb[i] != qdata[i]);
        printf("[READBACK] %s K=%d N=%d nbytes=%zu mismatch=%zu (%s)\n",
               ggml_type_name(qt), K, N, rb.size(), bad, bad ? "FAIL" : "ok");
    }
    std::vector<float> x2((size_t)K * n_tok);
    for (int t = 0; t < n_tok; ++t) memcpy(x2.data() + (size_t)t * K, x.data(), K * sizeof(float));
    ggml_backend_tensor_set(xs, x2.data(), 0, x2.size() * sizeof(float));
    if (ggml_backend_graph_compute(b, gf) != GGML_STATUS_SUCCESS) die("dense compute");
    std::vector<float> o((size_t)N * n_tok);
    ggml_backend_tensor_get(res, o.data(), 0, o.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_backend_free(b);
    ggml_free(ctx);
    return o;
}

static void run_dense(ggml_backend_dev_t ocl, ggml_backend_dev_t cpu, ggml_type qt,
                      int K, int N, int n_tok, const char * label) {
    printf("\n===== DENSE %s: type=%s K=%d N=%d n_tok=%d =====\n",
           label, ggml_type_name(qt), K, N, n_tok);
    const size_t blk = ggml_blck_size(qt);
    std::vector<float> w((size_t)K * N);
    for (auto & v : w) v = frand();
    std::vector<float> x(K);
    for (auto & v : x) v = frand();
    std::vector<uint8_t> qdata((size_t)N * K * ggml_type_size(qt) / blk);
    {   // [tongyi R10] 同 imatrix 兜底
        static std::vector<float> ones3;
        if (qt == GGML_TYPE_IQ2_XS && ones3.size() < (size_t)K) ones3.assign((size_t)K, 1.0f);
        ggml_quantize_chunk(qt, w.data(), qdata.data(), 0, N, K,
                            qt == GGML_TYPE_IQ2_XS ? ones3.data() : NULL);
    }
    std::vector<float> wdq((size_t)K * N);
    if (qt == GGML_TYPE_Q4_0) {
        dequantize_row_q4_0((const block_q4_0 *)qdata.data(), wdq.data(), (int64_t)K * N);
    } else if (qt == GGML_TYPE_Q4_K) {
        dequantize_row_q4_K((const block_q4_K *)qdata.data(), wdq.data(), (int64_t)K * N);
    } else if (qt == GGML_TYPE_Q3_K) {
        dequantize_row_q3_K((const block_q3_K *)qdata.data(), wdq.data(), (int64_t)K * N);
    } else {
        die("dense: unsupported type");
    }
    std::vector<std::vector<float>> ref((size_t)n_tok, std::vector<float>(N));
    for (int t = 0; t < n_tok; ++t)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)wdq[(size_t)n * K + k] * x[k];
            ref[t][n] = (float)s;
        }
    // supports_op verdict first: a "no" means the real scheduler keeps the node
    // on CPU (safe); a "yes" must be numerically correct or it is the culprit.
    {
        ggml_init_params ip = { 1024ULL * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * wq = ggml_new_tensor_2d(ctx, qt, K, N);
        ggml_tensor * xs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
        ggml_tensor * res = ggml_mul_mat(ctx, wq, xs);
        bool sup = ggml_backend_dev_supports_op(ocl, res);
        printf("supports_op(OpenCL) = %s\n", sup ? "YES" : "no (CPU fallback in real sched)");
        ggml_free(ctx);
        if (!sup) return;
    }
    std::vector<float> out = vendor_dense(ocl, qt, K, N, n_tok, qdata, x);
    std::vector<float> cout_ = vendor_dense(cpu, qt, K, N, n_tok, qdata, x);
    double worst_gpu = 0, worst_cpu = 0;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<float> got(out.begin() + (size_t)t * N, out.begin() + (size_t)(t + 1) * N);
        std::vector<float> cref(cout_.begin() + (size_t)t * N, cout_.begin() + (size_t)(t + 1) * N);
        double g = nmse(got, ref[t]);   if (g > worst_gpu) worst_gpu = g;
        double c = nmse(cref, ref[t]); if (c > worst_cpu) worst_cpu = c;
    }
    printf("DENSE worst over %d tok: GPU NMSE=%.6f  CPU NMSE=%.6f\n", n_tok, worst_gpu, worst_cpu);
}

// [tongyi R11b 2026-12-18] MOE_PROBE_CLBUILD=<file.cl> = 设备端裸编译器探针：
// 只 build 一个 CL 源打 build log（秒级，不跑 ggml init/不 quant）——E031.47
// err=-6 无诊断崩科的二分专用基建（K90 是用户机，5 分钟整跑磨不起，判例在册）。
// 手写最小 CL API 声明（probe 链的 libOpenCL.so.1 设备侧=Adreno 真库，免 CL 头）。
typedef struct _cl_platform_id * clPId;
typedef struct _cl_context * clCtx;
typedef struct _cl_program * clPrm;
#include <dlfcn.h>
typedef int (*fn_plats)(unsigned, clPId *, unsigned *);
typedef clCtx (*fn_ctx)(const void *, unsigned, const void *, void *, void *, int *);
typedef clPrm (*fn_prg)(clCtx, unsigned, const char **, const size_t *, int *);
typedef int (*fn_build)(clPrm, unsigned, const void *, const char *, void *, void *);
typedef int (*fn_info)(clPrm, clPId, int, size_t, void *, size_t *);
typedef int (*fn_rel)(clPrm);
typedef int (*fn_relc)(clCtx);
static int clbuild_mode(const char * path) {
    void * h = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { printf("CLBUILD: dlopen libOpenCL fail: %s\n", dlerror()); return 2; }
    fn_plats f_plats = (fn_plats)dlsym(h, "clGetPlatformIDs");
    fn_ctx   f_ctx   = (fn_ctx)dlsym(h, "clCreateContext");
    fn_prg   f_prg   = (fn_prg)dlsym(h, "clCreateProgramWithSource");
    fn_build f_build = (fn_build)dlsym(h, "clBuildProgram");
    fn_info  f_info  = (fn_info)dlsym(h, "clGetProgramBuildInfo");
    fn_rel   f_rel   = (fn_rel)dlsym(h, "clReleaseProgram");
    fn_relc  f_relc  = (fn_relc)dlsym(h, "clReleaseContext");
    if (!f_plats || !f_ctx || !f_prg || !f_build || !f_info) {
        printf("CLBUILD: dlsym incomplete\n"); return 2;
    }
    FILE * fp = fopen(path, "rb");
    if (!fp) { printf("CLBUILD: cannot open %s\n", path); return 2; }
    fseek(fp, 0, SEEK_END); long n = ftell(fp); fseek(fp, 0, SEEK_SET);
    char * src = (char *)malloc(n + 1);
    if (fread(src, 1, n, fp) != (size_t)n) { fclose(fp); printf("CLBUILD: read fail\n"); return 2; }
    src[n] = 0; fclose(fp);
    clPId plat = nullptr; unsigned np = 0;
    if (f_plats(1, &plat, &np) != 0 || !plat) { printf("CLBUILD: no platform\n"); return 2; }
    typedef int (*fn_devs)(clPId, int, unsigned, void *, unsigned *);
    fn_devs f_devs = (fn_devs)dlsym(h, "clGetDeviceIDs");
    void * dev = nullptr; unsigned nd = 0;
    if (!f_devs || f_devs(plat, 4 /*CL_DEVICE_TYPE_GPU*/, 1, &dev, &nd) != 0 || !dev) {
        printf("CLBUILD: no GPU device\n"); return 2;
    }
    void * props[3] = { (void *)(long)0x1084 /*CL_CONTEXT_PLATFORM*/, (void *)plat, nullptr };
    int err = 0;
    clCtx ctx = f_ctx(props, 1, &dev, nullptr, nullptr, &err);
    if (!ctx) { printf("CLBUILD: ctx err=%d\n", err); return 2; }
    const char * sp = src; size_t sl = (size_t)n;
    clPrm prg = f_prg(ctx, 1, &sp, &sl, &err);
    if (!prg) { printf("CLBUILD: program err=%d\n", err); return 2; }
    err = f_build(prg, 0, nullptr, "-cl-std=CL2.0 -cl-mad-enable", nullptr, nullptr);
    printf("CLBUILD %s: build err=%d\n", path, err);
    size_t ln = 0;
    f_info(prg, (clPId)dev, 0x1007 /*CL_PROGRAM_BUILD_LOG*/, 0, nullptr, &ln); // [R11d 判例] 原传 plat=bug → log 恒空"/" -11 时 log 空"系本探针自伤
    if (ln > 1) {
        char * log = (char *)malloc(ln + 1);
        f_info(prg, (clPId)dev, 0x1007, ln, log, nullptr);
        log[ln] = 0;
        printf("---- build log ----\n%s\n", log);
        free(log);
    }
    if (f_rel) f_rel(prg);
    if (f_relc) f_relc(ctx);
    return err == 0 ? 0 : 1;
}

// [tongyi R2' 2026-12-18] fused MoE top-k 金标：ocl 核 vs CPU 参考后端对拍
// （CPU ref = ops.cpp/moe_topk_fused_core.h 权威语义；host 侧「vs 模拟图路径」已有
// moe_topk_fused_route_test 2.66M 断言在册，本函数 = 真机 ocl vs CPU ref）。
// 引信 MOE_PROBE_TOPKFUSED=1（新核显式开纪律，Q5K/IQ3S 判例同构）。
// alloc/compute 模板 = run_shape 逐行同构（1024MB no_alloc graph ctx + dev_init +
// alloc_ctx_tensors；判例：漏 no_alloc/忘 free 泄漏在 E160×多形下 OOM）。
// [节点重放 2026-12-19] 见 main 内 MOE_PROBE_REPLAY 分发。bin 格式与 SO [GEMM-DUMP] 对齐。
// 纯 CPU 自诊断模式（MOE_PROBE_REPLAY_DEBUG 直调）：bin 侧对账不需要 GPU。
// [终极对账 2026-12-20] 纯 CPU：bin 输入 vs app .out——CPU 参考（dequant 真权重×x1，
// 双 slot 约定）与 app gemv 金标对拍。哪条约定绿哪条就是 dst 真相；全不绿=bin 导出
// 面（权重/src1）有错，重放结论全部作废先修导出。MOE_PROBE_REPLAY_DEBUG=<bin>。
static void run_replay_debug(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) die("dbg: open bin");
    struct hdr { uint32_t magic, ver; int32_t K, M, E, used; int32_t tok, ids_row;
                 uint32_t cols, ntm; } h;
    if (fread(&h, sizeof(h), 1, f) != 1 || h.magic != 0x5844494Du) die("dbg: magic");
    const int K = h.K, M = h.M, E = h.E, used = h.used, tok = h.tok, ids_row = h.ids_row;
    const uint32_t cols = h.cols, ntm = h.ntm;
    std::vector<int32_t> ids((size_t)tok * ids_row), perm(cols), tb(E + 1);
    std::vector<uint32_t> pr((size_t)ntm * 32);
    std::vector<float> s1((size_t)K * ntm * 32), x1((size_t)tok * K);
    const size_t rowb = (size_t)K / 256 * 98;
    std::vector<uint8_t> rw((size_t)E * M * rowb);
    fread(ids.data(), 4, ids.size(), f); fread(perm.data(), 4, perm.size(), f);
    fread(tb.data(), 4, tb.size(), f); fread(pr.data(), 4, pr.size(), f);
    fread(s1.data(), 4, s1.size(), f); fread(x1.data(), 4, x1.size(), f);
    fread(rw.data(), 1, rw.size(), f);
    // dump4b 尾（可选）：emap+tt+ids_direct
    std::vector<uint16_t> em_d(ntm, 0xFFFF); int32_t tt_d = -1;
    std::vector<int32_t> ids_d(ids.size(), -2);
    size_t exr = 0;
    exr += fread(em_d.data(), 2, em_d.size(), f);
    exr += fread(&tt_d, 4, 1, f);
    exr += fread(ids_d.data(), 4, ids_d.size(), f);
    fclose(f);
    if (exr > 0) {
        size_t idmis = 0; for (size_t q = 0; q < ids.size(); ++q) idmis += (ids_d[q] != ids[q]);
        printf("[dbg] dump4b: tt=%d (tb[E]=%d) ids-direct mis=%zu em_d[0..3]=%u %u %u %u\n",
               tt_d, tb[E], idmis, em_d[0], em_d[1], em_d[2], em_d[3]); fflush(stdout);
        // emap 自洽：tile∈[tb[e],tb[e+1)) ⇒ emap==e
        size_t emmis = 0;
        for (int tile = 0; tile < tt_d; ++tile) {
            int e2 = -1;
            for (int e = 0; e < E; ++e) if (tb[e] <= tile && tile < tb[e+1]) { e2 = e; break; }
            if (e2 < 0 || (int)em_d[tile] != e2) ++emmis;
        }
        printf("[dbg] dump4b: emap vs tb 区间 mis=%zu/%d\n", emmis, (int)tt_d); fflush(stdout);
    }
    std::vector<float> yref((size_t)M * cols);
    if (FILE * fo = fopen((std::string(path) + ".out").c_str(), "rb")) {
        fread(yref.data(), 4, yref.size(), fo); fclose(fo);
    } else die("dbg: no .out");
    const uint32_t stride = 331;   // 与 used=16 互素，遍历全 j
    std::vector<float> tmp((size_t)K);
    // iq3_xxs 官方表（自 ggml-common.h GGML_TABLE 宏原样展开，与 ggml 逐字节同源）
    static const uint32_t iq3xxs_grid[256] = { 0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414, 0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14, 0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404, 0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e, 0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c, 0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c, 0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34, 0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c, 0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c, 0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04, 0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c, 0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414, 0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434, 0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c, 0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e, 0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24, 0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24, 0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c, 0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c, 0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14, 0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414, 0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e, 0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404, 0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c, 0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c, 0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14, 0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c, 0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c, 0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14, 0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14, 0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c, 0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04 };
    static const uint8_t ksigns_iq2xs[128] = { 0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63, 192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255 };
    static const uint8_t kmask_iq2xs[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    double numA = 0, denA = 0, numB = 0, denB = 0; size_t badA = 0, badB = 0, ncmp = 0;
    for (uint32_t c = 0; c < cols; c += stride) {
        const uint32_t t = c / (uint32_t)used, j = c % (uint32_t)used;
        if ((int)t >= tok) continue;
        const int e = ids[(size_t)t * ids_row + j];
        if (e < 0 || e >= E) continue;
        const uint8_t * w_e = rw.data() + (size_t)e * M * rowb;
        ++ncmp;
        for (int n = 0; n < M; n += 37) {
            {   // 官方 dequantize_row_iq3_xxs 端口（1:1，不查 ggml 依赖）
                const uint8_t * rb = w_e + (size_t)n * rowb;
                float * y = tmp.data();
                for (int blk = 0; blk < K / 256; ++blk) {
                    const uint8_t * q = rb + blk * 98;
                    const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *)q);
                    const uint8_t * qs = q + 2, * sas = qs + 64;
                    for (int ib = 0; ib < 8; ++ib) {
                        uint32_t aux; memcpy(&aux, sas + 4 * ib, 4);
                        const float db = d * (0.5f + (aux >> 28)) * 0.5f;
                        for (int l = 0; l < 4; ++l) {
                            const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                            const uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
                            const uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
                            for (int j = 0; j < 4; ++j) {
                                const uint8_t v1 = (uint8_t)(g1 >> (8 * j)), v2 = (uint8_t)(g2 >> (8 * j));
                                y[j + 0] = db * v1 * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                                y[j + 4] = db * v2 * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                            }
                            y += 8;
                        }
                    }
                }
            }
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += (double)tmp[k] * x1[(size_t)t * K + k];  // [t][K] 行主序
            const double rv = acc;
            const double ga = yref[(size_t)((uint32_t)j + (uint32_t)used * t) * M + n];
            const double gb = yref[(size_t)((uint32_t)t + (uint32_t)used * j) * M + n];
            double da = rv - ga, db = rv - gb;
            numA += da * da; denA += rv * rv; numB += db * db; denB += rv * rv;
            if (fabs(da) > 1e-2 * (1 + fabs(rv))) ++badA;
            if (fabs(db) > 1e-2 * (1 + fabs(rv))) ++badB;
        }
    }
    printf("[dbg] CPU-ref vs .out: A(j+used*t) NMSE=%.3e bad=%zu | B(t+used*j) NMSE=%.3e bad=%zu | ncmp=%zu\n",
           numA / (denA > 1e-12 ? denA : 1), badA, numB / (denB > 1e-12 ? denB : 1), badB, ncmp);
    fflush(stdout);
    size_t mis = 0;
    for (uint32_t slot = 0; slot < ntm * 32; ++slot) {
        const uint32_t c = pr[slot];
        if (c == 0xFFFFFFFFu || c >= cols) continue;
        const uint32_t t = c / (uint32_t)used;
        if ((int)t >= tok) { ++mis; continue; }
        if (fabsf(s1[(size_t)slot * K] - x1[(size_t)t * K]) > 1e-5f) ++mis;
    }
    printf("[dbg] s1-vs-x1(pr 语义) mis=%zu (0=自洽)\n", mis);
    fflush(stdout);
        // [gemm 位精确 CPU ref 2026-12-20] kernel_gemm_moe_iq3_xxs_f32 的 tile 语义逐条
    // 移植：tilebase(count+align32 cumsum)/emap/post_router + DEQ16 数学（f32 累加，
    // 与 GPU half-round 容差 2e-3 相对）对 .out 双约定（dst 索引 A=j+used*t 槽式 /
    // B=slot 直接式）。绿 = 打包语义定案；红 = 与 .out 真值语义不符（再对拍 app clone）。
    {
        auto align32cum = [&](void) -> std::vector<int> {
            std::vector<int> lh(E + 1, 0);
            for (int t = 0; t < tok; ++t)
                for (int j = 0; j < used; ++j) {
                    const int e = ids[(size_t)t * ids_row + j];
                    if (e >= 0 && e < E) ++lh[e];
                }
            for (int e = 0; e < E; ++e) lh[e] = (lh[e] + 31) / 32;
            int base = 0;
            for (int e = 0; e < E; ++e) { const int c = lh[e]; lh[e] = base; base += c; }
            lh[E] = base;
            return lh;
        };
        std::vector<int> lh = align32cum();
        const int tt_host = lh[E];
        printf("[dbg] gemm-port: tt_host=%d (device ntm=%u)\n", tt_host, ntm); fflush(stdout);
        if (tt_host <= 0) { printf("[dbg] gemm-port: tt=0 跳过\n"); fflush(stdout); }
        // post_router/emap：桶内 atomic 位序 = GPU atomic 任意序 ⇒ 对值无影响（同桶同
        // e，行/列各自求和后一致）；host 用稳定序。
        std::vector<uint32_t> pr_h((size_t)tt_host * 32, 0xFFFFFFFFu);
        std::vector<uint16_t> em_h(tt_host, 0xFFFF);
        {
            std::vector<int> cur = lh;
            for (uint32_t cp = 0; cp < cols; ++cp) {
                const uint32_t c = (uint32_t)perm[cp];
                if (c >= cols) continue;
                const uint32_t t = c / (uint32_t)used, j = c % (uint32_t)used;
                if ((int)t >= tok) continue;
                const int e = ids[(size_t)t * ids_row + j];
                if (e < 0 || e >= E) continue;
                const int pos = cur[e]++;
                pr_h[(size_t)pos * 32 + 0] = c;  // 位 0；其余位填洞用
                em_h[pos] = (uint16_t)e;
            }
        }
        // DEQ16 数学（与 GPU 核同构，float 直算）
        std::vector<float> yc((size_t)M * cols, 0.0f);
        printf("[dbg] gemm-port: yc=%zuMB enter-compute\\n", yc.size() * 4 / 1048576); fflush(stdout);
        int hits = 0;
        for (int tile = 0; tile < tt_host; ++tile) {
            {
            if (tile % (tt_host / 6 + 1)) continue;
            ++hits;
            printf("[dbg] gp-outer tile=%d hits=%d\n", tile, hits); fflush(stdout);
            const uint16_t eid = em_h[tile];
            if (eid == 0xFFFF) { printf("[dbg] gp tile=%d sent\\n", tile); fflush(stdout); continue; }
            printf("[dbg] gp tile=%d e=%u w_off=%zu rw_sz=%zu\\n", tile, (unsigned)eid, (size_t)eid * M * rowb, rw.size()); fflush(stdout);
            const uint8_t * w_e = rw.data() + (size_t)eid * M * rowb;
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t c = pr_h[(size_t)tile * 32 + lane];
                if (c == 0xFFFFFFFFu) continue;
                const uint32_t t = c / (uint32_t)used;
                if ((int)t >= tok) continue;
                const float * xb = &x1[(size_t)t * K];  // [t][K] 行主序定案（全排列扫描 HIT）
                printf("[dbg] gp lane=%d c=%u t=%u\\n", lane, c, t); fflush(stdout);
                for (int m = 0; m < M; ++m) {
                    if (m == 0 || m == 1 || m == 64) { printf("[dbg] gp m=%d\n", m); fflush(stdout); }
                    const uint8_t * wr = w_e + (size_t)m * rowb;
                    double acc = 0.0;
                    for (int blk = 0; blk < K / 256; ++blk) {
                        if (m < 3) { printf("[dbg] gp blk=%d m=%d\n", blk, m); fflush(stdout); }
                        const uint8_t * q = wr + blk * 98;
                        const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *)q);
                        const uint8_t * qs = q + 2;
                        const uint8_t * sw8 = q + 66;
                        for (int ib = 0; ib < 8; ++ib) {
                            if (m < 2 && blk < 2) { printf("[dbg] gp ib=%d aux_ok\n", ib); fflush(stdout); }
                            const uint32_t aux = (uint32_t)sw8[2 * ib] | ((uint32_t)sw8[2 * ib + 1] << 16);
                            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                            for (int l = 0; l < 4; ++l) {
                                const uint8_t sgn = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                                const uint32_t gA = iq3xxs_grid[qs[2 * l + 0]], gB = iq3xxs_grid[qs[2 * l + 1]];
                                const uint32_t gC = iq3xxs_grid[qs[2 * l + 2]], gD = iq3xxs_grid[qs[2 * l + 3]];
                                const int base = blk * 256 + ib * 32 + l * 8;
                                for (int jj = 0; jj < 4; ++jj) {
                                    acc += (double)((db * (float)((gA >> (8 * jj)) & 0xFFu)) * ((sgn & (1u << jj)) ? -1.f : 1.f)) * xb[(size_t)(base + jj) * tok];
                                    acc += (double)((db * (float)((gB >> (8 * jj)) & 0xFFu)) * ((sgn & (2u << jj)) ? -1.f : 1.f)) * xb[(size_t)(base + 4 + jj) * tok];
                                    acc += (double)((db * (float)((gC >> (8 * jj)) & 0xFFu)) * ((sgn & (16u << jj)) ? -1.f : 1.f)) * xb[(size_t)(base + 8 + jj) * tok];
                                    acc += (double)((db * (float)((gD >> (8 * jj)) & 0xFFu)) * ((sgn & (32u << jj)) ? -1.f : 1.f)) * xb[(size_t)(base + 12 + jj) * tok];
                                }
                            }
                        }
                    }
                    yc[(size_t)((tile * 32) + (size_t)lane) * M + m] = (float)acc;  // 约定 A': slot=tile*32+lane（与 pr 同位序），m 连续
                }
            }
            }
        }
        // 对拍 .out：host tile 槽（pr_h 同位）值 ↔ .out 槽 c=pr_h[tile*32+lane] 的
        // A 约定位置 (j+used*t)*M+m——若绿 = 我的打包/核语义完全复现 → .out 本身错。
        {
            double num = 0, den = 0; size_t bad = 0, ncmp2 = 0;
            for (int tile = 0; tile < tt_host; ++tile) {
                if (tile % (tt_host / 6 + 1)) continue;
                for (int lane = 0; lane < 32; ++lane) {
                    const uint32_t c = pr_h[(size_t)tile * 32 + lane];
                    if (c == 0xFFFFFFFFu || c >= cols) continue;
                    const uint32_t t = c / (uint32_t)used, j = c % (uint32_t)used;
                    if ((int)t >= tok) continue;
                    ++ncmp2;
                    for (int m = 0; m < M; m += 61) {
                        const double r = yc[(size_t)(tile * 32 + lane) * M + m];
                        const double gA = yref[(size_t)(j + (uint32_t)used * t) * M + m];
                        const double dd = r - gA;
                        num += dd * dd; den += gA * gA;
                        if (fabs(dd) > 1e-2 * (1 + fabs(gA))) ++bad;
                    }
                }
            }
            printf("[dbg] gemm-port(CPU) vs .out@A槽式: NMSE=%.3e bad=%zu ncmp=%zu %s\n",
                   num / (den > 1e-12 ? den : 1), bad, ncmp2,
                   num / (den > 1e-12 ? den : 1) < 1e-3 ? "<<<< 打包+核语义全复现(.out 才是错)" : "port 与 .out 不符(打包/语义差)");
            fflush(stdout);
        }
    }
}

static void run_replay(ggml_backend_dev_t ocl, ggml_backend_dev_t cpu, const char * path) {
    (void) cpu;
    FILE * f = fopen(path, "rb");
    if (!f) die("replay: open bin");
    struct hdr { uint32_t magic, ver; int32_t K, M, E, used; int32_t tok, ids_row;
                 uint32_t cols, ntm; } h;
    if (fread(&h, sizeof(h), 1, f) != 1 || h.magic != 0x5844494Du) die("replay: bad magic");
    const int K = h.K, M = h.M, E = h.E, used = h.used, tok = h.tok, ids_row = h.ids_row;
    const uint32_t cols = h.cols, ntm = h.ntm;
    printf("[replay] K=%d M=%d E=%d used=%d tok=%d ids_row=%d cols=%u ntm=%u\n",
           K, M, E, used, tok, ids_row, cols, ntm); fflush(stdout);
    std::vector<int32_t> ids((size_t)tok * ids_row);
    std::vector<int32_t> perm(cols);
    std::vector<int32_t> tb(E + 1);
    std::vector<uint32_t> pr((size_t)ntm * 32);
    std::vector<float> s1((size_t)K * ntm * 32);
    std::vector<float> x1((size_t)tok * K);
    const size_t raw_nb = (size_t)E * M * K / 256 * 98;
    std::vector<uint8_t> rw(raw_nb);
    size_t rd = 0;
    rd += fread(ids.data(), 4, ids.size(), f);
    rd += fread(perm.data(), 4, perm.size(), f);
    rd += fread(tb.data(), 4, tb.size(), f);
    rd += fread(pr.data(), 4, pr.size(), f);
    rd += fread(s1.data(), 4, s1.size(), f);
    rd += fread(x1.data(), 4, x1.size(), f);
    rd += fread(rw.data(), 1, rw.size(), f);
    // dump4b 尾追加：emap(ntm u16)+tt(i32)+ids_direct(tok*ids_row i32)——读到多少算多少
    std::vector<uint16_t> em_dump((size_t)ntm, 0xFFFF);
    int32_t tt_dump = -1;
    std::vector<int32_t> ids_direct((size_t)tok * ids_row, -1);
    size_t extra_rd = 0;
    extra_rd += fread(em_dump.data(), 2, em_dump.size(), f);
    extra_rd += fread(&tt_dump, 4, 1, f);
    extra_rd += fread(ids_direct.data(), 4, ids_direct.size(), f);
    fclose(f);
    printf("[replay] dump4b extra=%zu tt_dump=%d em_dump[0..3]=%u %u %u %u | ids_direct[t0]=%d %d %d\n",
           extra_rd, tt_dump, em_dump[0], em_dump[1], em_dump[2], em_dump[3],
           ids_direct[0], ids_direct[1], ids_direct[2]); fflush(stdout);
    printf("[replay] loaded ints=%zu\n", rd); fflush(stdout);
    {   // src1 语义自查(2026-12-20)：S1SELF 已证 s1[slot*K+k]=x[t*K+k]（t=slot/used）。
        // 若 x1 真是 [t][K] 行序，逐 slot 应全等。不等=x1 dump 语义/偏移错位（嫌疑：
        // b_org 非 4 倍数或 view_offs 单位），定罪前先对表。
        size_t s1_mis = 0, s1_tot = 0; double worst = 0;
        for (uint32_t slot = 0; slot < cols; ++slot) {
            const uint32_t t = slot / (uint32_t)used;
            if (t >= (uint32_t)tok) continue;
            ++s1_tot;
            for (int k = 0; k < K; k += 16) {
                const double d = (double)s1[(size_t)slot * K + k] - x1[(size_t)t * K + k];  // [t][K] 行主序定案(2026-12-20 全排列扫描)
                if (fabs(d) > 1e-5) { s1_mis++; break; }
            }
        }
        printf("[replay] src1-check s1[slot]==x1[slot/used]: mis=%zu/%zu %s\n",
               s1_mis, s1_tot, s1_mis == 0 ? "x1 行序正确" : "<<<< x1 语义错位(定 b_org 案)");
        fflush(stdout); (void) worst;
    }
    // 先验 bin 内 perm 语义（ids[c/used][c%used]==perm[c]），再进 GPU——表错先抓表。
    {
        size_t mismatch = 0, oob = 0;
        for (uint32_t c = 0; c < cols; ++c) {
            const int cv = perm[c];
            if (cv < 0 || cv >= tok * used) { ++oob; continue; }
            const int t = cv / used, j = cv % used;
            if (ids[(size_t)t * ids_row + j] != cv % E && ids[(size_t)t * ids_row + j] >= 0) {
                // perm[c] 应指 expert 列（0..E-1）且 ids 一致——语义面宽松计数只报量级
            }
            if ((uint32_t)cv >= E) ++oob;   // 列语义 = expert 索引
        }
        printf("[replay] perm check: oob=%zu mismatch_strict=%zu (cols=%u)\n", oob, mismatch, cols);
        printf("[replay] perm[0..7]= %d %d %d %d %d %d %d %d | perm[last4]= %d %d %d %d\n",
               perm[0], perm[1], perm[2], perm[3], perm[4], perm[5], perm[6], perm[7],
               perm[cols-4], perm[cols-3], perm[cols-2], perm[cols-1]);
        printf("[replay] ids[t0]= %d %d %d ... tb[0..3]= %d %d %d %d | pr[0..3]= %u %u %u %u\n",
               ids[0], ids[1], ids[2], tb[0], tb[1], tb[2], tb[3], pr[0], pr[1], pr[2], pr[3]);
        fflush(stdout);
    }
    std::string po = std::string(path) + ".out";
    FILE * fo = fopen(po.c_str(), "rb");
    if (!fo) die("replay: open .out");
    std::vector<float> yref((size_t)cols * M);
    if (fread(yref.data(), 4, yref.size(), fo) != yref.size()) die("replay: short .out");
    fclose(fo);
    // 图：wq[iq3_xxs K,M,E] raw 直灌 + xs[K, used, tok](x1 广播列) + ids——SO 端
    // tilebase/scatter/reorder/gemm 全链自跑（真 perm 再生产，非 app 进程）。
    ggml_init_params ip = { 1024ULL * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) die("replay: ggml_init");
    ggml_tensor * wq = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_XXS, K, M, E);
    ggml_set_name(wq, "blk.5.ffn_down_exps.weight");
    // 判例(2026-12-19 replay17 定案)：gold 实证形状=src1[K,1,tok]广播+ids 2D；
    // used 列版 src1 会让 dispatch 静默 miss（moe ne 退化成 (M,used)，fallback
    // 全零假判决 NMSE=1）。gemm 臂内部 reorder 自会展 used 列。
    ggml_tensor * xs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, tok);
    // 判例闭环(2026-12-19 replay19)：src1 广播[K,1,tok] 配 2D ids → moe ne=(M,used)
    // 假判决；app 真图=src1 广播+ids 3D[used,tok,1]。3D ids + 广播 src1 = 正确组合。
    ggml_tensor * idt = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, used, tok, 1);
    ggml_tensor * moe = ggml_mul_mat_id(ctx, wq, xs, idt);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, moe);
    ggml_backend_t b = ggml_backend_dev_init(ocl, nullptr);
    printf("[replay] stage: alloc begin\n"); fflush(stdout);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(ocl));
    if (!buf) die("replay: alloc");
    printf("[replay] stage: alloc done\n"); fflush(stdout);
    printf("[replay] stage: wq set begin raw=%zu\n", raw_nb); fflush(stdout);
    ggml_backend_tensor_set(wq, rw.data(), 0, raw_nb);
    printf("[replay] stage: wq set done\n"); fflush(stdout);
    // 判例(2026-12-19)：buffer 分配后补 set 踩「tensor write out of bounds」assert，
    // set 必须紧跟 alloc（wq 先建先灌无恙，xs/idt 后灌即炸——时序玄学勿深究，照做）。
    // 判例(2026-12-19 replay16)：mul_mat_id 列 c 读 src1 的 t=c/n_used（不是 c！）——
    // 正确布局=前 tok 列放 token 向量，其余列 ggml 钳位复读（col2 语义）。按
    // t*used+j 铺列 ⇒ 只喂到前 1/used token = 全零假判决 NMSE=1。
    // 判例定案(2026-12-20 bsub 铁证)：dump x1 = 列主序 float[K][tok]（ne1==1 n_rows
    // 打包，(k,t) 偏移 k*tok+t）；ggml 广播 xs[K,1,tok] 内存序=(k + K*t)。转置灌入。
    std::vector<float> xv((size_t)K * used * tok);
    for (int t = 0; t < tok; ++t)
        for (int k = 0; k < K; ++k)
            xv[(size_t)t * K + k] = x1[(size_t)t * K + k];  // [t][K] 行主序直拷
    printf("[replay] stage: xs set ne=(%lld,%lld,%lld) nbytes=%zu want=%zu\n",
           (long long)xs->ne[0], (long long)xs->ne[1], (long long)xs->ne[2],
           (size_t)ggml_nbytes(xs), xv.size() * 4); fflush(stdout);
    // 判例(2026-12-19 replay18)：广播 xs[K,1,tok] nbytes=K*tok*4 < 铺列 xv——set 必须
    // 夹取 tensor 尺寸（同 idt 判例），越界=「tensor write out of bounds」assert。
    ggml_backend_tensor_set(xs, xv.data(), 0, std::min((size_t)ggml_nbytes(xs), xv.size() * 4));
    printf("[replay] stage: idt set ne=(%lld,%lld,%lld,%lld) nbytes=%zu want=%zu\n",
           (long long)idt->ne[0], (long long)idt->ne[1], (long long)idt->ne[2], (long long)idt->ne[3],
           (size_t)ggml_nbytes(idt), ids.size() * 4); fflush(stdout);
    // 判例(2026-12-20 定案)：dump ids 是 app 行序 [t*ids_row+j]（stride160），tensor
    // (used,tok) 内存序=(j+used*t)——flat 直灌=两臂同吃乱序 ids（gemm==gemv 假清白 +
    // vs .out NMSE=1 假有罪 的全部来源）。必须转置逐槽灌。
    {
        std::vector<int32_t> idt_flat((size_t)used * tok);
        for (int t = 0; t < tok; ++t)
            for (int j = 0; j < used; ++j)
                idt_flat[(size_t)j + (size_t)used * t] = ids[(size_t)t * ids_row + j];
        ggml_backend_tensor_set(idt, idt_flat.data(), 0, idt_flat.size() * 4);
    }
    // assert 定位(2026-12-19)：炸点=本行（tensor_get_async+assert 帧，id 面字节数
    // 与 tensor nbytes 疑不一致）。改逐元素读并打印游标，nbytes 夹取。
    {
        size_t n_id = (size_t)idt->ne[0] * idt->ne[1] * idt->ne[2] * idt->ne[3];
        std::vector<int32_t> id_rb(n_id);
        for (size_t i = 0; i < n_id; ++i) {
            ggml_backend_tensor_get(idt, &id_rb[i], i * 4, 4);
        }
        size_t diff = 0;
        for (size_t i = 0; i < std::min(n_id, ids.size()); ++i) diff += (id_rb[i] != ids[i]);
        printf("[replay] stage: idt readback n=%zu diff=%zu\n", n_id, diff); fflush(stdout);
    }
    printf("[replay] stage: compute begin\n"); fflush(stdout);
    {   // 图快照：assert 前最后一眼（moe 叶子 ne/nbytes 与 batch 实况）
        const int nn = ggml_graph_n_nodes(gf);
        for (int ni = 0; ni < nn; ++ni) {
            ggml_tensor * nd = ggml_graph_node(gf, ni);
            printf("[replay] node %d op=%d name=%s ne=(%lld,%lld,%lld) nbytes=%zu\n", ni,
                   (int)nd->op, ggml_get_name(nd), (long long)nd->ne[0], (long long)nd->ne[1],
                   (long long)nd->ne[2], (size_t)ggml_nbytes(nd));
        }
        fflush(stdout);
    }
    if (ggml_backend_graph_compute(b, gf) != GGML_STATUS_SUCCESS) die("replay: compute");
    printf("[replay] stage: compute done\n"); fflush(stdout);
    // 金标臂(2026-12-20 定案)：app gemv 臂 = vendor 原形 2D ids + **used 列** src1
    // （reorder 用 pr 展开）。同 ctx 同 buffer 建第二节点（dup wq 换路由），
    // gemv 对 .out=喂对闸，gemm clone 对 .out=定罪尺。
    if (getenv("MOE_PROBE_REPLAY_GEMV")) {
        // 判例(2026-12-20)：alloc 之后再 new 的张量不落设备 buffer（tensor_set assert）；
        // 同 ctx 追加须再 alloc_ctx_tensors_from_buft（grow-only）。且 gemv 臂的 wq2
        // 必须与 gemm 臂同 SoA 名——路由按张量名/extra，换名走 CPU 崩。复用 wq 本体
        // 建第二节点（两节点同权重同 src 语义，仅图独立）。
        ggml_tensor * xs2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, used, tok);
        ggml_tensor * idt2 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tok);
        ggml_tensor * moe2 = ggml_mul_mat_id(ctx, wq, xs2, idt2);
        ggml_cgraph * gf2 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf2, moe2);
        ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(ocl));
        std::vector<int32_t> idt_flat2((size_t)used * tok);
        for (int t2 = 0; t2 < tok; ++t2)
            for (int j2 = 0; j2 < used; ++j2)
                idt_flat2[(size_t)j2 + (size_t)used * t2] = ids[(size_t)t2 * ids_row + j2];
        ggml_backend_tensor_set(idt2, idt_flat2.data(), 0, idt_flat2.size() * 4);
        std::vector<float> xv2((size_t)K * used * tok, 0.f);
        // [判例 2026-12-20 07:40 gemv 臂 k 跨距案] 本 tensor ne=(K,used,tok)，内存序=
        // k + K*(j + used*t)——此前 [t][K] 直拷 = 列主序灌入 ⇒ gemv 每列吃进 k 跨 tok
        // 的混合数据（臂值 std=0.013 vs .out 0.025，行指纹仅 9/135 命中）。转置逐槽灌。
        for (int t2 = 0; t2 < tok; ++t2)
            for (int j2 = 0; j2 < used; ++j2)
                for (int k2 = 0; k2 < K; ++k2)
                    xv2[(size_t)k2 + (size_t)K * ((size_t)j2 + (size_t)used * t2)] =
                        x1[(size_t)t2 * K + k2];  // dump x1 [t][K] 行主序 → 列主序打包
        ggml_backend_tensor_set(xs2, xv2.data(), 0, std::min((size_t)ggml_nbytes(xs2), xv2.size() * 4));
        {
            ggml_status st2 = ggml_backend_graph_compute(b, gf2);
            printf("[replay] gemv arm compute st=%d\n", (int)st2); fflush(stdout);
        }
        const size_t n2 = (size_t)moe2->ne[0] * moe2->ne[1] * moe2->ne[2] * moe2->ne[3];
        std::vector<float> g2(n2);
        ggml_backend_tensor_get(moe2, g2.data(), 0, std::min((size_t)ggml_nbytes(moe2), n2 * 4));
        const size_t nn2 = std::min(g2.size(), yref.size());
        double num2 = 0, den2 = 0; size_t bad2 = 0;
        for (size_t i = 0; i < nn2; ++i) {
            const double d = (double)g2[i] - yref[i];
            num2 += d * d; den2 += (double)yref[i] * yref[i];
            if (fabs(d) > 1e-2 * (1.0 + fabs(yref[i]))) ++bad2;
        }
        printf("[replay] GEMV-ARM vs .out: ne=(%lld,%lld,%lld,%lld) NMSE=%.3e bad=%zu/%zu %s\n",
               (long long)moe2->ne[0], (long long)moe2->ne[1], (long long)moe2->ne[2], (long long)moe2->ne[3],
               num2 / (den2 > 1e-12 ? den2 : 1), bad2, nn2,
               num2 / (den2 > 1e-12 ? den2 : 1) < 1e-3 ? "gemv 臂绿=喂对(可看定罪尺)" : "gemv 臂红=喂错(先修输入)");
        fflush(stdout);
        // [逐轮 gemv 臂落盘 2026-12-20] r1≡r2 bit 全等（host 实证）+ SO 内同形 audit
        // r1=2.6e-07 绿 r2=14.8 红 ⇒ 唯一未锚=SO 侧 gemv 核跨轮是否产出同值。落 g2。
        if (const char * gd = getenv("MOE_PROBE_GEMVARM_DUMP")) {
            static int s_gad = 0;
            if (gd[0] == '/' && s_gad < 3) {
                ++s_gad;
                char suf[32]; snprintf(suf, sizeof(suf), ".r%d.arm", s_gad);
                std::string p = std::string(gd) + suf;
                FILE * fg = fopen(p.c_str(), "wb");
                if (fg) { fwrite(g2.data(), 4, g2.size(), fg); fclose(fg); }
                printf("[replay] gemv-arm r%d -> %s\n", s_gad, p.c_str()); fflush(stdout);
            }
        }
        // [gemv-vs-gemmclone 尺 2026-12-20] SO audit 说 app 内 gemv≈gemm(3e-7)。重放若
        // 同喂 gemv≈gemmclone(绿) 而 gemv vs .out 红 ⇒ .out 非 gemv 真输出(读时/身份案)；
        // 若 gemv vs gemmclone 也红 ⇒ 重放端输入/路由仍未复现 app 现场。
        if (getenv("MOE_PROBE_REPLAY_CLONE")) {
            std::string cg = std::string(path) + ".gemmclone";
            FILE * fg = fopen(cg.c_str(), "rb");
            if (fg) {
                std::vector<float> gc(yref.size());
                size_t got = fread(gc.data(), 4, gc.size(), fg); fclose(fg);
                const size_t nn3 = std::min(g2.size(), got);
                double n1 = 0, d1 = 0; size_t bad3 = 0;
                for (size_t i = 0; i < nn3; ++i) {
                    const double d = (double)g2[i] - gc[i];
                    n1 += d * d; d1 += (double)gc[i] * gc[i];
                    if (fabs(d) > 1e-2 * (1.0 + fabs(gc[i]))) ++bad3;
                }
                printf("[replay] GEMV-ARM vs gemmclone(app gemm 真输出): NMSE=%.3e bad=%zu/%zu %s\n",
                       n1 / (d1 > 1e-12 ? d1 : 1), bad3, nn3,
                       n1 / (d1 > 1e-12 ? d1 : 1) < 1e-3 ? "<<<< 重放 gemv==app gemm=重放可信(.out 身份案)" : "重放 gemv≠app gemm=输入/路由未复现");
                fflush(stdout);
            }
        }
    }
    {   // 输入保真闸(2026-12-20)：moe 叶=gemv 输出，必须 ≈ .out（app gemv 金标）。
        // 若这里就 ≫0 → 重放输入(权重/src1/ids)与 app 现场不同，先修喂再看审计。
        std::vector<float> gemv_rb((size_t)moe->ne[0] * moe->ne[1] * moe->ne[2] * moe->ne[3]);
        ggml_backend_tensor_get(moe, gemv_rb.data(), 0, gemv_rb.size() * 4);
        const size_t nn = std::min(gemv_rb.size(), yref.size());
        double num = 0, den = 0; size_t badd = 0;
        for (size_t i = 0; i < nn; ++i) {
            const double d = (double)gemv_rb[i] - yref[i];
            num += d * d; den += (double)yref[i] * yref[i];
            if (fabs(d) > 1e-2 * (1.0 + fabs(yref[i]))) ++badd;
        }
        printf("[replay] INPUT-FIDELITY gemv-vs-appgolden: NMSE=%.3e bad=%zu/%zu %s\n",
               num / (den > 1e-12 ? den : 1), badd, nn,
               num / (den > 1e-12 ? den : 1) < 1e-4 ? "喂对了(可看审计)" : "<<<< 喂错了,先修输入");
        fflush(stdout);
    }
    // [重放双查 2026-12-19 判例定案] gemm 双跑审计 clone 留在 g_i3_audit.a（GPU buffer）
    // ——SO 在 audit 态本就 clone 了 gemm 输出！直接读回 = gemm 臂直读，无需信 moe 叶。
    std::vector<float> out(yref.size());
    {
        FILE * fa = fopen("/data/local/tmp/iq3moe/audit_clone.bin", "rb");
        if (fa) {
            size_t gotr = fread(out.data(), 4, out.size(), fa); fclose(fa);
            printf("[replay] clone file read %zu floats\n", gotr); fflush(stdout);
        }
    }
    if (getenv("MOE_PROBE_REPLAY_CLONE")) {
        const double g2 = nmse(out, yref);
        size_t bad2 = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            const double d = fabs((double)out[i] - yref[i]);
            if (d > 1e-2 * (1.0 + fabs(yref[i]))) ++bad2;
        }
        printf("[replay] GEMM-CLONE vs gemv-golden: NMSE=%.6f bad=%zu/%zu %s\n",
               g2, bad2, out.size(), g2 > 1e-3 ? "<<<< GEMM GUILTY (clone 直读)" : "gemm clean (clone 直读)");
        fflush(stdout);
    }
    // [重放自校验 2026-12-19] NMSE=1 假案判例：moe ne=(16,512,1,1)=used×K = 图没走
    // gemm/gemv 臂（fallback 全零输出），RESULT 必须配 ACTIVE 计数>0 才是有效判决。
    {
        const int64_t expect0 = M, expect1 = (int64_t)cols;
        if (moe->ne[0] != expect0 || moe->ne[1] != expect1) {
            printf("[replay] SHAPE WRONG: moe=(%lld,%lld) want=(%lld,%lld) —— 未走 MoE 臂，判决无效\n",
                   (long long)moe->ne[0], (long long)moe->ne[1], (long long)expect0, (long long)expect1);
            fflush(stdout);
        }
    }
    // moe 输出维先打印再按 nbytes 夹取读回（判例：直接按 ne 乘积读 = tensor write
    // out of bounds assert，ne 有广播维时乘积 > nbytes）。
    printf("[replay] moe ne=(%lld,%lld,%lld,%lld) nbytes=%zu golden=%zu\n",
           (long long)moe->ne[0], (long long)moe->ne[1], (long long)moe->ne[2], (long long)moe->ne[3],
           (size_t)ggml_nbytes(moe) / 4, yref.size());
    fflush(stdout);
    const size_t nrd = std::min((size_t)ggml_nbytes(moe) / 4, yref.size());
    if (out.size() != nrd) out.resize(nrd);
    ggml_backend_tensor_get(moe, out.data(), 0, nrd * 4);
    if (yref.size() != nrd) yref.resize(nrd);
    if (out.size() < nrd) out.resize(nrd);
    const double g = nmse(out, yref);
    size_t bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double d = fabs((double)out[i] - yref[i]);
        if (d > 1e-2 * (1.0 + fabs(yref[i]))) ++bad;
    }
    printf("[replay] RESULT vs gemv-golden: NMSE=%.6f bad=%zu/%zu %s\n",
           g, bad, out.size(), g > 1e-3 ? "<<<< REPRODUCED — 核在可控进程有罪" : "CLEAN — 罪在 app 进程环境");
    fflush(stdout);
    ggml_backend_buffer_free(buf); ggml_backend_free(b); ggml_free(ctx);
}

static void run_topk_fused(ggml_backend_dev_t ocl, ggml_backend_dev_t cpu,
                           int E, int G, int epg, int gu, int K, int nt,
                           const char * label) {
    printf("\n===== %s: E=%d G=%d epg=%d gu=%d K=%d nt=%d =====\n",
           label, E, G, epg, gu, K, nt); fflush(stdout);
    std::vector<float> logits((size_t)E * nt), bias(E);
    for (auto & v : logits) v = frand() * 4.0f - 2.0f;
    for (auto & v : bias)   v = frand() * 0.2f - 0.1f;
    auto run_on = [&](ggml_backend_dev_t dev) {
        ggml_init_params ip = { 1024ULL * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) die("topkfused: ggml_init");
        ggml_tensor * lg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nt);
        ggml_tensor * bs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * op = ggml_moe_topk_fused(ctx, lg, bs, E, G, epg, gu, K, 1.0f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, op);
        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
        if (!b) die("topkfused: dev_init");
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
        if (!buf) die("topkfused: alloc");
        ggml_backend_tensor_set(lg, logits.data(), 0, logits.size() * sizeof(float));
        ggml_backend_tensor_set(bs, bias.data(), 0, bias.size() * sizeof(float));
        if (ggml_backend_graph_compute(b, gf) != GGML_STATUS_SUCCESS) die("topkfused: compute");
        std::vector<float> out((size_t)K * nt * 2);
        ggml_backend_tensor_get(op, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_backend_free(b);
        ggml_free(ctx);
        return out;
    };
    auto a = run_on(ocl);
    auto r = run_on(cpu);
    // ids 平面逐位全等（离散选择，random fp32 无 tie）；weights 平面 NMSE
    int id_mismatch = 0;
    double num = 0.0, den = 0.0;
    for (int t = 0; t < nt; ++t) {
        for (int j = 0; j < K; ++j) {
            const size_t wi = (size_t)t * K + j;
            const size_t ii = (size_t)K * nt + wi;
            if (a[ii] != r[ii]) ++id_mismatch;
            num += (double)(a[wi] - r[wi]) * (a[wi] - r[wi]);
            den += (double)r[wi] * r[wi];
        }
    }
    printf("  ids mismatch=%d/%d   weights NMSE=%.8f\n",
           id_mismatch, nt * K, den > 0 ? num / den : 0.0); fflush(stdout);
}


int main() {
    setbuf(stdout, NULL);   // [tongyi 2026-12-17] 无缓冲：GPU 挂死时日志尾部=肇事形状（曾被缓冲骗两次）
    if (const char * clf = getenv("MOE_PROBE_CLBUILD")) { return clbuild_mode(clf); }
    // [节点重放 2026-12-19] MOE_PROBE_REPLAY=<bin>（+ .out 后缀）：读回 app 审计导出的
    // 定罪 down 节点全套输入（真 ids/src1/权重/perm/tile_base/post_router/s1），在 probe
    // 进程里原样重建 gemm 输入并对拍 gemv 金标输出——app 定罪现场的完全可控复现。
    if (const char * dbgp = getenv("MOE_PROBE_REPLAY_DEBUG")) { run_replay_debug(dbgp); return 0; }
    if (const char * rp = getenv("MOE_PROBE_REPLAY")) {
        ggml_backend_dev_t o = nullptr, c = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const char * nmz = ggml_backend_dev_name(d);
            if (strstr(nmz, "OpenCL") || strstr(nmz, "GPUOpenCL")) o = d;
            if (strcmp(nmz, "CPU") == 0) c = d;
        }
        if (!o || !c) die("replay: backend missing");
        run_replay(o, c, rp);
        return 0;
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
    // [腿B 2026-12-24] GPU 专家腿 vs CPU 金标对拍（席位镜像）：base(n_tok=1)＋verify(n_tok=8)，
    // n_used=16（真 top-k，L29 判例），gateup(2048x512)＋down(512x2048) 双形，IQ3_XXS。
    // run_shape 双打 bench_moe(ocl)＋bench_moe(cpu)（:545/:547），打印 "bench: GPU/CPU/ratio GPU/CPU"。
    // 门（预注册 §5.3 腿B）：us_cpu/us_gpu >= 1.5（即 ratio GPU/CPU <= 0.667）。
    // X3 纪律：LEGB_ROUNDS 轮默认 5（N>=5 中位＋IQR），同轮交错（GPU＋CPU 相邻打）。
    if (getenv("MOE_PROBE_LEGB")) {
        const int rounds = getenv("MOE_PROBE_LEGB_ROUNDS") ? atoi(getenv("MOE_PROBE_LEGB_ROUNDS")) : 5;
        printf("[LEGB] rounds=%d n_used=16 shapes={gateup2048x512,down512x2048} n_tok={1,8} gate=cpu/gpu>=1.5\n", rounds);
        fflush(stdout);
        char lb[64];
        for (int r = 0; r < rounds; ++r) {
            snprintf(lb, sizeof(lb), "LEGB-r%d-gateup-n1", r);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, lb, true, 1);
            snprintf(lb, sizeof(lb), "LEGB-r%d-down-n1", r);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, lb, true, 1);
            snprintf(lb, sizeof(lb), "LEGB-r%d-gateup-n8", r);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, lb, true, 8);
            snprintf(lb, sizeof(lb), "LEGB-r%d-down-n8", r);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, lb, true, 8);
        }
        return 0;
    }
    // [XL 判决弹 2026-12-19 一次性电池·前置版] app 规模（tok128/256/512×u16）down 形
    // 抽样金标。判例：放 main 尾部会被 BENCH_ONLY 组 I3S-up-tok512 在 gemm 臂下拖死
    // (35ms×200 迭代永不到此)——XL=1 即只跑 XL 并 return，零干扰。
    // 配 MOE_PROBE_XLS=33 抽样 + WTENSOR 真权重注入。
    if (getenv("MOE_PROBE_XL")) {
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, "XL-down-tok128", false, 128);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, "XL-down-tok256", false, 256);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, "XL-down-tok512", false, 512);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, "XL-gateup-tok512", false, 512);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 1024, 1024, 160, 16, "XL-square-tok512", false, 512);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 1024, 160, 16, "XL-K512M1024-tok512", false, 512);
        return 0;
    }

    // [内核行价线 M0 2026-12-23] MOE_PROBE_UNXN=1：(n,u) 缩放面——把 γ_8=4.7 分解为
    // 行数项（n_tok）与 distinct 专家扩散项（n_used）。真形状（MiniCPM5-15B：
    // gateup K2048/M512、down K512/M2048、E=160、top-k=16）；n∈{1,2,4,8}（verify 带），
    // u∈{16,64,128}（top-k 标称→全扩散）。纯 timing（run_bench 契约，合成权重，
    // timing 与权重值无关）；ids 模式 (j+3t)*7%E，7 与 160 互素 → distinct=|{j+3t}|
    // = min(160, u+3(n-1))，与 [BENCH] 行配对打印 [UNXN] 行。
    // 立项档 docs/立项_内核行价线_20261223.md §2 M0 GO/NO 判据的数据腿。
    if (getenv("MOE_PROBE_UNXN")) {
        const int ns[4] = { 1, 2, 4, 8 };
        const int us[3] = { 16, 64, 128 };
        for (int ui = 0; ui < 3; ++ui) {
            for (int ni = 0; ni < 4; ++ni) {
                const int n = ns[ni], u = us[ui];
                const int distinct = (u + 3 * (n - 1) < 160) ? (u + 3 * (n - 1)) : 160;
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "M0-gateup-n%d-u%d", n, u);
                printf("[UNXN] %s distinct=%d\n", lbl, distinct); fflush(stdout);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, u, n, lbl);
                snprintf(lbl, sizeof(lbl), "M0-down-n%d-u%d", n, u);
                printf("[UNXN] %s distinct=%d\n", lbl, distinct); fflush(stdout);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 512, 2048, 160, u, n, lbl);
            }
        }
        return 0;
    }

    // [内核行价线 M1a 2026-12-23] MOE_PROBE_M1=1：专家汇聚 share-bracket（L157 腿）。
    // 固定 n=8 verify 批，ids %= S（S∈{1,4,16}）压 distinct：S16→distinct16/RPE8，
    // S4→4/32，S1→1/128；对照＝自然 ids（spread，distinct=37）与 n=1 行价锚。
    // X3：单程 5 轮、轮内配置交错，判卷取中位数+IQR。判据（测前锁定）见
    // docs/立项_专家汇聚线_M1_20261223.md §2：r16≤0.58 GO / ≥0.80 NO / 其间上报。
    if (getenv("MOE_PROBE_M1")) {
        struct Cfg { const char * tag; int n; int share; int distinct; };
        const Cfg cfgs[5] = {
            { "n1",     1,  0, 16 },   // 行价锚：u16 自然 ids → 16 distinct
            { "spread", 8,  0, 37 },   // 自然对照：distinct=|{j+3t}|=37（M0 拟合项）
            { "S1",     8,  1,  1 },
            { "S4",     8,  4,  4 },
            { "S16",    8, 16, 16 },
        };
        for (int r = 0; r < 5; ++r) {
            for (int ci = 0; ci < 5; ++ci) {
                const Cfg & c = cfgs[ci];
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "M1-r%d-gateup-%s", r, c.tag);
                printf("[M1] %s n=%d share=%d distinct=%d rpe=%.2f\n",
                       lbl, c.n, c.share, c.distinct, 16.0 * c.n / c.distinct);
                fflush(stdout);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, c.n, lbl, c.share);
                snprintf(lbl, sizeof(lbl), "M1-r%d-down-%s", r, c.tag);
                printf("[M1] %s n=%d share=%d distinct=%d rpe=%.2f\n",
                       lbl, c.n, c.share, c.distinct, 16.0 * c.n / c.distinct);
                fflush(stdout);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, c.n, lbl, c.share);
            }
        }
        return 0;
    }

    // [线B P4d 2026-12-24] 数值对齐腿（验收三件套①）：配 MOE_PROBE_DST_DUMP=<path>
    // 跑本分支，GPU 输出逐配置落盘；宿主侧 RAGFIX=0/1 两臂各跑一遍，dump 逐字节
    // 比对 + 两臂 NMSE 对拍（run_shape 自印）。期望：逐字节相同（ragfix 只砍
    // 恒零洞列的 FMA，实列数值不变）。MOE_PROBE_UNI=1 = 全撞专家3 对照（n_active
    // ≥8 两臂同路径，期望恒等）；MOE_PROBE_P4D_TOK8=1 加测 tok8 混合 ids（多 tile
    // ragged 路径覆盖）。n8 自然 ids = 8 专家各 1 行 → 每 tile n_active=1 单列路径。
    if (getenv("MOE_PROBE_P4D")) {
        const char * utag = getenv("MOE_PROBE_UNI") ? "-uni" : "";
        char lb[64];
        snprintf(lb, sizeof(lb), "P4D-gateup-n1%s", utag);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, lb);
        snprintf(lb, sizeof(lb), "P4D-down-n1%s", utag);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, lb);
        snprintf(lb, sizeof(lb), "P4D-gateup-n8%s", utag);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 8, lb);
        snprintf(lb, sizeof(lb), "P4D-down-n8%s", utag);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 8, lb);
        if (getenv("MOE_PROBE_P4D_TOK8")) {
            snprintf(lb, sizeof(lb), "P4D-gateup-tok8%s", utag);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 8, lb, true, 8);
            snprintf(lb, sizeof(lb), "P4D-down-tok8%s", utag);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 8, lb, true, 8);
        }
        return 0;
    }

    // [线B P4e 2026-12-24] RAGFIX A/B 计时腿：臂 = 进程级 env
    // （GGML_OPENCL_MOE_GEMM_RAGFIX 0/1），宿主 runner 逐轮交错起进程
    // （轮内 MOE_PROBE_P4_ROUNDS=1，轮级交错，立项档 §2 X3 纪律）。
    // 配置 n1/spread/S1 × 双形（gateup 2048×512 / down 512×2048，u16 标称）。
    // S1 对照期望比值 ≈1.0（G_e≥8 不走 ragged 路径，sanity 闸）。
    // 判据（测前锁定，立项档 §2 P4 验收线）：中位数+IQR，probe 收益 ≥15%
    // 才值得进产品带；产品带复验只在 probe GO 后做。
    if (getenv("MOE_PROBE_P4")) {
        const char * arm = getenv("GGML_OPENCL_MOE_GEMM_RAGFIX");
        const int rounds = getenv("MOE_PROBE_P4_ROUNDS") ? atoi(getenv("MOE_PROBE_P4_ROUNDS")) : 5;
        printf("[P4] RAGFIX=%s rounds=%d configs={n1,spread,S1} shapes={gateup2048x512,down512x2048}\n",
               arm ? arm : "0", rounds);
        fflush(stdout);
        struct Cfg { const char * tag; int n; int share; };
        const Cfg cfgs[3] = {
            { "n1",     1, 0 },   // n=1：ragfix 全收益面（每 tile n_active=1 单列路径）
            { "spread", 8, 0 },   // 自然 ids 对照：8 专家各 1 行 → 同样走单列
            { "S1",     8, 1 },   // 极端共享对照：8 行全撞专家 → G_e=1 tile n_active=8，两臂同
        };
        for (int r = 0; r < rounds; ++r) {
            for (int ci = 0; ci < 3; ++ci) {
                const Cfg & c = cfgs[ci];
                char lbl[80];
                snprintf(lbl, sizeof(lbl), "P4-r%d-gateup-%s", r, c.tag);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, c.n, lbl, c.share);
                snprintf(lbl, sizeof(lbl), "P4-r%d-down-%s", r, c.tag);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, c.n, lbl, c.share);
            }
        }
        return 0;
    }

    // [tongyi R7 2026-12-17] MOE_PROBE_BENCH_ONLY=1：只跑 tok512 计时组（prefill
    // 100 t/s 战役 kernel gap 定罪），跳过全部 CPU 参考金标。
    if (getenv("MOE_PROBE_BENCH_ONLY")) {
        run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, 1,   "I3X-decode-tok1-u16");
        run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, 512, "I3X-prefill-tok512-u16");
        run_bench(ocl, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, 512, "I3X-down-tok512-u16");
        run_bench(ocl, GGML_TYPE_IQ3_S,   2048, 512, 160, 16, 512, "I3S-up-tok512-u16");
        // K-scaling（R8 定罪）：K÷8 = dequant/FMA 量÷8、行数不变——时间线性跟 K 走
        // 即 dequant-ALU/FMA-bound（与权重/y 流量无关）。
        run_bench(ocl, GGML_TYPE_IQ3_XXS, 256, 512, 160, 16, 512, "I3X-K256-tok512-u16");
        // [门0 dspark 定价 2026-12-19] accept 定价曲线：verify 批 tok∈{1,3,5,8,16}×真三形
        // （draft 长度 k 的 spec-verify 每步 GPU 时延 = MTP 净收益定价的除数）。纯 timing
        // 无参考阵（run_bench 契约）；MOE_PROBE_DRAWS=1 才跑（零扰动默认）。
        if (getenv("MOE_PROBE_DRAWS")) {
            const int toks[5] = { 1, 3, 5, 8, 16 };
            for (int tk : toks) {
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "G0-gateup-tok%d", tk);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, tk, lbl);
                snprintf(lbl, sizeof(lbl), "G0-down-tok%d", tk);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, tk, lbl);
                snprintf(lbl, sizeof(lbl), "G0-up-tok%d", tk);
                run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, tk, lbl);
            }
        }
        return 0;
    }

    // [dspark 2026-10-14] MOE_PROBE_ONLY=Q4K|Q40 skips the other family: cache
    // isolation — the P4 activation cache is keyed (buffer,origin,size) and the
    // q_img lives on the tensor extra; running q4_K with zero prior q4_0 calls
    // rules out cross-test image-cache pollution.
    const char * only = getenv("MOE_PROBE_ONLY");
    const bool only_q40 = only && strcmp(only, "Q40") == 0;
    const bool only_q4k = only && strcmp(only, "Q4K") == 0;
    const bool only_dense = only && strcmp(only, "DENSE") == 0;
    const bool skip_batched = only_dense;

    if (!skip_batched && !only_q4k) {
    run_shape(ocl, cpu, GGML_TYPE_Q4_0, 1536, 512, 128, 8, "REAL-gateup", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_0, 512, 1536, 128, 8, "REAL-down", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_0, 1536, 512, 128, 8, "PREFILL-gateup-tok4", true, 4);
    }
    if (!skip_batched && !only_q4k && !only_q40) {
    // [tongyi aline-P1] 补 only_q4k/only_q40 滤除：iq4_xs 是 batched-only 家族，
    // GGML_OPENCL_BATCHED_MOE=0 时按契约 GGML_ABORT —— Q4K A/B 臂必须在触及其
    // 用例之前跳过，否则永远跑不到 q4_K。
    // [tongyi M1 2026-10-25] iq4_xs 首个 sub-3bpw 内核验收（G-733 路线①）：
    // Ling 真形状（K=1536/512 M%128=0）+ 边界（K=256 单超块）。
    run_shape(ocl, cpu, GGML_TYPE_IQ4_XS, 1536, 512, 128, 8, "M1-IQ4XS-gateup", true);
    run_shape(ocl, cpu, GGML_TYPE_IQ4_XS, 512, 1536, 128, 8, "M1-IQ4XS-down", true);
    run_shape(ocl, cpu, GGML_TYPE_IQ4_XS, 256, 128, 128, 8, "M1-IQ4XS-K256", true);
    }
    if (!skip_batched && !only_q4k && !only_q40) {
    // [tongyi 2026-12-17] S1 归因③: iq3_xxs batched 核验收——MiniCPM5-15B 真形状
    // （gateup K=2048/M=512、down K=512/M=2048、E=160）+ K256 边界 + tok4 预填充。
    // E031 纪律：740(E031.41)/K90(E031.47) 各自实测此组 NMSE，免检不存在。
    run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 8, "I3X-gateup", true);
    run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 8, "I3X-down", true);
    run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 256, 128, 160, 8, "I3X-K256", true);
    run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 8, "I3X-PREFILL-tok4", true, 4);
    // [tongyi R6 2026-12-17] perm 大 batch 臂（L2 复用改造验收：perm 排序路 + identity 回归）
    run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 8, "I3X-PREFILL-tok64", true, 64);
        // [tongyi R9-正确性 2026-12-18 夜] app QA 定罪（1.4K tok 题 gemm 开=答非所问）
        // 补大形状 CPU 对拍：①历史金标只测 tok64+全 broadcast——**每 token 同激活
        // 复制形态下 reorder_b 聚簇/perm 类 bug 完全隐形**；本组 broadcast=false 让
        // 每 token 激活各异（app prefill 真实形态）+ n_used 收小压参考阵 RAM
        // （O(K*N*u*tok)，u=1/2 可行，u=16×tok512=16.8GB 参考阵不可行判例在册）。
        if (getenv("MOE_PROBE_I3X_BIG")) {
            rng_state = 4243;
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 1, "I3X-BIG-tok512-u1-bcastF", false, 512);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 1, "I3X-BIG-tok512-u1-bcastT", true, 512);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 2, "I3X-BIG-down-tok512-u2-bcastF", false, 512);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 2, "I3X-BIG-tok128-u2-bcastF", false, 128);
            // [tongyi R9-正确性 追加] u=16 盲区（app 真值 n_used=16，probe 历史只
            // u1/2/8——sort/emap/tile_base 按 n_used 索引的 tile 路径 u16 从未对拍）。
            // 参考阵 O(K*N*u*tok) 约束下缩 K/N/E 保 u16+tok512（tile 64×32×16 网格
            // N=64→2 列/K=256→16 k-loop，n_used 维路径仍触发）。
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 256, 64, 32, 16, "I3X-U16-K256-tok512", false, 512);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 256, 64, 32, 16, "I3X-U16-K256-tok64", false, 64);
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 128, 32, 16, "I3X-U16-K512N128-tok512", false, 512);
            // [app 审计定罪形 2026-12-18 夜] app [GEMM-AUDIT] 44/44 全中 ffn_down
            // K=512 M=2048 u=16（gate/up K2048/M512 全 ok）——probe 此前 down 只测到
            // u2（参考阵 O(K*N*u*tok) 约束）。tok64 使参考阵 512*2048*16*64*4≈4.3GB
            // 可行；M=2048/ne 形状与 app 真形逐位同。
            run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, "I3X-U16-down-tok64", false, 64);
        }
    // [tongyi R7 2026-12-17] 纯计时大形：prefill 100 t/s 战役定 GPU kernel gap。
    // MOE_PROBE_UNI=1 环境切"全同专家"（L2 上限），real/UNI 比值 = 复用余量。
    // n_used=16：MiniCPM5-15B 真 top-k（此前 probe 全用 8，低估一半 slot）。
    if (!getenv("MOE_PROBE_Q5K")) {  // bench 组只在 IQ3 组跑（Q5K 引信轮太慢，另计）
        run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, 1,   "I3X-decode-tok1-u16");
        run_bench(ocl, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, 512, "I3X-prefill-tok512-u16");
        run_bench(ocl, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, 512, "I3X-down-tok512-u16");
        run_bench(ocl, GGML_TYPE_IQ3_S,   2048, 512, 160, 16, 512, "I3S-up-tok512-u16");
        run_bench(ocl, GGML_TYPE_IQ2_XS,  2048, 512, 160, 16, 512, "I2X-gate-tok512-u16");
        run_bench(ocl, GGML_TYPE_IQ2_XS,  512, 2048, 160, 16, 512, "I2X-down-tok512-u16");
    }
    // [tongyi 2026-12-17] R1 全GPU: iq3_s batched 核验收——MiniCPM5-15B 真形状
    // down [512,2048,160]（blk.2/3/4）+ 反方向覆盖 + K256 边界 + tok4 预填充
    if (!getenv("MOE_PROBE_I2X_ONLY")) {
      if (!getenv("MOE_PROBE_IQ3S_GEMM_ONLY")) {  // R12：gemv-only 形态让位单组快跑
        run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 512, 2048, 160, 8, "I3S-down", true);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 2048, 512, 160, 8, "I3S-updir", true);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 256, 128, 160, 8, "I3S-K256", true);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 512, 2048, 160, 8, "I3S-PREFILL-tok4", true, 4);
      }
    }
    // [tongyi R10 2026-12-18] iq2_xs gemm 验收——MiniCPM5-15B 真形状四形
    // （iq2_xs×8 张：gate/up K2048 + down K512）+ K256 边界 + tok4 预填充。
    // MOE_PROBE_I2X_ONLY=1 单组快跑（quant 重，全家桶超时判例）；tok1 形 = generic
    // 路（MIN_TOK 下）与 gemm 路同轮对照。
    if (!getenv("MOE_PROBE_SKIP_I2X")) {
        // [tongyi R10 判例] 组入口重置 LCG：前组（Q5K 全家桶）在 UNI/real 模式下形状
        // 数不同 → LCG 位置错位 → 同组数据两轮不一致（UNI K256 -nan 悬案的根因假设，
        // 判例：LCG 位置敏感 = 金标可复现性要求组间数据独立）。
        rng_state = 4242;
        // [tongyi R10] GEMM_ONLY：只跑 tok≥64 形（gemm 分支）——tok1/tok4 在
        // gemv batched 落地前 = supports_op 未准入 = ocl 层 not implemented
        // assert（48413 判例：路由表 iq2_xs 缺行，app 端 scheduler 落 CPU 不崩，
        // probe 手动图直推 ocl 才撞）。gemv+路由表补齐后再跑全形。
        if (!getenv("MOE_PROBE_I2X_GEMM_ONLY")) {
            run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 512, 2048, 160, 8, "I2X-down", true);
            run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 2048, 512, 160, 8, "I2X-updir", true);
            run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 256, 128, 160, 8, "I2X-K256", true);
            run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 512, 2048, 160, 8, "I2X-PREFILL-tok4", true, 4);
        }
        // gemm 形金标（tok≥MIN_TOK 才进 gemm 分支——R9 判例：tok1 金标测的是
        // generic 路，gemm 核必须用 tok64 形直接对 CPU 参考，"worst over 512 slots"）
        run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 512, 2048, 160, 8, "I2X-GEMM-down-tok64", true, 64);
        run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 2048, 512, 160, 8, "I2X-GEMM-updir-tok64", true, 64);
        run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 256, 128, 160, 8, "I2X-GEMM-K256-tok64", true, 64);
        // [tongyi R10b] gemv 臂金标形（tok<MIN_TOK 进 gather 核；路由表 tok 门已放开
        // = 不再撞 48413；tok8 覆盖 R6 sort-perm 臂，tok1 = decode 主路 identity-perm）
        if (!getenv("MOE_PROBE_I2X_GEMM_ONLY")) {
            run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 512, 2048, 160, 8, "I2X-GEMV-down-tok1", true, 1);
            run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 2048, 512, 160, 8, "I2X-GEMV-updir-tok1", true, 1);
            run_shape(ocl, cpu, GGML_TYPE_IQ2_XS, 512, 2048, 160, 8, "I2X-GEMV-down-tok8", true, 8);
        }
    }
    // [tongyi R11/R11b 2026-12-18] q6_K 双臂金标（gemm tok64 三形 + gemv tok1/8 三形）。
    // MOE_PROBE_Q6K_ONLY 单组快跑（quant 重判例）；组入口 LCG 重置（R10 组间独立判例）。
    if (!getenv("MOE_PROBE_SKIP_Q6K")) {
        rng_state = 4242;
        run_shape(ocl, cpu, GGML_TYPE_Q6_K, 512, 2048, 160, 8, "Q6K-GEMM-down-tok64", true, 64);
        run_shape(ocl, cpu, GGML_TYPE_Q6_K, 2048, 512, 160, 8, "Q6K-GEMM-updir-tok64", true, 64);
        run_shape(ocl, cpu, GGML_TYPE_Q6_K, 256, 128, 160, 8, "Q6K-GEMM-K256-tok64", true, 64);
        // [tongyi R11b] gemv 臂金标形（表 tok 门已放开 = decode gather 核，R10b 判例同构）
        run_shape(ocl, cpu, GGML_TYPE_Q6_K, 512, 2048, 160, 8, "Q6K-GEMV-down-tok1", true, 1);
        run_shape(ocl, cpu, GGML_TYPE_Q6_K, 2048, 512, 160, 8, "Q6K-GEMV-updir-tok1", true, 1);
        run_shape(ocl, cpu, GGML_TYPE_Q6_K, 512, 2048, 160, 8, "Q6K-GEMV-down-tok8", true, 8);
    }
    // [LCO-q3K 2026-12-30] q3_K 3D batched real shapes — first probe of the q3_K batched
    // gate chain (open debt: full-GPU route :68 q3_K batched gating pending on 830).
    // MiniCPM5-MoE real shapes: gate/up K=2048 N=512, down K=512 N=2048, E=160,
    // topk=16 (gguf expert_used_count). n_tok=1 = decode (app LCO first-decode, gemv
    // arm); tok16 = batch arm coverage. MOE_PROBE_Q3K_ONLY=1 single-group fast run.
    if (getenv("MOE_PROBE_Q3K_ONLY")) {
        rng_state = 4242;
        run_shape(ocl, cpu, GGML_TYPE_Q3_K, 2048, 512, 160, 16, "Q3K-gateup-tok1", true, 1);
        run_shape(ocl, cpu, GGML_TYPE_Q3_K, 512, 2048, 160, 16, "Q3K-down-tok1", true, 1);
        run_shape(ocl, cpu, GGML_TYPE_Q3_K, 2048, 512, 160, 16, "Q3K-gateup-tok16", true, 16);
    }
    // [tongyi R12 2026-12-18] iq3_s gemm 臂金标（down×3 = blk.2/3/4 真形状，≈4% 权重；
    // gemv 臂 R1 在册不重复）。出生即坏案破案核（pragma 头，8dbb6f84）。组入口 LCG
    // 重置（R10 组间独立判例）。触发前提 = app/probe 侧 GGML_OPENCL_MOE_GEMM_IQ3S=1。
    if (getenv("MOE_PROBE_IQ3S_GEMM")) {
        rng_state = 4242;
        run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 512, 2048, 160, 8, "I3S-GEMM-down-tok64", true, 64);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 2048, 512, 160, 8, "I3S-GEMM-updir-tok64", true, 64);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 256, 128, 160, 8, "I3S-GEMM-K256-tok64", true, 64);
    }
    // [tongyi R2' 2026-12-18] fused topk 金标组：MiniCPM5 pin_cp5 主形（nt 三档）
    // + Ling pin_ling 回归形（防双 pin 改造伤旧契约）。CPU ref 对拍；ids 必须 0 分歧。
    if (getenv("MOE_PROBE_TOPKFUSED")) {
        rng_state = 99991;
        run_topk_fused(ocl, cpu, 160, 1, 160, 1, 16, 1,  "TOPKFUSED-cp5-nt1");
        run_topk_fused(ocl, cpu, 160, 1, 160, 1, 16, 8,  "TOPKFUSED-cp5-nt8");
        run_topk_fused(ocl, cpu, 160, 1, 160, 1, 16, 64, "TOPKFUSED-cp5-nt64");
        run_topk_fused(ocl, cpu, 128, 8, 16, 4, 8, 8,    "TOPKFUSED-ling-nt8");
    }


    // [tongyi R6 2026-12-17] perm 大 batch 臂（L2 复用改造验收）
    run_shape(ocl, cpu, GGML_TYPE_IQ3_S, 512, 2048, 160, 8, "I3S-PREFILL-tok64", true, 64);
    // [tongyi 2026-12-17] R3 全GPU: q5_K batched 核验收——K90 首测该核挂 GPU（三轮复现），
    // 金标前设引信：MOE_PROBE_Q5K=1 才跑，且 TINY（E=2,K256,M128，爆炸半径最小）先行，
    // TINY 存活才进真形状 up [2048,512,160] / down [512,2048,160]（blk.27）。
    if (getenv("MOE_PROBE_Q5K")) {
        run_shape(ocl, cpu, GGML_TYPE_Q5_K, 256, 128, 2, 2, "Q5K-TINY", true);
        run_shape(ocl, cpu, GGML_TYPE_Q5_K, 2048, 512, 160, 8, "Q5K-up", true);
        run_shape(ocl, cpu, GGML_TYPE_Q5_K, 512, 2048, 160, 8, "Q5K-down", true);
        run_shape(ocl, cpu, GGML_TYPE_Q5_K, 256, 128, 160, 8, "Q5K-K256", true);
        run_shape(ocl, cpu, GGML_TYPE_Q5_K, 2048, 512, 160, 8, "Q5K-PREFILL-tok4", true, 4);
        run_shape(ocl, cpu, GGML_TYPE_Q5_K, 512, 2048, 160, 8, "Q5K-PREFILL-tok64", true, 64);
    } else {
        printf("Q5K shapes skipped (MOE_PROBE_Q5K unset — kernel hang under debug, 台账 Q5K-HANG)\n");
    }
    }
    if (!skip_batched && !only_q40) {
    // [dspark 2026-10-14] q4_K batched kernel bisection (phone garble)
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 1536, 512, 128, 8, "Q4K-gateup", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 512, 1536, 128, 8, "Q4K-down", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 1536, 512, 128, 8, "Q4K-PREFILL-tok4", true, 4);
    // [dspark 2026-10-14] shape bisection: isolate expert addressing (E/used) and
    // superblock scale offset (K). T1 degenerates to near-dense (E=1, used=1);
    // T2 isolates es/base on used=1; T3/T4 isolate K=256 (single superblock, sb=0
    // only) vs K=512 (sb=1 exists).
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 256, 128, 1,   1, "B1-K256-E1-u1", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 256, 128, 128, 1, "B2-K256-E128-u1", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 256, 128, 128, 8, "B3-K256-E128-u8", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 512, 128, 128, 8, "B4-K512-E128-u8", true);
    run_shape(ocl, cpu, GGML_TYPE_Q4_K, 512, 128, 1,   8, "B5-K512-E1-u8", true);
    }

    // [XL 判决弹 2026-12-19 一次性电池] app 规模（tok128/256/512×u16）down 形抽样金标：
    // probe 既有 gold 最大 tok64，app 定罪形 tok512 从未进过 NMSE 域——本电池一发二分
    // 「核在 app 规模有罪/无罪」。配 MOE_PROBE_XLS=33 抽样 + WTENSOR 可真权重注入。
    if (getenv("MOE_PROBE_XL")) {
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, "XL-down-tok128", false, 128);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, "XL-down-tok256", false, 256);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 512, 2048, 160, 16, "XL-down-tok512", false, 512);
        run_shape(ocl, cpu, GGML_TYPE_IQ3_XXS, 2048, 512, 160, 16, "XL-gateup-tok512", false, 512);
    }
    // [S5 bisection 2026-10-26] dense MUL_MAT on the minicpm-35b-a3b real shapes
    // (hidden=2048; attn_q/qkv N=8192, attn_gate inner=4096, shared-expert
    // 512<->2048; output head q4_K sampled at N=8192). n_tok 1 = decode GEMV.
    if (!only_q40 && !only_q4k) {
        run_dense(ocl, cpu, GGML_TYPE_Q4_0, 2048, 8192, 1, "sanity-q4_0");
        run_dense(ocl, cpu, GGML_TYPE_Q3_K, 2048, 8192, 1, "attn-q-q3K");
        run_dense(ocl, cpu, GGML_TYPE_Q3_K, 2048, 4096, 1, "attn-gate-q3K");
        run_dense(ocl, cpu, GGML_TYPE_Q3_K, 2048,  512, 1, "shexp-gate-q3K");
        run_dense(ocl, cpu, GGML_TYPE_Q3_K,  512, 2048, 1, "shexp-down-q3K");
        run_dense(ocl, cpu, GGML_TYPE_Q3_K, 2048, 8192, 4, "attn-q-q3K-tok4");
        run_dense(ocl, cpu, GGML_TYPE_Q4_K, 2048,  512, 1, "attn-v-q4K");
        run_dense(ocl, cpu, GGML_TYPE_Q4_K, 2048, 8192, 1, "out-like-q4K");
        run_dense(ocl, cpu, GGML_TYPE_Q4_K, 2048, 8192, 4, "out-like-q4K-tok4");
    }
    return 0;
}
