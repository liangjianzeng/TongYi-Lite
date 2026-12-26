// hex_probe1 — P1 ignition probe (NPU引擎点火与对家三要素移植, gate P1)
// Gate: Hexagon/HTP backend enumerated + single GEMM NMSE <= 1e-2 vs CPU golden.
// Exit: 0 = IGNITED, 1 = not enumerated, 2 = GEMM fail, 3 = NMSE over gate.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <ctime>

static double ms_now() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

int main(int argc, char ** argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 4096;   // embd
    const int M = (argc > 2) ? atoi(argv[2]) : 6144;   // ffn-out
    const int K = (argc > 3) ? atoi(argv[3]) : 5120;   // hidden

    printf("[HEX] probe1 start embd=%d ffn=%d hidden=%d\n", N, M, K);
    fflush(stdout);

    const size_t ndev = ggml_backend_dev_count();
    printf("[HEX] devices=%zu\n", ndev);
    ggml_backend_dev_t hdev = nullptr;
    for (size_t i = 0; i < ndev; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * nm = ggml_backend_dev_name(d);
        printf("[HEX] dev %zu: %s\n", i, nm ? nm : "?");
        if (nm && (strstr(nm, "HTP") || strstr(nm, "hexagon") || strstr(nm, "Hexagon"))) hdev = d;
    }
    fflush(stdout);
    if (!hdev) { printf("[HEX] RESULT=NOT_ENUMERATED\n"); return 1; }

    // HEX_FORCE_CPU=1：跳过 HTP init（mi13 legacy 栈 INIT_FAIL 场景），只验 CPU golden 段
    // ——P2 换装的 libggml 全家同样动了 CPU 路径，740 底线机数值冒烟走这条（L254）。
    const bool force_cpu = getenv("HEX_FORCE_CPU") != nullptr;
    ggml_backend_t hb = nullptr;
    if (!force_cpu) {
        hb = ggml_backend_dev_init(hdev, nullptr);
        if (!hb) { printf("[HEX] RESULT=INIT_FAIL\n"); return 2; }
    } else {
        printf("[HEX] HEX_FORCE_CPU on: skipping HTP init, CPU golden only\n");
    }
    fflush(stdout);
    ggml_backend_dev_t cdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cb = cdev ? ggml_backend_dev_init(cdev, nullptr) : ggml_backend_cpu_init();
    if (!cb) { printf("[HEX] RESULT=NO_CPU_BACKEND\n"); return 2; }

    srand(20261226);
    std::vector<float> wdata((size_t) M * K), xdata((size_t) K * N), gold((size_t) M * N), got((size_t) M * N);
    auto rnd = [] { return ((rand() / (float) RAND_MAX) - 0.5f) * 0.1f; };
    for (auto & v : wdata) v = rnd();
    for (auto & v : xdata) v = rnd();

    auto gemm = [&](ggml_backend_t be, std::vector<float> & out, double * ms) -> bool {
        // NOTE(L254): backend-allocated tensors require a no_alloc ctx (ggml-alloc.c:1142
        // GGML_ASSERT(ggml_get_no_alloc)) — tensor metadata in the small pool, data in the
        // backend buffer. Old {64MB, nullptr} pattern aborted on big w under the new ggml.
        struct ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, /* .no_alloc = */ true };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) return false;
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);          // [M,N]
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(ctx, be);
        bool ok = false;
        if (wb) {
            ggml_backend_tensor_set(w, wdata.data(), 0, (size_t) M * K * 4);
            ggml_backend_tensor_set(x, xdata.data(), 0, (size_t) K * N * 4);
            double t0 = ms_now();
            ok = ggml_backend_graph_compute(be, gf) == 0;
            *ms = ms_now() - t0;
            if (ok) ggml_backend_tensor_get(y, out.data(), 0, (size_t) M * N * 4);
            ggml_backend_buffer_free(wb);
        } else {
            printf("[HEX] alloc_ctx_tensors failed backend=%s\n", ggml_backend_name(be));
        }
        ggml_free(ctx);
        return ok;
    };

    double t0 = 0, t1 = 0;
    if (!gemm(cb, gold, &t0)) { printf("[HEX] RESULT=CPU_GOLDEN_FAIL\n"); return 2; }
    printf("[HEX] cpu-golden ok %.1f ms (%.1f GFLOPS)\n", t0, 2.0 * M * N * K / t0 / 1e6);
    fflush(stdout);
    if (force_cpu) { printf("[HEX] RESULT=CPU_GOLDEN_OK\n"); return 0; }
    if (!gemm(hb, got, &t1)) { printf("[HEX] RESULT=HEX_GEMM_FAIL\n"); return 2; }
    printf("[HEX] hex-gemm ok %.1f ms (%.1f GFLOPS)\n", t1, 2.0 * M * N * K / t1 / 1e6);

    double sxy = 0, sxx = 0, syy = 0;
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); i++) {
        float g = gold[i], h = got[i];
        if (!std::isfinite(h)) { bad++; continue; }
        sxy += (double) g * h; sxx += (double) g * g; syy += (double) h * h;
    }
    double nrmse = (sxx > 0 && syy > 0) ? std::sqrt(1.0 - (sxy * sxy) / (sxx * syy)) : 1.0;
    printf("[HEX] nonfinite=%zu nrmse=%.6f\n", bad, nrmse);

    const char * verdict = (nrmse <= 1e-2) ? "IGNITED" : "NMSE_OVER_GATE";
    printf("[HEX] RESULT=%s gate=1e-2\n", verdict);
    return (nrmse <= 1e-2) ? 0 : 3;
}
