/* T0_skeleton.c — Strata 第二引擎 M1 探针包 · T0：空发骨架测试（发射税地板）
 *
 * 出处：docs/性能计划_GPU主导15tps_分期施工_20261215.md §4.1 预注册表 T0 行
 *       docs/复盘评估_Strata_OpenCL多轮优化_20261215.md §2·L1「每次 launch ＝ 一次同步 RPC」
 *       「1200 发 × 0.3-1ms ＝ 0.36-1.2 s/tok，纯地板 0.83-2.8 t/s——与核速无关」。
 * 判据（预注册，**唯一正本在 README.md「M1 预注册判据表」**；判据打在 **批量体体制** 上）：
 *       绿 batched ≤20ms/token（保留 ~1200 发可行）
 *       黄 20-40ms（融合降发数变必选，M3 计划并入）
 *       红 >40ms（只有 megakernel/persistent 一路＝高风险，或整体转 M2' 减发优先）
 * 本探针只出数，不写结论。
 *
 * 方法（任务书 + lead 派单口径）：模拟引擎 decode 步形态——每「token」提交 LAUNCHES 次
 *   NDRange（默认 1170，台账波4.5 实测 ~1170 发/token），no-op 核 global 尺寸按固定种子
 *   伪随机从 SIZE_MIN..SIZE_MAX 栅格抽（默认 32..4096）；两种体制各测 TOKENS 个 token 取中位：
 *     ① sync    ＝ 每发 enqueue 后立刻 clFinish（复现现状 eager 逐发同步的地板）
 *     ② batched ＝ token 边界一次 clFinish（M2 §5.2 事件化提交要落地的形态）
 *   另出一个「空 token」地板（0 发 + 一次 clFinish）用于分离 clFinish 自身成本。
 *
 * 核谱口径（点名，禁止当实测核谱引用）：
 *   default 谱 ＝ 在 32·2^k（k=0..7 → 32..4096）栅格上等概率抽，种子固定可复现；这是**骨架近似**。
 *   census 谱（T0_SPECTRUM=census）＝ 按台账波4.5 top 核发射计数（norm_rot 567 / gdn_step_norm 426 /
 *     moe triad 280 / gemv_sk 105，合计 1378 → 等比缩到 LAUNCHES）分族，每族的 global 尺寸区间
 *     是 **ASSUMED（假定值，可 env 覆写）**，不是实测；真核谱复测属 M2 §5.2 的「T0 骨架数的复测版」。
 *
 * 口径：ms = 一个 token 的墙钟（该 token 全部 enqueue + 收口 clFinish 的 CLOCK_MONOTONIC 差）；
 *       中位 = TOKENS 个样本排序中位数（偶数取两中间值算术平均）；
 *       per_launch_us = 中位 token 时间 ÷ LAUNCHES × 1e3。
 *
 * 用法（设备上）：
 *   ./T0_skeleton                                    1170 发/token × 8 token × 2 体制
 *   LAUNCHES=1170 TOKENS=8 T0_SEED=20261215 ./T0_skeleton
 *   T0_SPECTRUM=census ./T0_skeleton                 台账 top4 核计数加权谱
 *   T0_LWS=0 ./T0_skeleton                           本地尺寸交驱动选（对照）
 *   T0_RESET_ARGS=1 ./T0_skeleton                    每发前重设 args（含 dispatch 设参腿成本）
 * 退出码：0 出数 / 2 选不到设备 / 4 驱动装载失败 / 1 运行期失败
 *
 * 编译：bash build_probe.sh android
 */
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h>

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ===================== OpenCL 装载层（自含副本，与 P1_gpu_bw.c 逐字同源） ===================== */
#define OCLFN(ret, name, args)                      \
    typedef ret(CL_API_ENTRY *fn_##name) args;      \
    static fn_##name p_##name

OCLFN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *));
OCLFN(cl_int, clGetPlatformInfo, (cl_platform_id, cl_platform_info, size_t, void *, size_t *));
OCLFN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *));
OCLFN(cl_int, clGetDeviceInfo, (cl_device_id, cl_device_info, size_t, void *, size_t *));
OCLFN(cl_context, clCreateContext, (const cl_context_properties *, cl_uint, const cl_device_id *,
                                    void (CL_CALLBACK *)(const char *, const void *, size_t, void *), void *, cl_int *));
OCLFN(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_command_queue_properties, cl_int *));
OCLFN(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void *, cl_int *));
OCLFN(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char **, const size_t *, cl_int *));
OCLFN(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id *, const char *,
                               void (CL_CALLBACK *)(cl_program, void *), void *));
OCLFN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *));
OCLFN(cl_kernel, clCreateKernel, (cl_program, const char *, cl_int *));
OCLFN(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void *));
OCLFN(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                       const size_t *, cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clEnqueueFillBuffer, (cl_command_queue, cl_mem, const void *, size_t, size_t, size_t,
                                    cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clFinish, (cl_command_queue));
OCLFN(cl_int, clReleaseMemObject, (cl_mem));
OCLFN(cl_int, clReleaseKernel, (cl_kernel));
OCLFN(cl_int, clReleaseProgram, (cl_program));
OCLFN(cl_int, clReleaseCommandQueue, (cl_command_queue));
OCLFN(cl_int, clReleaseContext, (cl_context));
OCLFN(void *, clGetExtensionFunctionAddressForPlatform, (cl_platform_id, const char *));

static void *g_ocl = NULL;
static const char *g_backend = "(linked)";
static fn_clGetExtensionFunctionAddressForPlatform g_eafp;
static cl_platform_id g_plat = NULL;

static void *ocl_sym(const char *n) {
    void *p = NULL;
#ifdef M1_USE_LINK
    p = dlsym(RTLD_DEFAULT, n);
#endif
    if (!p && g_ocl) p = dlsym(g_ocl, n);
    if (!p && g_eafp && g_plat) p = g_eafp(g_plat, n);
    return p;
}
#define OCL_REQ(name)                                                        \
    do {                                                                     \
        p_##name = (fn_##name) ocl_sym(#name);                               \
        if (!p_##name) { fprintf(stderr, "FATAL: 驱动缺 %s\n", #name); exit(4); } \
    } while (0)
#define OCL_OPT(name)                                                        \
    do {                                                                     \
        p_##name = (fn_##name) ocl_sym(#name);                               \
        if (!p_##name) fprintf(stderr, "NOTE: 驱动无 %s（走降级腿）\n", #name); \
    } while (0)

static int env_int(const char *k, int dflt) {
    const char *v = getenv(k);
    if (!v || !*v) return dflt;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    return (end && end != v) ? (int) n : dflt;
}
static const char *env_str(const char *k, const char *dflt) {
    const char *v = getenv(k);
    return (v && *v) ? v : dflt;
}
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *) a, y = *(const double *) b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}
static double median_of(double *v, int n) {
    double *t = (double *) malloc((size_t) n * sizeof(double));
    if (!t) return 0.0;
    memcpy(t, v, (size_t) n * sizeof(double));
    qsort(t, (size_t) n, sizeof(double), cmp_double);
    double r = (n % 2) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
    free(t);
    return r;
}

/* xorshift64*：固定种子 ⇒ 每次跑同一组尺寸序列（可复现，A/B 才有可比性） */
static uint64_t g_rng;
static void rng_seed(uint64_t s) { g_rng = s ? s : 0x2545F4914F6CDD1Dull; }
static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1Dull;
}
static int rng_below(int n) { return n > 0 ? (int) (rng_next() >> 33) % n : 0; }

/* ---------------------------- 核谱（launch 计划） ---------------------------- */
#define MAX_LAUNCH 4096
typedef struct {
    size_t gws[MAX_LAUNCH];
    size_t lws[MAX_LAUNCH];
    int n;
} plan_t;

static const char *cl_err_name(cl_int e) {
    switch (e) {
        case CL_SUCCESS: return "CL_SUCCESS";
        case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
        case CL_INVALID_WORK_DIMENSION: return "CL_INVALID_WORK_DIMENSION";
        case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
        case CL_INVALID_WORK_ITEM_SIZE: return "CL_INVALID_WORK_ITEM_SIZE";
        case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
        case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
        default: return "";
    }
}

/* 栅格：32·2^k（k=0..K-1），上限不超过 size_max；每档可被 env 覆写 */
static size_t g_grid[16];
static int g_grid_n;

/* 一族核的发射计数 + 假定尺寸区间（census 谱用；区间是 ASSUMED，见文件头口径） */
typedef struct { const char *name; int count; int size_min; int size_max; } fam_t;

static void build_plan(plan_t *p, int launches, int lws_mode, int size_min, int size_max,
                       const fam_t *fams, int nfam, int *hist, int hist_n) {
    p->n = 0;
    int total_w = 0;
    if (fams && nfam > 0) {
        for (int i = 0; i < nfam; ++i) total_w += fams[i].count;
    }
    for (int i = 0; i < launches; ++i) {
        size_t g;
        if (fams && nfam > 0 && total_w > 0) {
            int r = rng_below(total_w);
            int f = 0, acc = 0;
            for (; f < nfam - 1; ++f) { acc += fams[f].count; if (r < acc) break; }
            int lo = fams[f].size_min, hi = fams[f].size_max;
            if (lo < size_min) lo = size_min;
            if (hi > size_max) hi = size_max;
            if (hi < lo) hi = lo;
            /* 族内也在栅格上抽（保持 32 对齐 + 2 的幂，与核谱同型） */
            int pick = size_min, k;
            for (k = 0; k < g_grid_n; ++k) {
                if (g_grid[k] >= (size_t) lo && g_grid[k] <= (size_t) hi) pick = (int) g_grid[k];
                if (g_grid[k] > (size_t) hi) break;
            }
            /* 在 [lo,hi] 覆盖到的栅格子集上等概率抽 */
            int cand[16], nc = 0;
            for (k = 0; k < g_grid_n; ++k)
                if (g_grid[k] >= (size_t) lo && g_grid[k] <= (size_t) hi && nc < 16) cand[nc++] = (int) g_grid[k];
            g = nc ? (size_t) cand[rng_below(nc)] : (size_t) pick;
            if (hist && hist_n) {
                for (k = 0; k < g_grid_n && k < hist_n; ++k) if (g_grid[k] == g) { ++hist[k]; break; }
            }
        } else {
            int k = rng_below(g_grid_n);
            g = g_grid[k];
            if (hist && hist_n && k < hist_n) ++hist[k];
        }
        size_t l = 0;
        if (lws_mode > 0) {
            l = (size_t) lws_mode;
            if (l > g) l = g;
            while (l > 1 && (g % l) != 0) l >>= 1;             /* 保整除（栅格是 2 的幂，一步即成） */
        }
        p->gws[i] = g;
        p->lws[i] = l;                                          /* 0 ⇒ 交驱动选 */
        ++p->n;
    }
}

static const char *KSRC =
    "__kernel void k_noop(__global const float4 *a, __global float *sink, const uint mask)\n"
    "{\n"
    "    const uint i = get_global_id(0);\n"
    "    const float4 v = a[i & mask];\n"          /* 64KiB L2 常驻小读：只测发射税，不掺带宽 */
    "    if (v.x + v.y + v.z + v.w == 1.2345e38f) sink[0] = v.x;\n"  /* 永假支：核体不可被当死码消除 */
    "}\n";

/* 一个 token 的墙钟（regime: 0=sync 逐发 clFinish，1=batched token 边界一次 clFinish） */
static double run_token(cl_command_queue q, cl_kernel k, cl_mem a, cl_mem sink, uint32_t mask,
                        const plan_t *p, int regime, int reset_args, cl_int *err_out) {
    cl_int e = CL_SUCCESS;
    const double t0 = now_s();
    for (int i = 0; i < p->n; ++i) {
        if (reset_args) {
            p_clSetKernelArg(k, 0, sizeof(cl_mem), &a);
            p_clSetKernelArg(k, 1, sizeof(cl_mem), &sink);
            p_clSetKernelArg(k, 2, sizeof(uint32_t), &mask);
        }
        e = p_clEnqueueNDRangeKernel(q, k, 1, NULL, &p->gws[i], p->lws[i] ? &p->lws[i] : NULL, 0, NULL, NULL);
        if (e != CL_SUCCESS) { *err_out = e; return -1.0; }
        if (regime == 0) {
            e = p_clFinish(q);
            if (e != CL_SUCCESS) { *err_out = e; return -1.0; }
        }
    }
    e = p_clFinish(q);                        /* batched：token 边界唯一一次收口；sync：空转（已排空） */
    if (e != CL_SUCCESS) { *err_out = e; return -1.0; }
    return now_s() - t0;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);   /* [lead 2026-12-15] 行缓冲：中途被 kill 也留现场 */
    const int launches_req = env_int("LAUNCHES", 1170);
    const int launches = launches_req < 1 ? 1 : (launches_req > MAX_LAUNCH ? MAX_LAUNCH : launches_req);
    const int tokens = env_int("TOKENS", 8);
    const int warm = env_int("WARM", 1);
    const int size_min = env_int("SIZE_MIN", 32);
    const int size_max = env_int("SIZE_MAX", 4096);
    const int lws_mode = env_int("T0_LWS", 64);          /* K90 原生 subgroup 宽 64；0 ⇒ 驱动选 */
    const int reset_args = env_int("T0_RESET_ARGS", 0);
    const char *spectrum = env_str("T0_SPECTRUM", "default");
    const uint64_t seed = (uint64_t) env_int("T0_SEED", 20261215);

    /* 预注册判据（正本＝README「M1 预注册判据表」T0 行 ← 性能计划 §4.1；此处只是常数拷贝） */
    const double T0_GREEN_MS = 20.0;     /* batched ≤20ms/token ⇒ 保留 ~1200 发可行 */
    const double T0_YELLOW_MS = 40.0;    /* 20-40ms ⇒ 融合降发数变必选（M3 并入）；>40 红 */

    const char *forced = getenv("PROBE_OCL");
#ifndef M1_USE_LINK
    {
        const char *cand[4];
        int n = 0;
        if (forced && *forced) cand[n++] = forced;
        else { cand[n++] = "libOpenCL.so"; cand[n++] = "/vendor/lib64/libOpenCL.so"; cand[n++] = "/system/lib64/libOpenCL.so"; }
        for (int i = 0; i < n; ++i) {
            void *h = dlopen(cand[i], RTLD_NOW | RTLD_GLOBAL);
            if (!h) { fprintf(stderr, "NOTE: dlopen %s: %s\n", cand[i], dlerror()); continue; }
            fn_clGetPlatformIDs gpi = (fn_clGetPlatformIDs) dlsym(h, "clGetPlatformIDs");
            cl_uint np = 0;
            cl_int rc = gpi ? gpi(0, NULL, &np) : -1;
            if (!gpi || rc != CL_SUCCESS || np == 0) {
                fprintf(stderr, "NOTE: %s rc=%d nplatform=%u ⇒ 不认\n", cand[i], rc, np);
                dlclose(h);
                continue;
            }
            g_ocl = h; g_backend = cand[i];
            break;
        }
        if (!g_ocl) { fprintf(stderr, "FATAL: 无可用 OpenCL 驱动（可 PROBE_OCL=<路径> 指定）\n"); return 4; }
    }
#else
    (void) forced;
#endif
    OCL_REQ(clGetPlatformIDs); OCL_REQ(clGetDeviceIDs); OCL_REQ(clGetDeviceInfo);
    OCL_REQ(clCreateContext); OCL_REQ(clCreateCommandQueue); OCL_REQ(clCreateBuffer);
    OCL_REQ(clCreateProgramWithSource); OCL_REQ(clBuildProgram); OCL_REQ(clGetProgramBuildInfo);
    OCL_REQ(clCreateKernel); OCL_REQ(clSetKernelArg); OCL_REQ(clEnqueueNDRangeKernel);
    OCL_REQ(clFinish); OCL_REQ(clReleaseMemObject); OCL_REQ(clReleaseKernel); OCL_REQ(clReleaseProgram);
    OCL_REQ(clReleaseCommandQueue); OCL_REQ(clReleaseContext);
    OCL_OPT(clGetExtensionFunctionAddressForPlatform); OCL_OPT(clEnqueueFillBuffer);

    cl_uint nplat = 0;
    if (p_clGetPlatformIDs(1, &g_plat, &nplat) != CL_SUCCESS || nplat == 0) {
        fprintf(stderr, "FATAL: 无 platform\n"); return 2;
    }
    cl_device_id dev = NULL;
    if (p_clGetDeviceIDs(g_plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != CL_SUCCESS || !dev) {
        fprintf(stderr, "NOTE: 无 GPU 设备，退化 CL_DEVICE_TYPE_ALL\n");
        if (p_clGetDeviceIDs(g_plat, CL_DEVICE_TYPE_ALL, 1, &dev, NULL) != CL_SUCCESS || !dev) {
            fprintf(stderr, "FATAL: 无可枚举设备\n"); return 2;
        }
    }
    char dname[256] = {0};
    cl_uint max_wg = 0, cu = 0;
    p_clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof dname - 1, dname, NULL);
    p_clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof max_wg, &max_wg, NULL);
    p_clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);

    /* 栅格：32·2^k ≤ size_max */
    g_grid_n = 0;
    for (int k = 0; k < 16; ++k) {
        size_t v = (size_t) 32u << k;
        if (v > (size_t) size_max) break;
        g_grid[g_grid_n++] = v;
    }
    if (g_grid_n == 0) { g_grid[0] = (size_t) size_min; g_grid_n = 1; }

    /* census 谱：top4 核计数（台账波4.5 条）＋**假定**尺寸区间（ASSUMED，env 可覆写） */
    fam_t fams[4];
    int nfam = 0;
    if (strcmp(spectrum, "census") == 0) {
        fams[0].name = "norm_rot";       fams[0].count = env_int("T0_N_NORM_ROT", 567);
        fams[0].size_min = env_int("T0_SZ_NORM_ROT_MIN", 32);  fams[0].size_max = env_int("T0_SZ_NORM_ROT_MAX", 1024);
        fams[1].name = "gdn_step_norm";  fams[1].count = env_int("T0_N_GDN", 426);
        fams[1].size_min = env_int("T0_SZ_GDN_MIN", 32);       fams[1].size_max = env_int("T0_SZ_GDN_MAX", 512);
        fams[2].name = "moe_triad";      fams[2].count = env_int("T0_N_TRIAD", 280);
        fams[2].size_min = env_int("T0_SZ_TRIAD_MIN", 256);    fams[2].size_max = env_int("T0_SZ_TRIAD_MAX", 4096);
        fams[3].name = "gemv_sk";        fams[3].count = env_int("T0_N_GEMV", 105);
        fams[3].size_min = env_int("T0_SZ_GEMV_MIN", 64);      fams[3].size_max = env_int("T0_SZ_GEMV_MAX", 2048);
        nfam = 4;
    }

    printf("T0_CFG backend=%s device=\"%s\" cu=%u max_wg=%u\n", g_backend, dname, cu, max_wg);
    printf("T0_CFG launches=%d tokens=%d warm=%d size_min=%d size_max=%d grid_n=%d lws_mode=%d reset_args=%d\n",
           launches, tokens, warm, size_min, size_max, g_grid_n, lws_mode, reset_args);
    printf("T0_CFG spectrum=%s seed=%llu\n", spectrum, (unsigned long long) seed);
    for (int i = 0; i < nfam; ++i)
        printf("T0_ASSUMED family=%s count=%d size=[%d,%d] (计数源＝台账波4.5；尺寸区间＝ASSUMED，非实测)\n",
               fams[i].name, fams[i].count, fams[i].size_min, fams[i].size_max);
    printf("T0_THRESH green_ms=%.1f yellow_ms=%.1f (正本＝README 预注册表 T0 行)\n", T0_GREEN_MS, T0_YELLOW_MS);
    printf("T0_KERNEL_BEGIN\n%sT0_KERNEL_END\n", KSRC);

    cl_int e = CL_SUCCESS;
    cl_context ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &e);
    if (!ctx || e != CL_SUCCESS) { fprintf(stderr, "FATAL: clCreateContext err=%d\n", e); return 1; }
    cl_command_queue q = p_clCreateCommandQueue(ctx, dev, 0, &e);
    if (!q || e != CL_SUCCESS) { fprintf(stderr, "FATAL: clCreateCommandQueue err=%d\n", e); return 1; }

    const uint32_t mask = 4095u;                                   /* 64KiB = 4096 个 float4 */
    cl_mem a = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t) 4096u * 16u, NULL, &e);
    cl_mem sink = p_clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 4096, NULL, &e);
    if (!a || !sink) { fprintf(stderr, "FATAL: 小缓冲分配 err=%d\n", e); return 1; }
    if (p_clEnqueueFillBuffer) {
        float z = 0.5f;
        p_clEnqueueFillBuffer(q, a, &z, sizeof z, 0, (size_t) 4096u * 16u, 0, NULL, NULL);
        p_clFinish(q);
    }

    cl_program prog = p_clCreateProgramWithSource(ctx, 1, &KSRC, NULL, &e);
    if (!prog) { fprintf(stderr, "FATAL: program err=%d\n", e); return 1; }
    e = p_clBuildProgram(prog, 1, &dev, "-O2", NULL, NULL);
    if (e != CL_SUCCESS) {
        char log[4096];
        size_t got = 0;
        p_clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log - 1, log, &got);
        log[got] = 0;
        fprintf(stderr, "FATAL: 核编译 err=%d\n%s\n", e, log);
        return 1;
    }
    cl_kernel k = p_clCreateKernel(prog, "k_noop", &e);
    if (!k) { fprintf(stderr, "FATAL: clCreateKernel err=%d\n", e); return 1; }
    p_clSetKernelArg(k, 0, sizeof(cl_mem), &a);
    p_clSetKernelArg(k, 1, sizeof(cl_mem), &sink);
    p_clSetKernelArg(k, 2, sizeof(uint32_t), &mask);

    /* 两体制共用同一份 launch 计划（同种子同序列，A 与 B 只差收口点） */
    rng_seed(seed);
    static plan_t plan;
    int hist[16] = {0};
    build_plan(&plan, launches, lws_mode, size_min, size_max, nfam ? fams : NULL, nfam, hist, 16);
    printf("T0_HIST");
    for (int i = 0; i < g_grid_n; ++i) printf(" size=%zu:%d", g_grid[i], hist[i]);
    printf(" (counts over %d launches)\n", plan.n);

    double sync_s[64], bat_s[64], floor_s[64];
    int ns = tokens < 64 ? tokens : 64;
    cl_int err = CL_SUCCESS;

    for (int r = -warm; r < ns; ++r) {
        double dt = run_token(q, k, a, sink, mask, &plan, 0, reset_args, &err);
        if (dt < 0) { fprintf(stderr, "FATAL: sync 体制 err=%d %s\n", err, cl_err_name(err)); return 1; }
        if (r >= 0) { sync_s[r] = dt; printf("T0_TOKEN regime=sync tok=%d ms=%.3f\n", r + 1, dt * 1e3); }
    }
    for (int r = -warm; r < ns; ++r) {
        double dt = run_token(q, k, a, sink, mask, &plan, 1, reset_args, &err);
        if (dt < 0) { fprintf(stderr, "FATAL: batched 体制 err=%d %s\n", err, cl_err_name(err)); return 1; }
        if (r >= 0) { bat_s[r] = dt; printf("T0_TOKEN regime=batched tok=%d ms=%.3f\n", r + 1, dt * 1e3); }
    }
    /* 空 token 地板：0 发 + 一次 clFinish（分离 clFinish/队列排空自身成本） */
    static plan_t empty_plan;
    empty_plan.n = 0;
    for (int r = -warm; r < ns; ++r) {
        double dt = run_token(q, k, a, sink, mask, &empty_plan, 1, reset_args, &err);
        if (dt < 0) { fprintf(stderr, "FATAL: 空 token err=%d\n", err); return 1; }
        if (r >= 0) floor_s[r] = dt;
    }

    const double sync_ms = median_of(sync_s, ns) * 1e3;
    const double bat_ms = median_of(bat_s, ns) * 1e3;
    const double floor_ms = median_of(floor_s, ns) * 1e3;
    const double per_sync = sync_ms * 1e3 / (double) plan.n;
    const double per_bat = bat_ms * 1e3 / (double) plan.n;

    /* 任务书指定格式的机读结论行 */
    printf("SKELETON sync_ms=%.3f batched_ms=%.3f per_launch_sync_us=%.2f per_launch_batched_us=%.2f\n",
           sync_ms, bat_ms, per_sync, per_bat);
    printf("SKELETON_EXTRA launches=%d tokens=%d warm=%d empty_token_ms=%.3f spectrum=%s seed=%llu "
           "lws_mode=%d reset_args=%d\n",
           plan.n, ns, warm, floor_ms, spectrum, (unsigned long long) seed, lws_mode, reset_args);
    const char *verdict = bat_ms <= T0_GREEN_MS ? "green" : (bat_ms <= T0_YELLOW_MS ? "yellow" : "red");
    printf("SKELETON_VERDICT batched=%s green_ms=%.1f yellow_ms=%.1f (判据正本＝README 预注册表 T0 行)\n",
           verdict, T0_GREEN_MS, T0_YELLOW_MS);

    p_clReleaseKernel(k);
    p_clReleaseProgram(prog);
    p_clReleaseMemObject(a);
    p_clReleaseMemObject(sink);
    p_clReleaseCommandQueue(q);
    p_clReleaseContext(ctx);
    printf("T0_DONE\n");
    return 0;
}
