/* P1_gpu_bw.c — Strata 第二引擎 M1 探针包 · P1：GPU DRAM 有效读带宽
 *
 * 出处：docs/性能计划_GPU主导15tps_分期施工_20261215.md §4.1 预注册表 P1 行
 *       docs/复盘评估_Strata_OpenCL多轮优化_20261215.md §2·L5（"全案最大单点未知：GPU 侧
 *       DRAM 读带宽至今未实测"；旧引 114GB/s 超理论峰值 84.8 已判口径作废）。
 * 判据（预注册，**唯一正本在 README.md「M1 预注册判据表」**，本文件只是同一份阈值的常数拷贝）：
 *       绿 ≥40 GB/s ｜ 黄 25–40 GB/s ｜ 红 <25 GB/s（→ GPU 主导 15 t/s No-Go，转 R2）
 * 本探针只出数，不写结论；裁决在人（性能计划 §4.2）。
 *
 * 口径（README §口径 同文，报告中必须点名）：
 *   · GB/s = kernel 有效字节 ÷ 墙钟；墙钟 = 该轮 enqueue + clFinish 的 CLOCK_MONOTONIC 差。
 *   · 读变体（默认）：每轮每个 chunk 的全部字节被 kernel 读一次 ⇒ 有效字节 = Σ chunk_bytes。
 *   · 写变体（编译期 -DWRITE=1）：每轮每个 chunk 的全部字节被 kernel 写一次 ⇒ 同上口径。
 *   · 样本：warmup 2 次（不计时，兼作首触页/时钟爬坡）+ 正式 5 次；中位 = 5 样本排序中位数。
 *   · working set 默认 2×768MiB = 1536MiB ≥1.5GiB，且分两块绕开 K90 实测
 *     CL_DEVICE_MAX_MEM_ALLOC_SIZE = 1024MiB 的单块上限（复盘 §2·L2 的"1024MiB 误读"案）。
 *
 * 用法（设备上，push 到 /data/local/tmp/m1/）：
 *   ./P1_gpu_bw                     读带宽（默认 CHUNK_MIB=768 CHUNKS=2 REPS=5 WARM=2）
 *   ./P1_gpu_bw_write               写带宽（同参数，编译期 -DWRITE=1 的变体）
 *   CHUNK_MIB=512 CHUNKS=3 REPS=9 ./P1_gpu_bw
 *   PROBE_OCL=/vendor/lib64/libOpenCL.so ./P1_gpu_bw     显式指定驱动
 * 退出码：0 出数 / 2 选不到设备 / 4 驱动装载失败 / 1 运行期失败
 *
 * 编译：bash build_probe.sh android   （NDK clang，arm64-v8a，只依赖 OpenCL 头 + libc/libdl）
 */
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300   /* K90 实测 OpenCL 3.0（QUALCOMM build 0800.75.1） */
#endif
#include <CL/cl.h>

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ===================== OpenCL 装载层（自含副本，见 README §装载策略） =====================
 * 单文件自含纪律：本块在 P1/P2/P3/T0 四个 .c 里各存一份逐字同源的副本（不引本地头文件）。
 * 装载策略（默认）＝ dlopen 真驱动，候选逐个试到"能枚举出 ≥1 个 platform"才认——照
 *   third_party/opencl-stub/opencl_stub.c:104-124 的实测教训：Android 系统代理 libOpenCL.so
 *   能 dlopen 成功却对 /data 进程返回 0 platform，"dlopen 成功即接受"会误判成无驱动。
 * 候选次序：$PROBE_OCL → "libOpenCL.so" → /vendor/lib64/libOpenCL.so → /system/lib64/libOpenCL.so。
 * 编译期 -DM1_USE_LINK=1 ＝ 依赖 DT_NEEDED 的 libOpenCL.so（链接期用现编 opencl-stub，见
 *   build_probe.sh 的 stub 模式），符号经 dlsym(RTLD_DEFAULT) 解析。 */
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
OCLFN(cl_int, clEnqueueWriteBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *,
                                     cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *,
                                    cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clFinish, (cl_command_queue));
OCLFN(cl_int, clReleaseMemObject, (cl_mem));
OCLFN(cl_int, clReleaseKernel, (cl_kernel));
OCLFN(cl_int, clReleaseProgram, (cl_program));
OCLFN(cl_int, clReleaseCommandQueue, (cl_command_queue));
OCLFN(cl_int, clReleaseContext, (cl_context));
OCLFN(void *, clGetExtensionFunctionAddressForPlatform, (cl_platform_id, const char *));

static void *g_ocl = NULL;              /* dlopen 句柄；M1_USE_LINK 模式为 NULL */
static const char *g_backend = "(linked)";
static fn_clGetExtensionFunctionAddressForPlatform g_eafp;
static cl_platform_id g_plat = NULL;

static void *ocl_sym(const char *n) {
    void *p = NULL;
#ifdef M1_USE_LINK
    p = dlsym(RTLD_DEFAULT, n);
#endif
    if (!p && g_ocl) p = dlsym(g_ocl, n);
    if (!p && g_eafp && g_plat) p = g_eafp(g_plat, n);   /* ICD 形态：向平台要扩展函数地址 */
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
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *) a, y = *(const double *) b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}
/* 中位口径：升序排序后取中位数；偶数个样本取两中间值的算术平均（README §口径）。 */
static double median_of(double *v, int n) {
    qsort(v, (size_t) n, sizeof(double), cmp_double);
    if (n <= 0) return 0.0;
    if (n % 2) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
/* /proc/meminfo 取一项（kB）；照抄 third_party/mesa-kgsl/tools/cl_alloc_probe.c:29-39 口径 */
static size_t meminfo_kb(const char *key) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t v = 0;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, strlen(key)) == 0) { sscanf(line + strlen(key), " %zu", &v); break; }
    }
    fclose(f);
    return v;
}
/* kgsl 时钟/占用采样（只读 sysfs，缺节点则沉默）——照 third_party/mesa-kgsl/tools/cl_bw_probe.c:62-73 */
static void kgsl_clocks(const char *tag) {
    static const char *files[] = {"min_clk_mhz", "max_clk_mhz", "cur_clk_mhz", "gpu_busy_percentage"};
    for (unsigned i = 0; i < sizeof files / sizeof files[0]; ++i) {
        char path[192];
        snprintf(path, sizeof path, "/sys/class/kgsl/kgsl-3d0/%s", files[i]);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        char buf[64];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        if (n) {
            if (buf[n - 1] == '\n') buf[n - 1] = 0;
            printf("CLOCK [%s] %s = %s\n", tag, files[i], buf);
        }
    }
}

static cl_program build_prog(cl_context ctx, cl_device_id dev, const char *src, const char *opts) {
    cl_int e = CL_SUCCESS;
    cl_program p = p_clCreateProgramWithSource(ctx, 1, &src, NULL, &e);
    if (!p) { fprintf(stderr, "FATAL: clCreateProgramWithSource err=%d\n", e); exit(1); }
    e = p_clBuildProgram(p, 1, &dev, opts, NULL, NULL);
    if (e != CL_SUCCESS) {
        char log[4096];
        size_t got = 0;
        if (p_clGetProgramBuildInfo)
            p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log - 1, log, &got);
        log[got] = 0;
        fprintf(stderr, "FATAL: clBuildProgram err=%d\n%s\n", e, log);
        exit(1);
    }
    return p;
}

/* ------------------------------- kernel 源（原样打进日志，口径可审） ------------------------------- */
#if defined(WRITE) && WRITE
static const char *KNAME = "k_write_stream";
static const char *KSRC =
    "__kernel void k_write_stream(__global float4 *a, __global float *sink, const ulong n4)\n"
    "{\n"
    "    const ulong gsz = get_global_size(0);\n"
    "    ulong i = get_global_id(0);\n"
    "    const float4 v = (float4)((float)(i & 1023u) * 0.25f, 1.5f, -2.5f, 3.5f);\n"
    "    for (; i < n4; i += gsz) a[i] = v;\n"   /* 全局写＝可观测副作用，编译器不可消 */
    "    if (v.x == 1.2345e38f) sink[0] = v.y;\n"  /* 永假支：留 sink 参，防整核被当死码 */
    "}\n";
#else
static const char *KNAME = "k_read_stream";
static const char *KSRC =
    "__kernel void k_read_stream(__global const float4 *a, __global float *sink, const ulong n4)\n"
    "{\n"
    "    const ulong gsz = get_global_size(0);\n"
    "    ulong i = get_global_id(0);\n"
    "    float4 s = (float4)(0.0f, 0.0f, 0.0f, 0.0f);\n"
    "    for (; i < n4; i += gsz) s += a[i];\n"
    /* 永假谓词 + sink 写：编译器无法证明 s 无用 ⇒ 读腿不会被优化掉（同 cl_bw_probe.c:80 手法） */
    "    if (s.x + s.y + s.z + s.w == 1.2345e38f) sink[0] = s.x;\n"
    "}\n";
#endif

int main(void) {
    const int chunk_mib = env_int("CHUNK_MIB", 768);
    const int chunks_req = env_int("CHUNKS", 2);
    const int reps = env_int("REPS", 5);
    const int warm = env_int("WARM", 2);
    const int lws_req = env_int("LWS", 256);
    const int gws_req = env_int("GWS", 4096);
    const int chunks_max = 8;
    int chunks = chunks_req < 1 ? 1 : (chunks_req > chunks_max ? chunks_max : chunks_req);
    const size_t want_total = (size_t) 1536u * 1024u * 1024u;   /* 预注册口径：≥1.5GiB working set */
#if defined(WRITE) && WRITE
    const char *mode = "write";
    const char *MODE_UP = "WRITE";
#else
    const char *mode = "read";
    const char *MODE_UP = "READ";
#endif

    /* ---- 装载驱动 ---- */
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
            if (!gpi || rc != CL_SUCCESS || np == 0) {          /* 能开但枚举不出 platform ＝ 假驱动 */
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
    OCL_OPT(clGetExtensionFunctionAddressForPlatform);
    OCL_OPT(clEnqueueFillBuffer); OCL_OPT(clEnqueueWriteBuffer);

    /* ---- 选设备（优先 GPU，退化到任意设备并点名） ---- */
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
    char dname[256] = {0}, dver[128] = {0}, ddrv[128] = {0};
    p_clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof dname - 1, dname, NULL);
    p_clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof dver - 1, dver, NULL);
    p_clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof ddrv - 1, ddrv, NULL);
    cl_ulong max_alloc = 0, gmem = 0;
    cl_uint cu = 0, max_wg = 0;
    p_clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof max_alloc, &max_alloc, NULL);
    p_clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gmem, &gmem, NULL);
    p_clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);
    p_clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof max_wg, &max_wg, NULL);

    printf("P1_CFG mode=%s backend=%s device=\"%s\" version=\"%s\" driver=\"%s\"\n", mode, g_backend, dname, dver, ddrv);
    printf("P1_CFG max_alloc_mib=%llu global_mem_mib=%llu cu=%u max_wg=%u\n",
           (unsigned long long) (max_alloc >> 20), (unsigned long long) (gmem >> 20), cu, max_wg);
    printf("P1_CFG want_chunk_mib=%d want_chunks=%d want_total_mib=%zu warm=%d reps=%d gws=%d lws_req=%d\n",
           chunk_mib, chunks_req, want_total >> 20, warm, reps, gws_req, lws_req);
    printf("P1_CFG mem_available_mib=%zu mem_free_mib=%zu\n", meminfo_kb("MemAvailable:") / 1024, meminfo_kb("MemFree:") / 1024);
    printf("P1_KERNEL_BEGIN\n%sP1_KERNEL_END\n", KSRC);

    cl_int e = CL_SUCCESS;
    cl_context ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &e);
    if (!ctx || e != CL_SUCCESS) { fprintf(stderr, "FATAL: clCreateContext err=%d\n", e); return 1; }
    cl_command_queue q = p_clCreateCommandQueue(ctx, dev, 0, &e);
    if (!q || e != CL_SUCCESS) { fprintf(stderr, "FATAL: clCreateCommandQueue err=%d\n", e); return 1; }

    /* ---- 分块分配：单块超 max_alloc_size 会被驱动拒（CL_INVALID_BUFFER_SIZE），
     *      故按 768MiB×2 组 1.5GiB；驱动仍拒时折半重试并 **响亮点名** 实际 working set。 ---- */
    cl_mem buf[8];
    size_t bytes[8];
    int nbuf = 0;
    size_t total = 0;
    for (int i = 0; i < chunks; ++i) {
        size_t b = (size_t) chunk_mib * 1024u * 1024u;
        cl_mem m = NULL;
        cl_int last_err = CL_SUCCESS;
        while (b >= ((size_t) 16u << 20)) {
            e = CL_SUCCESS;
            m = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, b, NULL, &e);
            if (m && e == CL_SUCCESS) break;
            last_err = e;
            printf("NOTE: clCreateBuffer(%zu MiB) err=%d ⇒ 折半重试\n", b >> 20, e);
            b /= 2;
            m = NULL;
        }
        if (!m) {
            fprintf(stderr, "WARN: 第 %d 块分配失败（末次 err=%d），working set 停在已成的 %d 块 / %zu MiB\n",
                    i + 1, last_err, nbuf, total >> 20);
            break;
        }
        buf[nbuf] = m; bytes[nbuf] = b; total += b; ++nbuf;
        printf("ALLOC chunk=%d mib=%zu\n", nbuf, b >> 20);
    }
    if (nbuf == 0) { fprintf(stderr, "FATAL: 一块都分配不出来\n"); return 1; }
    if (total < want_total)
        printf("WARN: working set %zu MiB < 预注册目标 %zu MiB（读数仍按实测字节出，不外推）\n",
               total >> 20, want_total >> 20);
    else
        printf("P1_CFG working_set_mib=%zu (>= 预注册目标 %zu MiB)\n", total >> 20, want_total >> 20);

    /* sink 小缓冲：只为防 DCE，不计入有效字节 */
    cl_mem sink = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, 4096, NULL, &e);
    if (!sink) { fprintf(stderr, "FATAL: sink 分配 err=%d\n", e); return 1; }

    /* 首灌（令页真实落地 + 读变体读到的是已映射页）：优先 clEnqueueFillBuffer，缺则写腿兜底 */
    {
        float pat = 1.5f;
        for (int i = 0; i < nbuf; ++i) {
            if (p_clEnqueueFillBuffer) {
                e = p_clEnqueueFillBuffer(q, buf[i], &pat, sizeof pat, 0, bytes[i], 0, NULL, NULL);
                if (e != CL_SUCCESS) { fprintf(stderr, "FATAL: fill chunk%d err=%d\n", i, e); return 1; }
            } else {
                if (!p_clEnqueueWriteBuffer) { fprintf(stderr, "FATAL: 无 fill 也无 write 腿，无法首灌\n"); return 1; }
                size_t step = (size_t) 16u << 20;
                void *h = malloc(step);
                if (!h) { fprintf(stderr, "FATAL: 首灌暂存 OOM\n"); return 1; }
                float *hp = (float *) h;
                for (size_t k = 0; k < step / sizeof(float); ++k) hp[k] = pat;
                for (size_t off = 0; off < bytes[i]; off += step) {
                    size_t len = bytes[i] - off < step ? bytes[i] - off : step;
                    e = p_clEnqueueWriteBuffer(q, buf[i], CL_FALSE, off, len, h, 0, NULL, NULL);
                    if (e != CL_SUCCESS) { fprintf(stderr, "FATAL: write chunk%d@%zu err=%d\n", i, off, e); return 1; }
                }
                free(h);
            }
        }
        e = p_clFinish(q);
        if (e != CL_SUCCESS) { fprintf(stderr, "FATAL: 首灌 clFinish err=%d\n", e); return 1; }
    }

    cl_program prog = build_prog(ctx, dev, KSRC, "-O2");
    cl_kernel k = p_clCreateKernel(prog, KNAME, &e);
    if (!k) { fprintf(stderr, "FATAL: clCreateKernel(%s) err=%d\n", KNAME, e); return 1; }
    cl_mem out = sink;
    kgsl_clocks("before");

    double t[32];
    if (reps < 1) { fprintf(stderr, "FATAL: REPS<1\n"); return 1; }
    if (reps > 32) { fprintf(stderr, "NOTE: REPS 钳到 32\n"); }
    int nrep = reps > 32 ? 32 : reps;

    for (int i = 0; i < nbuf; ++i) {
        size_t n4 = bytes[i] / 16;                       /* float4 = 16B */
        cl_ulong n4a = (cl_ulong) n4;
        p_clSetKernelArg(k, 0, sizeof(cl_mem), &buf[i]);
        p_clSetKernelArg(k, 1, sizeof(cl_mem), &out);
        p_clSetKernelArg(k, 2, sizeof(cl_ulong), &n4a);
        size_t gws = (size_t) gws_req;
        size_t lws = (size_t) lws_req;
        if (lws && (gws % lws) != 0) gws = (gws / lws) * lws;
        if (max_wg && lws > max_wg) lws = max_wg;
        if (lws == 0 || (max_wg && lws > max_wg)) lws = 0;   /* 0 ⇒ 交驱动选 */

        double sample[32];
        for (int r = -warm; r < nrep; ++r) {
            double t0 = now_s();
            e = p_clEnqueueNDRangeKernel(q, k, 1, NULL, &gws, lws ? &lws : NULL, 0, NULL, NULL);
            if (e != CL_SUCCESS) { fprintf(stderr, "FATAL: enqueue chunk%d err=%d\n", i, e); return 1; }
            e = p_clFinish(q);
            if (e != CL_SUCCESS) { fprintf(stderr, "FATAL: finish chunk%d err=%d\n", i, e); return 1; }
            double dt = now_s() - t0;
            if (r >= 0) {
                if (r < 32) sample[r] = dt;
                printf("BW_%s chunk=%d run=%d wall_ms=%.3f bytes=%zu gws=%zu lws=%zu GB/s=%.2f\n",
                       MODE_UP,
                       i + 1, r + 1, dt * 1e3, bytes[i], gws, lws, (double) bytes[i] / dt / 1e9);
            }
        }
        t[i] = median_of(sample, nrep);                   /* 该块的独立中位（诊断用） */
        printf("BW_%s chunk=%d MEDIAN wall_ms=%.3f GB/s=%.2f\n",
               MODE_UP,
               i + 1, t[i] * 1e3, (double) bytes[i] / t[i] / 1e9);
    }

    /* 合轮：一轮 = 依次扫完所有块，有效字节 = Σ bytes（working set 整体过一遍 DRAM） */
    double round[32];
    for (int r = -warm; r < nrep; ++r) {
        double t0 = now_s();
        for (int i = 0; i < nbuf; ++i) {
            size_t n4 = bytes[i] / 16;
            cl_ulong n4a = (cl_ulong) n4;
            size_t gws = (size_t) gws_req, lws = (size_t) lws_req;
            if (lws && (gws % lws) != 0) gws = (gws / lws) * lws;
            if (max_wg && lws > max_wg) lws = max_wg;
            if (lws == 0 || (max_wg && lws > max_wg)) lws = 0;
            p_clSetKernelArg(k, 0, sizeof(cl_mem), &buf[i]);
            p_clSetKernelArg(k, 1, sizeof(cl_mem), &out);
            p_clSetKernelArg(k, 2, sizeof(cl_ulong), &n4a);
            e = p_clEnqueueNDRangeKernel(q, k, 1, NULL, &gws, lws ? &lws : NULL, 0, NULL, NULL);
            if (e != CL_SUCCESS) { fprintf(stderr, "FATAL: 合轮 enqueue err=%d\n", e); return 1; }
        }
        e = p_clFinish(q);
        if (e != CL_SUCCESS) { fprintf(stderr, "FATAL: 合轮 finish err=%d\n", e); return 1; }
        double dt = now_s() - t0;
        if (r >= 0 && r < 32) round[r] = dt;
        if (r >= 0)
            printf("BW_%s_full run=%d wall_ms=%.3f bytes=%zu GB/s=%.2f\n",
                   MODE_UP, r + 1, dt * 1e3, total, (double) total / dt / 1e9);
    }
    double med = median_of(round, nrep);
    double gbps = (double) total / med / 1e9;
    printf("BW_%s_full MEDIAN wall_ms=%.3f bytes=%zu GB/s=%.2f samples=%d\n",
           MODE_UP, med * 1e3, total, gbps, nrep);
    kgsl_clocks("after");

    /* 机读结论行（run_m1.sh 的 SUMMARY 与裁决会对这一行；阈值正本见 README） */
    printf("P1_RESULT mode=%s working_set_mib=%zu median_gbps=%.2f reps=%d warm=%d\n",
           mode, total >> 20, gbps, nrep, warm);

    for (int i = 0; i < nbuf; ++i) p_clReleaseMemObject(buf[i]);
    p_clReleaseMemObject(sink);
    p_clReleaseKernel(k);
    p_clReleaseProgram(prog);
    p_clReleaseCommandQueue(q);
    p_clReleaseContext(ctx);
    printf("P1_DONE\n");
    return 0;
}
