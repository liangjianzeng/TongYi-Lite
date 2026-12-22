/* P2_multiblock.c — Strata 第二引擎 M1 探针包 · P2：多块 cl_mem 并存池
 *
 * 出处：docs/性能计划_GPU主导15tps_分期施工_20261215.md §4.1 预注册表 P2 行 + §5.1（分块池心智）
 *       docs/复盘评估_Strata_OpenCL多轮优化_20261215.md §2·L2「1024MiB 误读＝本案最贵的单点决策」：
 *       驱动 CL_DEVICE_MAX_MEM_ALLOC_SIZE=1024MiB 是**单块**上限而非驻留上限；M2 的多块 RAM
 *       专家池（512MiB×N，目标 4-6GiB）能否成立，全靠本探针定谳（复盘 §5·P1 决策闭账 P2）。
 * 判据（预注册，**唯一正本在 README.md「M1 预注册判据表」**）：
 *       绿 全成功 ｜ 黄 总量成功但 >4GiB 触顶 ｜ 红 多块并存失败
 * 本探针只出数，不写结论。
 *
 * 方法（任务书口径）：依次创建 512MiB×N 块（N 从 1 递增到失败或 MAX_BLOCKS=20）。
 *   每块：clEnqueueWriteBuffer(1MiB pattern, CL_TRUE) → clFinish → clEnqueueReadBuffer(1MiB) → 逐 uint 校验。
 *   **全部已建块持有到结束不释放**（＝"并存"这一问的正身），末尾再做一次全池复验
 *   （复验抓的是"后建的块把先建块的内容顶掉/踩掉"这类驱动侧池化行为），最后统一释放。
 * 口径：total_mib = 成功并存的最大块数 × 实测块大小（MiB，1MiB=1048576B）；
 *       时间戳为 CLOCK_MONOTONIC；"成功"＝ create 成功 ∧ 写腿 err=0 ∧ 读腿 err=0 ∧ 1MiB 全字校验通过。
 *
 * 用法（设备上）：
 *   ./P2_multiblock                                  512MiB×N，N≤20
 *   BLOCK_MIB=1024 MAX_BLOCKS=8 ./P2_multiblock      复刻计划 §4.1 的 8×1GiB 表述
 *   VERIFY_KIB=4096 BLOCK_MIB=256 MAX_BLOCKS=32 ./P2_multiblock
 * 退出码：0 出数（成功与否都算出数）/ 2 选不到设备 / 4 驱动装载失败 / 1 运行期失败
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
OCLFN(cl_int, clEnqueueWriteBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *,
                                     cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *,
                                    cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clFinish, (cl_command_queue));
OCLFN(cl_int, clReleaseMemObject, (cl_mem));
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
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}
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
static const char *cl_err_name(cl_int e) {
    switch (e) {
        case CL_SUCCESS: return "CL_SUCCESS";
        case CL_INVALID_BUFFER_SIZE: return "CL_INVALID_BUFFER_SIZE";
        case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
        case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
        case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
        case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
        case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
        default: return "";
    }
}
/* 第 blk 块、第 i 个 uint 的校验图案：块号与偏移都进哈希（换块/错位都能抓） */
static uint32_t pattern_of(int blk, size_t i) {
    uint64_t x = ((uint64_t) (unsigned) blk << 32) ^ (uint64_t) i ^ 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (uint32_t) (x & 0xFFFFFFFFu);
}

int main(void) {
    /* [lead 修正 2026-12-15] 行缓冲逐行落盘：首跑被内核 kill（rc=137）时 4KB 块缓冲里的
     * 全部 BLOCK 进度随波沉没（evidence p2_crimescene.txt）。逐行 flush 后中途死也留现场。 */
    setvbuf(stdout, NULL, _IOLBF, 0);
    int block_mib = env_int("BLOCK_MIB", 512);
    const int max_blocks = env_int("MAX_BLOCKS", 20);
    const int verify_kib = env_int("VERIFY_KIB", 1024);
    const int keep = env_int("KEEP_ALIVE", 1);            /* 1 = 并存到结束（P2 的正身） */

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
    OCL_REQ(clEnqueueWriteBuffer); OCL_REQ(clEnqueueReadBuffer); OCL_REQ(clFinish);
    OCL_REQ(clReleaseMemObject); OCL_REQ(clReleaseCommandQueue); OCL_REQ(clReleaseContext);
    OCL_OPT(clGetExtensionFunctionAddressForPlatform);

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
    cl_ulong max_alloc = 0;
    p_clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof dname - 1, dname, NULL);
    p_clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof max_alloc, &max_alloc, NULL);
    cl_ulong gmem = 0;
    p_clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gmem, &gmem, NULL);

    if (block_mib < 1) block_mib = 1;
    const size_t max_alloc_mib = (size_t) (max_alloc >> 20);
    if (max_alloc && (size_t) block_mib > max_alloc_mib) {
        printf("WARN: 请求块 %d MiB > CL_DEVICE_MAX_MEM_ALLOC_SIZE(%zu MiB) ⇒ 钳到上限（单块上限≠驻留上限，复盘 §2·L2）\n",
               block_mib, max_alloc_mib);
        block_mib = (int) max_alloc_mib;
    }
    const size_t blk_bytes = (size_t) block_mib * 1024u * 1024u;
    const size_t ver_bytes = (size_t) verify_kib * 1024u;
    if (ver_bytes > blk_bytes) { fprintf(stderr, "FATAL: VERIFY_KIB 超过块大小\n"); return 1; }

    printf("P2_CFG backend=%s device=\"%s\" block_mib=%d max_blocks=%d verify_kib=%d keep_alive=%d\n",
           g_backend, dname, block_mib, max_blocks, verify_kib, keep);
    printf("P2_CFG max_alloc_mib=%zu global_mem_mib=%zu mem_available_mib=%zu mem_free_mib=%zu\n",
           max_alloc_mib, gmem >> 20, meminfo_kb("MemAvailable:") / 1024, meminfo_kb("MemFree:") / 1024);

    cl_int e = CL_SUCCESS;
    cl_context ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &e);
    if (!ctx || e != CL_SUCCESS) { fprintf(stderr, "FATAL: clCreateContext err=%d\n", e); return 1; }
    cl_command_queue q = p_clCreateCommandQueue(ctx, dev, 0, &e);
    if (!q || e != CL_SUCCESS) { fprintf(stderr, "FATAL: clCreateCommandQueue err=%d\n", e); return 1; }

    uint32_t *hbuf = (uint32_t *) malloc(ver_bytes);
    uint32_t *rbuf = (uint32_t *) malloc(ver_bytes);
    if (!hbuf || !rbuf) { fprintf(stderr, "FATAL: 校验暂存 OOM\n"); return 1; }

    cl_mem *pool = (cl_mem *) calloc((size_t) max_blocks, sizeof(cl_mem));
    if (!pool) { fprintf(stderr, "FATAL: pool 数组 OOM\n"); return 1; }

    int built = 0;
    size_t resident_bytes = 0;
    int stop_reason_none = 1;
    for (int i = 0; i < max_blocks; ++i) {
        size_t t0 = now_s();
        e = CL_SUCCESS;
        cl_mem m = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, blk_bytes, NULL, &e);
        double create_ms = (now_s() - t0) * 1e3;
        if (!m || e != CL_SUCCESS) {
            printf("BLOCK i=%d ok=0 stage=create err=%d %s create_ms=%.1f resident_mib=%zu mem_available_mib=%zu\n",
                   i + 1, e, cl_err_name(e), create_ms, resident_bytes >> 20, meminfo_kb("MemAvailable:") / 1024);
            stop_reason_none = 0;
            break;
        }
        /* 写 1MiB pattern（块首），阻塞落卡 */
        for (size_t k = 0; k < ver_bytes / sizeof(uint32_t); ++k) hbuf[k] = pattern_of(i + 1, k);
        t0 = now_s();
        e = p_clEnqueueWriteBuffer(q, m, CL_TRUE, 0, ver_bytes, hbuf, 0, NULL, NULL);
        double write_ms = (now_s() - t0) * 1e3;
        if (e != CL_SUCCESS) {
            printf("BLOCK i=%d ok=0 stage=write err=%d %s write_ms=%.1f resident_mib=%zu mem_available_mib=%zu\n",
                   i + 1, e, cl_err_name(e), write_ms, resident_bytes >> 20, meminfo_kb("MemAvailable:") / 1024);
            p_clReleaseMemObject(m);
            stop_reason_none = 0;
            break;
        }
        e = p_clFinish(q);
        if (e != CL_SUCCESS) {
            printf("BLOCK i=%d ok=0 stage=finish err=%d %s resident_mib=%zu\n",
                   i + 1, e, cl_err_name(e), resident_bytes >> 20);
            p_clReleaseMemObject(m);
            stop_reason_none = 0;
            break;
        }
        /* 读回校验 */
        memset(rbuf, 0, ver_bytes);
        t0 = now_s();
        e = p_clEnqueueReadBuffer(q, m, CL_TRUE, 0, ver_bytes, rbuf, 0, NULL, NULL);
        double read_ms = (now_s() - t0) * 1e3;
        size_t bad = 0, first_bad = 0;
        if (e == CL_SUCCESS) {
            for (size_t k = 0; k < ver_bytes / sizeof(uint32_t); ++k)
                if (rbuf[k] != hbuf[k]) { if (!bad) first_bad = k; ++bad; }
            e = p_clFinish(q);
        }
        if (e != CL_SUCCESS || bad) {
            printf("BLOCK i=%d ok=0 stage=verify err=%d %s mismatch=%zu first_idx=%zu read_ms=%.1f resident_mib=%zu\n",
                   i + 1, e, cl_err_name(e), bad, first_bad, read_ms, resident_bytes >> 20);
            p_clReleaseMemObject(m);
            stop_reason_none = 0;
            break;
        }
        pool[built] = m;
        resident_bytes += blk_bytes;
        ++built;
        printf("BLOCK i=%d ok=1 create_ms=%.1f write_ms=%.1f read_ms=%.1f verify=PASS words=%zu resident_mib=%zu mem_available_mib=%zu\n",
               i + 1, create_ms, write_ms, read_ms, ver_bytes / sizeof(uint32_t),
               resident_bytes >> 20, meminfo_kb("MemAvailable:") / 1024);
        if (!keep) { p_clReleaseMemObject(m); pool[built - 1] = NULL; resident_bytes -= blk_bytes; }
    }

    /* 全池复验：所有已建块**同时在场**时再逐块读回 1MiB 对图案。
     * 这一趟才是"多块并存"的真判据（前一趟只证明"当前这块能用"）。 */
    int reverify_bad = 0;
    if (keep && built > 0) {
        for (int i = 0; i < built; ++i) {
            memset(rbuf, 0, ver_bytes);
            e = p_clEnqueueReadBuffer(q, pool[i], CL_TRUE, 0, ver_bytes, rbuf, 0, NULL, NULL);
            size_t bad = 0;
            if (e == CL_SUCCESS) {
                for (size_t k = 0; k < ver_bytes / sizeof(uint32_t); ++k)
                    if (rbuf[k] != pattern_of(i + 1, k)) ++bad;
                e = p_clFinish(q);
            }
            if (e != CL_SUCCESS || bad) {
                printf("REVERIFY i=%d ok=0 err=%d %s mismatch=%zu\n", i + 1, e, cl_err_name(e), bad);
                ++reverify_bad;
            } else {
                printf("REVERIFY i=%d ok=1\n", i + 1);
            }
        }
    }

    for (int i = 0; i < built; ++i) if (pool[i]) p_clReleaseMemObject(pool[i]);
    free(pool);
    free(hbuf);
    free(rbuf);
    p_clReleaseCommandQueue(q);
    p_clReleaseContext(ctx);

    const size_t total_mib = resident_bytes >> 20;
    /* 机读结论行（任务书指定格式，run_m1.sh SUMMARY 与裁决会读这行） */
    printf("POOL_RESULT total_blocks=%d total_mib=%zu\n", built, total_mib);
    printf("P2_RESULT block_mib=%d blocks=%d total_mib=%zu reverify_bad=%d stop_reason=%s "
           "reached_4gib=%d reached_6gib=%d mem_available_mib_after=%zu\n",
           block_mib, built, total_mib, reverify_bad, stop_reason_none ? "max_blocks_reached" : "first_failure",
           total_mib >= 4096 ? 1 : 0, total_mib >= 6144 ? 1 : 0, meminfo_kb("MemAvailable:") / 1024);
    printf("P2_DONE\n");
    return 0;
}
