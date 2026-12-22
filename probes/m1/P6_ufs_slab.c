/* P6_ufs_slab.c — Strata 第二引擎 M1 探针包 · P6：UFS slab 模式随机读（SSD 备胎位地板）
 *
 * 出处：docs/性能计划_GPU主导15tps_分期施工_20261215.md §4.1 预注册表 P6 行
 *       docs/复盘评估_Strata_OpenCL多轮优化_20261215.md §0-1「91% 专家在 SSD 的 UFS 地板单独把上限钉在
 *       ≈3 t/s（301MB ÷ 0.95-1.3GB/s）」；§2·L2（ring 换入形态）。
 * 判据（预注册，**唯一正本在 README.md「M1 预注册判据表」**）：
 *       绿 ≥0.9 GB/s 且 p95 <3ms ｜ 黄 0.5-0.9 ｜ 红 <0.5（SSD 备胎位也收紧 f 下限）
 * 本探针只出数，不写结论。
 *
 * 读形态（对齐引擎 third_party/strata/engine/src/q4lite/q4_ssd_tier.cu 的 stage()）：
 *   q4_ssd_tier.cu:196-205 = 每层把本层 miss 的专家**一次性全部 submit**（preadv 同型），再统一 wait；
 *   每次读 len = body_bytes 上对齐到扇区（align = max(4096, sector)）；偏移 = file_base + file_off[k]。
 *   本探针据此取：256MiB 代理文件、320 次 × 1600KiB（=400×4096，4KiB 对齐，≈1.6MB）随机读、
 *   固定种子（可复现）、单线程与 4 线程两档（4 线程＝"同层多读并发"的近似）。
 * 冷态口径：优先 O_DIRECT（裸设备路径，绕页缓存）；驱动/文件系统不支持时退化
 *   buffered + 每读前 posix_fadvise(POSIX_FADV_DONTNEED) 逐块逼近冷（任务书口径），并在输出点名 mode。
 *   每档开跑前对整文件再 fadvise(DONTNEED) 一次；能写 /proc/sys/vm/drop_caches 就 sync+drop（root 才有权限，
 *   失败只 NOTE 不致命）。
 * 口径：GB/s = 实际读到的字节 ÷ 该档墙钟（含 submit+wait 全过程）；p50/p95 = **单次 pread 调用**延迟分位；
 *       1600KiB = 1638400 B（4096 的整数倍；"1.6MiB"是任务书近似说法，此处以字节数为准）。
 *
 * 用法（设备上）：
 *   ./P6_ufs_slab [文件路径]                     默认 /data/local/tmp/m1/p6_slab.bin（缺则自动建）
 *   FILE_MB=256 SLAB_BYTES=1638400 READS=320 THREADS=1,4 SEED=20261215 ./P6_ufs_slab
 *   ./P6_ufs_slab /data/local/tmp/m1/model.bin 32     末位数字＝读次数（任务书便捷式）
 *   RECREATE=1 ./P6_ufs_slab                     强制重建代理文件
 * 退出码：0 出数 / 1 运行期失败（文件建不出来等）
 *
 * 编译：bash build_probe.sh android（需 -pthread）
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define DEF_PATH "/data/local/tmp/m1/p6_slab.bin"
#define DEF_FILE_MB 256
#define DEF_SLAB_BYTES 1638400          /* 1600KiB = 400 × 4096，扇区对齐（引擎 align=max(4096,sector) 同型） */
#define DEF_READS 320
#define DEF_SEED 20261215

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
/* 分位口径：升序后取第 ceil(p*n) 个（1-based）；n=0 返 0 */
static double percentile(double *v, int n, double p) {
    if (n <= 0) return 0.0;
    qsort(v, (size_t) n, sizeof(double), cmp_double);
    int idx = (int) (p * (double) n + 0.999999);
    if (idx < 1) idx = 1;
    if (idx > n) idx = n;
    return v[idx - 1];
}
static double median_of(double *v, int n) {
    if (n <= 0) return 0.0;
    qsort(v, (size_t) n, sizeof(double), cmp_double);
    if (n % 2) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
/* xorshift64*：固定种子 ⇒ 偏移序列可复现（A/B 可比） */
static uint64_t g_rng;
static void rng_seed(uint64_t s) { g_rng = s ? s : 0x2545F4914F6CDD1Dull; }
static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1Dull;
}

typedef struct {
    int fd;
    int cold_buffered;                  /* 1 = 每读前 fadvise(DONTNEED) 逼近冷 */
    size_t slab;
    off_t file_bytes;
    size_t slots;                       /* 文件内可放的 slab 槽数 */
    const size_t *offs;                 /* 本线程负责的偏移子表 */
    int n;
    double *lat;                        /* 每次 pread 的秒数 */
    int ok, err, shortread;
    size_t bytes;
} job_t;

static void *job_run(void *vp) {
    job_t *J = (job_t *) vp;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, J->slab) != 0 || !buf) { J->ok = 0; J->err = ENOMEM; return NULL; }
    for (int i = 0; i < J->n; ++i) {
        if (J->cold_buffered) posix_fadvise(J->fd, (off_t) J->offs[i], (off_t) J->slab, POSIX_FADV_DONTNEED);
        double t0 = now_s();
        ssize_t got = 0, done = 0;
        while (done < (ssize_t) J->slab) {
            got = pread(J->fd, (char *) buf + done, (size_t) (J->slab - (size_t) done), (off_t) J->offs[i] + (off_t) done);
            if (got < 0) {
                if (errno == EINTR) continue;
                J->err = errno;
                break;
            }
            if (got == 0) { J->shortread++; break; }
            done += got;
        }
        if (J->lat) J->lat[i] = now_s() - t0;
        if (done == (ssize_t) J->slab) { J->ok++; J->bytes += (size_t) done; }
    }
    free(buf);
    return NULL;
}

/* 跑一档：threads 个线程并发跑完 reads 次读（读按 round-robin 分给线程） */
static void run_pass(const char *label, int fd, int cold_buffered, int threads, const size_t *offs,
                     int reads, size_t slab, size_t file_bytes) {
    pthread_t th[8];
    job_t jobs[8];
    double *lat[8];
    if (threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    memset(jobs, 0, sizeof jobs);
    memset(lat, 0, sizeof lat);
    for (int t = 0; t < threads; ++t) {
        int n = reads / threads + (t < reads % threads ? 1 : 0);
        jobs[t].fd = fd;
        jobs[t].cold_buffered = cold_buffered;
        jobs[t].slab = slab;
        jobs[t].file_bytes = (off_t) file_bytes;
        jobs[t].n = n;
        lat[t] = (double *) malloc((size_t) (n > 0 ? n : 1) * sizeof(double));
        jobs[t].lat = lat[t];
    }
    /* 线程按 stride 取偏移：为保持"同一序列"，给每线程单独构造子表 */
    size_t *sub[8];
    for (int t = 0; t < threads; ++t) {
        int n = jobs[t].n;
        sub[t] = (size_t *) malloc((size_t) (n > 0 ? n : 1) * sizeof(size_t));
        for (int i = 0; i < n; ++i) sub[t][i] = offs[(size_t) t + (size_t) i * (size_t) threads];
        jobs[t].offs = sub[t];
    }

    posix_fadvise(fd, 0, (off_t) file_bytes, POSIX_FADV_DONTNEED);   /* 整文件先逐出（逼近冷） */
    double t0 = now_s();
    for (int t = 0; t < threads; ++t) {
        if (pthread_create(&th[t], NULL, job_run, &jobs[t]) != 0) { jobs[t].err = EAGAIN; threads = t; break; }
    }
    for (int t = 0; t < threads; ++t) pthread_join(th[t], NULL);
    double wall = now_s() - t0;

    double *all = (double *) malloc((size_t) (reads > 0 ? reads : 1) * sizeof(double));
    int an = 0, ok = 0, errc = 0, shrt = 0, last_errno = 0;
    size_t bytes = 0;
    for (int t = 0; t < threads; ++t) {
        for (int i = 0; i < jobs[t].n && an < reads; ++i) all[an++] = jobs[t].lat[i];
        ok += jobs[t].ok;
        errc += (jobs[t].n - jobs[t].ok);
        shrt += jobs[t].shortread;
        if (jobs[t].err) last_errno = jobs[t].err;
        bytes += jobs[t].bytes;
        free(lat[t]);
        free(sub[t]);
    }
    double p50 = percentile(all, an, 0.50), p95 = percentile(all, an, 0.95), med = median_of(all, an);
    double gbps = wall > 0 ? (double) bytes / wall / 1e9 : 0.0;
    printf("P6_PASS mode=%s threads=%d reads=%d ok=%d err=%d short=%d errno=%d slab_bytes=%zu "
           "total_bytes=%zu wall_ms=%.1f GB/s=%.3f p50_ms=%.3f p95_ms=%.3f median_ms=%.3f\n",
           label, threads, reads, ok, errc, shrt, last_errno, slab, bytes, wall * 1e3, gbps,
           p50 * 1e3, p95 * 1e3, med * 1e3);
    free(all);
}

static int build_file(const char *path, size_t bytes) {
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) { fprintf(stderr, "FATAL: 建文件 %s 失败: %s\n", path, strerror(errno)); return 0; }
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, (size_t) 4 << 20) != 0 || !buf) { close(fd); return 0; }
    unsigned char *b = (unsigned char *) buf;
    for (size_t i = 0; i < ((size_t) 4 << 20); ++i) b[i] = (unsigned char) (i * 31u + 7u);
    size_t done = 0;
    while (done < bytes) {
        size_t want = bytes - done < ((size_t) 4 << 20) ? bytes - done : ((size_t) 4 << 20);
        ssize_t w = write(fd, buf, want);
        if (w <= 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "FATAL: 写文件失败 @%zu: %s\n", done, strerror(errno));
            free(buf);
            close(fd);
            return 0;
        }
        done += (size_t) w;
    }
    fsync(fd);
    free(buf);
    close(fd);
    return 1;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);   /* [lead 2026-12-15] 行缓冲：中途被 kill 也留现场 */
    const char *path = DEF_PATH;
    int reads_cli = -1;
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] >= '0' && argv[i][0] <= '9') reads_cli = atoi(argv[i]);
        else path = argv[i];
    }
    const int file_mb = env_int("FILE_MB", DEF_FILE_MB);
    const size_t file_bytes = (size_t) file_mb * 1024u * 1024u;
    size_t slab = (size_t) env_int("SLAB_BYTES", DEF_SLAB_BYTES);
    slab = (slab / 4096) * 4096;                       /* 强制 4KiB 对齐（O_DIRECT 前置条件） */
    if (slab < 4096) slab = 4096;
    int reads = reads_cli > 0 ? reads_cli : env_int("READS", DEF_READS);
    const uint64_t seed = (uint64_t) env_int("SEED", DEF_SEED);
    const int recreate = env_int("RECREATE", 0);

    if (reads < 1) reads = 1;
    if (reads > 400000) reads = 400000;

    struct stat st;
    int have = (stat(path, &st) == 0 && S_ISREG(st.st_mode));
    if (recreate || !have || (size_t) st.st_size < file_bytes) {
        printf("P6_NOTE action=build path=%s bytes=%zu reason=%s\n", path, file_bytes,
               recreate ? "RECREATE=1" : (!have ? "missing" : "too_small"));
        if (!build_file(path, file_bytes)) return 1;
    }
    const size_t slots = file_bytes / slab;
    if (slots == 0) { fprintf(stderr, "FATAL: 文件比一个 slab 还小\n"); return 1; }

    printf("P6_CFG path=%s file_mib=%zu slab_bytes=%zu slots=%zu reads=%d seed=%llu align=4096 "
           "threshold_source=README_P6_row\n", path, file_bytes >> 20, slab, slots, reads,
           (unsigned long long) seed);

    /* 偏移表：槽对齐随机（有放回）＝引擎 ring 复用同一批槽的形态 */
    size_t *offs = (size_t *) malloc((size_t) reads * sizeof(size_t));
    if (!offs) return 1;
    rng_seed(seed);
    size_t dup = 0;
    for (int i = 0; i < reads; ++i) {
        size_t slot = (size_t) ((rng_next() >> 33) % (uint64_t) slots);
        offs[i] = slot * slab;
        if (i > 0 && offs[i] == offs[i - 1]) ++dup;
    }
    printf("P6_CFG offset_plan=slot_aligned_random_with_replacement adjacent_dup=%zu\n", dup);

    /* 能 drop 缓存就 drop（root 才成，失败只 NOTE） */
    {
        sync();
        FILE *f = fopen("/proc/sys/vm/drop_caches", "w");
        if (f) { fprintf(f, "3\n"); fclose(f); printf("P6_NOTE drop_caches=ok\n"); }
        else printf("P6_NOTE drop_caches=skipped (%s)\n", strerror(errno));
    }

    /* 档 1：O_DIRECT（若支持） */
    int fd_direct = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd_direct < 0)
        printf("P6_PASS mode=direct skipped=1 reason=open_EINVAL_%d（本 fs 不支持 O_DIRECT ⇒ 走 fadvise 逼近冷）\n",
               errno);
    else {
        run_pass("direct", fd_direct, 0, 1, offs, reads, slab, file_bytes);   /* 单线程档 */
        run_pass("direct", fd_direct, 0, 4, offs, reads, slab, file_bytes);   /* 4 线程档（同层多读并发近似） */
        close(fd_direct);
    }
    /* 档 2：buffered + 每读前 DONTNEED 逼近冷 */
    int fd_buf = open(path, O_RDONLY | O_CLOEXEC);
    if (fd_buf < 0) { fprintf(stderr, "FATAL: 打不开 %s: %s\n", path, strerror(errno)); free(offs); return 1; }
    posix_fadvise(fd_buf, 0, (off_t) file_bytes, POSIX_FADV_RANDOM);
    run_pass("cold_buffered", fd_buf, 1, 1, offs, reads, slab, file_bytes);
    run_pass("cold_buffered", fd_buf, 1, 4, offs, reads, slab, file_bytes);
    close(fd_buf);
    free(offs);

    printf("P6_RESULT reads=%d slab_bytes=%zu total_bytes=%llu (判据＝GB/s 与 p95，正本见 README 预注册表 P6 行)\n",
           reads, slab, (unsigned long long) ((unsigned long long) reads * (unsigned long long) slab));
    printf("P6_DONE\n");
    return 0;
}
