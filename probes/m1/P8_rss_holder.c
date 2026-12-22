/* P8_rss_holder.c — Strata 第二引擎 M1 探针包 · P8 的被测体（RSS 持有者）
 *
 * 为什么需要它：P8 的 soak 由 P8_lmk_soak.sh（host 侧 adb 驱动）采样，但"把 RSS 顶到 11-13GiB 并驻留
 *   30min"必须有个真进程做载体——shell 侧没有可复用的匿名页持有工具（toybox 无此能力），故自含一支。
 * 判据（预注册，**唯一正本在 README.md「M1 预注册判据表」**P8 行）：无 kill 绿 / 有 kill 可缓解 黄 / 必死 红；
 *   本体只负责"持有 + 自报 RSS + 正常退出写 done 标记"，kill 与否由 soak 脚本按 done 标记与存活判定。
 *
 * 用法（设备上，通常由 P8_lmk_soak.sh 拉起）：
 *   ./P8_rss_holder <target_mib> <hold_s>
 *   HOLDER_SAMPLE_S=30 HOLDER_DONE=/data/local/tmp/m1/p8_done ./P8_rss_holder 12288 1800
 * 环境变量：
 *   HOLDER_SAMPLE_S  自报 RSS 的采样间隔秒（默认 30）
 *   HOLDER_DONE      正常退出时写的 done 标记文件路径（缺省 ./p8_done）
 *   HOLDER_STEP      touch 步长字节（默认 4096＝逐页；调大可加速预热）
 *   HOLDER_CHUNK_MIB 每次 mmap 的块大小（默认 256，分块 mmap 便于观察爬升）
 * 退出码：0 正常完成 / 1 参数或资源失败
 *
 * 编译：bash build_probe.sh android
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_term = 0;
static void on_term(int sig) { (void) sig; g_term = 1; }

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
/* 自身 RSS（MiB）：/proc/self/statm 第 2 字段＝resident pages */
static size_t self_rss_mib(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long size = 0, resident = 0;
    int got = fscanf(f, "%lu %lu", &size, &resident);
    fclose(f);
    if (got < 2) return 0;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 4096;
    return (size_t) ((resident * (unsigned long) ps) >> 20);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);   /* [lead 2026-12-15] 行缓冲：中途被 kill 也留现场 */
    if (argc < 3) {
        fprintf(stderr, "用法: %s <target_mib> <hold_s>   (env: HOLDER_SAMPLE_S/HOLDER_DONE/HOLDER_STEP/HOLDER_CHUNK_MIB)\n",
                argv[0]);
        return 1;
    }
    int target_mib = atoi(argv[1]);
    int hold_s = atoi(argv[2]);
    if (target_mib < 16 || target_mib > 15000) { fprintf(stderr, "FATAL: target_mib 越界（16..15000）\n"); return 1; }
    if (hold_s < 1) { fprintf(stderr, "FATAL: hold_s < 1\n"); return 1; }
    const int sample_s = env_int("HOLDER_SAMPLE_S", 30);
    const long step = (long) env_int("HOLDER_STEP", 4096);
    const int chunk_mib = env_int("HOLDER_CHUNK_MIB", 256);
    const char *done = getenv("HOLDER_DONE");
    if (!done || !*done) done = "./p8_done";

    signal(SIGTERM, on_term);
    signal(SIGINT, on_term);

    const size_t total = (size_t) target_mib * 1024u * 1024u;
    const size_t chunk = (size_t) chunk_mib * 1024u * 1024u;
    printf("HOLDER_BEGIN pid=%d target_mib=%d hold_s=%d sample_s=%d step=%ld chunk_mib=%d done=%s\n",
           (int) getpid(), target_mib, hold_s, sample_s, step, chunk_mib, done);
    fflush(stdout);

    /* 分块 mmap + touch：每块落页后即自报一次，方便从日志看 RSS 爬升曲线 */
    void *map[64];
    size_t map_sz[64];
    int nmap = 0;
    size_t touched = 0;
    size_t max_rss_mib = 0;
    const double t_start = now_s();
    while (touched < total && nmap < 64 && !g_term) {
        size_t want = total - touched < chunk ? total - touched : chunk;
        void *p = mmap(NULL, want, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            printf("HOLDER_MMAP_FAIL want_mib=%zu errno=%d (%s) touched_mib=%zu\n",
                   want >> 20, errno, strerror(errno), touched >> 20);
            fflush(stdout);
            break;
        }
        map[nmap] = p; map_sz[nmap] = want; ++nmap;
        volatile unsigned char *b = (volatile unsigned char *) p;
        for (size_t i = 0; i < want && !g_term; i += (size_t) (step > 0 ? step : 4096)) b[i] = (unsigned char) (i & 0xFF);
        touched += want;
        size_t rss = self_rss_mib();
        if (rss > max_rss_mib) max_rss_mib = rss;
        printf("HOLDER_CHUNK idx=%d chunk_mib=%zu touched_mib=%zu rss_mib=%zu\n",
               nmap - 1, want >> 20, touched >> 20, rss);
        fflush(stdout);
    }
    if (touched == 0) { fprintf(stderr, "FATAL: 一页都没驻上\n"); return 1; }

    /* 驻留阶段：按 sample_s 自报 RSS（soak 脚本同时从外部采 dumpsys/PSI/lmkd） */
    size_t rss = self_rss_mib();
    if (rss > max_rss_mib) max_rss_mib = rss;
    printf("HOLDER_RSS rss_mib=%zu target_mib=%d t_s=0\n", rss, target_mib);
    fflush(stdout);
    int sampled = 0;
    while (!g_term) {
        double el = now_s() - t_start;
        if (el >= (double) hold_s) break;
        /* 睡到下一个采样点（分段睡，SIGTERM 能及时回） */
        for (int s = 0; s < sample_s && !g_term; ++s) {
            struct timespec ts = {0, 100 * 1000 * 1000};
            nanosleep(&ts, NULL);
            if (now_s() - t_start >= (double) hold_s) break;
        }
        rss = self_rss_mib();
        if (rss > max_rss_mib) max_rss_mib = rss;
        printf("HOLDER_RSS rss_mib=%zu target_mib=%d t_s=%d\n", rss, target_mib, (int) (now_s() - t_start));
        fflush(stdout);
        ++sampled;
    }

    int rc = 0;
    if (g_term) {
        printf("HOLDER_SIGTERM received t_s=%d max_rss_mib=%zu\n", (int) (now_s() - t_start), max_rss_mib);
        fflush(stdout);
        rc = 0;                                     /* 外部收工＝正常结束（不是被 LMK 杀） */
    } else {
        printf("HOLDER_HOLD_DONE held_s=%d samples=%d max_rss_mib=%zu\n", (int) (now_s() - t_start), sampled, max_rss_mib);
    }
    for (int i = 0; i < nmap; ++i) munmap(map[i], map_sz[i]);
    /* done 标记＝"我是正常走完的"；soak 见不到它且进程已消失 ⇒ 判被杀 */
    FILE *f = fopen(done, "w");
    if (f) { fprintf(f, "done t_s=%d max_rss_mib=%zu\n", (int) (now_s() - t_start), max_rss_mib); fclose(f); }
    printf("HOLDER_EXIT ok=1 max_rss_mib=%zu target_mib=%d held_s=%d\n", max_rss_mib, target_mib, (int) (now_s() - t_start));
    fflush(stdout);
    return rc;
}
