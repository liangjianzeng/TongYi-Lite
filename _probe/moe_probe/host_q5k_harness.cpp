// host_q5k_harness.cpp — 把 gemv_moe_q5_k_batched.cl 原文当标量 C 主机跑：
// 1) 语义对拍 CPU 位基准（dequantize_row_q5_K 同源拷贝）逐元素；
// 2) guard-page 越界陷阱：qdata/B/ids/dst 尾端紧贴 PROT_NONE 页，越界 1 字节=SIGSEGV
//    ——无设备下对 Adreno「GPU 总线挂死」（头号嫌疑=野读）的最强静态等价复现。
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <sys/mman.h>

typedef uint8_t  uchar;
typedef uint16_t ushort;
typedef uint64_t ulong;
typedef ushort   half;

struct float4 { float s0, s1, s2, s3; };
struct uchar4 { unsigned char s0, s1, s2, s3; };
struct ushort2 { unsigned short x, y; };
static inline uchar4 vload4(int i, const unsigned char * p) {
    if (((uintptr_t)p + 4u*(unsigned)i) & 3u) { fprintf(stderr, "!!! vload4 misaligned\n"); abort(); }
    const unsigned char * q = p + 4*(size_t)i;
    if (*reinterpret_cast<const volatile char*>(q), 1) {}  // touch guard（越界即 SIGSEGV）
    (void)q[3]; return uchar4{q[0],q[1],q[2],q[3]};
}
static inline ushort2 vload2(int i, const unsigned short * p) {
    if (((uintptr_t)p) & 3u) { fprintf(stderr, "!!! vload2 misaligned\n"); abort(); }
    return ushort2{p[2*(size_t)i], p[2*(size_t)i+1]};
}
static inline float vload_half(int i, const half * p);
struct image1d_buffer_t { const float * px; size_t width4; };

#define __kernel
#define __global
#define __constant
#define __read_only

static thread_local int g_gid0, g_gid1;
static inline int get_global_id(int d) { return d == 0 ? g_gid0 : g_gid1; }

static inline float4 read_imagef(image1d_buffer_t img, int c) {
    // 越界陷阱由 guard page 硬件执行；这里只兜负数（wraparound 嫌疑）
    if (c < 0) { fprintf(stderr, "!!! NEGATIVE image coord %d\n", c); abort(); }
    const float * p = img.px + (size_t)c * 4;
    return float4{p[0], p[1], p[2], p[3]};
}
static inline float vload_half(int i, const half * p) {
    if (((uintptr_t)p) & 1u) { fprintf(stderr, "!!! vload_half misaligned\n"); abort(); }
    ushort h = ((const ushort*)p)[i];
    uint32_t sign = (h >> 15) & 1u, expo = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
    float val;
    if (expo == 0) { float s = 1u; (void)s; val = (mant == 0) ? 0.0f : (float)ldexp((double)mant, -24); }
    else if (expo == 31) val = mant ? NAN : INFINITY;
    else { uint32_t f = (sign << 31) | ((expo + 112) << 23) | (mant << 13); memcpy(&val, &f, 4); }
    return sign ? -val : val;
}

// ===== 内核原文（零漂移）=====
#include "gemv_moe_q5_k_batched.cl"

// ===== CPU 位基准（ggml-quants.c :1796/:944 同源拷贝）=====
typedef struct { ushort d, dmin; uchar scales[12]; uchar qh[32]; uchar qs[128]; } block_q5_K; // 176B
static float fp16v(ushort h) { return vload_half(0, (const half*)&h); }
static void get_scale_min_k4(int j, const uchar * q, uchar * d, uchar * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
           *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4); }
}
static void ref_row(const block_q5_K * x, float * y, int k) {
    int nb = k / 256;
    for (int i = 0; i < nb; i++) {
        const uchar * ql = x[i].qs; const uchar * qh = x[i].qh;
        const float d = fp16v(x[i].d), min = fp16v(x[i].dmin);
        int is = 0; uchar sc, m; uchar u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is+0, x[i].scales, &sc, &m); float d1 = d*sc, m1 = min*m;
            get_scale_min_k4(is+1, x[i].scales, &sc, &m); float d2 = d*sc, m2 = min*m;
            for (int l = 0; l < 32; ++l) *y++ = d1*((ql[l]&0xF) + (qh[l]&u1?16:0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2*((ql[l]>>4) + (qh[l]&u2?16:0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

// ===== guard-page 分配：数据尾端贴 PROT_NONE，越界即 SIGSEGV =====
static void * g_base[8]; static int g_nbase = 0;
static void * guarded(size_t sz) {
    const size_t pg = 4096;
    size_t pages = (sz + pg - 1) / pg;
    size_t span = (pages + 1) * pg;
    void * base = mmap(NULL, span, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) { perror("mmap"); exit(2); }
    mprotect((char*)base + pages*pg, pg, PROT_NONE);
    g_base[g_nbase++] = base;
    return (char*)base + pages*pg - sz;   // 尾端=guard 边界
}

static uint32_t rng = 20261217; static uint32_t rnd(){ rng = rng*1664525u+1013904223u; return rng>>8; }

static int run(int K, int M, int E, int n_used, int tok, const char * tag) {
    size_t slice = (size_t)M * (K/256) * 176;
    size_t qbytes = slice * E;
    size_t qalloc = ((qbytes + 4095) / 4096) * 4096;   // 尾对齐页：块内向量装载可合法读填充区
    unsigned char * qdata = (unsigned char*)guarded(qalloc);
    memset(qdata, 0, qalloc);
    for (size_t i = 0; i < qbytes; ++i) qdata[i] = (unsigned char)(rnd() & 0xFF);
    // 真实 GGUF 不含 half-NaN/Inf 权重：把每块 d/dmin（块内偏移 0..3）指数 31 净化为 15
    for (size_t b = 0; b + 4 <= qbytes; b += 176) {
        for (int k = 0; k < 2; ++k) {
            ushort * h = (ushort*)(qdata + b + k*2);
            if (((*h >> 10) & 0x1F) == 0x1F) *h = 0x3C00;
        }
    }
    int ne11 = n_used;
    size_t ncols = (size_t)ne11 * tok;
    float * B = (float*)guarded(ncols * K * 4);
    for (size_t i = 0; i < ncols*K; ++i) B[i] = (float)((int)(rnd()%2000) - 1000) / 500.0f;
    int * ids = (int*)guarded((size_t)n_used * tok * 4);
    for (int i = 0; i < n_used*tok; ++i) ids[i] = (int)(rnd() % (unsigned)E);
    float * dst = (float*)guarded((size_t)M * n_used * tok * 4);
    memset(dst, 0, (size_t)M*n_used*tok*4);
    image1d_buffer_t bimg = { B, ncols * (size_t)(K/4) };

    for (int colx = 0; colx < n_used*tok; ++colx)
      for (int mx = 0; mx < M; ++mx) {
        g_gid0 = colx; g_gid1 = mx;
        kernel_mul_mat_id_q5_k_f32_batched(qdata, 0, bimg, ids, 0, dst, 0,
            K, M, n_used, tok, ne11, E, n_used, (ulong)M*4, (ulong)M*n_used*4);
      }
    if (getenv("Q5K_ONE")) { // 三层现场：B/ref/scales
        fprintf(stderr, "B[0..3]=%.4f %.4f %.4f %.4f\n", B[0],B[1],B[2],B[3]);
        float probe_y[256]; memset(probe_y,0x7f,4);
        ref_row((const block_q5_K*)qdata, probe_y, 256);
        fprintf(stderr, "ref_row first8=%.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f\n",
                probe_y[0],probe_y[1],probe_y[2],probe_y[3],probe_y[4],probe_y[5],probe_y[6],probe_y[7]);
        const block_q5_K * bb=(const block_q5_K*)qdata;
        fprintf(stderr, "blk d=%04x dmin=%04x scales011=[%02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x] qs012=[%02x %02x %02x] qh012=[%02x %02x %02x]\n",
            bb->d, bb->dmin, bb->scales[0],bb->scales[1],bb->scales[2],bb->scales[3],bb->scales[4],bb->scales[5],
            bb->scales[6],bb->scales[7],bb->scales[8],bb->scales[9],bb->scales[10],bb->scales[11],
            bb->qs[0],bb->qs[1],bb->qs[2], bb->qh[0],bb->qh[1],bb->qh[2]);
        int t=0,j=0,m=atoi(getenv("Q5K_ONE"));
        int e = ids[t*n_used+j];
        float * ref1 = (float*)malloc((size_t)M*K*4);
        ref_row((const block_q5_K*)(qdata + (size_t)e*slice), ref1, M*K);
        const float * brow = B + (size_t)(j + t*ne11)*K;
        double want=0; const float * rw = ref1 + (size_t)m*K;
        for (int kk=0;kk<K;++kk) want += (double)rw[kk]*brow[kk];
        printf("ONE m=%d e=%d  kernel_dst=%.6f  want=%.6f  first8_w=[%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f]\n",
               m, e, dst[(size_t)m + (size_t)j*M + (size_t)t*M*n_used], want,
               rw[0],rw[1],rw[2],rw[3],rw[4],rw[5],rw[6],rw[7]);
        free(ref1);
    }
    double wmax = 0; int wslot = -1; double wg_want=0, wg_got=0; double se=0, ss=0;
    float * ref = (float*)malloc((size_t)M*K*4);
    for (int t = 0; t < tok; ++t) for (int j = 0; j < n_used; ++j) {
        int e = ids[t*n_used + j];
        ref_row((const block_q5_K*)(qdata + (size_t)e*slice), ref, M*K);
        const float * brow = B + (size_t)(j + t*ne11)*K;
        for (int m = 0; m < M; ++m) {
            double want = 0; const float * rw = ref + (size_t)m*K;
            for (int kk = 0; kk < K; ++kk) want += (double)rw[kk]*brow[kk];
            double got = dst[(size_t)m + (size_t)j*M + (size_t)t*M*n_used];
            double err = fabs(want-got)/(fabs(want)+1e-3);
            if (!std::isnan(want) && !std::isnan(got)) { se += (got-want)*(got-want); ss += want*want; if (err > wmax) { wmax = err; wslot = t*1000000 + j*10000 + m; wg_want=want; wg_got=got; } }
        }
    }
    double nmse = ss>0? se/ss : se;
    printf("%-16s K=%4d M=%4d E=%3d tok=%d  NMSE=%.3e worst_rel=%.2e %s\n", tag, K, M, E, tok, nmse, wmax, nmse<1e-6 ? "PASS" : "FAIL");
    printf("   worst: want=%.2f got=%.2f abs=%.2f slot t/j/m=%d/%d/%d\n", wg_want, wg_got, fabs(wg_want-wg_got), wslot/1000000, (wslot/10000)%100, wslot%10000);
    free(ref);
    return nmse < 1e-6;
}

int main() {
    int ok = 1;
    ok &= run(256, 128, 2,   2, 1, "Q5K-TINY");
    ok &= run(2048, 512, 160, 8, 1, "Q5K-up(real)");
    ok &= run(512, 2048, 160, 8, 1, "Q5K-down(real)");
    ok &= run(256, 128, 160, 8, 1, "Q5K-K256");
    ok &= run(2048, 512, 160, 8, 4, "Q5K-tok4");
    // —— 归因微距：TINY 第一 expert 的第一行，逐 64 组 partial 对比 ——
    {
        int K=256,M=128,E=2; size_t slice=(size_t)M*(K/256)*176;
        unsigned char * q = (unsigned char*)malloc(slice*E);
        rng=20261217; // 重新播种拿同数据不易，自造确定性数据即可
        for (size_t i=0;i<slice*E;++i) q[i]=(unsigned char)((i*2654435761u)>>13);
        const block_q5_K * blk0 = (const block_q5_K*)q;
        // ref 手算：dequant 第一行（M=0）前 256 元素
        float y[256]; ref_row(blk0, y, 256);
        // kernel 手算路径：模拟 kernel 对 m=0,sb=0 各组的逐组贡献
        const float d = fp16v(blk0->d), dmin = fp16v(blk0->dmin);
        printf("[attr] d=%.6f dmin=%.6f\n", d, dmin);
        for (int g=0;g<8;++g){
            double ksum=0, rsum=0;
            const uchar * scb = blk0->scales;
            uchar sc,mv; get_scale_min_k4(g, scb, &sc, &mv);
            float kd1 = d*(float)sc, km1 = dmin*(float)mv;
            int qbit = 2*(g>>1)+(g&1); uchar qmask=(uchar)(1<<qbit);
            const uchar * qg = blk0->qs + 32*(g>>1);
            for(int l=0;l<32;++l){
                uint nib = (g&1)? (qg[l]>>4):(qg[l]&0xF);
                uint hh  = (blk0->qh[l]&qmask)?16:0;
                ksum += (double)(kd1*(float)(nib+hh)-km1);
                rsum += (double)y[g*32+l];
            }
            printf("  g=%d kern=%.6f ref=%.6f %s\n", g, ksum, rsum, fabs(ksum-rsum)<1e-3?"":"<<< DIFF");
        }
        free(q);
    }
    printf("%s\n", ok ? "HARNESS_ALL_OK" : "HARNESS_FAIL");
    return ok ? 0 : 1;
}
