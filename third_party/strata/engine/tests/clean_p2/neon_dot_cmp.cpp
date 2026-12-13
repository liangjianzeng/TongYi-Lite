// neon_dot_cmp: the optimised NEON kernels dot_<N>_opt against the in-TU reference kernels dot_<N> (the oracles), on random and edge rows.
//   neon_dot_cmp [rows_per_kernel]
// Acceptance per the WP1.2 ruling (probes/parity/HOST_TEST_MATRIX.md §4.1 tolerance table + lead
// decision 2026-12-12 02:2x, option D — distributional):
//   - integer legs q4_K_q8_K / q5_K_q8_K / iq4_xs_q8_K and the dispatcher picks: bit-exact (0 ULP);
//   - the q8_0_q8_0 leg: the literal per-row "<= 2 ULP" bound is registered as UNREACHABLE on this
//     row population (measured 2026-12-12: 18098/1200000 rows over 2 ULP, tail to 2.08e9 ULP — the
//     fp16-scale full-range x int-dot x multi-block population produces fp32 catastrophic-cancellation
//     rows where any two accumulation orders diverge without bound; see DELTA_REGISTRY.md D5). The
//     leg is therefore judged DISTRIBUTIONALLY against the registered baseline (lead margins:
//     diff-ratio cap = baseline + 1.2pp, <=2 ULP coverage floor = baseline - 6pp):
//       main variant:      ratio 6.35% (76151/1200000)  -> cap 7.55%; coverage 76.2% (58053/76151)  -> floor 70.2%
//       --nonfinite:       ratio 1.76% (5266/300000, incl. 4049 NaN-vs-NaN) -> cap 2.96%;
//                          finite coverage 77.9% (948/1217) -> floor 71.9%
//     Positioning: distributional regression detection — a kernel regression shifts ratio/coverage
//     sharply; micro-regressions below ~0.3% of rows can slip under the margins (risk accepted by
//     the lead 2026-12-12 02:2x). Per-row ULP counts are still computed and reported in full.
//   - --nonfinite: NaN == NaN passes (payloads may differ); a NaN on one side only vs a finite/inf
//     on the other is a genuine divergence and still fails. NaN detection is bit-level (test-side
//     fix per §4.1: NaN rows must never be counted as mismatches; the bit test cannot be folded
//     away by FP optimisation flags the way a floating-point a != a test can).
//   exit 0 only when every leg meets its acceptance check.
// Also checks that the dispatcher's table (dot_kernel) hands out kernels that equal the oracle.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "strata/quant/dot.hpp"

namespace strata::quant::neon {
#define DECL(N) void dot_##N(int, float*, const void*, const void*); void dot_##N##_opt(int, float*, const void*, const void*);
DECL(q8_0_q8_0) DECL(q4_K_q8_K) DECL(q5_K_q8_K) DECL(iq4_xs_q8_K)
}  // namespace strata::quant::neon

using namespace strata::quant;

// ---- bit-level fp32 helpers (test-side acceptance, WP1.2 / HOST_TEST_MATRIX.md §4.1) ----
// NaN test on the bit pattern (robust under any FP flag).
static bool bits_is_nan(uint32_t u) { return (u & 0x7fffffffu) > 0x7f800000u; }
// Monotonic integer ruler over fp32 bit patterns (sign-magnitude mapped to total order).
// For same-sign finite values |ruler(a) - ruler(b)| is exactly the ULP distance; across zero it
// counts the gap through +-0, which is conservative (can only overstate, never understate).
static int64_t bits_ruler(uint32_t u) {
    const uint64_t mag = u & 0x7fffffffu;
    return (u & 0x80000000u) ? -(int64_t)mag - 1 : (int64_t)mag;
}
static int64_t bits_ulps(uint32_t ua, uint32_t ub) {
    const int64_t d = bits_ruler(ua) - bits_ruler(ub);
    return d < 0 ? -d : d;
}

static std::mt19937_64 rng(20261201);
static bool g_nonfinite = false;   // --nonfinite: half scales / float scales may be inf or NaN

static uint16_t rand_half(int kind) {
    if (g_nonfinite && rng() % 5 == 0) { static const uint16_t nf[] = {0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7d55}; return nf[rng() % 5]; }
    switch (kind) {
        case 0: return (uint16_t)(((rng() % 30 + 1) << 10) | (rng() & 1023)) | (uint16_t)((rng() & 1) << 15);          // any finite normal
        case 1: return (uint16_t)((rng() & 1023) | ((rng() & 1) << 15));                                                 // subnormal or zero
        case 2: return (uint16_t)(0x2800 + (rng() % 0x1400));                                                            // moderate positive
        case 3: return (uint16_t)(0xA800 + (rng() % 0x1400));                                                            // moderate negative
        case 4: return (rng() & 1) ? 0x7bff : 0xfbff;                                                                    // largest finite
        default: return 0;
    }
}
static float rand_float(int kind) {
    if (g_nonfinite && rng() % 5 == 0) { static const float nf[] = {INFINITY, -INFINITY, NAN, -NAN}; return nf[rng() % 4]; }
    switch (kind) {
        case 0: return std::ldexp((float)((int)(rng() % 2001) - 1000) / 997.f, (int)(rng() % 20) - 14);
        case 1: return std::ldexp(1.0f, -140) * (float)(rng() % 100);                                                    // subnormal
        case 2: return 0.0f;
        case 3: return -std::ldexp((float)(rng() % 1000 + 1) / 700.f, (int)(rng() % 10) - 5);
        default: return std::ldexp((float)(rng() % 1000 + 1) / 700.f, (int)(rng() % 40) - 20);
    }
}

struct Kernel {
    const char* name;
    int wbytes, abytes, wblock;
    void (*oracle)(int, float*, const void*, const void*);
    void (*opt)(int, float*, const void*, const void*);
    int nhalf;   // half fields at offset 0 and 2
    bool q8k;
    int ulp_tol; // per-row fp32 ULP tolerance (0 = bit-exact; §4.1: q8_0_q8_0 leg = 2)
};

static void fill(const Kernel& k, uint8_t* W, uint8_t* A, int nb, int wmode, int amode, bool bs_consistent) {
    for (int b = 0; b < nb; ++b) {
        uint8_t* w = W + (size_t)k.wbytes * b;
        uint8_t* a = A + (size_t)k.abytes * b;
        for (int i = 0; i < k.wbytes; ++i) w[i] = (uint8_t)rng();
        if (wmode == 1) std::memset(w, 0xFF, k.wbytes);
        if (wmode == 2) std::memset(w, 0x00, k.wbytes);
        if (wmode == 3) for (int i = 0; i < k.wbytes; ++i) w[i] = (rng() & 1) ? 0xFF : 0x00;
        for (int h = 0; h < k.nhalf; ++h) {
            const uint16_t v = rand_half((int)(rng() % 6));
            std::memcpy(w + 2 * h, &v, 2);
        }
        if (k.q8k) {
            const float yd = rand_float((int)(rng() % 6));
            std::memcpy(a, &yd, 4);
            int8_t* qa = (int8_t*)(a + 4);
            for (int i = 0; i < 256; ++i) {
                switch (amode) {
                    case 0: qa[i] = (int8_t)((int)(rng() % 255) - 127); break;
                    case 1: qa[i] = (rng() & 1) ? 127 : -127; break;
                    case 2: qa[i] = (int8_t)(rng() & 1 ? -128 : 127); break;
                    case 3: qa[i] = 0; break;
                    default: qa[i] = (int8_t)(rng() % 3 - 1); break;
                }
            }
            int16_t* bs = (int16_t*)(a + 260);
            for (int t = 0; t < 16; ++t) {
                int s = 0;
                for (int i = 0; i < 16; ++i) s += qa[16 * t + i];
                bs[t] = bs_consistent ? (int16_t)s : (int16_t)(rng() % 4001 - 2000);
            }
        } else {
            const uint16_t d = rand_half((int)(rng() % 6));
            std::memcpy(a, &d, 2);
            int8_t* qa = (int8_t*)(a + 2);
            for (int i = 0; i < 32; ++i) {
                switch (amode) {
                    case 0: qa[i] = (int8_t)((int)(rng() % 255) - 127); break;
                    case 1: qa[i] = (rng() & 1) ? 127 : -127; break;
                    case 2: qa[i] = (int8_t)(rng() & 1 ? -128 : 127); break;
                    case 3: qa[i] = 0; break;
                    default: qa[i] = (int8_t)(rng() % 3 - 1); break;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    const long rows = argc > 1 ? std::atol(argv[1]) : 1200000;
    for (int i = 2; i < argc; ++i) if (!std::strcmp(argv[i], "--nonfinite")) g_nonfinite = true;
    const Kernel ks[] = {
        // §4.1 tolerance table + lead decision 2026-12-12 02:2x (option D): the q8_0_q8_0 leg counts
        // per-row fp32 ULP distances (ulp_tol = 2 = the counting unit) but is JUDGED DISTRIBUTIONALLY
        // (ratio cap + coverage floor below), because the literal per-row <=2 ULP bound is unreachable
        // on this row population: the oracle (arm_dots.inc:774, NEON two-way interleaved 4-lane
        // accumulation) and the opt kernel (DN_Q80_PAIR dual accumulators) diverge without bound on
        // catastrophic-cancellation rows (fp16 scale product up to ~4.29e9 x int dot up to ~5.2e5).
        // The production Q8_0xQ8_0 dispatch goes to the oracle itself and stays bit-exact on-device —
        // the whole comparison exists only for this oracle-vs-opt acceptance.
        // The integer legs are exact accumulation and stay bit-exact (0 ULP, judged per-row).
        {"q8_0_q8_0", 34, 34, 32, neon::dot_q8_0_q8_0, neon::dot_q8_0_q8_0_opt, 1, false, 2},
        {"q4_K_q8_K", 144, 292, 256, neon::dot_q4_K_q8_K, neon::dot_q4_K_q8_K_opt, 2, true, 0},
        {"q5_K_q8_K", 176, 292, 256, neon::dot_q5_K_q8_K, neon::dot_q5_K_q8_K_opt, 2, true, 0},
        {"iq4_xs_q8_K", 136, 292, 256, neon::dot_iq4_xs_q8_K, neon::dot_iq4_xs_q8_K_opt, 1, true, 0},
    };
    // Distributional acceptance constants (lead decision 2026-12-12 02:2x, option D). Baselines are
    // the registered 2026-12-12 measurements of this test (seed 20261201, this revision); margins:
    // ratio cap = baseline + 1.2pp, coverage floor = baseline - 6pp. See DELTA_REGISTRY.md D5.
    const double ratio_cap = g_nonfinite ? 2.96 : 7.55;   // baselines 1.76% / 6.35%
    const double cov_floor = g_nonfinite ? 71.9 : 70.2;   // baselines 77.9% / 76.2%
    int failures = 0;
    for (const Kernel& k : ks) {
        long bad = 0, nan_both = 0, n_total = 0, n_diff = 0, n_within = 0;
        long buck[5] = {0, 0, 0, 0, 0};   // over-tolerance finite rows: 3-10 / 11-100 / 101-1k / 1k-1M / >1M ULP
        int64_t max_ulp = 0;
        for (long it = 0; it < rows; ++it) {
            const int nb = (it % 50 == 0) ? 1 + (int)(rng() % 64) : 1 + (int)(rng() % 8);
            std::vector<uint8_t> W((size_t)k.wbytes * nb), A((size_t)k.abytes * nb);
            const int wmode = (it % 20 == 7) ? 1 + (int)(rng() % 3) : 0;
            fill(k, W.data(), A.data(), nb, wmode, (int)(rng() % 5), (it % 9) != 4);
            float a = 1234.5f, b = 5432.1f;
            k.oracle(nb * k.wblock, &a, W.data(), A.data());
            k.opt(nb * k.wblock, &b, W.data(), A.data());
            uint32_t ua, ub;
            std::memcpy(&ua, &a, 4);
            std::memcpy(&ub, &b, 4);
            ++n_total;
            if (ua != ub) {
                ++n_diff;
                if (bits_is_nan(ua) && bits_is_nan(ub)) { ++nan_both; continue; }   // NaN == NaN passes (payload may differ)
                if (k.ulp_tol > 0 && !bits_is_nan(ua) && !bits_is_nan(ub)) {
                    const int64_t d = bits_ulps(ua, ub);
                    if (d > max_ulp) max_ulp = d;
                    if (d <= k.ulp_tol) { ++n_within; continue; }                   // within the §4.1 ULP tolerance
                    ++buck[d <= 10 ? 0 : (d <= 100 ? 1 : (d <= 1000 ? 2 : (d <= 1000000 ? 3 : 4)))];
                }
                if (++bad <= 3) std::printf("  MISMATCH %s nb=%d wmode=%d: oracle %a (%08x) opt %a (%08x)\n", k.name, nb, wmode, a, ua, b, ub);
            }
        }
        if (k.ulp_tol > 0) {
            // distributional verdict (option D): bit-diff ratio cap + <=ULP-tolerance coverage floor
            const long n_fd = n_diff - nan_both;   // finite bit-diff rows (the coverage denominator)
            const double ratio = n_total ? 100.0 * (double)n_diff / (double)n_total : 0.0;
            const double coverage = n_fd ? 100.0 * (double)n_within / (double)n_fd : 100.0;
            const bool ratio_ok = ratio <= ratio_cap;
            const bool cov_ok = coverage >= cov_floor;
            const bool leg_ok = ratio_ok && cov_ok;
            std::printf("%s %-12s %ld rows: %ld bit-diff (%.2f%%, cap %.2f%%) — %ld NaN-vs-NaN pass, %ld within %d-ULP (coverage %.2f%%, floor %.2f%%), %ld over (3-10:%ld 11-100:%ld 101-1k:%ld 1k-1M:%ld >1M:%ld; max %lld ULP)\n",
                        leg_ok ? "ok  " : "FAIL", k.name, n_total, n_diff, ratio, ratio_cap, nan_both, n_within, k.ulp_tol, coverage, cov_floor,
                        bad, buck[0], buck[1], buck[2], buck[3], buck[4], (long long)max_ulp);
            if (!ratio_ok) std::printf("  OVER-BASELINE %s: bit-diff ratio %.2f%% exceeds cap %.2f%% (baseline+1.2pp)\n", k.name, ratio, ratio_cap);
            if (!cov_ok) std::printf("  OVER-BASELINE %s: <=%d-ULP coverage %.2f%% below floor %.2f%% (baseline-6pp)\n", k.name, k.ulp_tol, coverage, cov_floor);
            if (!leg_ok) ++failures;
        } else {
            std::printf("%s %-12s %ld rows: %ld mismatches (%ld NaN-vs-NaN)\n", bad ? "FAIL" : "ok  ", k.name, n_total, bad, nan_both);
            if (bad) ++failures;
        }
        // the dispatcher hands out kernels that equal the oracle
        const DotKernel* dk = nullptr;
        const Type wt = k.name[0] == 'q' && k.name[1] == '8' ? Type::Q8_0 : (k.name[1] == '4' ? Type::Q4_K : (k.name[1] == '5' ? Type::Q5_K : Type::IQ4_XS));
        dk = dot_kernel(wt, Arith::Neon, Isa::Neon);
        if (!dk || !dk->fn) { std::printf("FAIL dispatcher gives no NEON kernel for %s\n", k.name); ++failures; continue; }
        std::vector<uint8_t> W((size_t)k.wbytes * 3), A((size_t)k.abytes * 3);
        long dbad = 0;
        for (int t = 0; t < 2000; ++t) {
            fill(k, W.data(), A.data(), 3, 0, (int)(rng() % 5), true);
            float a = 0, b = 0;
            k.oracle(3 * k.wblock, &a, W.data(), A.data());
            dk->fn(3 * k.wblock, &b, W.data(), A.data());
            uint32_t ua, ub;   // dispatcher picks stay bit-exact (§4.1); NaN == NaN passes
            std::memcpy(&ua, &a, 4);
            std::memcpy(&ub, &b, 4);
            dbad += (ua != ub) && !(bits_is_nan(ua) && bits_is_nan(ub));
        }
        std::printf("%s dispatcher kernel \"%s\" equals the oracle (%ld / 2000 differ)\n", dbad ? "FAIL" : "ok  ", dk->name, dbad);
        if (dbad) ++failures;
    }
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
