#pragma once
// Delta D4 round 2: CPU-tier CUDA FP8 stub (strata-q4-lite CPU-only builds; q4_qsa_bw.cu's KV fp8 path).
// OCP E4M3: 1 sign / 4 exponent (bias 7) / 3 mantissa; S.1111.111 is NaN, there is no infinity,
// the largest finite value is 448.  float -> fp8 saturates to the largest finite value
// (cvt.rn.satfinite semantics); underflow goes to zero with round-to-nearest-even.
#include "cuda_runtime.h"

namespace cpu_compat_detail {
inline unsigned char fp8_e4m3_encode(float f) {
    unsigned bits;
    memcpy(&bits, &f, sizeof(bits));
    const unsigned sign = (bits >> 24) & 0x80u;
    const unsigned expb = (bits >> 23) & 0xFFu;
    const unsigned man = bits & 0x7FFFFFu;
    if (expb == 0xFFu) return (unsigned char)(sign | 0x7Fu);   // inf / NaN -> NaN (e4m3 has no inf)
    if (expb == 0) return (unsigned char)sign;                 // float subnormal: far below e4m3 range -> ±0
    const int e = (int)expb - 127;
    if (e >= -6) {
        // normal target: E = e + 7, M = round(man / 2^20) with ties to even
        unsigned M = (man + 0x7FFFFu + ((man >> 20) & 1u)) >> 20;
        int E = e + 7;
        if (M == 8u) { M = 0; ++E; }
        if (E > 15 || (E == 15 && M > 6)) return (unsigned char)(sign | 0x7Eu);   // satfinite -> 448
        return (unsigned char)(sign | ((unsigned)E << 3) | M);
    }
    // subnormal target: M * 2^-9 with M in [1, 7]; source = (1 + man/2^23) * 2^e
    const int s = 14 - e;                       // M = round(sig >> s), sig = the 24-bit significand
    if (s >= 30) return (unsigned char)sign;    // sig < 2^24 <= half(2^29): rounds to 0
    const unsigned long long sig = (1ULL << 23) | man;
    const unsigned long long half = 1ULL << (s - 1);
    unsigned long long q = sig >> s;
    const unsigned long long r = sig & ((1ULL << s) - 1);
    if (r > half || (r == half && (q & 1ULL))) ++q;
    if (q > 7u) return (unsigned char)(sign | (1u << 3));   // rounded up into the smallest normal
    return (unsigned char)(sign | (unsigned)q);
}
inline float fp8_e4m3_decode(unsigned char v) {
    const unsigned sign = (unsigned)(v >> 7) << 31;
    const unsigned E = (v >> 3) & 0xFu;
    const unsigned M = v & 0x7u;
    unsigned bits;
    if (E == 0xFu && M == 0x7u) {
        bits = sign | 0x7FC00000u;                                  // NaN
    } else if (E == 0) {
        if (M == 0) {
            bits = sign;                                            // ±0
        } else {
            unsigned k = 0, m = M;
            while (m > 1u) { m >>= 1; ++k; }                        // 2^k <= M < 2^(k+1)
            bits = sign | ((unsigned)(118 + k) << 23) | ((M - (1u << k)) << (23 - k));
        }
    } else {
        bits = sign | ((unsigned)(E - 7 + 127) << 23) | (M << 20);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
}  // namespace cpu_compat_detail

struct __nv_fp8_e4m3 {
    unsigned char __x;
    __nv_fp8_e4m3() {}
    __nv_fp8_e4m3(float f) { __x = cpu_compat_detail::fp8_e4m3_encode(f); }
    operator float() const { return cpu_compat_detail::fp8_e4m3_decode(__x); }
};


