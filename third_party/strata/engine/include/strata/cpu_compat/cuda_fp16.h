#pragma once
// Delta D4: CPU-tier CUDA fp16 stub. Correct IEEE-754 binary16 encode/decode (round-to-nearest-even)
// so CPU decode paths that carry fp16 buffers (e.g. --kv fp16) stay bit-correct on these builds.
#include "cuda_runtime.h"

struct __half {
    unsigned short __x;
};
struct __half2 {
    __half x, y;
};

inline float __half2float(__half h) {
    const unsigned short v = h.__x;
    const unsigned sign = (unsigned)(v >> 15) << 31;
    const int exp = (int)((v >> 10) & 0x1F);
    const unsigned mant = (unsigned)(v & 0x3FF);
    unsigned bits;
    if (exp == 0) {
        if (mant == 0) { bits = sign; }
        else {  // subnormal: normalize
            int e = -1;
            unsigned m = mant;
            do { m <<= 1; e++; } while (!(m & 0x400));
            // FIX(lead 2026-12-13): subnormal biased exp = (-15-e)+127 = 112-e.
            // was (-14-e): missing +127 -> (unsigned) wrap -> exponent-field garbage
            // -> ~1e31-1e38 (often wrong sign) for fp16 subnormals (|v|<6.1e-5).
            // Broke embed_s8k Dh decode (host replay) -> extreme ~1e37 -> 打通 blocker.
            bits = sign | ((unsigned)(112 - e) << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((unsigned)(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

inline __half __float2half(float f) {
    unsigned bits;
    memcpy(&bits, &f, sizeof(bits));
    const unsigned sign = (bits >> 16) & 0x8000;
    int exp = (int)((bits >> 23) & 0xFF) - 127;
    unsigned mant = bits & 0x7FFFFF;
    unsigned h;
    if (exp == 128 - 127 && ((bits >> 23) & 0xFF) == 0) { h = sign; }  // +0/-0 fast path
    else if (((bits >> 23) & 0xFF) == 0xFF) {  // inf/nan
        h = sign | 0x7C00 | (mant ? (0x200 | (mant >> 13)) : 0);
    } else if (exp >= 15) {  // overflow -> inf
        h = sign | 0x7C00;
    } else if (exp >= -14) {  // normal
        h = sign | ((unsigned)(exp + 15) << 10) | (mant >> 13);
        // round-to-nearest-even on the dropped 13 bits
        const unsigned rest = mant & 0x1FFF;
        if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) {
            h++;
            if ((h & 0x7C00) == 0x7C00 && (h & 0x3FF) == 0 && (h >> 15) == ((sign >> 15))) { /* inf clamp ok */ }
        }
    } else if (exp >= -24) {  // subnormal
        const unsigned shift = (unsigned)(-14 - exp) + 13;
        unsigned m = mant | 0x800000;
        m >>= shift;
        h = sign | (m >> 1) ;
        const unsigned rest = (mant | 0x800000) & ((1u << shift) - 1);
        if (rest > ((1u << shift) >> 1) || (rest == ((1u << shift) >> 1) && (h & 1))) h++;
    } else {  // underflow -> 0
        h = sign;
    }
    __half out;
    out.__x = (unsigned short)h;
    return out;
}

inline __half2 __floats2half2_rn(float a, float b) {
    __half2 h2;
    h2.x = __float2half(a);
    h2.y = __float2half(b);
    return h2;
}
inline float __low2float(__half2 h) { return __half2float(h.x); }
inline float __high2float(__half2 h) { return __half2float(h.y); }
inline __half __float2half_rn(float f) { return __float2half(f); }
inline __half __ushort_as_half(unsigned short v) { __half h; h.__x = v; return h; }
inline unsigned short __half_as_ushort(__half h) { return h.__x; }
inline __half2 __halves2half2(__half a, __half b) { __half2 h2; h2.x = a; h2.y = b; return h2; }
// The real cuda_fp16.h also exports a bare `half2` alias (cuda_fp16.h:5320 in CUDA 12.x) -
// strata's quant/common headers (strata-quant-common.h) and q8_1_finite.hpp use the unprefixed
// name; mirror it so those headers compile unchanged on the CPU tier.
typedef __half2 half2;
inline __half2 make_half2(__half a, __half b) { return __halves2half2(a, b); }
// scalar half ops via float (CPU-tier semantics; RN conversion already above)
inline __half __hadd(__half a, __half b) { return __float2half(__half2float(a) + __half2float(b)); }
inline __half __hsub(__half a, __half b) { return __float2half(__half2float(a) - __half2float(b)); }
inline __half __hmul(__half a, __half b) { return __float2half(__half2float(a) * __half2float(b)); }
inline __half __hfma(__half a, __half b, __half c) { return __float2half(__half2float(a) * __half2float(b) + __half2float(c)); }
inline __half2 __hadd2(__half2 a, __half2 b) { __half2 r; r.x = __hadd(a.x, b.x); r.y = __hadd(a.y, b.y); return r; }
inline __half2 __hsub2(__half2 a, __half2 b) { __half2 r; r.x = __hsub(a.x, b.x); r.y = __hsub(a.y, b.y); return r; }
inline __half2 __hmul2(__half2 a, __half2 b) { __half2 r; r.x = __hmul(a.x, b.x); r.y = __hmul(a.y, b.y); return r; }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) { __half2 r; r.x = __hfma(a.x, b.x, c.x); r.y = __hfma(a.y, b.y, c.y); return r; }
// --- Delta D4 round 2: half2 <-> float2 conversions and the remaining half / half2 constructors
inline float2 __half22float2(__half2 h) { float2 r; r.x = __half2float(h.x); r.y = __half2float(h.y); return r; }
inline __half2 __float2half2_rn(float a, float b) { return __floats2half2_rn(a, b); }
// single-float form (CUDA cuda_fp16.h has it: both halves get the same value)
inline __half2 __float2half2_rn(float a) { return __halves2half2(__float2half_rn(a), __float2half_rn(a)); }
inline __half2 __half2half2(__half h) { return __halves2half2(h, h); }
inline __half __low2half(__half2 h) { return h.x; }
inline __half __high2half(__half2 h) { return h.y; }
inline __half2 __highs2half2(__half2 h) { __half hi = __high2half(h); return __halves2half2(hi, hi); }
