#pragma once
// Delta D4 round 2: CPU-tier CUDA BF16 stub (strata-q4-lite CPU-only builds).
// __nv_bfloat16 is the top 16 bits of an IEEE-754 binary32 with round-to-nearest-even; conversions
// go through the float bits, so the CPU decode paths stay bit-consistent with the GPU layout.
#include "cuda_runtime.h"

namespace cpu_compat_detail {
inline unsigned short bf16_rn_bits(float f) {
    unsigned bits;
    memcpy(&bits, &f, sizeof(bits));
    // round-to-nearest-even on the 16 dropped mantissa bits (inf/nan propagate through the add)
    const unsigned lsb = (bits >> 16) & 1u;
    return (unsigned short)((bits + 0x7FFFu + lsb) >> 16);
}
inline float bf16_to_float(unsigned short v) {
    unsigned bits = (unsigned)v << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
}  // namespace cpu_compat_detail

struct __nv_bfloat16 {
    unsigned short __x;
    __nv_bfloat16() {}
    __nv_bfloat16(float f) { __x = cpu_compat_detail::bf16_rn_bits(f); }
    operator float() const { return cpu_compat_detail::bf16_to_float(__x); }
};

struct __nv_bfloat162 {
    __nv_bfloat16 x, y;
};

inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16(f); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __nv_bfloat16(f); }
inline float __bfloat162float(__nv_bfloat16 b) { return cpu_compat_detail::bf16_to_float(b.__x); }
inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { return b.__x; }
inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short v) { __nv_bfloat16 b; b.__x = v; return b; }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    __nv_bfloat162 r;
    r.x = __nv_bfloat16(a);
    r.y = __nv_bfloat16(b);
    return r;
}
inline __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) { __nv_bfloat162 r; r.x = a; r.y = a; return r; }
inline __nv_bfloat16 __low2bfloat16(__nv_bfloat162 h) { return h.x; }
inline __nv_bfloat16 __high2bfloat16(__nv_bfloat162 h) { return h.y; }
inline float2 __bfloat1622float2(__nv_bfloat162 h) {
    float2 r;
    r.x = __bfloat162float(h.x);
    r.y = __bfloat162float(h.y);
    return r;
}
// packed bf16 arithmetic (overloads of the fp16 names; distinct argument types)
inline __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) {
    __nv_bfloat162 r;
    r.x = __nv_bfloat16(__bfloat162float(a.x) + __bfloat162float(b.x));
    r.y = __nv_bfloat16(__bfloat162float(a.y) + __bfloat162float(b.y));
    return r;
}
inline __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) {
    __nv_bfloat162 r;
    r.x = __nv_bfloat16(__bfloat162float(a.x) - __bfloat162float(b.x));
    r.y = __nv_bfloat16(__bfloat162float(a.y) - __bfloat162float(b.y));
    return r;
}
inline __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) {
    __nv_bfloat162 r;
    r.x = __nv_bfloat16(__bfloat162float(a.x) * __bfloat162float(b.x));
    r.y = __nv_bfloat16(__bfloat162float(a.y) * __bfloat162float(b.y));
    return r;
}
inline __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) {
    __nv_bfloat162 r;
    r.x = __nv_bfloat16(__bfloat162float(a.x) * __bfloat162float(b.x) + __bfloat162float(c.x));
    r.y = __nv_bfloat16(__bfloat162float(a.y) * __bfloat162float(b.y) + __bfloat162float(c.y));
    return r;
}
