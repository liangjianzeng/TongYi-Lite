// q3k_digest.cpp — r7 variant (i): offline q3_K planes embedding (H2/H3/H5a).
//
// Reads a GGUF (v2/v3) MoE model file, host-decodes every 3D Q3_K expert
// tensor into the OpenCL planes layout, and writes a new GGUF:
//   - data section: verbatim copy of the input data section (all original
//     tensor bytes keep their relative offsets), followed by appended
//     plane blobs (32-byte aligned);
//   - tensor records: every original record unchanged (same relative off),
//     plus three records per converted tensor:
//       <name>__plq    n_dims=1  GGML_TYPE_I32  (uint pixels)
//       <name>__plse0  n_dims=1  GGML_TYPE_F16  (even-row scales)
//       <name>__plse1  n_dims=1  GGML_TYPE_F16  (odd-row scales)
//   - metadata: original KV bytes copied verbatim, plus marker KV
//     "tongyi.q3k_planes_embedded" = uint32 1.
//
// The host decode loop below is copied VERBATIM from
//   third_party/llama.cpp/ggml/src/ggml-opencl/ggml-opencl.cpp:20351-20413
// (set_tensor Q3_K 3D path), and the fp16 conversions from
//   third_party/llama.cpp/ggml/src/ggml-impl.h:421-492 (ggml_compute_fp16_to_fp32,
//   ggml_compute_fp32_to_fp16) wrapped exactly as ggml.c:463-471 does, so
// host digest == engine host decode == GPU pack kernel by construction
// (moe_q3k_pack.cl:6 documents the kernel replicates the host packing exactly).
//
// Gates mirror ggml-opencl.cpp:20318-20326 + llama-moe-slot.cpp:24955-24995:
//   type Q3_K, n_dims==3, dims[2]>1, dims[0]%256==0, dims[1]%128==0.
//
// Build (host mingw):
//   C:\mingw64\bin\g++ -O2 -std=c++17 -Wall -I third_party/llama.cpp/ggml/src
//       tools/q3k_digest.cpp -o _bench/q3k_digest.exe
//
// Usage:
//   q3k_digest          <in.gguf> <out.gguf>   convert, then self-check (H5a)
//   q3k_digest --verify <in.gguf> <out.gguf>   self-check only
//
// Exit: 0 all gates pass; 1 gate failure; 2 usage/IO error.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// ggml constants (third_party/llama.cpp/ggml/include/ggml.h)
// ---------------------------------------------------------------------------
static const uint32_t GGML_TYPE_F16  = 1;   // ggml.h:220
static const uint32_t GGML_TYPE_Q3_K = 11;  // ggml.h:230
static const uint32_t GGML_TYPE_I32  = 26;  // ggml.h:245
typedef uint16_t ggml_fp16_t;               // ggml.h:197

// GGUF metadata types (third_party/llama.cpp/ggml/include/gguf.h:55-67)
enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

static const char * MARKER_KEY = "tongyi.q3k_planes_embedded";

// ---------------------------------------------------------------------------
// FP16 <-> FP32 — verbatim from ggml-impl.h:421-486, wrappers as ggml.c:463-471
// ---------------------------------------------------------------------------
static inline float fp32_from_bits(uint32_t w) {
    union {
        uint32_t as_bits;
        float as_value;
    } fp32;
    fp32.as_bits = w;
    return fp32.as_value;
}

static inline uint32_t fp32_to_bits(float f) {
    union {
        float as_value;
        uint32_t as_bits;
    } fp32;
    fp32.as_value = f;
    return fp32.as_bits;
}

static inline float ggml_compute_fp16_to_fp32(ggml_fp16_t h) {
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;

    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
#if (defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 199901L) || defined(__GNUC__) && !defined(__STRICT_ANSI__)) && (!defined(__cplusplus) || __cplusplus >= 201703L)
    const float exp_scale = 0x1.0p-112f;
#else
    const float exp_scale = fp32_from_bits(UINT32_C(0x7800000));
#endif
    const float normalized_value = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;

    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value) : fp32_to_bits(normalized_value));
    return fp32_from_bits(result);
}

static inline ggml_fp16_t ggml_compute_fp32_to_fp16(float f) {
#if (defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 199901L) || defined(__GNUC__) && !defined(__STRICT_ANSI__)) && (!defined(__cplusplus) || __cplusplus >= 201703L)
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
#else
    const float scale_to_inf = fp32_from_bits(UINT32_C(0x77800000));
    const float scale_to_zero = fp32_from_bits(UINT32_C(0x08800000));
#endif
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;

    const uint32_t w = fp32_to_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000)) {
        bias = UINT32_C(0x71000000);
    }

    base = fp32_from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;
    const uint32_t bits = fp32_to_bits(base);
    const uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign);
}

static float ggml_fp16_to_fp32(ggml_fp16_t x) {
    return ggml_compute_fp16_to_fp32(x);
}

static ggml_fp16_t ggml_fp32_to_fp16(float x) {
    return ggml_compute_fp32_to_fp16(x);
}

// ---------------------------------------------------------------------------
// Minimal GGUF header walker — copied from src/llama-moe-experts.cpp:79-247
// with two additions: kv-section byte range capture (kv_start_p/kv_end_p) and
// marker-KV capture. file_version recorded for re-emission.
// ---------------------------------------------------------------------------
struct gguf_header_scan {
    struct rec {
        std::string name;
        uint64_t dims[4] = { 0, 0, 0, 0 };
        uint32_t n_dims  = 0;
        uint32_t type    = 0;
        uint64_t off     = 0;
    };

    const uint8_t * p   = nullptr;
    const uint8_t * end = nullptr;
    bool more = false;

    uint32_t n_expert     = 0;
    uint32_t n_expert_used = 0;
    uint32_t alignment    = 32;
    bool saw_expert_count = false;
    bool saw_expert_used  = false;

    // additions for the digest tool:
    uint32_t file_version = 0;
    const uint8_t * kv_start_p = nullptr;  // first byte of the KV section
    const uint8_t * kv_end_p   = nullptr;  // one past the last KV value
    bool saw_marker = false;
    uint32_t marker_value = 0;
    uint64_t n_kv_captured = 0;

    bool raw(void * dst, size_t n) {
        if ((size_t) (end - p) < n) {
            more = true;
            return false;
        }
        memcpy(dst, p, n);
        p += n;
        return true;
    }
    template <typename T>
    bool val(T & v) {
        return raw(&v, sizeof(v));
    }
    bool str(std::string & s) {
        uint64_t n;
        if (!val(n) || n > (uint64_t) (end - p)) {
            more = true;
            return false;
        }
        s.assign((const char *) p, (size_t) n);
        p += n;
        return true;
    }

    bool kv_value(uint32_t type, int depth, const std::string & key) {
        if (depth > 4) {
            throw std::runtime_error("gguf: kv array nesting too deep");
        }
        switch (type) {
            case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: {
                uint8_t v; return val(v);
            }
            case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: {
                uint16_t v; return val(v);
            }
            case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: {
                uint32_t v;
                if (!val(v)) {
                    return false;
                }
                if (type == GGUF_TYPE_UINT32) {
                    static const std::string ec = ".expert_count";
                    static const std::string eu = ".expert_used_count";
                    if (key.size() >= ec.size() &&
                        key.compare(key.size() - ec.size(), ec.size(), ec) == 0) {
                        n_expert = v; saw_expert_count = true;
                    } else if (key.size() >= eu.size() &&
                               key.compare(key.size() - eu.size(), eu.size(), eu) == 0) {
                        n_expert_used = v; saw_expert_used = true;
                    } else if (key == "general.alignment" && v) {
                        alignment = v;
                    } else if (key == MARKER_KEY) {
                        marker_value = v;
                        saw_marker = (v == 1);
                    }
                }
                return true;
            }
            case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: {
                uint64_t v; return val(v);
            }
            case GGUF_TYPE_STRING: {
                std::string s; return str(s);
            }
            case GGUF_TYPE_ARRAY: {
                uint32_t elem;
                uint64_t n;
                if (!val(elem) || !val(n)) {
                    return false;
                }
                if (n > 10000000) {
                    throw std::runtime_error("gguf: kv array too large");
                }
                for (uint64_t i = 0; i < n; ++i) {
                    if (!kv_value(elem, depth + 1, key)) {
                        return false;
                    }
                }
                return true;
            }
            default:
                throw std::runtime_error("gguf: bad kv type " + std::to_string(type));
        }
    }

    bool parse(std::vector<rec> & out) {
        out.clear();
        char magic[4];
        uint32_t version;
        uint64_t n_tensors, n_kv;
        if (!raw(magic, 4)) {
            return false;
        }
        if (memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("gguf: bad magic");
        }
        if (!val(version)) {
            return false;
        }
        if (version < 2 || version > 3) {
            throw std::runtime_error("gguf: unsupported version " + std::to_string(version));
        }
        file_version = version;
        if (version == 2) {
            uint32_t a, b;
            if (!val(a) || !val(b)) {
                return false;
            }
            n_tensors = a;
            n_kv      = b;
        } else {
            if (!val(n_tensors) || !val(n_kv)) {
                return false;
            }
        }
        n_kv_captured = n_kv;
        if (n_tensors > 1000000 || n_kv > 100000) {
            throw std::runtime_error("gguf: absurd header counts");
        }
        kv_start_p = p;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            if (!str(key)) {
                return false;
            }
            uint32_t type;
            if (!val(type)) {
                return false;
            }
            if (!kv_value(type, 0, key)) {
                return false;
            }
        }
        kv_end_p = p;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            rec r;
            if (!str(r.name) || !val(r.n_dims)) {
                return false;
            }
            if (r.n_dims > 4) {
                throw std::runtime_error("gguf: tensor '" + r.name + "' has " +
                                         std::to_string(r.n_dims) + " dims");
            }
            for (uint32_t d = 0; d < r.n_dims; ++d) {
                if (!val(r.dims[d])) {
                    return false;
                }
            }
            if (!val(r.type) || !val(r.off)) {
                return false;
            }
            out.push_back(std::move(r));
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Routed-family name pattern — copied from src/llama-moe-experts.cpp:43-74
// (reporting only; the conversion gate is shape/type based, mirroring the
// engine set_tensor/ensure_planes gates).
// ---------------------------------------------------------------------------
static bool routed_family(const std::string & family) {
    return family == "ffn_gate_exps" ||
           family == "ffn_up_exps" ||
           family == "ffn_down_exps" ||
           family == "ffn_gate_up_exps";
}

static std::string routed_family_name(const std::string & name, int32_t & layer) {
    layer = -1;
    if (name.compare(0, 4, "blk.") != 0) {
        return {};
    }
    const size_t d1 = name.find('.', 4);
    if (d1 == std::string::npos) {
        return {};
    }
    const std::string lstr = name.substr(4, d1 - 4);
    if (lstr.empty() || lstr.find_first_not_of("0123456789") != std::string::npos) {
        return {};
    }
    static const std::string suffix = ".weight";
    if (name.size() <= d1 + 1 + suffix.size() ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return {};
    }
    const std::string family = name.substr(d1 + 1, name.size() - suffix.size() - (d1 + 1));
    if (!routed_family(family)) {
        return {};
    }
    layer = (int32_t) std::strtol(lstr.c_str(), nullptr, 10);
    return family;
}

// ggml_row_size for Q3_K only (ggml.c): (K + 255)/256 * 110.
static uint64_t q3k_row_size(uint64_t K) {
    return ((K + 255) / 256) * 110;
}

// Conversion gate — mirrors ggml-opencl.cpp:20318-20326 (3D MoE planes) and
// llama-moe-slot.cpp:24955-24995 (ensure_planes). Returns reason string when
// the tensor is Q3_K but does not convert ("(pass)" when it does).
static std::string q3k_gate_reason(const gguf_header_scan::rec & r) {
    if (r.type != GGML_TYPE_Q3_K) {
        return "not-q3k";
    }
    if (r.n_dims != 3) {
        return "q3k-2d-or-more";
    }
    if (r.dims[2] <= 1) {
        return "q3k-3d-E<=1";
    }
    if (r.dims[0] % 256 != 0) {
        return "q3k-K%256!=0";
    }
    if (r.dims[1] % 128 != 0) {
        return "q3k-M%128!=0";
    }
    return {};
}

// ---------------------------------------------------------------------------
// Host decode — VERBATIM copy of ggml-opencl.cpp:20351-20413 loop body.
// `data` points at the tensor's raw expert-major bytes: [E][Mc][n_sb][110].
// ---------------------------------------------------------------------------
static void q3k_decode_planes(const uint8_t * data, int Mc, int Kc, int Ec,
                              std::vector<uint32_t> & qplane,
                              std::vector<ggml_fp16_t> & se0,
                              std::vector<ggml_fp16_t> & se1) {
    const size_t n_blk  = (size_t)Kc / 32;    // 32-elem blocks per row
    const size_t n_sb   = (size_t)Kc / 256;   // superblocks per row
    const size_t layer_pix      = (size_t)Mc * n_blk * 3;       // uint pixels (6 per rp)
    const size_t se_layer_half2 = n_blk * ((size_t)Mc / 2);     // half2 per layer

    qplane.assign((size_t)Ec * layer_pix, 0);
    se0.assign((size_t)Ec * se_layer_half2 * 2, 0);
    se1.assign((size_t)Ec * se_layer_half2 * 2, 0);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const uint8_t * base = (const uint8_t *)data;
    const size_t q3_blk_bytes = 110;   // sizeof(block_q3_K): hmask32 + qs64 + scales12 + d2
                                       // NOTE field order: hmask@0, qs@32, scales@96, d@108 (!)

    for (int e = 0; e < Ec; ++e) {
        for (int r = 0; r < Mc; ++r) {
            const uint8_t * row = base + ((size_t)e * Mc + r) * n_sb * q3_blk_bytes;
            const size_t jo = (size_t)(r & 1) * 3;   // q-plane column group for this row
            const size_t rp = (size_t)r >> 1;
            // se plane for this row's parity; index (e, k, rp), 2 halves each
            ggml_fp16_t * se_plane = (r & 1) == 0 ? se0.data() : se1.data();
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t * blk = row + sb * q3_blk_bytes;
                const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *)(blk + 108));
                const uint8_t * hm = blk + 0;
                const uint8_t * qs = blk + 32;
                // decode the 16 4-bit scales (aux32 shuffle, ggml-quants.c)
                uint32_t aux[4];
                memcpy(aux, blk + 96, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const int8_t * scales = (const int8_t *)aux;   // 16 values (int8, per ggml-quants.c)

                for (int pos = 0; pos < 8; ++pos) {   // 32-block k = sb*8 + pos
                    const size_t k = sb * 8 + (size_t)pos;
                    const float dl0 = d * ((int)scales[pos * 2]     - 32);  // elems 0..15
                    const float dl1 = d * ((int)scales[pos * 2 + 1] - 32);  // elems 16..31

                    ggml_fp16_t * se2 = se_plane + ((size_t)e * se_layer_half2
                                         + k * ((size_t)Mc / 2) + rp) * 2;
                    se2[0] = ggml_fp32_to_fp16(dl0);
                    se2[1] = ggml_fp32_to_fp16(dl1);

                    uint32_t qs_lo = 0, qs_hi = 0, hmb = 0;
                    for (int l = 0; l < 32; ++l) {
                        const int e_in_sb = pos * 32 + l;
                        const int chunk = e_in_sb >> 7;                  // 128-chunk
                        const int half  = (e_in_sb >> 4) & 1;            // 16-elem half
                        const int shift = 2 * ((e_in_sb >> 5) & 3);      // 2-bit lane
                        // qs/hmask are per-superblock arrays (qs 64B, hmask 32B);
                        // qs already points at this superblock's qs[0] (blk+34).
                        // byte = chunk*32 + half*16 + (e&15), bit-lane shift = 2*((e>>5)&3);
                        // hmask byte = e&31, bit = e>>5 (see dequantize_row_q3_K).
                        const uint8_t qs_byte = qs[chunk * 32 + half * 16 + (e_in_sb & 15)];
                        const uint32_t code2 = (qs_byte >> shift) & 3u;
                        const uint32_t hbit  = (hm[e_in_sb & 31] >> (e_in_sb >> 5)) & 1u;
                        if (l < 16) qs_lo |= code2 << (2 * l);
                        else        qs_hi |= code2 << (2 * (l - 16));
                        hmb |= hbit << l;
                    }
                    const size_t pix = (size_t)e * layer_pix + k * 3 * (size_t)Mc;
                    qplane[pix + (jo + 0) * ((size_t)Mc / 2) + rp] = qs_lo;
                    qplane[pix + (jo + 1) * ((size_t)Mc / 2) + rp] = qs_hi;
                    qplane[pix + (jo + 2) * ((size_t)Mc / 2) + rp] = hmb;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static uint64_t file_size(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("failed to open '" + path + "'");
    }
    const uint64_t s = (uint64_t) f.tellg();
    f.close();
    return s;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
struct plan_entry {
    const gguf_header_scan::rec * rec;
    uint64_t raw_bytes;
    uint64_t count_q, count_se0, count_se1;   // element counts
    uint64_t bytes_q, bytes_se0, bytes_se1;
    uint64_t off_q, off_se0, off_se1;         // relative to data_start (set later)
};

int main(int argc, char ** argv) {
    try {
        bool verify_only = false;
        int arg0 = 1;
        if (argc >= 2 && std::strcmp(argv[1], "--verify") == 0) {
            verify_only = true;
            arg0 = 2;
        }
        if (argc < arg0 + 2) {
            std::cerr << "usage: q3k_digest [--verify] <in.gguf> <out.gguf>\n";
            return 2;
        }
        const std::string in_path  = argv[arg0];
        const std::string out_path = argv[arg0 + 1];

        // ---- pass 1: parse input header -----------------------------------
        std::vector<gguf_header_scan::rec> recs;
        uint64_t hdr_end_in = 0, data_start_in = 0;
        gguf_header_scan scan_in;
        std::vector<uint8_t> kv_bytes_in;   // input KV section, verbatim
        {
            std::ifstream f(in_path, std::ios::binary | std::ios::ate);
            if (!f) {
                throw std::runtime_error("failed to open '" + in_path + "'");
            }
            const uint64_t fsize = (uint64_t) f.tellg();
            f.seekg(0);
            std::vector<uint8_t> buf;
            bool parsed = false;
            for (int attempt = 0; attempt < 16; ++attempt) {
                const uint64_t want = std::min<uint64_t>(fsize, buf.size() + (uint64_t) 4 * 1024 * 1024);
                const size_t old = buf.size();
                buf.resize((size_t) want);
                f.read((char *) buf.data() + old, (std::streamsize) (want - old));
                if (!f) {
                    throw std::runtime_error("gguf: failed reading header of '" + in_path + "'");
                }
                scan_in = gguf_header_scan{};
                scan_in.p   = buf.data();
                scan_in.end = buf.data() + buf.size();
                if (scan_in.parse(recs)) {
                    parsed = true;
                    hdr_end_in = (uint64_t) (scan_in.p - buf.data());
                    data_start_in = (hdr_end_in + scan_in.alignment - 1) / scan_in.alignment * scan_in.alignment;
                    kv_bytes_in.assign(buf.data() + (scan_in.kv_start_p - buf.data()),
                                       buf.data() + (scan_in.kv_end_p - buf.data()));
                    break;
                }
                if (buf.size() >= fsize) {
                    throw std::runtime_error("gguf: truncated header in '" + in_path + "'");
                }
            }
            if (!parsed) {
                throw std::runtime_error("gguf: header of '" + in_path + "' exceeds 64 MB");
            }
        }
        const uint64_t fsize_in = file_size(in_path);
        const uint64_t data_size_in = fsize_in - data_start_in;

        std::cout << "input:  " << in_path << "  (" << fsize_in << " bytes)\n";
        std::cout << "gguf version " << scan_in.file_version
                  << ", alignment " << scan_in.alignment
                  << ", n_tensors " << recs.size()
                  << ", n_kv " << scan_in.n_kv_captured << "\n";
        std::cout << "expert_count " << scan_in.n_expert
                  << ", expert_used_count " << scan_in.n_expert_used
                  << ", data_start " << data_start_in << "\n";
        if (scan_in.saw_marker) {
            std::cerr << "input already carries marker '" << MARKER_KEY
                      << "' = " << scan_in.marker_value << " — aborting (input must be unmarked)\n";
            return 2;
        }

        // ---- classify -----------------------------------------------------
        std::vector<plan_entry> plan;
        std::vector<size_t> q3k_indices;      // indices into recs of q3_K tensors
        uint64_t total_raw = 0, total_planes = 0;
        uint64_t type_bytes[64] = { 0 };      // coarse: bytes per ggml type id (id < 64)
        for (size_t i = 0; i < recs.size(); ++i) {
            const auto & r = recs[i];
            if (r.type < 64) {
                // bytes per tensor (best effort, Q3_K exact)
                if (r.type == GGML_TYPE_Q3_K && r.n_dims >= 3) {
                    type_bytes[r.type] += q3k_row_size(r.dims[0]) * r.dims[1] * r.dims[2];
                } else if (r.type == GGML_TYPE_F16 || r.type == GGML_TYPE_I32) {
                    uint64_t b = r.dims[0];
                    for (uint32_t d = 1; d < r.n_dims; ++d) b *= r.dims[d];
                    type_bytes[r.type] += b * (r.type == GGML_TYPE_F16 ? 2 : 4);
                }
            }
            const std::string reason = q3k_gate_reason(r);
            if (reason == "not-q3k") {
                continue;
            }
            q3k_indices.push_back(i);
            if (!reason.empty()) {
                int32_t layer = -1;
                const std::string fam = routed_family_name(r.name, layer);
                std::cout << "  skip q3_K '" << r.name << "'"
                          << (fam.empty() ? " (non-routed)"
                                          : " (layer " + std::to_string(layer) + " " + fam + ")")
                          << ": " << reason << "\n";
                continue;
            }
            plan_entry pe;
            pe.rec = &recs[i];
            const uint64_t K = r.dims[0], M = r.dims[1], E = r.dims[2];
            const uint64_t n_blk = K / 32;
            pe.raw_bytes  = q3k_row_size(K) * M * E;
            pe.count_q    = E * M * n_blk * 3;
            pe.count_se0  = E * n_blk * (M / 2) * 2;
            pe.count_se1  = pe.count_se0;
            pe.bytes_q    = pe.count_q * 4;
            pe.bytes_se0  = pe.count_se0 * 2;
            pe.bytes_se1  = pe.count_se1 * 2;
            pe.off_q = pe.off_se0 = pe.off_se1 = 0;
            total_raw += pe.raw_bytes;
            total_planes += pe.bytes_q + pe.bytes_se0 + pe.bytes_se1;
            // sanity: raw extent must fit the file
            if (r.off + pe.raw_bytes > data_size_in) {
                throw std::runtime_error("tensor '" + r.name + "' raw extent exceeds data section");
            }
            plan.push_back(pe);
        }
        if (plan.empty()) {
            std::cerr << "no convertible 3D Q3_K tensors found — wrong file?\n";
            return 2;
        }
        // name collision check
        for (const auto & pe : plan) {
            for (const auto & r : recs) {
                const std::string n = pe.rec->name;
                if (r.name == n + "__plq" || r.name == n + "__plse0" || r.name == n + "__plse1") {
                    throw std::runtime_error("plane name collision for '" + n + "'");
                }
            }
        }

        std::cout << "convert: " << plan.size() << " tensors, q3_K raw " << total_raw
                  << " bytes -> planes " << total_planes << " bytes\n";
        std::cout << "expected output size ~ "
                  << (fsize_in + total_planes) << " bytes\n";

        // ---- pass 2: compute plane offsets (32-aligned, after data section)
        uint64_t cursor = data_size_in;
        const uint64_t ALIGN = 32;
        for (auto & pe : plan) {
            cursor = (cursor + ALIGN - 1) / ALIGN * ALIGN;
            pe.off_q = cursor;
            cursor += pe.bytes_q;
            cursor = (cursor + ALIGN - 1) / ALIGN * ALIGN;
            pe.off_se0 = cursor;
            cursor += pe.bytes_se0;
            cursor = (cursor + ALIGN - 1) / ALIGN * ALIGN;
            pe.off_se1 = cursor;
            cursor += pe.bytes_se1;
        }
        const uint64_t planes_end_rel = cursor;   // relative to data_start

        if (verify_only) {
            // verify mode still needs the plan offsets — recompute deterministically
            // (same formula), then run the self-check against the existing output.
        }

        // ---- pass 3: write output -----------------------------------------
        if (!verify_only) {
            std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("failed to open output '" + out_path + "' for writing");
            }
            auto put_u32 = [&out](uint32_t v) { out.write((const char *) &v, 4); };
            auto put_u64 = [&out](uint64_t v) { out.write((const char *) &v, 8); };
            auto put_str = [&](const std::string & s) {
                put_u64(s.size());
                out.write(s.data(), (std::streamsize) s.size());
            };

            const uint64_t n_tensors_out = recs.size() + 3 * plan.size();
            // header
            out.write("GGUF", 4);
            put_u32(scan_in.file_version);
            // n_kv counts the ORIGINAL kv entries plus the marker appended below.
            if (scan_in.file_version == 2) {
                put_u32((uint32_t) n_tensors_out);
                put_u32((uint32_t) (scan_in.n_kv_captured + 1));
            } else {
                put_u64(n_tensors_out);
                put_u64(scan_in.n_kv_captured + 1);
            }
            // kv bytes verbatim + marker
            out.write((const char *) kv_bytes_in.data(), (std::streamsize) kv_bytes_in.size());
            put_str(MARKER_KEY);
            put_u32(GGUF_TYPE_UINT32);
            put_u32(1);
            // tensor records: originals (same relative offsets)
            for (const auto & r : recs) {
                put_str(r.name);
                put_u32(r.n_dims);
                for (uint32_t d = 0; d < r.n_dims; ++d) {
                    put_u64(r.dims[d]);
                }
                put_u32(r.type);
                put_u64(r.off);
            }
            // plane records
            for (const auto & pe : plan) {
                const std::string n = pe.rec->name;
                put_str(n + "__plq");   put_u32(1); put_u64(pe.count_q);
                put_u32(GGML_TYPE_I32); put_u64(pe.off_q);
                put_str(n + "__plse0"); put_u32(1); put_u64(pe.count_se0);
                put_u32(GGML_TYPE_F16); put_u64(pe.off_se0);
                put_str(n + "__plse1"); put_u32(1); put_u64(pe.count_se1);
                put_u32(GGML_TYPE_F16); put_u64(pe.off_se1);
            }
            // pad to alignment, then data section (verbatim copy of input data)
            const uint64_t hdr_end_out = (uint64_t) out.tellp();
            const uint64_t data_start_out =
                (hdr_end_out + scan_in.alignment - 1) / scan_in.alignment * scan_in.alignment;
            for (uint64_t z = hdr_end_out; z < data_start_out; ++z) {
                out.put(0);
            }
            std::ifstream in(in_path, std::ios::binary);
            in.seekg((std::streamoff) data_start_in);
            std::vector<char> chunk(8u * 1024 * 1024);
            uint64_t copied = 0;
            while (copied < data_size_in) {
                const uint64_t want = std::min<uint64_t>(chunk.size(), data_size_in - copied);
                in.read(chunk.data(), (std::streamsize) want);
                const std::streamsize got = in.gcount();
                if (got <= 0) {
                    throw std::runtime_error("short read of input data section");
                }
                out.write(chunk.data(), got);
                copied += (uint64_t) got;
                if ((copied / (512u * 1024 * 1024)) != ((copied - (uint64_t) got) / (512u * 1024 * 1024))) {
                    std::cout << "  data copy " << copied << " / " << data_size_in << "\n";
                    std::cout.flush();
                }
            }
            // plane blobs: decode each converted tensor from the (just-copied) raw
            // bytes read back from the OUTPUT file, so the self-check doubles as
            // the writer path (no shared state between copy and decode).
            out.flush();
            // NOTE: `out` stays open; plane blobs are seekp-ed into place below
            // (single stream — Windows app-mode seekp would be ineffective).
            // A separate read handle on the same file is fine (CRT sharing).
            std::ifstream outf(out_path, std::ios::binary);
            if (!outf) {
                throw std::runtime_error("failed to reopen output for raw read");
            }
            std::vector<uint8_t> rawbuf;
            for (size_t pi = 0; pi < plan.size(); ++pi) {
                const auto & pe = plan[pi];
                rawbuf.resize((size_t) pe.raw_bytes);
                outf.seekg((std::streamoff) (data_start_out + pe.rec->off));
                outf.read((char *) rawbuf.data(), (std::streamsize) pe.raw_bytes);
                if ((uint64_t) outf.gcount() != pe.raw_bytes) {
                    throw std::runtime_error("short read of raw tensor '" + pe.rec->name + "'");
                }
                std::vector<uint32_t> qplane;
                std::vector<ggml_fp16_t> se0, se1;
                q3k_decode_planes(rawbuf.data(), (int) pe.rec->dims[1], (int) pe.rec->dims[0],
                                  (int) pe.rec->dims[2], qplane, se0, se1);
                // write q, pad, se0, pad, se1 — offsets already planned 32-aligned
                auto write_blob = [&out, &qplane, &se0, &se1, &pe, data_start_out](uint64_t off,
                        const void * src, uint64_t bytes) {
                    // off is RELATIVE to data_start (GGUF convention)
                    out.seekp((std::streamoff) (data_start_out + off));
                    out.write((const char *) src, (std::streamsize) bytes);
                };
                write_blob(pe.off_q,   qplane.data(), pe.bytes_q);
                write_blob(pe.off_se0, se0.data(),    pe.bytes_se0);
                write_blob(pe.off_se1, se1.data(),    pe.bytes_se1);
                if ((pi % 8) == 0 || pi + 1 == plan.size()) {
                    std::cout << "  decoded " << (pi + 1) << " / " << plan.size()
                              << " ('" << pe.rec->name << "')\n";
                    std::cout.flush();
                }
            }
            out.flush();
            out.close();
            std::cout << "output written: " << out_path << "\n";
        }

        // ---- pass 4: self-check (H5a gate) --------------------------------
        // Re-parse the output header independently.
        std::vector<gguf_header_scan::rec> orecs;
        uint64_t hdr_end_out2 = 0, data_start_out2 = 0;
        gguf_header_scan scan_out;
        std::vector<uint8_t> out_kv;
        {
            std::ifstream f(out_path, std::ios::binary | std::ios::ate);
            if (!f) {
                throw std::runtime_error("verify: failed to open '" + out_path + "'");
            }
            const uint64_t fsize = (uint64_t) f.tellg();
            f.seekg(0);
            std::vector<uint8_t> buf;
            bool parsed = false;
            for (int attempt = 0; attempt < 16; ++attempt) {
                const uint64_t want = std::min<uint64_t>(fsize, buf.size() + (uint64_t) 4 * 1024 * 1024);
                const size_t old = buf.size();
                buf.resize((size_t) want);
                f.read((char *) buf.data() + old, (std::streamsize) (want - old));
                if (!f) {
                    throw std::runtime_error("verify: failed reading header");
                }
                scan_out = gguf_header_scan{};
                scan_out.p   = buf.data();
                scan_out.end = buf.data() + buf.size();
                if (scan_out.parse(orecs)) {
                    parsed = true;
                    hdr_end_out2 = (uint64_t) (scan_out.p - buf.data());
                    data_start_out2 = (hdr_end_out2 + scan_out.alignment - 1) / scan_out.alignment * scan_out.alignment;
                    out_kv.assign(buf.data() + (scan_out.kv_start_p - buf.data()),
                                  buf.data() + (scan_out.kv_end_p - buf.data()));
                    break;
                }
                if (buf.size() >= fsize) {
                    throw std::runtime_error("verify: truncated header");
                }
            }
            if (!parsed) {
                throw std::runtime_error("verify: output header exceeds 64 MB");
            }
        }
        const uint64_t fsize_out = file_size(out_path);

        int failures = 0;
        auto gate = [&](const std::string & name, bool ok, const std::string & detail) {
            std::cout << (ok ? "[PASS] " : "[FAIL] ") << name;
            if (!detail.empty()) {
                std::cout << " — " << detail;
            }
            std::cout << "\n";
            if (!ok) {
                ++failures;
            }
        };

        // G1: header structure
        gate("G1a marker kv present and == 1",
             scan_out.saw_marker && scan_out.marker_value == 1, "");
        gate("G1b tensor count == input + 3*converted",
             orecs.size() == recs.size() + 3 * plan.size(),
             "out " + std::to_string(orecs.size()) + " vs expect " +
             std::to_string(recs.size() + 3 * plan.size()));
        gate("G1c original records unchanged (name/dims/type/off)", [&]() {
            if (orecs.size() < recs.size()) {
                return false;
            }
            for (size_t i = 0; i < recs.size(); ++i) {
                const auto & a = recs[i];
                const auto & b = orecs[i];
                if (a.name != b.name || a.n_dims != b.n_dims || a.type != b.type ||
                    a.off != b.off) {
                    return false;
                }
                for (uint32_t d = 0; d < a.n_dims; ++d) {
                    if (a.dims[d] != b.dims[d]) {
                        return false;
                    }
                }
            }
            return true;
        }(), "");
        gate("G1d plane records well-formed", [&]() {
            size_t oi = recs.size();
            for (const auto & pe : plan) {
                const std::string n = pe.rec->name;
                struct expect { std::string name; uint64_t count; uint32_t type; uint64_t off; };
                const expect es[3] = {
                    { n + "__plq",    pe.count_q,   GGML_TYPE_I32, pe.off_q },
                    { n + "__plse0",  pe.count_se0, GGML_TYPE_F16, pe.off_se0 },
                    { n + "__plse1",  pe.count_se1, GGML_TYPE_F16, pe.off_se1 },
                };
                for (int k = 0; k < 3; ++k, ++oi) {
                    if (oi >= orecs.size()) {
                        return false;
                    }
                    const auto & b = orecs[oi];
                    if (b.name != es[k].name || b.n_dims != 1 || b.dims[0] != es[k].count ||
                        b.type != es[k].type || b.off != es[k].off) {
                        return false;
                    }
                }
            }
            return true;
        }(), "");
        gate("G1e kv section: input bytes verbatim + marker appended",
             out_kv.size() >= kv_bytes_in.size() &&
             std::memcmp(out_kv.data(), kv_bytes_in.data(), kv_bytes_in.size()) == 0,
             "in kv " + std::to_string(kv_bytes_in.size()) + " B, out kv " +
             std::to_string(out_kv.size()) + " B");

        // G2: full data-section byte equality (input vs output, same relative offs)
        {
            std::ifstream a(in_path, std::ios::binary);
            std::ifstream b(out_path, std::ios::binary);
            a.seekg((std::streamoff) data_start_in);
            b.seekg((std::streamoff) data_start_out2);
            std::vector<char> ca(4u * 1024 * 1024), cb(4u * 1024 * 1024);
            bool same = true;
            uint64_t pos = 0;
            const uint64_t n = std::min(data_size_in, fsize_out - data_start_out2);
            while (pos < n) {
                const uint64_t want = std::min<uint64_t>(ca.size(), n - pos);
                a.read(ca.data(), (std::streamsize) want);
                b.read(cb.data(), (std::streamsize) want);
                if ((uint64_t) a.gcount() != want || (uint64_t) b.gcount() != want) {
                    same = false;
                    break;
                }
                if (std::memcmp(ca.data(), cb.data(), (size_t) want) != 0) {
                    same = false;
                    std::cout << "  first diff at data offset " << pos << "\n";
                    break;
                }
                pos += want;
            }
            gate("G2 data section byte-identical (rel. offsets preserved)", same && n == data_size_in,
                 "compared " + std::to_string(pos) + " B");
        }

        // G3: per-tensor planes re-decode bit-exact from the OUTPUT file
        {
            std::ifstream outf(out_path, std::ios::binary);
            std::vector<uint8_t> rawbuf;
            std::vector<uint8_t> qbuf, s0buf, s1buf;
            bool all_ok = true;
            std::string first_bad;
            for (const auto & pe : plan) {
                rawbuf.resize((size_t) pe.raw_bytes);
                outf.seekg((std::streamoff) (data_start_out2 + pe.rec->off));
                outf.read((char *) rawbuf.data(), (std::streamsize) pe.raw_bytes);
                if ((uint64_t) outf.gcount() != pe.raw_bytes) {
                    all_ok = false; first_bad = pe.rec->name + " (raw short read)";
                    break;
                }
                std::vector<uint32_t> qplane;
                std::vector<ggml_fp16_t> se0, se1;
                q3k_decode_planes(rawbuf.data(), (int) pe.rec->dims[1], (int) pe.rec->dims[0],
                                  (int) pe.rec->dims[2], qplane, se0, se1);
                qbuf.resize((size_t) pe.bytes_q);
                memcpy(qbuf.data(), qplane.data(), (size_t) pe.bytes_q);
                s0buf.resize((size_t) pe.bytes_se0);
                memcpy(s0buf.data(), se0.data(), (size_t) pe.bytes_se0);
                s1buf.resize((size_t) pe.bytes_se1);
                memcpy(s1buf.data(), se1.data(), (size_t) pe.bytes_se1);

                struct blob { uint64_t off; uint64_t bytes; const uint8_t * want; };
                const blob blobs[3] = {
                    { pe.off_q,   pe.bytes_q,   qbuf.data() },
                    { pe.off_se0, pe.bytes_se0, s0buf.data() },
                    { pe.off_se1, pe.bytes_se1, s1buf.data() },
                };
                std::vector<char> have(4u * 1024 * 1024);
                for (int k = 0; k < 3; ++k) {
                    uint64_t pos = 0;
                    while (pos < blobs[k].bytes) {
                        const uint64_t want = std::min<uint64_t>(have.size(), blobs[k].bytes - pos);
                        outf.seekg((std::streamoff) (data_start_out2 + blobs[k].off + pos));
                        outf.read(have.data(), (std::streamsize) want);
                        if ((uint64_t) outf.gcount() != want) {
                            all_ok = false;
                            first_bad = pe.rec->name + " (plane blob " + std::to_string(k) + " short read)";
                            break;
                        }
                        if (std::memcmp(have.data(), blobs[k].want + pos, (size_t) want) != 0) {
                            all_ok = false;
                            first_bad = pe.rec->name + " (plane blob " + std::to_string(k) +
                                        " mismatch at " + std::to_string(pos) + ")";
                            break;
                        }
                        pos += want;
                    }
                    if (!all_ok) {
                        break;
                    }
                }
                if (!all_ok) {
                    break;
                }
            }
            gate("G3 planes re-decode bit-exact from output file", all_ok, first_bad);
        }

        // G4: size formulas + final file size
        gate("G4a planes bytes == 0.5*E*M*K per tensor (formula)", [&]() {
            for (const auto & pe : plan) {
                const uint64_t EMK = pe.rec->dims[0] * pe.rec->dims[1] * pe.rec->dims[2];
                const uint64_t planes = pe.bytes_q + pe.bytes_se0 + pe.bytes_se1;
                if (planes * 2 != EMK) {
                    return false;
                }
            }
            return true;
        }(), "");
        gate("G4b output file size == planned",
             fsize_out == data_start_out2 + planes_end_rel,
             "actual " + std::to_string(fsize_out) + " vs planned " +
             std::to_string(data_start_out2 + planes_end_rel));

        // ---- report --------------------------------------------------------
        std::cout << "\n---- summary ----\n";
        std::cout << "converted tensors: " << plan.size() << "\n";
        std::cout << "q3_K raw bytes (GPU slot savings): " << total_raw << "\n";
        std::cout << "planes bytes (file growth): " << total_planes << "\n";
        std::cout << "input  " << in_path  << " " << fsize_in  << " B\n";
        std::cout << "output " << out_path << " " << fsize_out << " B\n";
        std::cout << (failures == 0 ? "ALL GATES PASS\n" : std::to_string(failures) + " GATE(S) FAILED\n");

        // write report file next to output
        {
            std::ofstream rep(out_path + ".report.txt");
            rep << "q3k_digest report\ninput: " << in_path << " (" << fsize_in << " B)\noutput: "
                << out_path << " (" << fsize_out << " B)\n";
            rep << "converted: " << plan.size() << " tensors; q3_K raw " << total_raw
                << " B; planes " << total_planes << " B\n";
            for (const auto & pe : plan) {
                rep << "  " << pe.rec->name << " K=" << pe.rec->dims[0] << " M=" << pe.rec->dims[1]
                    << " E=" << pe.rec->dims[2] << " raw=" << pe.raw_bytes << " planes="
                    << (pe.bytes_q + pe.bytes_se0 + pe.bytes_se1) << "\n";
            }
            rep << (failures == 0 ? "ALL GATES PASS\n" : "FAILED\n");
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}