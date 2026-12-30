/**
 * TongYi-Lite JNI Bridge
 *
 * Design principles (validated against llama.cpp b10173 official com.arm.aichat example):
 * 1. Direct JNI calls to llama C API — NO HTTP server inside the APK
 * 2. Token-by-token callback to Dart via JNI to achieve streaming typewriter effect
 * 3. Thread-safe: inference runs on a dedicated native thread, not the UI thread
 */

#include <android/log.h>
#include <jni.h>
#include <sys/system_properties.h>
#include <cstdlib>
#include <cstring>
#include <cctype>   // fix(review#6a): std::tolower for HTP device-name probe
#include <string>
#include <vector>
#include <chrono>
#include <mutex>
#include <thread>
#include <future>
#include <condition_variable>
#include <atomic>
#include <algorithm>
#include <limits>
#include <cmath>
#include <functional>
#include <sstream>
#include <deque>
#include <fstream>
#include <cstdlib>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>   // [TONGYI-LITE] pipe/dup2/read for the stderr->logcat forwarder
#include <cerrno>     // [TONGYI-LITE] errno for the same

// llama.cpp headers
#include "llama.h"
#include "common.h"
#include "speculative.h"   // official MTP/NextN speculative decoding driver
#include "sampling.h"      // common_sampler / common_sampler_sample_and_accept_n
#include "chat.h"          // common_chat_templates_* — GGUF 内嵌 jinja 模板（CLI --jinja 同路径）
#include "ggml-backend.h"
// gguf API + ggml type traits (dequant helpers kept for general use).
#include "ggml.h"
#include "gguf.h"
#include "ggml-opencl.h"   // [moe-cap-gate 2026-12-07] ggml_backend_opencl_moe_supported
#include "llama-moe-slot.h" // fix(review#3): llama_moe_slot_bank_buft —— bank 归属预判与模型加载同码（仅日志，不改控制流）
// [M1 D2 2026-12-28] internal llama.cpp headers for the D2 accuracy-gate
// instrumentation (nativeDumpKvCache / nativeTopKFromPrompt below):
//   llama-kv-cache.h / -iswa.h  per-layer K/V storage accessors (spark2_5 is
//                               ISWA: base cache for non-SWA layers + window
//                               cache for SWA layers);
//   ggml-common.h               block_q4_0 / block_q8_0 layouts + QK constants;
//   ggml-quants.h               GGML_API dequantize_row_q4_0 / _q8_0.
// (llama-kv-cells.h arrives via llama-kv-cache.h.)
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
// qwen3.5-4b is in the M1 test matrix (2026-12-23 owner directive): it is a
// HYBRID arch (GDN recurrent layers + attention layers) -> its KV lives in
// llama_memory_hybrid{_iswa}::get_mem_attn(), not a top-level llama_kv_cache.
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "ggml-common.h"
#include "ggml-quants.h"
#include <filesystem>
#include <set>

// mtmd — llama.cpp mainline vision/multimodal library (mmproj + image encoding)
#include "mtmd.h"
#include "mtmd-helper.h"

#define LOG_TAG "TongYiLite"
static void reportLoadingLog(const char *message);
static void reportSpecLog(const char *fmt, ...);
// fix(review#5, 问题5): 结构化加载失败码 — 实现见 g_last_loading_msg 附近（同 reportLoadingLog 的前置声明模式）。
// load() 各关键路径落值，Kotlin 经 nativeGetLastLoadInfo 读走 JSON。
static void set_last_load_info(const std::string & backend, int gpu_layers, const char * reason);
static std::string get_last_load_info();
// fix(review#5): FASTRPC_WALL 判定的进程内唯一「加载日志」来源（ggmlLogToLogcat 尾档）。
static void reset_ggml_log_tail();
static bool ggml_log_tail_has_fastrpc_wall();
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// [moe-cap-gate 2026-12-07] 当前模型是否 MoE（专家模型）：
//  - 带 split-MoE manifest -> 是（manifest 只为 MoE 模型生成）；
//  - 否则只读 GGUF header（no_alloc，不碰张量数据）扫 ffn_*_exps /
//    moe_exps 张量名。dense 模型返回 false，门禁不触发。
static bool model_is_moe_experts(const char * model_path, const char * manifest_path) {
    if (manifest_path && manifest_path[0] != '\0') {
        return true;
    }
    if (model_path == nullptr) {
        return false;
    }
    struct gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * ctx = gguf_init_from_file(model_path, params);
    if (ctx == nullptr) {
        return false;
    }
    bool moe = false;
    const int64_t n = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n && !moe; i++) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (name != nullptr && (strstr(name, "ffn_gate_exps") != nullptr ||
                                strstr(name, "ffn_up_exps") != nullptr ||
                                strstr(name, "ffn_down_exps") != nullptr ||
                                strstr(name, "moe_exps") != nullptr)) {
            moe = true;
        }
    }
    gguf_free(ctx);
    return moe;
}

// ============================================================================
// GPU detection
// ============================================================================
// Probe the ggml backend registry for a usable GPU device (Vulkan on Android).
// Returns the number of layers to offload: 0 when no GPU is present, or a
// large value ("all layers") when one is. Doing this at runtime — instead of
// hardcoding n_gpu_layers — keeps the same APK working on devices whose driver
// does not expose Vulkan, where blindly asking for GPU layers used to hang the
// loader while trying to reserve device memory.
// [tongyi R7 2026-12-17 user-directed] prefill 分块上限：loadModel 按卸载形态定
// ——全 GPU(>=90 层) => 引擎 n_ubatch(512)；其余 => 32（bonsai 104s 停止响应判例
// 只约束非全 GPU 退路）。env TONGYI_PREFILL_CHUNK 覆写。见 n_ubatch 决议处赋值。
static volatile int g_prefill_chunk_cap = 32;

static int detect_gpu_layers() {
    const size_t n_dev = ggml_backend_dev_count();
    LOGI("ggml backend devices: %zu", n_dev);

    int gpu_found = 0;
    for (size_t i = 0; i < n_dev; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) {
            continue;
        }
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        size_t free_mem = 0, total_mem = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);
        LOGI("  device[%zu] name=%s desc=%s type=%d mem=%.0f/%.0f MiB",
             i,
             ggml_backend_dev_name(dev)        ? ggml_backend_dev_name(dev)        : "?",
             ggml_backend_dev_description(dev) ? ggml_backend_dev_description(dev) : "?",
             (int)type,
             free_mem  / 1048576.0,
             total_mem / 1048576.0);
        // Accept both discrete GPUs (GGML_BACKEND_DEVICE_TYPE_GPU) and
        // integrated GPUs (GGML_BACKEND_DEVICE_TYPE_IGPU). On Android the
        // Vulkan backend enumerates Adreno / Mali as IGPU (type=2), NOT as
        // GPU (type=1), so only checking GPU used to miss mobile Vulkan.
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU ||
            type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpu_found = 1;
        }
    }

    if (!gpu_found) {
        LOGW("No GPU backend available -> CPU-only inference");
        return 0;
    }
    LOGI("GPU backend available -> offloading all layers");
    return 999;
}

// ============================================================================
// Generation stats — captured at completion time, surfaced to Dart so the UI
// shows the SAME tokens/sec the native log reports (real llama.cpp token count
// / pure generation time), not emitted-character count over wall-clock time
// that also includes prompt prefill. Written by completion(), read by
// Java_..._nativeGetLastStats().
// ============================================================================
struct GenStats {
    int    n_gen       = 0;   // real llama.cpp decoded tokens (tok/s numerator)
    double t_gen_ms    = 0;   // pure generation wall time (tok/s denom, excludes prefill)
    double t_prompt_ms = 0;   // prompt prefill time (气泡 Prefill tok/s 的分母)
    double t_vision_ms = 0;   // image-encode (vision) wall time, ms — "识图时间"
    double t_audio_ms  = 0;   // audio-encode (speech) wall time, ms — "听音时间"
    int    lcp_prefix  = -1;  // B5: LCP 增量 prefill 保住的 token 数（-1 = 无测量）
    int    n_prompt    = 0;   // B5: 本次请求 prompt token 总数（LCP 分母 / Prefill 分子）
};
static GenStats g_last_stats;

// ============================================================================
// CPU topology — count big cores for the thread pool
// ============================================================================
// Reads /proc/cpuinfo and counts how many cores are "big" (performance) vs
// "little" (efficiency). Rationale: for inference thread count we want ALL
// cores when the SoC has no little cluster (e.g. Snapdragon 8s Gen 4 =
// 1×X4 + 7×A720, all big), but only the big cores when the SoC is big.LITTLE
// (little cores are slower and cause contention / thermal issues). The old
// heuristic `nt = hc/2` wasted half the machine on all-big SoCs (measured:
// 8 cores → 4 threads → 27B Q1_0 CPU 0.8 tok/s, 4B Q4_K_M CPU 6.8 tok/s).
// ARM Cortex part IDs (from /proc/cpuinfo "CPU part"):
//   little: A53=0xd03, A55=0xd05, A510=0xd46, A520=0xd80
//   big:    A72=0xd08, A73=0xd09, A75=0xd40, A76=0xd41, A77=0xd42, A78=0xd44,
//           A710=0xd47, A715=0xd48, A720=0xd81, A725=0xd4b, X1=0xd45, X2=0xd46,
//           X3=0xd4a, X4=0xd82, X925=0xd84, X930=0xd85
// Unknown parts (Qualcomm custom: Kryo Gold 0x805 etc.; alioth/K40 甚至把 A55 簇
// 报成 0xd0d) cannot be trusted as big — fall back to the per-core cpufreq
// cpuinfo_max_freq: < 2.05 GHz = little cluster (A55 1.8 GHz / A510 ≤2.0 GHz),
// ≥ 2.05 GHz = big (A7xx/X 类 ≥2.4 GHz). Unreadable freq → keep old "big" default.
// Returns number of big cores, or -1 if /proc/cpuinfo cannot be parsed.
static int read_cpu_max_freq_khz(int cpu) {
    if (cpu < 0) return -1;
    char path[96];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    std::ifstream f(path);
    long v = -1;
    if (f.is_open()) f >> v;
    return (f.is_open() && v > 0) ? (int) v : -1;
}

static int detect_big_core_count() {
    std::ifstream f("/proc/cpuinfo");
    if (!f.is_open()) {
        LOGW("detect_big_core_count: cannot open /proc/cpuinfo");
        return -1;
    }
    int big = 0, little = 0;
    std::string line;
    int cur_cpu = -1;
    while (std::getline(f, line)) {
        // Track "processor : N" so unknown parts can consult that core's freq.
        if (line.compare(0, 9, "processor") == 0) {
            size_t colon = line.find(':');
            cur_cpu = colon != std::string::npos
                      ? atoi(line.c_str() + colon + 1) : -1;
            continue;
        }
        // "CPU part\t: 0xd81"
        size_t p = line.find("CPU part");
        if (p == std::string::npos) continue;
        size_t colon = line.find(':', p);
        if (colon == std::string::npos) continue;
        unsigned long part = strtoul(line.c_str() + colon + 1, nullptr, 16);
        switch (part) {
            case 0xd03: // A53
            case 0xd05: // A55
            case 0xd46: // A510
            case 0xd80: // A520
                little++;
                break;
            default: {
                // Unknown part — decide by that core's max frequency instead
                // of blindly treating it as big (K40/870 misreport gave
                // big=8 little=0 and put 4×A55 into the decode thread pool).
                const int khz = read_cpu_max_freq_khz(cur_cpu);
                if (khz > 0 && khz < 2050000) {
                    little++;
                } else {
                    big++;
                }
                break;
            }
        }
    }
    if (big + little == 0) return -1;
    LOGI("CPU topology: big=%d little=%d", big, little);
    return big;
}

// ============================================================================
// LoadingCallback — C-side callback interface for loading progress logs
// ============================================================================

// ============================================================================
// InferenceEngine — wraps model + context + generation
// ============================================================================

// ----------------------------------------------------------------------------
// UTF-8 helpers — keep Java string construction crash-free
// ----------------------------------------------------------------------------
// llama.cpp emits token pieces as raw bytes. For bytes >= 0x80 with no matching
// vocab token it uses "byte-fallback" tokens that produce ONE byte at a time
// (e.g. a lone 0xBE). Passing such bytes straight to JNI's NewStringUTF() aborts
// the process ("input is not valid Modified UTF-8: illegal start byte"). We
// therefore (a) buffer raw bytes across tokens and only forward *complete* UTF-8
// sequences to the callback, and (b) build Java strings via UTF-16 so any stray
// byte becomes U+FFFD instead of crashing the app.
// ----------------------------------------------------------------------------
static int utf8_seq_len(const std::string &s, size_t pos) {
    if (pos >= s.size()) return 0;
    unsigned char c = (unsigned char)s[pos];
    int len;
    if      (c < 0x80)       len = 1;
    else if ((c & 0xE0) == 0xC0) len = 2;
    else if ((c & 0xF0) == 0xE0) len = 3;
    else if ((c & 0xF8) == 0xF0) len = 4;
    else return -1; // invalid lead byte -> consume 1 as replacement
    if (pos + (size_t)len > s.size()) return 0; // incomplete tail, wait for more
    for (int k = 1; k < len; k++) {
        unsigned char cc = (unsigned char)s[pos + k];
        if ((cc & 0xC0) != 0x80) return -1; // not a continuation byte -> invalid
    }
    return len;
}

static jstring utf8_to_jstring(JNIEnv *env, const std::string &s) {
    std::u16string u16;
    size_t i = 0;
    while (i < s.size()) {
        int adv = utf8_seq_len(s, i);
        if (adv <= 0) { u16.push_back(0xFFFD); i++; continue; } // invalid/incomplete -> replacement
        uint32_t cp = (unsigned char)s[i] &
                      ((adv == 1) ? 0x7F : (adv == 2) ? 0x1F : (adv == 3) ? 0x0F : 0x07);
        for (int k = 1; k < adv; k++) {
            cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        }
        i += adv;
        if (cp <= 0xFFFF) {
            u16.push_back((char16_t)cp);
        } else {
            cp -= 0x10000;
            u16.push_back((char16_t)(0xD800 | (cp >> 10)));
            u16.push_back((char16_t)(0xDC00 | (cp & 0x3FF)));
        }
    }
    return env->NewString((const jchar *)u16.data(), (jsize)u16.size());
}

// SentencePiece encodes spaces as U+2581 ("▁"). Render it as a normal ASCII
// space so output doesn't show a missing-glyph box.
static void sp_space_to_ascii(std::string &s) {
    const char sp[3] = { (char)0xE2, (char)0x96, (char)0x81 }; // "▁" UTF-8
    size_t pos = 0;
    while ((pos = s.find(sp, pos, 3)) != std::string::npos) {
        s.replace(pos, 3, " ");
        pos += 1;
    }
}

// Length of the common prefix of two token vectors. Used by cross-turn KV
// incremental prefill to decide how many KV positions can be kept.
static int longest_common_prefix(const std::vector<llama_token> &a,
                                 const std::vector<llama_token> &b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return (int)i;
}

// MemAvailable from /proc/meminfo (bytes); 0 when unreadable. On UMA SoCs
// (Adreno OpenCL/Vulkan) GPU buffers ARE system RAM, and an over-committed
// GPU offload does not fail cleanly — it hard-hangs the KGSL subsystem and
// reboots the whole phone (observed 3x with Ternary-Bonsai-2-27B PTQ1_0 on
// OpenCL). Callers must treat 0 as "unknown" and skip the guard.
static int64_t read_mem_available_bytes() {
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) return 0;
    char line[256];
    while (f.getline(line, sizeof(line))) {
        long long kb = 0;
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) return kb * 1024LL;
    }
    return 0;
}

// KV cache K-type selection (Settings -> Inference Engine -> KV Precision).
// 0 = q4_0 (default), 1 = q8_0. V is always F16: quantized V requires flash
// attention (llama-context refuses otherwise) and this app keeps FA disabled.
// [R-012] Exception: MLA models (bailingmoe3, detected via
// llama_model_is_mla()) have no independent V cache — type_v is mirrored to
// type_k at ctx creation purely to pass llama-context's type_k == type_v
// precondition, so q4_0/q8_0 applies to the MLA compressed-K cache directly.
static std::atomic<int> g_kv_cache_type{0};
// [dspark 2026-10-14] P1: opt-in flash attention (设置→推理引擎). 0=off (default,
// legacy behavior), 1=on. Applied at the next model load. See the ctx-creation
// note: hybrid archs force it off until FA-after-KV-reuse is verified there.
static std::atomic<int> g_flash_attn{0};

// --- OOM guard configuration (vk_flags.conf overridable, 2026-09-27) ---
// The guard protects against KGSL/dm wedges (full device reboots) when total
// demand exceeds physical RAM on UMA phones. Its headroom constants are
// judgement calls, so expose them instead of hardcoding:
//   TONGYILITE_NO_OOM_GUARD=1           skip guard refusals entirely (risk: hard reboot)
//   TONGYILITE_OOM_PRE_HEADROOM_MB=<n>  pre-load headroom,  default 768
//   TONGYILITE_OOM_POST_HEADROOM_MB=<n> post-load headroom, default 1536
// The effective values are printed to the loading log on every attempt so the
// guard's inputs and math stay visible to the user.
static bool oom_guard_disabled() {
    const char *e = getenv("TONGYILITE_NO_OOM_GUARD");
    // [测量口 2026-10-30] vk_flags.conf 写 TONGYI_OOM_GUARD_FORCE=1 ⇒ 无视 App 开关强制启用守卫。
    // 用途：守卫口径修好后，需要在"开关被人工关掉"的机器上证明**开着守卫也能加载**（否则取证
    // 只能跑在旁路态，等于没验收）。仅影响本进程本次启动，不改任何持久设置。
    const char *fw = getenv("TONGYI_OOM_GUARD_FORCE");
    if (fw && fw[0] == '1') return false;
    return e && e[0] == '1';
}
static int64_t oom_headroom_bytes(const char *name, int64_t default_mb) {
    const char *e = getenv(name);
    if (!e || !*e) return default_mb << 20;
    char *end = nullptr;
    long long mb = strtoll(e, &end, 10);
    if (end == e || mb < 0) return default_mb << 20;
    return (int64_t)mb << 20;
}

// [tongyi r7 H4c 2026-12-30] Pre-load OOM estimate correction for plane-embedded
// GGUFs. tools/q3k_digest.cpp embeds the batched-MoE q3_K planes as carrier
// tensors and flags the file with KV marker tongyi.q3k_planes_embedded == 1;
// the engine then uploads the planes straight from the mmap and never
// dereferences the raw q3_K span, which stays cold in the page cache. The plain
// weights_est = st_size proxy would over-count that cold span, so walk the GGUF
// header (KV section + tensor records; layout mirrored from
// tools/q3k_digest.cpp gguf_header_scan) and return the raw q3_K bytes to
// subtract. Returns 0 for unmarked files — their estimate stays bit-identical
// to the r6 baseline. Any parse anomaly also yields 0 (conservative direction:
// the pre-check simply stays stricter).
static bool gguf_kv_skip(const uint8_t * & p, const uint8_t * end, uint32_t type, int depth) {
    if (depth > 4) {
        return false;
    }
    switch (type) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: {
            if ((size_t)(end - p) < 1) return false;
            p += 1;
            return true;
        }
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: {
            if ((size_t)(end - p) < 2) return false;
            p += 2;
            return true;
        }
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: {
            if ((size_t)(end - p) < 4) return false;
            p += 4;
            return true;
        }
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: {
            if ((size_t)(end - p) < 8) return false;
            p += 8;
            return true;
        }
        case GGUF_TYPE_STRING: {
            uint64_t n = 0;
            memcpy(&n, p, 8);
            p += 8;
            if ((size_t)(end - p) < n) return false;
            p += n;
            return true;
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            memcpy(&elem, p, 4);
            memcpy(&cnt, p + 4, 8);
            p += 12;
            if (cnt > 10000000) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!gguf_kv_skip(p, end, elem, depth + 1)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

static int64_t gguf_q3k_cold_raw_bytes(const char * path, int64_t file_size) {
    if (path == nullptr || file_size <= 0) {
        return 0;
    }
    // The header (KV section + tensor records) is a few MB at most; the digest
    // tool itself caps header parsing at 64 MB. Mirror that cap.
    static const int64_t kHeaderCap = 64ll * 1024 * 1024;
    const size_t cap = (size_t) std::min<int64_t>(file_size, kHeaderCap);
    std::vector<uint8_t> buf;
    {
        FILE * f = fopen(path, "rb");
        if (f == nullptr) {
            return 0;
        }
        buf.resize(cap);
        const size_t got = fread(buf.data(), 1, cap, f);
        fclose(f);
        buf.resize(got);
    }
    if (buf.size() < 24 || memcmp(buf.data(), "GGUF", 4) != 0) {
        return 0;
    }
    const uint8_t * p   = buf.data();
    const uint8_t * end = p + buf.size();
    auto take = [&](void * dst, size_t n) -> bool {
        if ((size_t)(end - p) < n) return false;
        memcpy(dst, p, n);
        p += n;
        return true;
    };
    auto take_str = [&](std::string & s) -> bool {
        uint64_t n = 0;
        if (!take(&n, 8) || (size_t)(end - p) < n) return false;
        s.assign((const char *) p, (size_t) n);
        p += n;
        return true;
    };

    p += 4; // magic
    uint32_t version = 0;
    if (!take(&version, 4)) return 0;
    if (version < 2 || version > 3) return 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (version == 2) {
        uint32_t a = 0, b = 0;
        if (!take(&a, 4) || !take(&b, 4)) return 0;
        n_tensors = a;
        n_kv      = b;
    } else {
        if (!take(&n_tensors, 8) || !take(&n_kv, 8)) return 0;
    }
    if (n_tensors > 1000000 || n_kv > 100000) return 0;

    bool embedded = false;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!take_str(key) || !take(&type, 4)) return 0;
        if (key == "tongyi.q3k_planes_embedded" && type == GGUF_TYPE_UINT32) {
            uint32_t v = 0;
            if (!take(&v, 4)) return 0;
            embedded = (v == 1);
            if (embedded) break;
        } else if (!gguf_kv_skip(p, end, type, 0)) {
            return 0;
        }
    }
    if (!embedded) {
        return 0;
    }

    int64_t cold = 0;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t n_dims = 0, type = 0;
        uint64_t dims[4] = { 0, 0, 0, 0 };
        uint64_t off = 0;
        if (!take_str(name) || !take(&n_dims, 4)) return 0;
        if (n_dims > 4) return 0;
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!take(&dims[d], 8)) return 0;
        }
        if (!take(&type, 4) || !take(&off, 8)) return 0;
        // Conversion gate — mirrors ggml-opencl set_tensor 3D MoE planes and
        // tools/q3k_digest.cpp q3k_gate_reason (Q3_K, 3 dims, E > 1,
        // K % 256 == 0, M % 128 == 0). Raw bytes = ggml_row_size(Q3_K) per row.
        if (type == GGML_TYPE_Q3_K && n_dims == 3 && dims[2] > 1 &&
            dims[0] % 256 == 0 && dims[1] % 128 == 0) {
            const uint64_t row = ((dims[0] + 255) / 256) * 110;
            cold += (int64_t)(row * dims[1] * dims[2]);
        }
    }
    return cold;
}

// [TongYi-Lite 2026-11-08 reload 竞态修复①] 在飞 decode 计数。
// 病根：load() 的 prefill-warmup（本文件 llama_decode 调用点）与 generate/completion 的
// decode 全都不持 mtx，而 unload() 只看 is_running 就直接 llama_free(context)。于是第二次
// loadModel 的 unload() 能在「别人的 decode 还在跑」时把 context 释放掉，那个 decode 随后
// 解引用已释放的图张量 → ggml_is_empty(NULL) SIGSEGV（fault addr 0x10）。
// 真机实测时序（K40，2026-11-08 20:02–20:04）：load#1 打完 "Model loaded." 后进入 warmup
// 的 128-token llama_decode（跑了 86 s），1.7 s 后 load#2 在另一条线程进来，unload() 照常
// 释放 context（ENTER 时 is_running=0，因为 warmup 从不置 is_running），~llama_context 打完
// 24 ms 后 warmup 那条 llama_decode 就炸了。
// 修法：所有 decode 进出计数，unload() 先置 should_stop 再等排空，然后才 free。
static std::atomic<int> g_decode_in_flight{0};
static std::mutex     g_decode_drain_mtx;
static std::condition_variable g_decode_drain_cv;

struct tyl_decode_guard {
    tyl_decode_guard() { g_decode_in_flight.fetch_add(1, std::memory_order_acq_rel); }
    ~tyl_decode_guard() {
        if (g_decode_in_flight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            g_decode_drain_cv.notify_all();
        }
    }
    tyl_decode_guard(const tyl_decode_guard &) = delete;
    tyl_decode_guard & operator=(const tyl_decode_guard &) = delete;
};

// --- Safe token sampling (2026-10-07 voice-input crash fix) ---
// The split-MoE slot runtime throws std::runtime_error ("requires more than
// N unique experts in one graph") when a ubatch exceeds the bank; crossing
// the C API boundary that means std::terminate -> SIGABRT. Catch and report
// as a decode failure so generation stops gracefully instead of killing the app.
static int32_t safe_decode(struct llama_context * ctx, llama_batch batch) {
    tyl_decode_guard tyl_guard;   // [TongYi-Lite 2026-11-08] 见上：让 unload() 能等在飞 decode
    try {
        return llama_decode(ctx, batch);
    } catch (const std::exception & e) {
        LOGE("llama_decode threw: %s", e.what());
        return -1;
    }
}

// 0.7.0: common_speculative_process() takes the C++ common_batch; wrap a legacy
// llama_batch (id/pos/first-seq/logits, which is all the spec impls read here)
static common_batch legacy_to_common_batch(const llama_batch & b) {
    common_batch cb;
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        const llama_seq_id seq = (b.seq_id[i] != nullptr && b.n_seq_id[i] > 0) ? b.seq_id[i][0] : 0;
        cb.add(b.token[i], b.pos[i], seq, b.logits[i] != 0);
    }
    return cb;
}

// llama_sampler_sample() contains two unrecoverable GGML_ASSERT aborts
// (logits == nullptr / selected out of range) that SIGABRT the whole app in
// release builds — tombstone from the field: ggml_abort inside
// llama_sampler_sample called straight from InferenceEngine::completion.
// This helper replicates llama_sampler_sample() minus the fatal asserts:
//   * null logits -> one recovery re-decode of the token already sitting at
//     recover_pos (restores the outputs buffer, e.g. after a turn where the
//     prefill loop was skipped by incremental KV reuse), then graceful -1;
//   * degenerate chain output (selected out of range) -> first candidate.
// Behavior is otherwise byte-identical (same chain, same apply/accept order).
// The candidate buffer is thread_local and reused across tokens/turns, so the
// per-token O(vocab) allocation stays a one-time cost.
static llama_token sample_token_safe(
        llama_context * ctx,
        struct llama_sampler * chain,
        llama_token recover_token,   // token already decoded at recover_pos (-1 = unknown)
        llama_pos    recover_pos,    // KV position of recover_token (-1 = no recovery)
        const char * tag) {
    static thread_local std::vector<llama_token_data> cur;
    const int n_vocab =
        llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr && recover_token >= 0 && recover_pos >= 0) {
        LOGW("[%s] logits unavailable -> recovery re-decode of token %d at pos %d",
             tag, (int)recover_token, (int)recover_pos);
        llama_batch rb = llama_batch_init(1, 0, 1);
        rb.n_tokens = 1;
        rb.token[0] = recover_token;
        rb.pos[0]   = recover_pos;
        rb.n_seq_id[0] = 1;
        rb.seq_id[0][0] = 0;
        rb.logits[0] = 1;
        const int ret = safe_decode(ctx, rb);
        llama_batch_free(rb);
        if (ret == 0) logits = llama_get_logits_ith(ctx, -1);
    }
    if (logits == nullptr) {
        LOGE("[%s] logits unavailable after recovery -> stop generation gracefully "
             "(no SIGABRT)", tag);
        return -1;
    }
    if ((int)cur.size() != n_vocab) cur.resize(n_vocab);
    for (llama_token t = 0; t < n_vocab; t++) {
        cur[t] = llama_token_data{t, logits[t], 0.0f};
    }
    llama_token_data_array cur_p = {
        /* .data    = */ cur.data(),
        /* .size    = */ cur.size(),
        /* .selected= */ -1,
        /* .sorted  = */ false,
    };
    llama_sampler_apply(chain, &cur_p);
    llama_token out = (cur_p.selected >= 0 && cur_p.selected < (int32_t)cur_p.size)
        ? cur_p.data[cur_p.selected].id
        : cur_p.data[0].id;
    llama_sampler_accept(chain, out);
    return out;
}

// --- Chat template rendering with growth (2026-10-07 local-agent empty-reply fix) ---
// llama_chat_apply_template() ALWAYS returns the full rendered length and only
// strncpy()s min(needed, buf_len) bytes. The old fixed 16KB stack buffer made
// agent-mode prompts (system prompt + tool defs ≈ 19KB on-device) overflow:
// the caller saw n > buf_len, misread it as failure and fell back to the raw
// prompt — empty in the agent path → 0-token prompt → "模型返回空响应".
// Render into a heap buffer sized by the first call's returned requirement.
static std::string apply_chat_template_grown(
        const std::vector<llama_chat_message> & chat,
        bool add_ass,
        const char * tag,
        const char * tmpl = "chatml") {
    std::vector<char> buf(16384);
    int32_t n = llama_chat_apply_template(
        tmpl, chat.data(), chat.size(), add_ass, buf.data(), (int32_t)buf.size());
    if (n > (int32_t)buf.size()) {
        LOGI("[%s] chat template needs %d bytes > default buffer, regrowing", tag, n);
        buf.resize((size_t)n + 4096);
        n = llama_chat_apply_template(
            tmpl, chat.data(), chat.size(), add_ass, buf.data(), (int32_t)buf.size());
    }
    if (n <= 0 || n >= (int32_t)buf.size()) {
        LOGW("[%s] chat template render failed (n=%d)", tag, n);
        return std::string();
    }
    return std::string(buf.data(), (size_t)n);
}

struct InferenceEngine {
    llama_model *model   = nullptr;
    const struct llama_vocab *vocab = nullptr; // extracted from model for new API
    llama_context *context = nullptr;
    llama_context *mtp_ctx = nullptr;  // second context running only the NextN/MTP head
    llama_model *draft_model = nullptr; // dspark draft model (independent GGUF head)
    llama_context *dspark_ctx = nullptr; // draft context for DFlash/DSpark speculative
    bool dspark_enabled = false;        // dspark head loaded and usable
    // [M0 seat-verify 2026-12-25] 降档① NPU verify 席（env TONGYILITE_VERIFY_NPU_SEAT=1）。
    // R-a（P-1 判决 L191）：trunk→HTP 设备 buft；共享 KV→HTP host buft；产品 ctx 一行不动。
    // 二次 model load（D-2 双驻留）：per-layer 权重放置只探测本层设备的 buft 表 + CPU 回退
    // （llama-model.cpp get_layer_buft_list），单次 load 无法同时 trunk→HTP、专家→OpenCL——
    // 先例：draft_model 二次 load + dspark ctx_other。verify_model = 同 GGUF 同 moe 参数、
    // devices=[HTP]；verify_ctx = 第三上下文，ctx_other=context 共享 KV。
    llama_model  *verify_model     = nullptr;
    llama_context *verify_ctx      = nullptr;
    bool          verify_npu_seat  = false;
    // devices 数组须与引擎同寿（model_params.devices 指向它；llama_prepare_model_devices
    // 在 load 期读取——与 static pinned_devices 同款理由，但成员数组随引擎释放）。
    ggml_backend_dev_t verify_devices[2] = {nullptr, nullptr};
    int  dspark_block_size = 16;        // trained DSpark noise-block size (dflash.block_size)
    llama_model_params model_params;
    llama_context_params ctx_params;

    // Vision: mtmd context for the loaded mmproj (multimodal projector).
    // null when no mmproj was loaded -> the model is text-only even if its
    // catalog type is vision. vision_loaded mirrors mmproj != nullptr.
    mtmd_context *mmproj = nullptr;
    bool vision_loaded = false;
    // Audio: whether the loaded mmproj also ships an audio encoder (Gemma 4 E2B
    // native speech). Mirrors mtmd_support_audio(mmproj) at load time so the
    // Dart UI can gate the mic button and the completion path can reject audio
    // when the current model cannot understand it.
    bool audio_loaded = false;
    int  audio_sample_rate = -1;

    // MTP (multi-token prediction) speculative decoding. Enabled at load time iff
    // the model contains NextN layers (llama_model_n_layer_nextn > 0). The MTP head
    // drafts several tokens cheaply; the target model then verifies them all in a
    // single forward pass, so one decode step yields several accepted tokens.
    bool mtp_enabled = false;
    // Clover (diffusion LLM) block-diffusion decode. Enabled at load time iff the
    // GGUF reports general.architecture == "clover_moe" and the vocab carries a
    // mask token. The answer is then produced by the masked-block self-speculative
    // scheduler (common_speculative DRAFT_SELF + entropy acceptance) — the same
    // path validated in the lab CLI (PR #31306 commit 2) — never by plain AR.
    bool clover_self_enabled = false;
    // Clover 架构标志（独立于 draft-self 实验开关）：completion 路径据此
    // 走 GGUF 内嵌 jinja 模板（dllm-CLOVER-APP-G，真机 830 乱码定罪：
    // 内置 chatml 回退+Qwen3 空 think 注入 → 偏离训练分布 → 空/乱码）。
    bool is_clover_model = false;
    // Nanbeige4.x 架构标志：同判据同修法（[nanbeige-garble 2026-11-09]）。
    // 其内嵌模板要求 assistant 段以 <think> 开启器收口（thinking off 时模板
    // 自渲染空 think 块），chatml 回退路不注入开启器 → 偏离训练分布 → 乱码
    // （真机 fuxi 2026-11-09 实锤，与 ling-garble 同症）。
    bool is_nanbeige_model = false;
    // [minicpm5-garble 2026-12-04] 同症同修族第四例：MiniCPM5-15B-A2.5B 内嵌
    // jinja（含 thinking 控制）必须走 jinja 路；chatml 裸渲染偏离训练分布
    // （真机 K40 实锤：首 token 后空 piece/碎片乱码早停；host CLI --jinja 干净）。
    bool is_minicpm5_model = false;
    int  n_draft_max = 1;   // how many tokens the MTP head drafts per step (upper bound).
                            // 2026-11-08 定案 2→1（机主裁决，不再真机 AB）：手机端
                            // GPU 解码 compute-bound（740 ornith 308ms/tok vs ~70ms
                            // 内存下限），verify 批 (1+n) 成本近线性——n=2 实测净亏
                            // （"MTP更慢"），n=1 把亏损压到最小；收益翻身只能等
                            // memory-bound 场景（CPU / 大批摊薄读权重）。自适应在
                            // n=1 下无下调空间，恒为 1。

    // Adaptive draft budget. Speculative gain hinges on ACCEPTANCE: each iteration
    // verifies a (1+n_draft)-token batch on the target, which on a compute-bound
    // model costs ~(1+n_draft) single-token decodes. If the head keeps producing
    // rejected drafts, that verify cost is pure waste. We track a running acceptance
    // rate and shrink n_draft (so the verify batch shrinks) when the head is doing
    // badly — the llama.cpp server does the same "draft only what pays off" idea
    // (slot.get_n_draft_max + per-slot acceptance stats).
    float  mtp_accept_sum   = 0;  // accepted draft tokens (running window)
    float  mtp_draft_sum    = 0;  // drafted tokens (running window)
    int    mtp_adaptive_max = n_draft_max;
    // 草稿空转自动关闭（2026-10-16）：dspark 连续多轮 drafted 0（如 dflash 头
    // 加载/对齐坏了）时，每 token 白跑一次草稿前向 + seq_rm，纯亏。连续
    // kSpecDeadStreak 次空草稿即禁用本会话草稿（adaptive 永不触发的盲区：
    // 退避门槛 drafted>=12 永远凑不齐）。
    static constexpr int kSpecDeadStreak = 8;
    int  mtp_empty_streak = 0;
    bool mtp_spec_dead    = false;

    // 收益门控（2026-12-22 止血件，宿主静态开发；正确性=USB 测试机，判卷=K90）。
    // 自适应按 accept 档位收缩 n，但当前 γ（行价≈0.34×n）下 rate=0.366 仍是净亏
    // （实测 4.3-5.8 vs no-spec 11.8）——门控用逐步 (n_draft, verify_ms) 最小二乘
    // 回归截距估 no-spec 单步时长，对比 spec 实测吞吐；净亏 → 关草稿走空草稿
    // fallback（n=0 普通解码，复用 mtp_spec_dead 同一条退化通路），周期重新探针。
    // conf 开关 TONGYILITE_SPEC_REVENUE_GATE=1（缺省关=不改产品行为，供 AB）。
    bool   rg_enabled    = false;
    bool   rg_off        = false;   // 当前窗口关断：跳过草稿，直通普通解码
    int    rg_off_steps  = 0;       // 关断期已跑步数（≥24 步重新探针）
    int    rg_win_steps  = 0;       // 当前窗口步数（每 8 步裁决一次）
    int    rg_n          = 0;       // 拟合样本数（含 n=0 直通步，恰为截距样本）
    double rg_sx  = 0, rg_sxx = 0, rg_sy = 0, rg_sxy = 0; // Σn,Σn²,Σverify_ms,Σn·verify_ms
    double rg_sz  = 0;              // Σsample_ms（直通步的 sample 相计入 plain 侧开销）
    double rg_tok = 0, rg_step = 0; // Σ(accepted+1), Σstep_ms（窗口内）

    // Cross-turn KV incremental prefill. Instead of wiping the whole KV and
    // re-prefilling the entire conversation every turn, we keep the common prefix
    // of the previous turn's prompt and only prefill the newly-added suffix.
    // prev_prompt_tokens is cached AFTER truncation so it matches the KV exactly.
    std::vector<llama_token> prev_prompt_tokens; // last turn's full prompt tokens (+gen)
    bool                     have_prev_kv = false; // KV currently == prev_prompt_tokens

    // [dspark 2026-10-14] KV checkpoint at a prefill chunk boundary (Tier-1 reuse).
    // Hybrid (recurrent-cell) archs reject ANY tail truncation via seq_rm unless
    // RS slots are allocated (n_rs_seq), and llama_state_seq_get_data does NOT
    // carry the RS rollback planes — so a checkpoint restored mid-sequence can
    // never be truncated further. The fix: snapshot the KV exactly AT a prefill
    // chunk boundary (cells + recurrent state), and on the next turn continue
    // decoding from that boundary — zero rollback, zero RS, zero extra VRAM.
    // Constraint: the new prompt must match the checkpoint tokens through the
    // checkpoint's whole length (LCP >= B), which the LCP check enforces.
    std::vector<uint8_t>     rs_ckp_data;    // llama_state_seq_get_data payload
    std::vector<llama_token> rs_ckp_tokens;  // prompt tokens [0, B) covered by it
    bool                     rs_ckp_valid = false;

    // Snapshot sequence-0 KV (cells + recurrent state) together with the token
    // prefix it corresponds to. Called between llama_decode() calls only.
    void capture_kv_checkpoint(llama_context * ctx,
                               const std::vector<llama_token> & toks, int n) {
        const size_t sz = llama_state_seq_get_size(ctx, 0);
        if (sz == 0) { rs_ckp_valid = false; return; }
        rs_ckp_data.resize(sz);
        const size_t got = llama_state_seq_get_data(ctx, rs_ckp_data.data(), sz, 0);
        if (got != sz) {
            LOGW("kv checkpoint capture failed (%zu/%zu bytes)", got, sz);
            rs_ckp_valid = false;
            return;
        }
        rs_ckp_tokens.assign(toks.begin(), toks.begin() + n);
        rs_ckp_valid = true;
    }

    // Generation state
    std::vector<llama_token> prompt_tokens;
    int n_prompt = 0;

    // Chat history — maintained across turns for multi-turn conversations.
    // Each entry is a llama_chat_message with role ("user"/"assistant") and content.
    std::vector<llama_chat_message> chat_history;

    // Control
    std::mutex mtx;
    std::atomic<bool> is_running{false};
    std::atomic<bool> should_stop{false};
    // User toggle: whether Qwen3-style "thinking" (<think>...</think>) is allowed.
    // Default false -> thinking is suppressed so the model answers directly.
    std::atomic<bool> enable_thinking{false};

    // Stats — atomic to prevent stale reads from completion() on another thread.
    std::atomic<int32_t> n_ctx{0};
    double t_prompt_ms = 0;
    double t_gen_ms = 0;
    int32_t n_gen = 0;
    double t_vision_ms = 0;   // vision image-encode wall time (识图时间)
    double t_audio_ms  = 0;   // audio-encode wall time (听音时间)

    // Persistent KV-cache write cursor. We use the proven com.arm.aichat design:
    // each turn APPENDS its tokens at monotonically increasing positions into the
    // SAME context, instead of clearing the cache and re-decoding from 0 every turn.
    // Clearing + re-decode collides with the hybrid recurrent cache's length tracking
    // on Adreno and corrupts multi-turn output (degenerate loop on round 2+).
    // kv_position is reset to 0 only for a brand-new conversation (resetContext()).
    llama_pos kv_position = 0;

    // Actual on-disk size of the loaded .gguf (bytes). The model is mmap'd, so
    // its resident memory footprint is bounded by this size — a far more honest
    // number than n_params*sizeof(float), which over-estimates quantized models
    // by ~8-16x (e.g. a 2.4 GB Q4_K_M reported as 16 GB). 0 when no model loaded.
    int64_t model_file_size_bytes_ = 0;

    bool load(const char *model_path, int requested_n_ctx = 4096,
              bool enable_gpu = true, int gpu_layers = 20,
              const char *gpu_backend = "auto", bool enable_mtp = false,
              const char *mmproj_path = nullptr,
              const char *draft_path = nullptr,
              const char *moe_manifest = nullptr, int moe_bank = 0,
              int64_t moe_slot_bytes = 0, int64_t moe_experts_bytes = 0,
              int64_t moe_resident_bytes = 0) {
        // Unload previous model FIRST — without holding the mutex during callbacks.
        // [TongYi-Lite 2026-11-08] 排不空就不能换模型：unload() 此时一个指针都没释放（宁可泄漏），
        // 这里必须放弃本次加载，否则等于在还在跑的 decode 底下换掉一切 → 必崩。
        if (!unload("load:pre")) {
            LOGE("load(): refusing to reload — an in-flight decode would not drain. "
                 "Keeping the previous model loaded instead of crashing.");
            reportLoadingLog("上一次推理尚未结束，暂时无法切换模型，请稍后再试");
            return false;
        }

        LOGI("Loading model from: %s", model_path);
        reportLoadingLog("正在加载 GGUF 模型文件...");

        // fix(review#5, 问题5): 每次加载尝试重置结构化失败码，防止上一次尝试的旧值滞留。
        set_last_load_info(gpu_backend ? gpu_backend : "auto", gpu_layers, "UNKNOWN");
        // fix(review#5): 重置 FASTRPC_WALL 指纹判定用的 ggml 日志捕获窗口。
        reset_ggml_log_tail();

        // Model params
        model_params = llama_model_default_params();

        // ---- split-MoE（超大 MoE 统一架构，2026-10-14）------------------
        // manifest 存在且 bank > 0 时启用专家 slot 动态加载：主 gguf 只含
        // dense 权重（专家被剥离），路由专家在运行时按 top-k preadv 读入
        // slot 窗口。moe_bank = 每层 prefill 槽位容量（>= n_expert_used）。
        // [k40-bank-sweep 2026-12-05] 诊断覆写口：in-place 形态在 Dart 层
        // 旁路手动 bank 覆写（model_provider），bank 扫描实验需要显式旋钮；
        // 仅 env 显式设置时生效，生产路径零影响。
        if (const char * eb = getenv("LLAMA_MOE_BANK")) {
            if (eb[0] >= '0' && eb[0] <= '9') {
                moe_bank = atoi(eb);
                LOGI("split-MoE: LLAMA_MOE_BANK override -> %d", moe_bank);
            }
        }
        const bool split_moe_wanted = moe_manifest && moe_manifest[0] != '\0' && moe_bank > 0;
        if (split_moe_wanted) {
            model_params.moe_experts_path = moe_manifest;
            model_params.moe_slot_bank    = moe_bank;
            // ---- decode 预取配方（2026-10-16，830 App 2.9 vs harness 8.46 根因修复）----
            // harness 热态 8.46 t/s 的既定配方（loop2-loop5/r10 全部如此）：
            //   DECODE_WINDOW=8 + LOOKAHEAD_PREFETCH=8 + PREFETCH_READ=6（IO_THREADS 默认 4）。
            // App 从未设这些 env -> lookahead-prefetch off（moe-ssd 日志 pfpredict=0
            // usedpf=0）-> decode 每 token 同步冷读 UFS（~470MB/token）-> 2.9 t/s。
            // 必须在 llama_model_load 之前 setenv：lookahead.init() 在模型加载期读。
            // LLAMA_MOE_LOOKAHEAD_PREFETCH 显式传值不覆盖（调试时可 adb 反向注入优先）。
            //
            // dllm-CLOVER-APP-M（2026-11-01，740 CLI 定罪）：DECODE_WINDOW=8 在
            // q3_K 专家整包（Clover Q3Kexp）上产乱码——S11（三件套全开）乱、
            // S12（仅 DECODE_WINDOW=8）乱、S13（仅 LOOKAHEAD_PREFETCH=8）净、
            // S10（全无预取 env）净，唯一变量即 DECODE_WINDOW。窗口打包
            // （8 步 × k8 = 64 次专家占用 > bank）溢出重装时错槽，logits 轻度
            // 污染（贪心可掩、温度采样必现）。minicpm q4_0 专家同配方一直
            // 干净 ⇒ q3_K 特异。根因修复在 moe 窗口打包侧（另案），此处先
            // 对 q3_K/clover 模型只保留已验证干净的 LOOKAHEAD_PREFETCH=8。
            const bool q3k_experts = strstr(moe_manifest, "Q3K") != nullptr
                                  || strstr(moe_manifest, "q3k") != nullptr
                                  || strstr(moe_manifest, "Q3_K") != nullptr
                                  // [tongyi tern 2026-11-04] PTQ1_0 三元专家：窗口打包在
                                  // 设备上未验证（S12 定罪的是 q3_K 打包错槽，raw 直读
                                  // 未测），保守同待遇——只保留 LOOKAHEAD_PREFETCH。
                                  || strstr(moe_manifest, "ptq1_0") != nullptr
                                  || strstr(moe_manifest, "PTQ1_0") != nullptr;
            // [minicpm5-garble 2026-12-05 K40 二分定罪] DECODE_WINDOW=8 在
            // minicpm5_moe 上单独开 → 空回答（0 tok），与 lookahead/prefetch
            // 叠加 → 碎片乱码；同 S12 q3_K 窗口错槽判例。该架构关窗口走纯
            // lookahead 配方（S13）；LOOKAHEAD_PREFETCH=8 保留（二分：LL=8 与
            // LL=8+PR=6 两种组合均干净）。
            const bool minicpm5_experts = strstr(moe_manifest, "minicpm5") != nullptr;
            if (!getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH")) {
                setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "8", 1);
                if (q3k_experts || minicpm5_experts) {
                    // DECODE_WINDOW 的窗口打包在 q3_K 上错槽（S12 定罪）/ minicpm5
                    // 真机二分定罪（2026-12-05 K40）——禁用；PREFETCH_READ 是
                    // lookahead 的读深参数，随 DECODE_WINDOW 一起回退默认
                    // （S13 配方=纯 lookahead，已验净）。
                    LOGI("split-MoE decode prefetch: %s experts -> DECODE_WINDOW "
                         "disabled (window packing miserves slots; S12 q3_K / "
                         "minicpm5 K40 bisect 2026-12-05); LOOKAHEAD_PREFETCH=8 kept",
                         minicpm5_experts && !q3k_experts ? "minicpm5" : "q3_K");
                } else {
                    setenv("LLAMA_MOE_DECODE_WINDOW", "8", 1);
                    setenv("LLAMA_MOE_PREFETCH_READ", "6", 1);
                }
                // IO_THREADS 保持默认 4（2026-10-16 830 A/B 定案）：试过 8 结果
                // prefill/decode 双双回退（prompt 5s->6.5s、decode 484->640ms/tok），
                // moe-ssd 读盘并行度 par 从 3.80 崩到 1.13——decode miss 天然按层
                // 串行、靠 lookahead 跨层重叠凑并行，IO 线程翻倍 + park_window
                // 调度切片反而把重叠打碎。4 是实测最优，勿再调大。
                LOGI("split-MoE decode prefetch recipe injected: "
                     "LOOKAHEAD_PREFETCH=8%s (IO_THREADS=4 default)",
                     q3k_experts ? " DECODE_WINDOW=off(q3_K)" : " DECODE_WINDOW=8 PREFETCH_READ=6");
            } else {
                LOGI("split-MoE prefetch envs already present, not overriding");
            }
            LOGI("split-MoE enabled: manifest=%s bank=%d", moe_manifest, moe_bank);
        }

        // GPU offloading policy (driven by the UI toggle + layer setting):
        //   - enable_gpu == false                   -> pure CPU (n_gpu_layers = 0)
        //   - gpu_backend == "cpu"                  -> pure CPU
        //   - gpu_backend == "vulkan"|"opencl"      -> force that backend (if device present)
        //   - gpu_backend == "auto" (default)       -> pick first working GPU backend
        // The backend is selected here by scanning the ggml backend registry for
        // devices of the requested type; llama.cpp then offloads layers only to
        // that backend because we only keep it in the devices list.
        // NOTE(2026-08-04, revised): Vulkan was earlier suspected numerically
        // corrupt on Adreno 825 (padding-token collapse), but on-device retests
        // with V0.1.3 show Vulkan decodes correctly and at throughput within ~2%
        // of OpenCL for both 4B (Q4_K_M) and 27B (Q1_0). The earlier collapse
        // was caused by unrelated pipeline bugs (n_ubatch=512 + missing
        // llama_sampler_accept), now fixed. OpenCL is still preferred in auto
        // mode because Adreno's OpenCL driver is highly optimized; Vulkan is a
        // fully usable alternative the user can select for comparison.
        std::string backend = gpu_backend ? gpu_backend : "auto";
        int effective_gpu_layers = 0;
        bool vulkan_ok = false, opencl_ok = false;
        // [kvfa-opencl 2026-11-10] 选中后端是否 OpenCL（KV 策反判据用，见 type_k 段）。
        bool opencl_selected = false;
        ggml_backend_dev_t vulkan_dev = nullptr, opencl_dev = nullptr;
        // [M1 R1 2026-12-23] A 线 ggml-hexagon：显式后端 "hexagon" 才选中；
        // auto 仍 OpenCL 优先（产品默认不变，待 M1 出口裁决再议）。
        bool hexagon_ok = false;
        ggml_backend_dev_t hexagon_dev = nullptr;
        if (enable_gpu) {
            // Probe the registry for backend devices of each type.
            const size_t n_dev = ggml_backend_dev_count();
            for (size_t i = 0; i < n_dev; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (!dev) continue;
                const char *dev_name = ggml_backend_dev_name(dev);
                const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
                if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                    type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    continue;
                }
                LOGI("  gpu dev[%zu] name=%s type=%d", i, dev_name ? dev_name : "?", (int)type);
                std::string dn = dev_name ? dev_name : "";
                if (dn.find("Vulkan") != std::string::npos ||
                    dn.find("vulkan") != std::string::npos) {
                    vulkan_ok = true;
                    if (vulkan_dev == nullptr) vulkan_dev = dev;
                }
                if (dn.find("OpenCL") != std::string::npos ||
                    dn.find("opencl") != std::string::npos ||
                    dn.find("CL") != std::string::npos) {
                    opencl_ok = true;
                    if (opencl_dev == nullptr) opencl_dev = dev;
                }
                // [M1 R1 2026-12-23] ggml-hexagon 设备名 = "HTP<n>"（device
                // get_name -> c_name()，type=GPU，能过上面的类型过滤）。
                if (dn.find("HTP") != std::string::npos ||
                    dn.find("Hexagon") != std::string::npos) {
                    hexagon_ok = true;
                    if (hexagon_dev == nullptr) hexagon_dev = dev;
                }
            }

            if (backend == "cpu") {
                LOGI("GPU backend forced to CPU");
                reportLoadingLog("已选择 CPU 推理");
            } else if (backend == "vulkan") {
                if (vulkan_ok) {
                    // NOTE: this was previously logged as "verified OK on Adreno 825 (Q4_K_M & Q1_0)",
                    // which claimed a Q1_0 verification that never actually happened. Measured
                    // 2026-09-26 on SM8735/Adreno 825 (vulkan.adreno.so 0800.71): Q1_0 models hang
                    // the GPU during the first prefill ("Adreno-GSL: log_gpu_snapshot" ->
                    // "ggml_vulkan: device lost on Vulkan0"). Only claim what has been measured.
                    LOGI("Vulkan selected (Adreno 825): Q4_K_M-class quants OK, Q1_0 currently HANGS the GPU.");
                    reportLoadingLog("已选择 Vulkan 后端");
                    effective_gpu_layers = gpu_layers;
                } else {
                    LOGW("Vulkan backend requested but not available -> CPU");
                    reportLoadingLog("Vulkan 不可用，回落 CPU");
                }
            } else if (backend == "opencl") {
                if (opencl_ok) {
                    LOGI("OpenCL selected");
                    reportLoadingLog("已选择 OpenCL 后端");
                    effective_gpu_layers = gpu_layers;
                    opencl_selected = true;
                } else {
                    LOGW("OpenCL backend requested but not available -> CPU");
                    reportLoadingLog("OpenCL 不可用，回落 CPU");
                }
            } else if (backend == "hexagon") {
                // [M1 R1 2026-12-23] NPU 腿：显式选择。不可用回落 CPU 并明示。
                if (hexagon_ok) {
                    LOGI("Hexagon NPU selected");
                    reportLoadingLog("已选择 Hexagon NPU 后端");
                    effective_gpu_layers = gpu_layers;
                } else {
                    LOGW("Hexagon backend requested but not available -> CPU");
                    reportLoadingLog("Hexagon NPU 不可用，回落 CPU");
                    // fix(review#5, 问题5): HTP 请求但本机无设备 → HTP_UNAVAILABLE；
                    // backend 记回落后的实际名（cpu），gpuLayers 记回落后值（此处仍为 0）。
                    set_last_load_info("cpu", effective_gpu_layers, "HTP_UNAVAILABLE");
                }
            } else { // auto: prefer OpenCL (well-optimized on Adreno; Vulkan equivalent)
                if (opencl_ok) {
                    LOGI("auto -> OpenCL");
                    reportLoadingLog("自动选择 OpenCL 后端");
                    effective_gpu_layers = gpu_layers;
                    opencl_selected = true;
                } else if (vulkan_ok) {
                    LOGI("auto -> Vulkan (equivalent to OpenCL on Adreno 825)");
                    reportLoadingLog("自动选择 Vulkan 后端");
                    effective_gpu_layers = gpu_layers;
                } else {
                    LOGI("auto -> no GPU backend found, CPU fallback");
                    reportLoadingLog("未检测到可用 GPU 后端，回落 CPU");
                }
            }
        } else {
            LOGI("GPU acceleration disabled by user -> pure CPU");
            reportLoadingLog("已关闭 GPU 加速，使用 CPU 推理");
        }

        // [moe-cap-gate 2026-12-07] MoE 能力门禁：OpenCL batched/dense MoE 内核
        // 在 Adreno A7X 之前代际准入门默认关（tongyi_route_table moe_admission_gate
        // gen_a6x_default_off），iq3_xxs 一类量化更连 batched 内核都没有。放 GPU
        // 分支 = MoE 层沉 CPU 岛 = 逐层 CPU↔GPU 同步税。K40 四形态实证
        // （2026-12-07 同 GGUF）：Form A 槽库 0.66 t/s / TTFT 644s，Form D
        // GPU-dense+标准图 736 tok prefill >400s 无首 token；纯 CPU 标准图 Form C
        // TTFT 79s / 4.9 t/s，端到端约 8 倍。能力门禁：MoE 模型 + OpenCL 将被
        // 选中 + 设备不支持 MoE-on-GPU -> 自动落纯 CPU 标准图，不在产品里留
        // 半 GPU 半 CPU 形态。Vulkan 分支无实证数据，不设闸。
        if (effective_gpu_layers > 0 && opencl_ok && backend != "cpu" &&
            (backend == "opencl" || backend == "auto") &&
            model_is_moe_experts(model_path, moe_manifest) &&
            !ggml_backend_opencl_moe_supported(opencl_dev)) {
            LOGW("MoE cap gate: OpenCL device cannot run MoE expert GEMM -> pure CPU standard graph");
            reportLoadingLog("本机 GPU 无法加速 MoE 专家，自动改用 CPU 标准图（实测快约 8 倍）");
            effective_gpu_layers = 0;
        }

        // [cpu-moe-branch 2026-12-07] 引擎按 GPU 状态分支推理逻辑：纯 CPU
        // （用户关 / 强制 cpu / 后端回落）走标准图——专家 mmap 常驻 + 官方
        // CPU mul_mat_id 内核；GPU 分支保留 split-MoE 槽库。同机实证
        // （K40 2026-12-07 同 GGUF）：官方 CPU-only tg 1.30 t/s / pp 2.81 t/s，
        // 槽库栈 decode 0.2-0.7 t/s——纯 CPU 下槽库是负资产，标准图是正解。
        const bool split_moe = split_moe_wanted && effective_gpu_layers > 0;
        if (split_moe_wanted && !split_moe) {
            model_params.moe_experts_path = nullptr;
            model_params.moe_slot_bank = 0;
            LOGI("split-MoE: pure-CPU run -> standard graph (experts mmap-resident + CPU kernels)");
            reportLoadingLog("CPU 推理：标准 MoE 图（专家 mmap 常驻 + CPU 内核）");
        } else if (split_moe) {
            reportLoadingLog("智能 MoE 加载: 开启 ✓（专家按需流式读入 + 解码预取，dense 常驻）");
            // fix(review#3, 问题3): 用与模型加载路径同一个 helper 预判 slot bank 归属并可见化。
            // 只加日志、不改控制流——真正决定 buft 的仍是模型 load_arch_tensors 里对同码 helper 的调用。
            if (const char * e = getenv("LLAMA_MOE_BANK_GPU"); e && e[0] == '1') {
                bool bank_on_gpu = false;
                (void) llama_moe_slot_bank_buft(&bank_on_gpu);
                reportLoadingLog(bank_on_gpu
                    ? "专家槽 bank = GPU FGSVM"
                    : "专家槽 bank = CPU：本机无可用 OpenCL，已降级（看 logcat [moe-slot]）");
            }
        }

        // Pin the chosen device explicitly via model_params.devices.
        // CRITICAL: without this, llama.cpp's default device selection applies
        // an iGPU de-dup workaround (llama.cpp src/llama.cpp ~line 260) that
        // keeps only the FIRST registered iGPU backend and silently drops the
        // rest. On this build OpenCL registers before Vulkan, so Adreno 825
        // was exclusively owned by OpenCL — selecting "vulkan" in the UI only
        // printed a log line and set n_gpu_layers, but the model buffers were
        // still placed on OpenCL. Quant types OpenCL has no kernel for
        // (e.g. PTQ1_0) then fell back to CPU inside the scheduler, which is
        // the "Vulkan selected yet 10x slower" mystery. Pinning the device
        // makes the UI setting actually control which backend owns the model.
        ggml_backend_dev_t chosen_dev = nullptr;
        if (enable_gpu && backend != "cpu" && effective_gpu_layers > 0) {
            if (backend == "vulkan") {
                chosen_dev = vulkan_dev;
            } else if (backend == "opencl") {
                chosen_dev = opencl_dev;
            } else if (backend == "hexagon") {
                // [M1 R1 2026-12-23] NPU 钉设备，同 vulkan/opencl 语义。
                // [L263 实锤] legacy 机（App 域无 unsigned-PD 权限/缺驱动）钉 HTP0 =
                // llama_init 硬拒载（"failed to initialize HTP0 backend"——注意
                // Java 层 "(OOM?)" 文案是误导，真因是后端 init 失败）。钉前预探测：
                // init 失败 → 降 auto 语义（OpenCL 优先，Adreno 优化好）＝模型能加载
                // 而不是整体拒载；成功路径（K90）探测即复用，钉 HTP0 语义不变。
                ggml_backend_t hprobe =
                    hexagon_dev ? ggml_backend_dev_init(hexagon_dev, nullptr) : nullptr;
                if (hprobe != nullptr) {
                    ggml_backend_free(hprobe);
                    chosen_dev = hexagon_dev;
                } else {
                    LOGW("hexagon dev init probe failed (legacy device?) — "
                         "falling back to auto backend (opencl/vulkan)");
                    chosen_dev = (opencl_dev != nullptr) ? opencl_dev : vulkan_dev;
                }
            } else { // auto: prefer OpenCL (well-optimized on Adreno)
                chosen_dev = (opencl_dev != nullptr) ? opencl_dev : vulkan_dev;
            }
        }
        static ggml_backend_dev_t pinned_devices[2] = {nullptr, nullptr};
        pinned_devices[0] = chosen_dev;
        pinned_devices[1] = nullptr;
        model_params.devices = (chosen_dev != nullptr) ? pinned_devices : nullptr;
        if (chosen_dev != nullptr) {
            LOGI("model_params.devices pinned to %s", ggml_backend_dev_name(chosen_dev));
        }

        // fix(review#5, 问题5): 结构化失败码的「effective 后端名」——取实际钉住设备名
        // （OpenCL0/Vulkan0/HTP0…），无钉住设备 = "cpu"。chosen_dev 此后不再变化，捕获安全。
        auto effective_backend_name = [&]() -> std::string {
            if (chosen_dev != nullptr) {
                const char * n = ggml_backend_dev_name(chosen_dev);
                return (n && n[0]) ? std::string(n) : backend;
            }
            return std::string("cpu");
        };

        model_params.n_gpu_layers = effective_gpu_layers;
        LOGI("n_gpu_layers = %d", model_params.n_gpu_layers);

        // MTP/NextN 张量加载必须跟随同一个用户开关（下方投机驱动的
        // mtp_enabled = enable_mtp && n_nextn>0）。loader 缺省 load_mtp=false，
        // nextn_flags() 会因此返回 TENSOR_SKIP 静默跳过全部 blk.N.nextn.* 张量；
        // 随后 enable_mtp=true 创建的 MTP 上下文（ctx_type=LLAMA_CONTEXT_TYPE_MTP）
        // 在 sched_reserve 时构建 graph_mtp，对 null 的 nextn.eh_proj 断言失败
        // → GGML_ASSERT "MTP block missing nextn.eh_proj" → 加载期 SIGABRT
        // （ornith-1.5-9b IQ2_XS MTP + OpenCL，740 真机 2026-11-08，tombstone 实锤）。
        model_params.load_mtp = enable_mtp;

        // Pure-CPU path: make sure NO GPU device reaches the llama scheduler.
        // llama_prepare_model_devices() fills model->devices from the ggml
        // registry whenever split_mode is LAYER (the default), so on SoCs whose
        // only GPU backend is Vulkan (e.g. MediaTek Mali: OpenCL unavailable)
        // the scheduler still registers that Vulkan backend even with
        // n_gpu_layers=0. sched_reserve() then calls a null backend callback
        // -> SIGSEGV (observed: fault addr 0x0 in libggml-vulkan.so on Dimensity).
        // split_mode=NONE + main_gpu=-1 makes llama_prepare_model_devices()
        // call devices.clear(), so the scheduler is CPU-only.
        if (effective_gpu_layers == 0) {
            model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
            model_params.main_gpu = -1;
            LOGI("pure-CPU mode: devices cleared (split_mode=NONE, main_gpu=-1)");
        }

        // Use mmap for loading — faster and lower peak memory than loading
        // the entire file into RAM. On Android internal storage (ext4/f2fs)
        // mmap works reliably; file-lock issues only affect FAT32/external SD.
        // 2026-11-08 曾试过「MemAvailable 紧张时改 LLAMA_LOAD_MODE_NONE 整读」——已撤销，
        // 两条理由：① K40 实测 MemAvailable 8.5 GB 根本不紧（旧判据误把 free 的 130 MB
        // 空闲当可用内存），「防 mmap 页逐出抖动」这个前提本身不成立；② 当时观察到
        // 「两次加载即崩 + raster 线程 SEGV 0x0 + destroyed-mutex」，归因给 no-mmap
        // 装载路径的堆损坏。
        // ⚠️ 该归因已被 a4835e51 动摇：同一症状（IQ 权重模型第二次 loadModel 必崩、
        // fault addr 0x0、栈经 unload → llama_model_free → ggml_backend_buffer_free →
        // buffer_context 析构）由 ggml-opencl 析构里被复制成两份的 extras 释放段
        // （q3_K/iq1_* /iq2_* /iq3_* 八池共 16 个 vector double free）更好地解释，
        // 且只有 IQ/量化权重才填这些池 —— 与 mmap/整读无关。故「no-mmap 路径本身有
        // 堆损坏」至今**未定罪**，据此回滚的修复①可能无罪。
        // 但在 IQ2_M「第二次 loadModel 不再崩」于真机复验之前，本行仍保守保持无条件 mmap。
        model_params.load_mode = LLAMA_LOAD_MODE_MMAP;

        // Use unique_lock so we can unlock before JNI callbacks to prevent deadlock.
        std::unique_lock<std::mutex> lock(mtx);

        // Pre-load OOM check (2026-09-27): the post-load guard cannot protect
        // against the weights themselves blowing physical RAM — by the time it
        // runs, the GPU-pinned allocations are already live and a KGSL wedge
        // happens DURING load_tensors, before any guard logic. Estimate the
        // worst-case demand (full file pinned + headroom for KV/graph/OS)
        // against pre-load MemAvailable and refuse early.
        {
            struct stat pst{};
            // split-MoE：纯 CPU 路径也要做预检（slot 窗口吃 RAM），不只 GPU 档。
            if (::stat(model_path, &pst) == 0 &&
                (effective_gpu_layers > 0 || split_moe)) {
                const int64_t avail_pre = read_mem_available_bytes();
                // split-MoE 主 gguf 只含 dense 权重（专家已剥离），文件大小即
                // dense 常驻；slot 窗口按 bank×单槽全层驻留字节（Dart 从 manifest
                // Σ bytes_per_expert 算得，缺省回退 MiniCPM 常量）+ 256MB 运行时缓冲。
                int64_t weights_est = (int64_t)pst.st_size;
                // [tongyi r7 H4c] plane-embedded GGUF: subtract the raw q3_K span
                // that stays cold in the page cache (the engine uploads the offline
                // planes instead of host-decoding the raw blocks). Unmarked files
                // get cold == 0 => estimate bit-identical to the r6 baseline.
                const int64_t cold_raw = gguf_q3k_cold_raw_bytes(model_path, pst.st_size);
                if (cold_raw > 0 && cold_raw < weights_est) {
                    weights_est -= cold_raw;
                }
                if (split_moe) {
                    const int64_t slot_bytes = moe_slot_bytes > 0 ? moe_slot_bytes : 1351680;
                    if (moe_resident_bytes > 0) {
                        // 显式常驻口径（含 bank 槽 + decode 窗口），由 Dart 按 manifest 几何算准。
                        weights_est += moe_resident_bytes + 268435456;
                    } else {
                        weights_est += (int64_t)moe_bank * slot_bytes + 268435456;
                    }
                    // in-place 整包 split（manifest=模型 gguf 本身）：文件含专家区，
                    // 但引擎只 mmap dense + slot 按需读，常驻估算扣掉专家字节
                    // （Dart 按目录元数据传入）。
                    if (moe_experts_bytes > 0) {
                        weights_est -= moe_experts_bytes;
                        if (weights_est < 0) {
                            weights_est = 0;
                        }
                    }
                }
                const int64_t pre_headroom = oom_headroom_bytes("TONGYILITE_OOM_PRE_HEADROOM_MB", 1024);
                char cmsg[384];
                if (cold_raw > 0) {
                    // [tongyi r7 H4c] show the cold-span correction so the guard's
                    // inputs and math stay visible to the user (same discipline as
                    // the un-adjusted line).
                    snprintf(cmsg, sizeof(cmsg),
                             "oom-guard 预检：可用 %.2f GB，权重估算 %.2f GB（文件 %.2f GB − 冷 raw %.2f GB），预检余量 %.0f MB，旁路=%s",
                             avail_pre / 1073741824.0, weights_est / 1073741824.0,
                             (double) pst.st_size / 1073741824.0, cold_raw / 1073741824.0,
                             pre_headroom / 1048576.0, oom_guard_disabled() ? "开" : "关");
                } else {
                    snprintf(cmsg, sizeof(cmsg),
                             "oom-guard 预检：可用 %.2f GB，权重估算 %.2f GB，预检余量 %.0f MB，旁路=%s",
                             avail_pre / 1073741824.0, weights_est / 1073741824.0,
                             pre_headroom / 1048576.0, oom_guard_disabled() ? "开" : "关");
                }
                LOGI("[oom-guard] %s", cmsg);
                reportLoadingLog(cmsg);
                if (!oom_guard_disabled() && avail_pre > 0 && avail_pre - weights_est < pre_headroom) {
                    char pmsg[320];
                    snprintf(pmsg, sizeof(pmsg),
                             "内存不足，已拒绝加载以防整机死机：模型 %.1f GB 超出当前可用 %.1f GB 扣除安全余量后的容量。"
                             "请换更小的量化版本",
                             pst.st_size / (1024.0 * 1024.0 * 1024.0),
                             avail_pre / (1024.0 * 1024.0 * 1024.0));
                    LOGE("[oom-guard] refuse PRE-load: avail=%lld weights_est=%lld",
                         (long long)avail_pre, (long long)weights_est);
                    // fix(review#5, 问题5): 加载前 oom-guard 拒载 → OOM_PRE（判定逻辑一字未动，只落码）。
                    set_last_load_info(effective_backend_name(), effective_gpu_layers, "OOM_PRE");
                    reportLoadingLog(pmsg);
                    return false;
                }
            }
        }

        model = llama_model_load_from_file(model_path, model_params);
        if (!model) {
            LOGE("Failed to load model from: %s", model_path);
            // fix(review#5, 问题5): 权重加载失败 → LOAD_FAIL；hexagon 腿且本次加载的 ggml 日志尾档
            // 含 fastrpc/mmap/共享内存映射类特征串 → FASTRPC_WALL。特征串已对照 fork 现网文案核实：
            //   "fastrpc_mmap failed"（ggml/src/ggml-hexagon/ggml-hexagon.cpp:622 throw）、
            //   "fastrpc wall hit"（:2311）、"fastrpc wall active"（:2927）、
            //   "buffer too large to map"（:555，IOVA 耗尽侧证）。
            // 保守面：仅 backend==hexagon 才认领墙；非 hexagon 一律 LOAD_FAIL——
            // FASTRPC_WALL 判定特征待真机定罪（真机复验前不外溢到别的后端）。
            const bool fastrpc_wall = (backend == "hexagon") && ggml_log_tail_has_fastrpc_wall();
            set_last_load_info(effective_backend_name(), effective_gpu_layers,
                               fastrpc_wall ? "FASTRPC_WALL" : "LOAD_FAIL");
            reportLoadingLog("模型文件加载失败，请检查文件是否完整");
            return false;
        }

        // Record the real on-disk size for the memory panel (mmap'd weights).
        {
            struct stat st{};
            if (::stat(model_path, &st) == 0) {
                model_file_size_bytes_ = (int64_t)st.st_size;
                LOGI("Model file size: %.1f MB", model_file_size_bytes_ / (1024.0 * 1024.0));
            } else {
                model_file_size_bytes_ = 0;
            }
        }

        vocab = llama_model_get_vocab(model);

        const int n_embd  = llama_model_n_embd(model);
        const int n_layer = llama_model_n_layer(model);
        const int n_nextn = llama_model_n_layer_nextn(model); // MTP head depth (0 = none)
        const int64_t n_params = llama_model_n_params(model);
        LOGI("GGUF model loaded. params=%lld, n_embd=%d, n_layer=%d, n_nextn=%d",
             (long long)n_params, n_embd, n_layer, n_nextn);

        // MTP is only possible when the model ships NextN (MTP) layers AND the user
        // opted in via the UI toggle (enable_mtp). Probe the head once here so both
        // n_rs_seq (below) and the completion() path know whether to run the
        // speculative driver. Keep mtp_enabled false if no head or no user opt-in.
        mtp_enabled = enable_mtp && (n_nextn > 0);

        // Clover block diffusion: detect via GGUF metadata (there is no public
        // llama_model_arch() in this tree) and require a mask token — the
        // DRAFT_SELF scheduler drafts a masked block inside the TARGET context,
        // so without <|mask|> it cannot run and we must fall back to plain AR.
        // Clover has no NextN head, so mtp_enabled stays false here; the two
        // speculative paths are mutually exclusive by architecture.
        {
            char arch_buf[64] = {0};
            const int32_t arch_len = llama_model_meta_val_str(
                model, "general.architecture", arch_buf, sizeof(arch_buf));
            const bool is_clover = arch_len > 0 && std::strcmp(arch_buf, "clover_moe") == 0;
            is_clover_model = is_clover;   // 模板路径判据（与 draft-self 开关无关）
            // [nanbeige-garble 2026-11-09] 同上判据族：nanbeige4.x 内嵌模板
            // 必须走 jinja 路（见成员声明处注释）。
            is_nanbeige_model = arch_len > 0 &&
                std::strcmp(arch_buf, "nanbeige") == 0;
            // [minicpm5-garble 2026-12-04] 判据族同族第四例，见成员声明注释。
            is_minicpm5_model = arch_len > 0 &&
                std::strcmp(arch_buf, "minicpm5_moe") == 0;
            // 2026-10-30 真机判卷（740/830 双机，ledger dllm-CLOVER-APP-D/E）：
            // draft-self + 熵接受在 Clover-35B 上 100% 假接受（高熵行阈值
            // min(ratio, delta*e^-H)→0，草稿不与目标 argmax 对表，mask 块
            // argmax 的占位 token 全量放行 → 输出 '<' 空转）；去熵接受的普通
            // 匹配则正确（等价 AR 速度）。产品路径必须走普通 AR；draft-self
            // 只留作实验开关（TONGYILITE_CLOVER_DRAFT_SELF=1 时启用，配
            // --temp 0 语义的贪心宿主采样器）。
            // Toggle for experiments: adb shell setprop debug.dllm.clover_ds 1
            // (or the env var, for CLI-side parity). Default off = plain AR.
            char ds_buf[8] = {0};
            __system_property_get("debug.dllm.clover_ds", ds_buf);
            const char * ds = getenv("TONGYILITE_CLOVER_DRAFT_SELF");
            const bool ds_on = ds_buf[0] == '1' || (ds && ds[0] == '1');
            clover_self_enabled = is_clover && ds_on &&
                llama_vocab_mask(vocab) != LLAMA_TOKEN_NULL;
            LOGI("clover block-diffusion probe: arch=%s len=%d mask=%d ds_prop=%s ds_env=%s -> enabled=%d",
                 arch_len > 0 ? arch_buf : "(none)", (int)arch_len,
                 (int)(is_clover && llama_vocab_mask(vocab) != LLAMA_TOKEN_NULL),
                 ds_buf, ds ? ds : "(unset)", (int)clover_self_enabled);
            if (clover_self_enabled) {
                // Lab-validated draft-self configuration: 15 drafted tokens per
                // masked block (block width n_max+1=16 fits the CPU n_ubatch=16;
                // the draft-self ctor clamps n_max to min(n_batch,n_ubatch)-1).
                n_draft_max = 15;
            }
        }

        char buf[256];
        snprintf(buf, sizeof(buf), "模型文件加载完成 (%.1fM 参数)", n_params / 1'000'000.0);

        // Release lock before calling reportLoadingLog (JNI callback) to avoid deadlock.
        lock.unlock();
        reportLoadingLog(buf);

        // ------------------------------------------------------------------
        // DSpark speculative decoding: load the independent draft model (e.g.
        // Bonsai-27B-dspark-Q4_1.gguf, a DFlash + Markov head) BEFORE the main
        // context is created, so we can read its trained noise-block size and
        // reserve enough RS rollback slots on the target context. Bonsai is
        // DSV4 arch: llama_kv_cache_dsv4::seq_rm() silently FAILS when
        // n_rs_seq=0 (rejected drafts are never removed), so the speculative
        // verify keeps decoding over stale compressed state -> acceptance
        // collapses and the path pays draft cost for ~zero gain. Mutually
        // exclusive with MTP (first branch wins).
        // ------------------------------------------------------------------
        if (mtp_enabled) {
            LOGI("MTP enabled -> dspark draft head ignored (mutually exclusive)");
            reportLoadingLog("MTP 已启用 → dspark 草稿头被忽略（二者互斥，MTP 优先）");
        } else if (draft_path && draft_path[0] != '\0') {
            LOGI("Loading dspark draft model: %s", draft_path);
            reportLoadingLog("正在加载投机草稿模型（dspark 加速）...");
            llama_model_params draft_params = llama_model_default_params();
            // Offload the draft head to the SAME backend as the target: DSpark
            // pays a draft forward + feature-injection (process) through the
            // head on EVERY iteration, so leaving it on CPU adds ~1s of CPU
            // work per iteration through the ~1.7GB Q4_1 head — that cost
            // cancels the GPU verify-batch gain (measured: no net speedup).
            // Match the target's offload policy; a pure-CPU target keeps the
            // draft on CPU too (n_gpu_layers=0).
            draft_params.n_gpu_layers = effective_gpu_layers;
            // Same device pinning as the target model — otherwise the draft
            // head lands on the first-registered iGPU (OpenCL) while the
            // target lives on Vulkan, splitting the KV/injection path.
            draft_params.devices = model_params.devices;
            // 判卷探针（2026-12-20 accept 塌方案）：conf 写 TONGYILITE_DSPARK_DRAFT_CPU=1
            // 把 draft 整头钉 CPU——accept 回升 → GPU 侧 bf16(f16-stored) 数值畸变定罪；
            // 不动 → 图谱接线路径问题。仅诊断用。
            if (getenv("TONGYILITE_DSPARK_DRAFT_CPU")) {
                LOGI("dspark draft pinned to CPU (accept decisor probe)");
                draft_params.n_gpu_layers = 0;
                draft_params.devices = nullptr;
            } else if (getenv("TONGYILITE_DSPARK_NGL")) {
                // 逐层判卷旋钮（2026-12-20 q8 后 accept 仍 0.053 → 畸变在激活算子链）：
                // conf 写 TONGYILITE_DSPARK_NGL=0/1/2 分层放 GPU，二分首个畸变层。
                draft_params.n_gpu_layers = atoi(getenv("TONGYILITE_DSPARK_NGL"));
                LOGI("dspark draft n_gpu_layers override = %d (probe)", draft_params.n_gpu_layers);
            }
            draft_model = llama_model_load_from_file(draft_path, draft_params);
            if (!draft_model) {
                LOGE("Failed to load dspark draft model -> dspark disabled");
            } else {
                // Read the trained block size (default 16, same fallback as
                // common_speculative_impl_draft_dflash in speculative.cpp).
                char bbuf[32] = {};
                dspark_block_size = 16;
                if (llama_model_meta_val_str(draft_model, "dflash.block_size", bbuf, sizeof(bbuf)) >= 0) {
                    dspark_block_size = std::atoi(bbuf);
                }
                if (dspark_block_size < 1) {
                    dspark_block_size = 16;
                }
                // DSpark drafts a WHOLE noise block per forward pass. With a tiny
                // n_draft (the old 2) the draft decode is not amortized over the
                // block, so on a bandwidth-bound 27B target the speculative path
                // nets ~zero gain. Use the full trained block.
                n_draft_max = dspark_block_size;
                // [dspark-optimize 2026-12-21] n_max 决测旋钮：官方 dspark greedy spec 用
                // n_max=4（block7 训练），我们在跑全块 7——verify batch 与 n 线性相关
                // （batch=n+1），小 n 换更便宜的 verify 轮。conf 写 TONGYILITE_DSPARK_NMAX=4
                // 即可决测（0/超界=维持全块）。
                if (const char * e = getenv("TONGYILITE_DSPARK_NMAX")) {
                    const int nreq = std::atoi(e);
                    if (nreq > 0 && nreq <= dspark_block_size) {
                        n_draft_max = nreq;
                        LOGI("dspark n_draft_max override via env = %d (block=%d)", nreq, dspark_block_size);
                    }
                }
                // split-MoE: the verify batch (n_draft+1 tokens x n_expert_used
                // experts) must fit the slot bank or the slot graph throws
                // mid-generation. Keep ubatch = bank/k and draft = bank/k-3 so
                // every graph's expert draws are <= bank no matter the spread.
                if (split_moe && moe_bank > 0) {
                    const int k_exp = std::max(1, llama_model_n_expert_used(model));
                    const int cap = moe_bank / k_exp - 3;
                    if (cap < 1) {
                        // bank too small for even a 1-token verify window: keep
                        // n_ubatch = bank/k would violate the split_equal assert
                        // (n_ubatch > n_rs_seq+1) on the first decode -> abort.
                        LOGW("split-MoE: bank=%d 容不下 dspark (k=%d 需 bank>=%d) -> 禁用投机解码",
                             moe_bank, k_exp, 4 * k_exp);
                        reportLoadingLog("专家池过小 → dspark 投机解码已自动禁用");
                        llama_model_free(draft_model);
                        draft_model = nullptr;
                        n_draft_max = 0;
                    } else if (n_draft_max > cap) {
                        LOGW("split-MoE: n_draft_max %d -> %d (bank=%d/%d-3)",
                             n_draft_max, cap, moe_bank, k_exp);
                        n_draft_max = cap;
                    }
                }
                // Let the verify batch (n_draft_max+1 rows) enter the MoE decode
                // window: window reuse + lookahead prefetch across spec rounds.
                // resolve_decode_window clamps rows back to what the per-layer
                // window can actually hold, so an over-ambitious cap degrades to
                // today's behavior, never to a throw.
                if (split_moe && n_draft_max > 0 && !getenv("LLAMA_MOE_WINDOW_MAX_ROWS")) {
                    char wr[16] = {};
                    snprintf(wr, sizeof(wr), "%d", n_draft_max + 1);
                    setenv("LLAMA_MOE_WINDOW_MAX_ROWS", wr, 1);
                    LOGI("dspark: LLAMA_MOE_WINDOW_MAX_ROWS=%s (n_draft_max+1)", wr);
                }
                LOGI("DSpark draft model loaded (block_size=%d) -> n_draft_max=%d",
                     dspark_block_size, n_draft_max);
                char dlog[96] = {};
                snprintf(dlog, sizeof(dlog), "dspark 草稿模型加载完成 (block_size=%d) → n_draft_max=%d",
                         dspark_block_size, n_draft_max);
                reportLoadingLog(dlog);
            }
        } else {
            LOGI("No dspark draft path -> dspark disabled");
            reportLoadingLog("无 dspark 草稿路径 → dspark 投机解码未启用");
        }

        // Context params — ensure n_ctx is valid before passing to llama.
        ctx_params = llama_context_default_params();

        const int trained_ctx = llama_model_n_ctx_train(model);
        int effective_n_ctx = (requested_n_ctx > 0) ? requested_n_ctx : ((trained_ctx > 0) ? trained_ctx : 512);

        // ------------------------------------------------------------------
        // OOM guard (2026-09-27, after Ternary-Bonsai-2-27B PTQ1_0 + OpenCL
        // hard-hung the phone three times — full device reboots, no app
        // crash, no logs). On UMA GPUs the weights AND the KV cache live in
        // system RAM; with the mmap'd file working set on top, the real peak
        // is (weights_on_gpu + KV + file cache + graph buffers). When that
        // exceeds physical RAM the KGSL/dm subsystem wedges and the device
        // watchdog reboots — nothing in userspace can survive it. So refuse
        // (or shrink n_ctx) BEFORE allocating, based on MemAvailable.
        // ------------------------------------------------------------------
        if (effective_gpu_layers > 0) {
            const int64_t mem_avail = read_mem_available_bytes();
            if (mem_avail > 0) {
                // Weights pinned on the GPU: full GGUF when all layers offload,
                // pro-rated otherwise. Plus draft head when it was loaded.
                const int n_layer_total = std::max(1, n_layer);
                const double offload_ratio =
                    std::min(1.0, (double)effective_gpu_layers / (double)n_layer_total);
                int64_t weights_gpu = (int64_t)(model_file_size_bytes_ * offload_ratio);
                if (draft_model) {
                    struct stat dst{};
                    if (draft_path && ::stat(draft_path, &dst) == 0) {
                        weights_gpu += (int64_t)dst.st_size;  // draft is offloaded too
                    }
                }
                // KV bytes for one position. K follows the KV precision setting
                // (q4_0 = 4.5 bits/elem -> 0.5625B, q8_0 = 1B); V stays F16 (2B).
                // Conservative: when the GQA shape is unknown assume full n_embd width.
                const int kv_heads   = std::max(1, llama_model_n_head_kv(model));
                const int n_head_    = llama_model_n_head(model);
                const int64_t kv_dim = (n_head_ > 0)
                    ? (int64_t)kv_heads * (n_embd / n_head_)
                    : (int64_t)n_embd;
                const double k_bytes_per_elem =
                    (g_kv_cache_type.load(std::memory_order_relaxed) == 1) ? 1.0 : 0.5625;
                const int64_t kv_per_pos = (int64_t)llround(
                    (double)n_layer_total * (double)kv_dim * (k_bytes_per_elem + 2.0));

                // Headroom for graph compute buffers, upload staging, the mmap
                // file working set, Android itself. Configurable (default 1536
                // MiB) via TONGYILITE_OOM_POST_HEADROOM_MB in vk_flags.conf;
                // effective values are logged so the math stays inspectable.
                const int64_t post_headroom =
                    oom_headroom_bytes("TONGYILITE_OOM_POST_HEADROOM_MB", 1536);
                const int64_t budget = mem_avail - post_headroom;
                // 2026-09-27 fix: do NOT subtract weights_gpu here. This guard
                // runs AFTER llama_model_load — the GPU-pinned weights are
                // already live and already excluded from MemAvailable, so
                // subtracting them again double-counted and refused every
                // model big enough to push post-load MemAvailable below
                // (weights + headroom): Qwen3.5-4B was refused with a NEGATIVE
                // kv_budget although it fits a 12 GB phone comfortably.
                // True pre-load protection is the pre-load check above.
                // [dspark 2026-10-24] Reserve for graph compute buffers too:
                // measured 322 MB (OpenCL) + 46 MB (CPU island) on Ling
                // Q4_K_M; the reserve scales with n_ubatch, not n_ctx, so one
                // flat number is honest. Without it the n_ctx clamp below
                // granted contexts whose KV ALONE filled MemAvailable — the
                // 16K Ling run died at free=13 MB (Android kill, WINDOW DIED,
                // no tombstone). Override: TONGYILITE_OOM_COMPUTE_MB=<n>.
                const int64_t compute_reserve = oom_headroom_bytes("TONGYILITE_OOM_COMPUTE_MB", 512);
                const int64_t kv_budget = budget - compute_reserve;

                if (oom_guard_disabled()) {
                    // Bypass must not be silent: "guard off + these numbers"
                    // is exactly the free=13 MB fingerprint. Keep it visible
                    // in logcat AND the loading log.
                    char bmsg[384];
                    snprintf(bmsg, sizeof(bmsg),
                             "OOM 守卫已被旁路（TONGYILITE_NO_OOM_GUARD=1）：可用 %.1f GB，"
                             "每 token KV 约 %.1f KB，KV 预算（扣 compute 预留 %.0f MB）%.1f GB ——"
                             "超限将不拦截，内存耗尽可能整机重启",
                             mem_avail / (1024.0 * 1024.0 * 1024.0),
                             kv_per_pos / 1024.0,
                             compute_reserve / (1024.0 * 1024.0),
                             kv_budget / (1024.0 * 1024.0 * 1024.0));
                    LOGW("[oom-guard] BYPASS: avail=%lld kv_per_pos=%lld kv_budget=%lld",
                         (long long)mem_avail, (long long)kv_per_pos, (long long)kv_budget);
                    reportLoadingLog(bmsg);
                }

                if (!oom_guard_disabled() && kv_budget < (int64_t)512 * kv_per_pos) {
                    char gmsg[420];
                    snprintf(gmsg, sizeof(gmsg),
                             "内存不足，已拒绝加载以防整机死机：可用 %.1f GB，GPU 权重约 %.1f GB，"
                             "每 token KV 约 %.1f KB（扣除余量 %.0f MB）。"
                             "请调低「GPU 层数」或上下文；如确认风险自负，可在 "
                             "/storage/emulated/0/TongYiLite/vk_flags.conf 写 "
                             "TONGYILITE_NO_OOM_GUARD=1 绕过",
                             mem_avail / (1024.0 * 1024.0 * 1024.0),
                             weights_gpu / (1024.0 * 1024.0 * 1024.0),
                             kv_per_pos / 1024.0,
                             post_headroom / (1024.0 * 1024.0));
                    LOGE("[oom-guard] refuse load: avail=%lld weights_gpu=%lld kv_per_pos=%lld budget=%lld bypass=%d",
                         (long long)mem_avail, (long long)weights_gpu,
                         (long long)kv_per_pos, (long long)budget,
                         oom_guard_disabled() ? 1 : 0);
                    // Model/draft are not yet visible to other threads (load() has
                    // not returned, is_loaded() still false), free under the mutex.
                    std::lock_guard<std::mutex> guard(mtx);
                    if (draft_model) { llama_model_free(draft_model); draft_model = nullptr; }
                    if (model) { llama_model_free(model); model = nullptr; }
                    vocab = nullptr;
                    model_file_size_bytes_ = 0;
                    // fix(review#5, 问题5): 加载后 oom-guard 拒载 → OOM_POST（判定逻辑一字未动，只落码）。
                    set_last_load_info(effective_backend_name(), effective_gpu_layers, "OOM_POST");
                    reportLoadingLog(gmsg);
                    return false;
                }
                const int64_t max_ctx = kv_budget / std::max<int64_t>(1, kv_per_pos);
                if (max_ctx < effective_n_ctx) {
                    const int orig_n_ctx = effective_n_ctx;
                    effective_n_ctx = (int)std::max<int64_t>(512, (max_ctx / 64) * 64);
                    LOGW("[oom-guard] n_ctx %d -> %d (avail=%lld weights_gpu=%lld kv_budget=%lld)",
                         orig_n_ctx, effective_n_ctx,
                         (long long)mem_avail, (long long)weights_gpu, (long long)kv_budget);
                    char gmsg[256];
                    snprintf(gmsg, sizeof(gmsg),
                             "内存不足：上下文已从 %d 自动下调到 %d（可用 %.1f GB，GPU 权重约 %.1f GB），可避免整机死机",
                             orig_n_ctx, effective_n_ctx,
                             mem_avail / (1024.0 * 1024.0 * 1024.0),
                             weights_gpu / (1024.0 * 1024.0 * 1024.0));
                    reportLoadingLog(gmsg);
                }
            }
        }

        if (requested_n_ctx <= 0 || requested_n_ctx != effective_n_ctx) {
            LOGW("Using effective n_ctx=%d (requested=%d, trained=%d)", effective_n_ctx, requested_n_ctx, trained_ctx);
        }

        ctx_params.n_ctx = effective_n_ctx;
        // n_batch  = logical max tokens per llama_decode call (prompt chunk size).
        // n_ubatch = physical max tokens processed per internal compute pass.
        // BOTH must be LARGE for fast prefill: llama.cpp only engages BLAS / parallel
        // matmul when the physical ubatch is >= ~32. The previous build used
        // n_ubatch = 16 here, which forced llama_decode to process the prompt in
        // 16-token physical passes -> prefill (TTFT) was 10-30x slower than it
        // should be. The real cause of the old "large-batch garbage logits" bug was
        // the CLASSIC (non-unified) KV backend, NOT large batches per se: the
        // official llama.android example uses the UNIFIED KV buffer + large batches
        // and works fine. We now enable the unified buffer (kv_unified=true) so
        // large batches are correct, and raise both batch sizes to 512.
        ctx_params.n_batch  = 512;
        // n_ubatch: physical prefill chunk size. 2026-10-16 重查定案：旧注释
        // "CPU ubatch>=32 -> quantized GEMM garbage" **不属实**——830 真机 dense
        // GLM-OCR-Q8 + 92-token prompt，ubatch 16/32/512 三档 96 token 贪心输出
        // 位级一致（md5 1a02cb6c6c1a）。当年（2026-08-04, 7c3c364）的归因无单
        // 变量隔离：同 commit 还修了 FLASH_ATTN AUTO-on-CPU + seq_rm 污染和
        // sampler_accept 缺失，garbage 大概率出自那两处；且当前 ggml-cpu
        // (b11267+KleidiAI) 分发（llamafile_sgemm→vec_dot）与 n_ubatch 无
        // "≥32 切 GEMM" 联动。split-MoE 路径下方有 bank/k clamp 自动保平安
        // （bank=64,k=8 -> ubatch 8），故 CPU/GPU 统一 512。
        ctx_params.n_ubatch = 512;
        // VULKAN_DEBUG: TONGYI_UBATCH overrides the prefill width from vk_flags.conf so
        // we can bisect "large physical batch vs. GPU backend" without a rebuild.
        if (const char * ub = getenv("TONGYI_UBATCH")) {
            const int v = atoi(ub);
            if (v >= 32 && v <= 2048) {
                ctx_params.n_ubatch = v;
                LOGW("n_ubatch overridden by TONGYI_UBATCH -> %d", v);
            } else {
                LOGW("TONGYI_UBATCH=%s ignored (out of range 32..2048)", ub);
            }
        }
        // [tongyi R7 2026-12-17 user-directed] 全 GPU 卸载下 prefill 必须喂引擎配置
        // ubatch(512)——≤32 停止响应分块只留给非全 GPU 退路（bonsai 104s 判例是
        // 半 GPU/CPU 形态的事故，全 GPU 大 kernel 不背这个锅）。gpuLayers>=90 约定
        // 为"全层 GPU"；env TONGYI_PREFILL_CHUNK 双向覆写（测量/回退通道）。
        g_prefill_chunk_cap = (effective_gpu_layers >= 90)
            ? (int)ctx_params.n_ubatch : 32;
        LOGI("[R7] prefill chunk cap = %d (effective_gpu_layers=%d, n_ubatch=%u)",
             g_prefill_chunk_cap, effective_gpu_layers, (unsigned)ctx_params.n_ubatch);
        // [测量通道二修 2026-10-30 · 为什么 n_batch 也必须跟着抬]
        // llama_context 构造把 n_ubatch 再夹一次：
        //   third_party/llama.cpp/src/llama-context.cpp:339
        //   cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch);
        // 这里 n_batch 一直是上面的硬编码 512 ⇒ 只写 TONGYI_UBATCH=2048 时，本文件
        // 的 "n_ubatch = 2048" 日志照打、split-MoE 也报 unclamped，但真正建出来的
        // context 仍是 n_ubatch=512（真机实证 1030 11:13 pid 7507：
        // llama_context: n_batch=512 / n_ubatch=512、sched_reserve pp bs=512、
        // [moe-ssd] prefill tok=512）⇒ K-0a 臂 B 与臂 A 逐字同配置，配对作废。
        // 故 conf 抬 ubatch 时同步把 n_batch 抬到 n_ubatch 的整数倍（llama.cpp 以
        // n_ubatch 切 n_batch，须整除；见 llama-context.cpp:3847-3848 同款 assert）。
        // 出货路径无影响：滑条被 UI/notifier 双向夹在 [32,512]（settings_screen.dart:1378
        // / settings_provider.dart:881），恒 <= n_batch=512 ⇒ 本分支永不进，逐字不变。
        if ((int) ctx_params.n_ubatch > (int) ctx_params.n_batch) {
            const int nb   = (int) ctx_params.n_batch;
            const int up   = ((int) ctx_params.n_ubatch + nb - 1) / nb * nb;
            LOGW("n_batch %d -> %d（须 >= 且整除 n_ubatch=%d，否则 llama-context.cpp:339 "
                 "把 n_ubatch 夹回 %d）", nb, up, (int) ctx_params.n_ubatch, nb);
            ctx_params.n_batch = up;
        }
        LOGI("n_batch = %d, n_ubatch = %d (%s backend)", ctx_params.n_batch, ctx_params.n_ubatch,
             enable_gpu ? "GPU" : "CPU");
        // split-MoE: one physical ubatch's unique experts must fit the slot bank
        // while dspark's split_equal assert needs n_ubatch > n_rs_seq+1
        // (= n_draft_max+2). The hard upper bound on per-layer unique experts is
        // n_expert (NOT tokens x k): every routed expert of the layer at most
        // once. So bank >= n_expert admits ANY ubatch width -> single-pass
        // prefill reads each (layer, expert) exactly once (~whole expert set,
        // e.g. 8.5GB for the 35B) instead of once per 8-token microbatch
        // (30GB+ measured). Below n_expert, bank/k approximates the
        // birthday-bound safe width (observed tok=8 @ bank=64, k=8).
        if (split_moe) {
            const int n_exp = llama_model_n_expert(model);
            const int k_exp = std::max(1, llama_model_n_expert_used(model));
            const int max_pass = (n_exp > 0 && moe_bank >= n_exp)
                ? std::numeric_limits<int>::max()
                : std::max(1, moe_bank / k_exp);
            if ((int) ctx_params.n_ubatch > max_pass) {
                LOGW("split-MoE: n_ubatch %d -> %d (bank=%d, n_exp=%d, k=%d, draft=%d)",
                     (int) ctx_params.n_ubatch, max_pass, moe_bank, n_exp, k_exp, n_draft_max);
                ctx_params.n_ubatch = max_pass;
            } else {
                LOGI("split-MoE: bank=%d >= n_exp=%d -> prefill ubatch %d unclamped "
                     "(single-pass expert streaming)", moe_bank, n_exp, (int) ctx_params.n_ubatch);
            }
        }
        // Flash attention (P1, 2026-10-14): opt-in via 设置→推理引擎→flash-attn.
        // The old hard-DISABLED existed because "unified KV + flash attn +
        // per-turn seq_rm" produced garbage logits from the first token of turn
        // 2 (verified on-device). Two mitigations now:
        //  - hybrid (recurrent) archs no longer partial-seq_rm — they restore a
        //    prefill-boundary checkpoint instead. But FA-after-restore on hybrid
        //    was never verified, so hybrid archs keep FA off until it is.
        //  - dense archs reuse the KV via plain seq_rm; FA there is llama.cpp's
        //    mainstream path. Enabled when the user opts in.
        const bool fa_requested   = g_flash_attn.load(std::memory_order_relaxed) != 0;
        const bool fa_hybrid_off  = fa_requested && llama_model_is_hybrid(model);
        ctx_params.flash_attn_type =
            (fa_requested && !fa_hybrid_off) ? LLAMA_FLASH_ATTN_TYPE_AUTO
                                             : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        // Thread strategy: use ALL cores on all-big SoCs (e.g. Snapdragon 8s Gen 4
        // = 1×X4 + 7×A720), or only the big cores on big.LITTLE SoCs (little cores
        // cause contention / thermal issues). Falls back to all cores if topology
        // cannot be read. The old `hc/2` heuristic halved throughput on all-big
        // SoCs (measured: 8 cores → 4 threads). Applies to generation + batch.
        {
            unsigned hc = std::thread::hardware_concurrency();
            int big = detect_big_core_count();
            int nt;
            if (big > 0) {
                nt = big; // big.LITTLE → big cores only; all-big → all cores
            } else {
                nt = (int)hc; // fallback: all cores
            }
            if (nt < 1) nt = 1;
            ctx_params.n_threads       = nt;
            ctx_params.n_threads_batch = nt;
            LOGI("n_threads = %d (hardware_concurrency=%u, big=%d)", nt, hc, big);
        }
        // Unified KV buffer: REQUIRED for large-batch prefill to be correct on this
        // build (eliminates the old classic-KV large-batch garbage-logits bug).
        // Per-turn KV clearing still uses llama_memory_seq_rm(0,0,n_ctx), which is
        // the documented API and works correctly on the unified buffer.
        ctx_params.kv_unified = true;
        // [dspark verify税山 2026-12-20 判卷探针] 统一 KV 是"整块单 buffer"分配：
        // 放不下即整体落 CPU，48 层 attention(FA+RESHAPE+GET_ROWS) 全踹 CPU 岛，
        // verify 890ms 里 GPU 核时仅 ~100ms。宿主官方 server unified=false 同模型
        // FA 在 GPU。conf 写 TONGYILITE_KV_UNI_OFF=1 → 走 classic 逐层分配（可部分
        // 卸载）。注意判例：classic 大容量 prefill 曾有 garbage-logits 病（本行上
        // 注释），此探针仅供小 prompt 计时判卷，不得进产品默认。
        if (getenv("TONGYILITE_KV_UNI_OFF")) {
            ctx_params.kv_unified = false;
            LOGE("KV unified: DISABLED by TONGYILITE_KV_UNI_OFF (probe only)");
        }

        // KV cache precision (设置→推理引擎→KV 精度): K quantized per setting,
        // default q4_0. V follows K when flash-attn is on: the OpenCL FA kernel
        // variants only accept K/V in the SAME format (f32_q4_0 / f32_q8_0), and
        // quantized V itself requires FA. With FA off, V stays F16 (quantized V
        // is unsupported without FA).
        // [R-012 ling/MLA] Exception: MLA models (bailingmoe3, hparams.is_mla())
        // have has_v == false — there is NO independent V cache, only the single
        // compressed ck per layer. llama-context requires type_k == type_v as a
        // precondition even though type_v is never materialized, so we mirror
        // type_v to type_k here to let the user's KV quantization reach the MLA
        // K cache (the quantized-V-requires-FA gate is MLA-exempt on the
        // llama.cpp side). Non-MLA models keep the exact previous behavior.
        switch (g_kv_cache_type.load(std::memory_order_relaxed)) {
            case 1:  ctx_params.type_k = GGML_TYPE_Q8_0; break;
            case 2:  ctx_params.type_k = GGML_TYPE_F16;  break;
            default: ctx_params.type_k = GGML_TYPE_Q4_0; break;
        }
        // [dllm-CLOVER-APP-I] Clover (dLLM hybrid GDN+attention) degrades badly on a
        // quantized K cache: with the q4_0 default the App emitted garbage after ~2
        // tokens on BOTH backends (raw-token DIAG evidence, 830 2026-10-31), while
        // every CLI leg ran f16 KV and stayed clean. Hybrid archs never hit the MLA
        // type_k==type_v rejection, so the bad default applied silently. Force F16 K
        // for Clover regardless of the user KV setting; other models keep the setting.
        if (is_clover_model && ctx_params.type_k != GGML_TYPE_F16) {
            LOGI("KV cache: clover dLLM arch - forcing type_k=F16 (quantized K garbles output)");
            ctx_params.type_k = GGML_TYPE_F16;
        }
        const bool model_is_mla = llama_model_is_mla(model);
        // [kvfa-opencl 2026-11-10] OpenCL 的 FA kernel 不收 rows 变体
        //（ggml-opencl.cpp GGML_OP_FLASH_ATTN_EXT: `op->src[5] != nullptr -> false`），
        // 而量化 KV 必须经 rows gather 才能进 FA。R-278c 之后量化 KV 无条件走 FA，
        // 于是 OpenCL 上每层 attention 节点都被调度器踹回 CPU：K90/Adreno 830 实测
        // nanbeige4.2-3b-q4_0 量化 KV decode 152ms/tok(6.6t/s) < 纯 CPU 112ms/tok(9)，
        // prefill-warmup 9.2s vs 4.6s——GPU 只剩 matmul + 逐层 ping-pong（用户
        // 「opencl 比 CPU 慢」2026-11-10）。f16 KV 让 attention 走标准 kq 全上 GPU
        // （R-278 decode 旁路，spark-x2.6 Q4_K_M 在 K90 的既有速度腿）。MLA/Clover
        // 各有上面的 force-F16 先例，不经过本策反；Vulkan 的 FA 支持 rows，不受影响。
        if (opencl_selected && !model_is_mla && ctx_params.type_k != GGML_TYPE_F16) {
            LOGI("KV cache: OpenCL backend - forcing type_k=F16 (OpenCL FA rejects "
                 "rows variant; quantized KV pushes attention to CPU ping-pong)");
            reportLoadingLog("OpenCL 不支持量化 KV 注意力，已改用 F16 KV 保持 GPU 加速");
            ctx_params.type_k = GGML_TYPE_F16;
        }
        if (model_is_mla && ctx_params.type_k != GGML_TYPE_F16) {
            // [ling-garble 2026-11-07] 量化 MLA 潜缓存数值坏：740 native 2×2 矩阵
            // （ling_e2e E2E_KVM/E2E_NOFA）—— q4_0/q4_0 无论 FA 开关全炸（A=!×48、
            // B="好的"+45×!），f16 无论 FA 开关全净（C 连贯、D 金标基线）。R-012
            // 镜像让 q4_0 默认真跑量化 ck → app 面 ling 乱码（740/830 实锤，首
            // token 即坏）。MLA 一律强制 F16，与 Clover force-F16 同构（quantized
            // K garbles output）；量化 MLA ck 的 tree 侧深修另案。
            LOGI("KV cache: MLA arch - forcing type_k=type_v=F16 (quantized MLA ck garbles output)");
            ctx_params.type_k = GGML_TYPE_F16;
        }
        ctx_params.type_v = (model_is_mla ||
                             ctx_params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED)
                                ? ctx_params.type_k : GGML_TYPE_F16;
        // [MC 设备窗口判例 2026-11-12] g_kv_cache_type 是「实际 KV 类型」唯一真源
        // （:1168 内存系数读它）。上面 clover/OpenCL/MLA 三个 force-F16 分支只改
        // ctx_params → 真身 F16 而 selector 仍 0（R8 实锤：OpenCL 强制 F16 成功、
        // 口径却拒）。终值统一回写，语义=实际类型。
        g_kv_cache_type.store(ctx_params.type_k == GGML_TYPE_F16    ? 2
                              : ctx_params.type_k == GGML_TYPE_Q8_0 ? 1
                                                                    : 0,
                              std::memory_order_relaxed);
        LOGI("KV cache: type_k=%s type_v=%s flash_attn=%s%s%s",
             ggml_type_name(ctx_params.type_k), ggml_type_name(ctx_params.type_v),
             ctx_params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED ? "auto" : "off",
             fa_hybrid_off ? " (hybrid arch: forced off)" : "",
             model_is_mla ? " (MLA: type_v mirrors type_k)" : "");

        // For speculative decoding (MTP or DSpark), partial draft acceptance is
        // rolled back via the rollback-sequence (RS) mechanism: llama_memory_seq_rm()
        // removes the unaccepted draft tokens past the commit point. DSV4 (Bonsai)
        // and hybrid archs REQUIRE n_rs_seq > 0 here - their seq_rm() returns false
        // without RS slots, so rejected drafts are never removed and the next verify
        // decodes over stale compressed state. Reserve enough RS slots for the worst
        // case (all drafts rejected); harmless when no speculative path is active.
        // Clover DRAFT_SELF uses the same RS rollback for the verify batch (and the
        // draft stage's checkpoint restore), so it needs RS slots too — clover is a
        // hybrid arch and its seq_rm() refuses to roll back without them.
        ctx_params.n_rs_seq = (mtp_enabled || draft_model != nullptr || clover_self_enabled)
                                  ? (n_draft_max + 1) : 0;

        if (effective_n_ctx > trained_ctx) {
            LOGW("Requested n_ctx=%d > trained=%d, capping.", effective_n_ctx, requested_n_ctx);
            ctx_params.n_ctx = trained_ctx;
            char buf2[128];
            snprintf(buf2, sizeof(buf2), "上下文已限制为训练最大值 %d", trained_ctx);
            reportLoadingLog(buf2);
        }

        // llama_init_from_model can hang indefinitely on OOM (no error code returned).
        // Run it in a separate thread with a timeout to prevent blocking the JNI thread.
        LOGI("Spawning context-creation thread (timeout=60s)...");
        reportLoadingLog("正在初始化推理上下文（可能需要30秒）...");

        std::future<llama_context*> future_ctx;

        auto spawn_ctx = [this]() {
            return std::async(std::launch::async, [this]() -> llama_context* {
                LOGI("Context creation thread started");
                llama_context *ctx = llama_init_from_model(this->model, this->ctx_params);
                if (ctx) {
                    LOGI("Context created successfully. n_ctx=%d", llama_n_ctx(ctx));
                } else {
                    LOGE("llama_init_from_model returned nullptr (OOM?)");
                }
                return ctx;
            });
        };

        future_ctx = spawn_ctx();

        auto wait_result = future_ctx.wait_for(std::chrono::seconds(60));
        if (wait_result == std::future_status::timeout) {
            LOGE("Context creation timed out after 60s — possible OOM or deadlock");
            // fix(review#5, 问题5): 上下文创建超时按加载失败计（枚举未单列，保守归 LOAD_FAIL）。
            set_last_load_info(effective_backend_name(), effective_gpu_layers, "LOAD_FAIL");
            reportLoadingLog("上下文初始化超时（内存不足或设备性能不够）");
            llama_model_free(model);
            model = nullptr;
            return false;
        }

        llama_context * new_ctx = future_ctx.get();
        const ggml_type orig_type_k = ctx_params.type_k;
        const ggml_type orig_type_v = ctx_params.type_v;
        if (!new_ctx && ctx_params.type_k != GGML_TYPE_F16) {
            // Rejected by the arch (e.g. MLA models require type_k == type_v):
            // one automatic retry with an F16 KV cache.
            // [R-012] For MLA, type_v mirrors type_k (quantized, FA off), so the
            // F16 retry MUST wash type_v as well - leaving it quantized would
            // fail the type_k == type_v precondition and kill the retry. For
            // non-MLA models with FA off type_v is already F16 (no-op), and the
            // FA-on case is covered by the flash_attn_type check below.
            LOGW("ctx init failed with quantized KV (type_k=%s) - retrying with F16 KV",
                 ggml_type_name(ctx_params.type_k));
            reportLoadingLog("KV 精度 Q4/Q8 与该模型架构不兼容，已自动回退 F16 KV 重试");
            ctx_params.type_k = GGML_TYPE_F16;
            if (ctx_params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED || model_is_mla) {
                ctx_params.type_v = GGML_TYPE_F16;   // FA combos need K/V in the same format
            }
            future_ctx = spawn_ctx();
            if (future_ctx.wait_for(std::chrono::seconds(60)) == std::future_status::timeout) {
                LOGE("Context retry creation timed out after 60s — possible OOM or deadlock");
                // fix(review#5, 问题5): F16 重试建上下文超时同样按加载失败计（保守归 LOAD_FAIL）。
                set_last_load_info(effective_backend_name(), effective_gpu_layers, "LOAD_FAIL");
                reportLoadingLog("上下文初始化超时（内存不足或设备性能不够）");
                llama_model_free(model);
                model = nullptr;
                return false;
            }
            new_ctx = future_ctx.get();
        }
        // [dspark 2026-10-24 G-781] n_ctx ladder: some GPU drivers refuse
        // single allocations above a hard cap (Adreno 650 vendor OpenCL:
        // ~996 MiB, err=-5 with 9+ GiB free — grid G-781), and context
        // creation dies on the ONE KV cache buffer of wide models (Ling
        // Q4_0 @ n_ctx 4096 = 1044893696 B > cap). Halving n_ctx halves the
        // KV allocation and decode throughput is unaffected (the e2e probe
        // already relies on that invariance via E2E_NCTX). Ladder 4096 ->
        // 2048 -> 1024 -> 512 (64-aligned), every step reported to the UI;
        // the guard's kv_budget math above keeps the halved context honest.
        // Scope note: this only helps allocation-size failures — a genuine
        // OOM is refused by the guard earlier, and the F16 retry above
        // already handled the arch-rejection failure mode.
        if (!new_ctx && effective_gpu_layers > 0 && ctx_params.n_ctx > 512) {
            // the F16 retry may have swapped in a 4x-larger KV — restore the
            // user's setting first, the ladder has better odds quantized
            ctx_params.type_k = orig_type_k;
            ctx_params.type_v = orig_type_v;
            const uint32_t requested_ctx = ctx_params.n_ctx;
            while (!new_ctx && ctx_params.n_ctx > 512) {
                const uint32_t next = std::max<uint32_t>(512, (ctx_params.n_ctx / 2u / 64u) * 64u);
                if (next == ctx_params.n_ctx) break;
                ctx_params.n_ctx = next;
                LOGW("ctx init failed at n_ctx=%u (driver single-alloc cap?) - retrying with n_ctx=%u (G-781 ladder)",
                     (unsigned)requested_ctx, (unsigned)next);
                char lmsg[192];
                snprintf(lmsg, sizeof(lmsg),
                         "GPU 创建上下文失败（驱动单块分配上限），上下文降至 %u 重试（decode 速度不受影响）",
                         (unsigned)next);
                reportLoadingLog(lmsg);
                future_ctx = spawn_ctx();
                if (future_ctx.wait_for(std::chrono::seconds(60)) == std::future_status::timeout) {
                    LOGE("Context ladder retry timed out at n_ctx=%u", (unsigned)next);
                    reportLoadingLog("上下文重试超时（内存不足或设备性能不够）");
                    break;
                }
                new_ctx = future_ctx.get();
            }
        }
        {
            std::lock_guard<std::mutex> ctx_lock(mtx);
            context = new_ctx;
        }
        if (!context) {
            LOGE("Failed to create context (OOM?)");
            // fix(review#5, 问题5): 上下文创建失败按加载失败计（枚举未单列，保守归 LOAD_FAIL）。
            set_last_load_info(effective_backend_name(), effective_gpu_layers, "LOAD_FAIL");
            reportLoadingLog("创建推理上下文失败（内存不足? 请尝试更小的模型）");
            llama_model_free(model);
            model = nullptr;
            return false;
        }

        this->n_ctx.store(static_cast<int32_t>(llama_n_ctx(context)));
        kv_position = 0; // fresh model -> fresh conversation

        const int ctx_val = static_cast<int>(this->n_ctx.load());
        const uint32_t n_ctx_seq = llama_n_ctx_seq(context);
        LOGI("Model loaded. n_ctx=%d, n_ctx_seq=%u, n_embd=%d, n_layer=%d",
             ctx_val, n_ctx_seq,
             llama_model_n_embd(model),
             llama_model_n_layer(model));

        // [TTFT prefill-warmup 2026-11-02] Precompile the flash_attn PREFILL variant
        // at load time. This build runs K/V=q4_0 with FA forced on by the quantized V
        // cache; ggml-opencl compiles FA kernels lazily via the Adreno driver on first
        // dispatch, and llama only reserves/warms the n_tokens==1 DECODE graph
        // (graph_reserve n_tokens=1) — the multi-token PREFILL FA program is not built
        // until the first real prompt, where it costs ~7-13s of clBuildProgram
        // (measured on 830: first-turn prompt 13241ms then 7309ms for a 32-token
        // message, while later prefills are 545ms). A throwaway prefill here forces
        // that kernel to compile under the loading spinner, then resetContext() wipes
        // the dummy KV so the conversation still starts clean. Disable for A/B with
        // env TONGYI_NO_PREFILL_WARMUP=1 (via vk_flags.conf).
        if (!getenv("TONGYI_NO_PREFILL_WARMUP")) {
            int wt_n = 128;
            if ((int) n_ctx_seq < wt_n) wt_n = (int) n_ctx_seq;
            if (wt_n >= 8) {
                const auto tw0 = std::chrono::steady_clock::now();
                // [TongYi-Lite 2026-11-08 reload 竞态修复③] 原来这里是**单发** 128-token
                // llama_decode：本机要跑 240–540 s 且全程不可中断。实测 20:50:02 那次
                // loadModel#2 的 unload() 因此等满 240 s 超时、之后照旧释放 → 20:55:05 仍崩在
                // ggml_is_empty。改成小块循环：块与块之间查 should_stop，unload() 的排空只要等
                // 一两个块（秒级）就能返回。块大小可 A/B：TONGYI_WARMUP_CHUNK=<token 数>（默认 8）。
                // ⚠️ 未验证：分块后预编译命中的是否仍是原来那发 128-token 触发的 FA prefill kernel
                //    变体，要用首 token 延迟复测（报告 §10 挂了待办）。
                int wt_chunk = 8;
                if (const char * cs = getenv("TONGYI_WARMUP_CHUNK")) {
                    const int c = atoi(cs);
                    if (c >= 1) wt_chunk = c;
                }
                std::vector<llama_token> wtoks(wt_n, 0);   // id 0: any valid vocab id (output discarded)
                int wrc = 0, done_tok = 0;
                bool stopped_early = false;
                for (int off = 0; off < wt_n; off += wt_chunk) {
                    // 块间唯一的可中断点：换模型 / 用户停止请求在这里落地
                    if (should_stop.load(std::memory_order_acquire)) { stopped_early = true; break; }
                    const int n = (wt_n - off < wt_chunk) ? (wt_n - off) : wt_chunk;
                    llama_batch wb = llama_batch_get_one(wtoks.data() + off, n);
                    // [TongYi-Lite 2026-11-08] 原来这里直接调 llama_decode()，绕过了 safe_decode 的
                    // 在飞计数 —— 正是这条 warmup decode 在第二次 loadModel 的 unload() 释放
                    // context 之后仍在跑，炸成 ggml_is_empty(NULL)。改走 safe_decode 统一记账。
                    const int r = safe_decode(context, wb);
                    if (r != 0) { wrc = r; break; }
                    done_tok += n;
                }
                const long wms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - tw0).count();
                LOGI("[TTFT] prefill-warmup: %d/%d tokens rc=%d in %ldms chunk=%d%s (FA prefill variant precompiled)",
                     done_tok, wt_n, wrc, wms, wt_chunk, stopped_early ? " STOPPED-EARLY" : "");
                // [M1-FIX-004 2026-12-24] warmup decode 失败 = 本模型/配置在此后端上
                // 根本跑不动（NPU fastrpc 映射字节墙：context 建得出来，compute-buffer
                // mmap 被拒，首发 decode 即抛）。原先只 LOGI 然后 load() 照旧 return
                // true -> UI 显示绿色「加载成功」，之后每次 decode 都抛 -> 空气泡。
                // 现在：把原因报给 UI 并诚实返回 false。
                if (wrc != 0) {
                    char wbuf[256];
                    snprintf(wbuf, sizeof(wbuf),
                             "预热 decode 失败 (rc=%d)：模型/上下文放不进当前后端内存墙，"
                             "请降低 GPU 层数或上下文长度后重试", wrc);
                    reportLoadingLog(wbuf);
                    LOGE("[TTFT] prefill-warmup rc=%d -> loadModel returns FALSE (was: false-green)", wrc);
                    // fix(review#5, 问题5): 预热身 decode 失败 → WARMUP_FAIL（M1-FIX-004 的诚实返回路径补结构化码）。
                    set_last_load_info(effective_backend_name(), effective_gpu_layers, "WARMUP_FAIL");
                    // 清理。墙毒化 context 上的 llama_free 会在 ~llama_context 里再抛
                    // （ggml-hex: fastrpc_mmap failed）——catch 住并置空指针，保持一致。
                    try { llama_free(context); } catch (const std::exception & e) {
                        LOGE("warmup-fail cleanup: llama_free(context) threw: %s", e.what());
                    }
                    context = nullptr;
                    try { llama_model_free(model); } catch (const std::exception & e) {
                        LOGE("warmup-fail cleanup: llama_model_free threw: %s", e.what());
                    }
                    model = nullptr;
                    n_ctx.store(0);
                    return false;
                }
                resetContext();   // drop the dummy prefill -> clean conversation
            }
        }

        // MTP: create a second context that runs ONLY the NextN head, reusing the
        // already-loaded target model. The driver (common_speculative) mirrors the
        // target hidden states into this context and uses it to draft tokens. See
        // llama.cpp tools/server/server-context.cpp + common/speculative.cpp for the
        // canonical setup (ctx_type=LLAMA_CONTEXT_TYPE_MTP, ctx_other=main ctx).
        if (mtp_enabled) {
            llama_context_params mtp_params = llama_context_default_params();
            mtp_params.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
            mtp_params.ctx_other = context;                       // main target context
            mtp_params.n_ctx     = (uint32_t)ctx_val;
            mtp_params.n_batch   = ctx_params.n_batch;            // room for [id_last + drafts]
            mtp_params.type_k    = ctx_params.type_k;             // follow KV precision setting
            mtp_params.type_v    = ctx_params.type_v;
            mtp_params.n_ubatch  = ctx_params.n_ubatch;
            mtp_params.n_rs_seq  = 0;                             // MTP ctx needs no rollback
            mtp_params.n_threads = ctx_params.n_threads;
            mtp_params.n_threads_batch = ctx_params.n_threads_batch;
            mtp_params.kv_unified = true;
            // MTP 头必须跟随主上下文的 FA 配置（2026-11-08，740 实机 tombstone）：
            // mtp_params 缺省 flash_attn_type=AUTO，resolve_fused_ops 会把 FA 探测
            // 开启（主上下文是 DISABLED 不跟随——ctx_other 继承仅 GEMMA4_ASSISTANT
            // 有），于是 unified KV 的 fused_kv_rows=true 分配 kv_rows 张量；而
            // R-278 规则令 decode 形态图 use_flash_attn=false →
            // build_attn_mha 断言 (use_flash_attn || kv_rows==nullptr) 失败 →
            // GGML_ASSERT → 每次加载 ~10s 后 SIGABRT 崩溃循环。
            // DISABLED + kv_unified=true 走 fork 预设的 dense-mask 全缓存回退
            // （单序列 App 语义等价），kv_rows 恒空，断言通过。
            mtp_params.flash_attn_type = ctx_params.flash_attn_type;

            mtp_ctx = llama_init_from_model(model, mtp_params);
            if (mtp_ctx) {
                LOGI("MTP context created (n_ctx=%d, n_draft_max=%d). Speculative decoding ON.",
                     ctx_val, n_draft_max);
            } else {
                // Not fatal: fall back to the single-token autoregressive path.
                mtp_enabled = false;
                mtp_ctx = nullptr;
                LOGW("MTP context creation failed (OOM?) -> falling back to plain decoding");
            }
        } else {
            LOGI("Model has no NextN layers -> MTP disabled (plain autoregressive decoding)");
        }

        // ------------------------------------------------------------------
        // DSpark: create the draft context from the ALREADY-LOADED draft model
        // (the model was loaded before the main context so n_rs_seq could be
        // sized correctly; see the load section above). The draft ctx uses the
        // DEFAULT context type (only MTP needs the special type); the
        // common_speculative driver mirrors target hidden states into it.
        // Failure is NOT fatal: falls back to MTP or plain decoding.
        // ------------------------------------------------------------------
        if (mtp_enabled) {
            LOGI("MTP enabled -> dspark draft head ignored (mutually exclusive)");
        } else if (draft_model) {
            LOGI("Creating dspark draft context (block_size=%d)", dspark_block_size);
            llama_context_params dspark_params = llama_context_default_params();
            dspark_params.ctx_other = context;          // mirror target hidden states
            dspark_params.n_ctx     = (uint32_t)ctx_val;
            dspark_params.n_batch   = ctx_params.n_batch;
            // draft head trains with full-precision attention; official spec-init defaults
            // draft cache to F16. Do NOT inherit the target's Q4_0 setting.
            dspark_params.type_k    = GGML_TYPE_F16;
            dspark_params.type_v    = GGML_TYPE_F16;
            dspark_params.n_ubatch  = ctx_params.n_ubatch;
            dspark_params.n_rs_seq  = 0;
            dspark_params.n_threads = ctx_params.n_threads;
            dspark_params.n_threads_batch = ctx_params.n_threads_batch;
            dspark_params.kv_unified = true;
            // DSpark decodes the whole noise block in ONE llama_process pass and
            // samples every block row (backend sampling). With the default per-seq
            // output limit (1) llama_process rejects the block (ret=-1), so every
            // draft came back empty on device. Mirrors the official spec-init
            // sizing (common_speculative_init: n_max+1 per seq).
            dspark_params.n_outputs_max         = (uint32_t)(n_draft_max + 1);
            dspark_params.n_outputs_max_per_seq = (uint32_t)(n_draft_max + 1);
            dspark_ctx = llama_init_from_model(draft_model, dspark_params);
            if (!dspark_ctx) {
                LOGE("Failed to create dspark draft context -> dspark disabled");
                llama_model_free(draft_model);
                draft_model = nullptr;
            } else {
                dspark_enabled = true;
                LOGI("DSpark draft context created (n_ctx=%d). Speculative decoding ON.", ctx_val);
                char slog[64] = {};
                snprintf(slog, sizeof(slog), "dspark 投机解码: 开启 ✓ (block_size=%d, n_ctx=%d)",
                         dspark_block_size, ctx_val);
                reportLoadingLog(slog);
            }
        } else {
            LOGI("No dspark draft path -> dspark disabled");
        }

        // ------------------------------------------------------------------
        // [M0 seat-verify 2026-12-25] 降档① NPU verify 席（env 门控，默认 OFF）：
        // TONGYILITE_VERIFY_NPU_SEAT=1 -> 二次 model load（D-2 双驻留，同 GGUF）钉
        // HTP + 第三 verify-only 上下文经 ctx_other 共享产品 KV。产品 ctx / MTP ctx /
        // dspark draft ctx 一行不动：prefill、k=0 保底、base decode 全留产品 ctx；
        // 只有 verify 批量 decode（下方 safe_decode 改派点，k>=1 实桶）与目标采样
        // 改派。驱动 = MTP/dspark 谁点亮谁（spec 循环共用：driver_tag/dft_ctx 均
        // 三元式）；15B 无 MTP 头（n_nextn=0）走 dspark。二次 load 的理由：
        // per-layer 权重放置只探测本层设备 buft 表 + CPU 回退（llama-model.cpp
        // get_layer_buft_list），单次 load 无法 trunk→HTP 而产品 ctx 留 OpenCL。
        // 放置按腿 A 已证席位（L175）：gl=100 全层→HTP 设备 buft；split-MoE slot
        // bank 随 LLAMA_MOE_BANK_GPU env（默认 CPU bank = 腿 A 形态）。GPU 专家腿
        // （R-a/S7）属迭代二。T1（产品 ctx GPU 访问 host-buft KV）是 M0 验收闭合点，
        // 靠验收三件套实测，不靠推断。
        // ------------------------------------------------------------------
        {
            const char * vseat_env = getenv("TONGYILITE_VERIFY_NPU_SEAT");
            const bool   vseat_req = vseat_env && vseat_env[0] == '1';
            if (vseat_req) {
                // 驱动可用性：改派点在共用 spec 循环内（driver_tag/dft_ctx 对
                // MTP/dspark 均三元式），任一驱动点亮即有 verify 批量可改派。
                // 15B n_nextn=0 无 MTP 头，走 dspark（目录为 minicpm5-15b 家族
                // 声明了 dspark 草稿头）；两者皆无 = 纯 AR，无席可改派。
                // fix(review#6b, 问题6b): 席架构闸 — recurrent/hybrid（Mamba/RWKV/GDN/LFM2 等）的
                // memory 对象不吃 mem_other，共享 KV 席对它们本就被忽略（llama-model.cpp
                // create_memory 侧已加同款响亮 LOG_ERROR 兜底，见 fix(review#6c)），故直接拦席、只加
                // 拦截条件，env 门控本身不动。
                // 依据：llama_model_is_recurrent/is_hybrid 本 fork 已导出（include/llama.h:705/708，
                // llama-model.cpp:4624/4628 → llm_arch_is_recurrent/hybrid，src/llama-arch.cpp:1538/1552
                // 白名单）。MiniCPM5（LLM_ARCH_MINICPM5_MOE）不在两名单内 → 双 false，普通
                // transformer 路不误拦。swa 面：llama.h 无 swa_type 公开 getter（仅
                // llama_model_n_swa 窗口大小，语义不对等），按任务书退保守路只拦 recurrent/hybrid，
                // swa 依赖 llama-model.cpp :4005-4022（create_memory swa 支）的响亮报错兜底。
                // model/context 此处必非空（上方失败均已 return），判空仅作防御。
                const bool arch_unshareable =
                    model != nullptr &&
                    (llama_model_is_recurrent(model) || llama_model_is_hybrid(model));
                if ((!mtp_enabled && !dspark_enabled) ||
                    hexagon_dev == nullptr || model == nullptr || context == nullptr ||
                    arch_unshareable) {
                    verify_npu_seat = false;
                    if (arch_unshareable) {
                        LOGW("verify-seat: arch not shareable (recurrent/hybrid/swa) -> seat OFF");
                        reportLoadingLog("verify-seat: arch not shareable (recurrent/hybrid/swa) -> seat OFF");
                    }
                    LOGW("verify-seat: requested but infeasible (mtp=%d dspark=%d hexagon=%p model=%p context=%p) -> seat OFF",
                         (int)mtp_enabled, (int)dspark_enabled, (void*)hexagon_dev, (void*)model, (void*)context);
                    // 注意：KV 载体钩子（llama-kv-cache.cpp）是 env 级的，可能已把产品 KV
                    // 放到 HTP host buft——没有席也无害（CPU 读 host buft 天然可行），记档。
                } else {
                    // ---- 二次 model load（D-2）：同文件、devices=[HTP] ----
                    llama_model_params vparams = model_params;
                    verify_devices[0] = hexagon_dev;
                    verify_devices[1] = nullptr;
                    vparams.devices      = verify_devices;
                    vparams.n_gpu_layers = 100;   // 全层 -> HTP（腿 A L175 gl=100）

                    // [L205 trunk-only seat 2026-12-26] 解耦逐字张量集约束（旧
                    // :1989-1990「两次 load 必须看到逐字相同的张量集合」）。
                    // 产品已 split（smartMoe=1）-> 照抄继承（moe_experts_path/
                    // moe_slot_bank/load_mode/load_mtp 同产品，腿 A 原形）。
                    // 产品未 split（smartMoe=0 全卸载）-> 产品 ctx = 整包常驻 GPU
                    // （L204 实测吃 ~5.2GB，加载后 MemAvailable 仅剩 2.36GB）；seat
                    // 若照抄 = 第二份整包 ~6.4GB 钉 HTP，双驻留 + draft 触顶，
                    // reaper 在二次加载中途 SIGKILL（L204 实锤：UMMS self-check
                    // rank=1 reclaimKb=5.75GiB）。故 seat 自行开启 split-MoE
                    // in-place 形态：moe_experts_path 指向同一整包（llama-moe-slot
                    // in-place fallback 从 gguf 张量表合成专家条目，
                    // minicpm5-moe.cpp:42-44），moe_slot_bank 确定性 4k
                    // （[L208 seatfix]，倒推漂移已废，见块内注）
                    // -> seat 常驻只剩 trunk（整包 dense 份额 ~1.2GiB），专家按需
                    // preadv 进 slot。verify 批量在席上 = trunk(HTP) + 专家(CPU bank
                    // 按需) = 腿 A 形态；GPU 专家腿（R-a/S7）属迭代二。
                    const bool prod_split = model_params.moe_experts_path
                                            && model_params.moe_experts_path[0]
                                            && model_params.moe_slot_bank > 0;
                    if (!prod_split) {
                        const int k_exp_seat = std::max(1, llama_model_n_expert_used(model));
                        const int n_exp_seat = std::max(1, llama_model_n_expert(model));
                        // [L208 seatfix] bank 确定性 = 4k，MemAvailable 降级为仅日志。
                        // 旧倒推随 MemAvailable 漂移 bank 64<->160（L205 实锤：
                        // avail=2.18GB -> budget=420MiB -> 210 -> 钳满槽 160）：verify 批量
                        // 宽 n_draft+1=8 行 + pf=off（产品配方块门在 split_moe_wanted，
                        // smartMoe=0 席错过）＝L205 乱码角落；干净角落（L207）=
                        // bank 64 / n_draft 1 / pf 8。bank 边际成本实测 ~1.22 MiB/槽
                        // （_bench/k90_smoff_result.txt），64 槽 ~78MiB——内存瓶颈是
                        // trunk 常驻，不是 bank。
                        int seat_bank = 4 * k_exp_seat;
                        if (seat_bank > n_exp_seat) seat_bank = n_exp_seat;
                        const int64_t avail = read_mem_available_bytes();
                        vparams.moe_experts_path = model_path;   // in-place：整包自身即专家表
                        vparams.moe_slot_bank    = seat_bank;
                        // [L208 seatfix] 席 in-place 注入 L207 验净配方：产品配方块
                        // （:749）门在 split_moe_wanted（产品 manifest），smartMoe=0 席
                        // 此前恒 pf=off。minicpm5 同配方＝纯 LOOKAHEAD_PREFETCH=8、
                        // DECODE_WINDOW off（S13；minicpm5 K40 二分 2026-12-05）。必须在
                        // 二次 load（:2048）前 setenv——lookahead.init() 在模型加载期
                        // 读 env。显式外传不覆盖（同 :782 纪律）。
                        if (strstr(model_path, "minicpm5") != nullptr
                                && !getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH")) {
                            setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "8", 1);
                            LOGI("verify-seat: in-place prefetch recipe injected (minicpm5): "
                                 "LOOKAHEAD_PREFETCH=8, DECODE_WINDOW off (S13)");
                        }
                        LOGI("verify-seat: product NOT split (smartMoe=0) -> seat in-place "
                             "split-moe: experts=<full gguf> bank=%d (n_exp=%d k=%d, "
                             "deterministic 4k; avail=%.2fGB log-only) "
                             "-> seat resident = trunk only (~1.2GiB), "
                             "experts on-demand slot bank",
                             seat_bank, n_exp_seat, k_exp_seat,
                             (double)avail / 1073741824.0);
                        // n_draft_max 随 seat bank 钳制：verify 批量（n_draft+1 行 × k
                        // 专家）须容得下，否则 slot 图谱中途 throw（:1256-1259 同律）。
                        const int cap = seat_bank / k_exp_seat - 3;
                        if (cap < 1) {
                            LOGW("verify-seat: seat bank=%d 容不下 dspark (k=%d 需 bank>=%d) "
                                 "-> n_draft_max=0", seat_bank, k_exp_seat, 4 * k_exp_seat);
                            n_draft_max = 0;
                        } else if (n_draft_max > cap) {
                            LOGW("verify-seat: n_draft_max %d -> %d (seat bank=%d/%d-3)",
                                 n_draft_max, cap, seat_bank, k_exp_seat);
                            n_draft_max = cap;
                        }
                    }
                    // prod_split（smartMoe=1）：vparams 已继承产品 moe 参数（逐字张量集）。
                    verify_model = llama_model_load_from_file(model_path, vparams);
                    if (!verify_model) {
                        LOGE("verify-seat: second model load failed -> seat OFF (product unaffected)");
                        reportLoadingLog("NPU verify 席：模型二次加载失败，回落产品席");
                        verify_npu_seat = false;
                    } else {
                        // ---- 第三上下文：verify-only，经 ctx_other 共享产品 KV
                        llama_context_params vctx_params = llama_context_default_params();
                        vctx_params.ctx_other       = context;              // share product KV
                        vctx_params.n_ctx           = (uint32_t)ctx_val;
                        vctx_params.n_batch         = ctx_params.n_batch;
                        vctx_params.type_k          = ctx_params.type_k;    // follow product KV precision
                        vctx_params.type_v          = ctx_params.type_v;
                        // 行桶化（M0-c）：verify 批量 = 1 + n_draft_max 个 token；单个物理
                        // ubatch 须容得下整批，否则「实桶」裂成 micro-ubatch（腿 C′ 按单
                        // ubatch 计价）。n_ubatch 须整除 n_batch（llama-context.cpp:3847）。
                        uint32_t v_ub = std::max((uint32_t)ctx_params.n_ubatch,
                                                 (uint32_t)(n_draft_max + 1));
                        const uint32_t v_nb = (uint32_t)ctx_params.n_batch;
                        while (v_ub <= v_nb && v_nb % v_ub != 0) { v_ub++; }
                        if (v_ub > v_nb) {
                            // 退化：n_draft_max+1 > n_batch（env 覆盖所致）。整批放不下
                            // 单 ubatch，交回 llama-context 的 n_ubatch=min(n_batch,·) 钳制。
                            LOGW("verify-seat: v_ub %u > n_batch %u -> clamp (real-bucket split)",
                                 v_ub, v_nb);
                            v_ub = v_nb;
                        }
                        vctx_params.n_ubatch        = v_ub;
                        vctx_params.n_rs_seq        = 0;                    // MTP/dspark 先例：回滚归产品 ctx
                        vctx_params.n_threads       = ctx_params.n_threads;
                        vctx_params.n_threads_batch = ctx_params.n_threads_batch;
                        vctx_params.kv_unified      = true;
                        vctx_params.flash_attn_type = ctx_params.flash_attn_type; // R-278 follow rule (MTP precedent)
                        verify_ctx = llama_init_from_model(verify_model, vctx_params);
                        if (!verify_ctx) {
                            LOGE("verify-seat: verify context creation failed -> seat OFF (product unaffected)");
                            llama_model_free(verify_model);
                            verify_model = nullptr;
                            verify_npu_seat = false;
                            reportLoadingLog("NPU verify 席：上下文创建失败，回落产品席");
                        } else {
                            verify_npu_seat = true;
                            LOGI("verify-seat ON: verify_model=%p (devices=[%s]) verify_ctx=%p "
                                 "n_ubatch=%u (product=%u) n_draft_max=%d -- verify batch re-dispatched; "
                                 "product ctx untouched (prefill/k0/base stay)",
                                 (void*)verify_model, ggml_backend_dev_name(hexagon_dev), (void*)verify_ctx,
                                 v_ub, (uint32_t)ctx_params.n_ubatch, n_draft_max);
                            char vmsg[192];
                            snprintf(vmsg, sizeof(vmsg),
                                     "NPU verify 席：开启 ✓（trunk→HTP，共享 KV→HTP host buft，verify 改派；ubatch=%u）",
                                     v_ub);
                            reportLoadingLog(vmsg);
                        }
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Vision: load the mmproj projector via mtmd (if provided).
        // mtmd_init_from_file needs the already-loaded text model to validate
        // embedding dims. Failure is NOT fatal: the model falls back to
        // text-only inference (vision_loaded stays false).
        // ------------------------------------------------------------------
        if (mmproj_path && mmproj_path[0] != '\0') {
            LOGI("Loading mmproj: %s", mmproj_path);
            reportLoadingLog("正在加载 mmproj 投影器（图像理解）...");
            mtmd_context_params mparams = mtmd_context_params_default();
            // 视觉编码后端跟随主推理后端选择（避免"主 Vulkan + 视觉 OpenCL"
            // 的不一致）：
            //   - 主后端为 Vulkan  -> MTMD_BACKEND_DEVICE=Vulkan（天玑 Mali 上
            //     OpenCL 不可用，且旧版强制 OpenCL 会显示矛盾并回退 CPU）
            //   - 主后端为 OpenCL  -> MTMD_BACKEND_DEVICE=OpenCL（Adreno 专项优化）
            //   - 主后端为 CPU    -> use_gpu=false（纯 CPU 编码）
            //
            // 历史：vision tower 曾在 Vulkan backend 下 SIGSEGV（fault addr 0x0），
            // 故旧实现一刀切强制 OpenCL/CPU。但本版本已修复 ggml-vulkan 的天玑
            // 崩溃（vkGetDeviceQueue2 -> vkGetDeviceQueue，见 ggml-vulkan.cpp），
            // Vulkan 视觉编码已可安全使用。
            std::string mm_backend;
            if (!enable_gpu) {
                mm_backend = "CPU";
            } else if (backend == "opencl") {
                mm_backend = "OpenCL";
            } else {
                mm_backend = "Vulkan";
            }
            mparams.use_gpu   = (mm_backend != "CPU");
            mparams.n_threads = ctx_params.n_threads;
            mparams.warmup    = true;
            // Adreno 上 ViT GPU offload 必须开 flash-attn：关闭会尝试分配 ~9.4GB
            // 缓冲导致失败（#25771/#23800）。用 AUTO 让 mtmd warmup 探测后启用。
            mparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            // 硬上限：单图 token 数（配合 Dart 侧图像缩小），控制 GPU 显存预算，
            // 规避 #23422 类显存不足 NULL 解引用崩溃。
            mparams.image_max_tokens = 512;
            if (mm_backend != "CPU") {
                // b11028 BREAKING CHANGE: libmtmd no longer reads the
                // MTMD_BACKEND_DEVICE env var (fe8156f clip.cpp had a getenv for
                // it; upstream removed it in favor of ctx_params.device).
                // Without this, vision backend selection silently ignores the
                // main backend choice. Env var kept for old-lib compatibility.
                ggml_backend_reg_t vreg = ggml_backend_reg_by_name(
                    mm_backend == "OpenCL" ? "opencl" : "vulkan");
                mparams.device = (vreg && ggml_backend_reg_dev_count(vreg) > 0)
                    ? ggml_backend_reg_dev_get(vreg, 0)
                    : nullptr;
                if (!mparams.device) {
                    LOGW("mmproj: backend registry '%s' not found, mtmd will auto-pick", mm_backend.c_str());
                    reportLoadingLog((std::string("视觉后端 ") + mm_backend + " 不可用，交由 mtmd 自动选择").c_str());
                }
                setenv("MTMD_BACKEND_DEVICE", mm_backend.c_str(), 1);
            } else {
                mparams.device = nullptr;
                unsetenv("MTMD_BACKEND_DEVICE");
            }
            LOGI("mmproj: attempting %s GPU encode (flash_attn=AUTO)", mm_backend.c_str());
            mmproj = mtmd_init_from_file(mmproj_path, model, mparams);
            if (mmproj) {
                vision_loaded = true;
                audio_loaded = mtmd_support_audio(mmproj);
                audio_sample_rate = mtmd_get_audio_sample_rate(mmproj);
                const char *marker = mtmd_get_marker(mmproj);
                LOGI("mmproj loaded OK on %s (marker=%s, audio=%d, sr=%d)",
                     mm_backend.c_str(), marker ? marker : "?", (int)audio_loaded, audio_sample_rate);
                reportLoadingLog((std::string("mmproj 投影器加载完成 ✓ 图像理解 (")
                                 + mm_backend + " GPU 编码)"
                                 + (audio_loaded ? " + 🎧 语音理解" : "")).c_str());
            } else {
                // GPU 初始化失败（backend 不可用 / 显存不足返回错误而非崩溃）
                // → 回退 CPU 编码，避免一刀切丢失视觉能力。
                LOGW("mmproj %s GPU load FAILED -> retry CPU encode", mm_backend.c_str());
                reportLoadingLog("mmproj GPU 编码不可用，回退 CPU 编码");
                mparams.use_gpu   = false;
                mparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                mmproj = mtmd_init_from_file(mmproj_path, model, mparams);
                if (mmproj) {
                    vision_loaded = true;
                    audio_loaded = mtmd_support_audio(mmproj);
                    audio_sample_rate = mtmd_get_audio_sample_rate(mmproj);
                    const char *marker = mtmd_get_marker(mmproj);
                    LOGI("mmproj loaded OK on CPU (marker=%s, audio=%d, sr=%d)",
                         marker ? marker : "?", (int)audio_loaded, audio_sample_rate);
                    reportLoadingLog((std::string("mmproj 投影器加载完成 ✓ 支持图像理解 (CPU 编码)")
                                     + (audio_loaded ? " + 🎧 语音理解" : "")).c_str());
                } else {
                    vision_loaded = false;
                    mmproj = nullptr;
                    LOGW("mmproj load FAILED -> text-only inference");
                    reportLoadingLog("mmproj 投影器加载失败，将仅文本推理");
                }
            }
        } else {
            LOGI("No mmproj provided -> text-only model");
        }

        char buf3[128];
        snprintf(buf3, sizeof(buf3), "推理上下文初始化完成 (n_ctx=%d)%s%s%s", ctx_val,
                 mtp_enabled ? "，MTP 加速已启用" : "",
                 vision_loaded ? "，视觉已启用" : "",
                 audio_loaded ? "，语音已启用" : "");
        reportLoadingLog(buf3);
        // fix(review#5, 问题5): 全部路径走通 → OK（backend/gpuLayers 记实际生效值）。
        set_last_load_info(effective_backend_name(), effective_gpu_layers, "OK");
        return true;
    }

    // [TongYi-Lite 2026-11-08] 返回 false = 有 decode 排不空，本次**没有**释放任何东西。
    // 调用方（load()）必须放弃这次加载；宁可泄漏一份旧模型，也不要在别人的 decode 底下
    // 把 context 释放掉 —— 实测那条路是必崩（SIGSEGV @ ggml_is_empty，见本文件 reload 竞态注释）。
    bool unload(const char *why = "jni") {
        const int v = static_cast<int>(n_ctx.load());
        LOGI("unload(%s) ENTER: context=%p model=%p n_ctx=%d is_running=%d", why, (void*)context, (void*)model, v, (int)is_running.load());
        std::lock_guard<std::mutex> lock(mtx);
        const int v2 = static_cast<int>(n_ctx.load());
        LOGI("unload(%s) LOCK ACQUIRED: context=%p model=%p n_ctx=%d", why, (void*)context, (void*)model, v2);
        // [TongYi-Lite 2026-11-08 reload 竞态修复②] 拿到锁不等于安全：正在跑的 decode 不持 mtx。
        // 先请它收手（should_stop 由各生成循环在块间检查，块 ≤32 token），再等在飞 decode 归零，
        // 之后才允许 llama_free()。
        should_stop = true;
        {
            const auto t_drain0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> wl(g_decode_drain_mtx);
            // 240 s 只是兜底：warmup 已改成分块可中断（见 [TTFT] prefill-warmup 处），
            // 正常情况下排空应在一两个块内完成（秒级）。
            const bool drained = g_decode_drain_cv.wait_for(wl, std::chrono::seconds(240), [] {
                return g_decode_in_flight.load(std::memory_order_acquire) == 0;
            });
            const long dms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_drain0).count();
            if (!drained) {
                // 排不空 → **什么都不释放**，直接失败。留一份旧模型泄漏，换掉一次必崩。
                const int still = g_decode_in_flight.load(std::memory_order_acquire);
                LOGE("unload(%s) drain TIMEOUT after %ldms with %d decode(s) still in flight — "
                     "REFUSING to free (leaking context=%p model=%p deliberately; a free here is a "
                     "guaranteed SIGSEGV in the running decode)",
                     why, dms, still, (void*)context, (void*)model);
                return false;
            }
            LOGI("unload(%s) DRAINED in-flight decodes in %ldms", why, dms);
            // 排空成功 → 归还 should_stop。必须还：completion_with_media() 读 should_stop
            // 却在入口不重置它（只有 completion() 在 2179/2197 重置），留着 true 会让下一次
            // 带媒体的补全一进门就以为自己被叫停而直接返回空结果。
            should_stop = false;
        }
        // [M1-FIX-004 2026-12-24] 墙毒化 context 上的 llama_free 会抛：~llama_context
        // 重试映射它记录过但没映射成功的 buffer -> "ggml-hex: fastrpc_mmap failed"。
        // 这个异常原先直接从 unload() 逃到 JNI -> std::terminate -> **卸载时** SIGABRT
        // （tombstone_27/28、10:00:30 梯子第一腿）。现在 catch 住、指针置空、照常完成
        // 状态复位——宁可泄漏半份模型，不要一次 terminate。
        try {
            if (mtp_ctx)  { llama_free(mtp_ctx);   mtp_ctx = nullptr; }
            if (dspark_ctx) { llama_free(dspark_ctx); dspark_ctx = nullptr; }
            // [M0 seat-verify] verify_ctx 先于 context 释放：它经 ctx_other 共享 context 的
            // KV cells；verify_model 与 model 同族释放。
            if (verify_ctx)  { llama_free(verify_ctx);  verify_ctx = nullptr; }
            if (context)  { llama_free(context);  context = nullptr; }
            if (mmproj)   { mtmd_free(mmproj);     mmproj = nullptr; }
            vision_loaded = false;
            audio_loaded = false;
            audio_sample_rate = -1;
            if (model)        { llama_model_free(model);        model = nullptr; }
            if (draft_model)  { llama_model_free(draft_model);  draft_model = nullptr; }
            if (verify_model) { llama_model_free(verify_model); verify_model = nullptr; }
        } catch (const std::exception & e) {
            LOGE("unload(%s) free THREW (%s) — nulling pointers, finishing state reset anyway",
                 why, e.what());
            mtp_ctx = nullptr; dspark_ctx = nullptr; context = nullptr; mmproj = nullptr;
            verify_ctx = nullptr;
            model = nullptr; draft_model = nullptr; verify_model = nullptr;
            vision_loaded = false;
            audio_loaded = false;
            audio_sample_rate = -1;
        }
        vocab = nullptr;
        mtp_enabled = false;
        dspark_enabled = false;
        verify_npu_seat = false;   // [M0 seat-verify] 席随卸载失效（verify_devices 成员数组随引擎，无需清）
        prev_prompt_tokens.clear();
        have_prev_kv = false;
        rs_ckp_data.clear();      rs_ckp_data.shrink_to_fit();
        rs_ckp_tokens.clear();    rs_ckp_tokens.shrink_to_fit();
        rs_ckp_valid = false;
        n_ctx = 0;
        is_running = false;
        model_file_size_bytes_ = 0;
        const int v3 = static_cast<int>(n_ctx.load());
        LOGI("unload(%s) DONE: context=%p model=%p n_ctx=%d", why, (void*)context, (void*)model, v3);
        return true;
    }

    bool is_loaded() const {
        // Must also verify n_ctx > 0 — pointers alone can be stale garbage after unload.
        return model != nullptr && context != nullptr && n_ctx > 0;
    }

    // Reset the conversation KV cache. Called on model load and when the user starts
    // a brand-new chat, so the OLD conversation does not bleed into the new one.
    // NOTE: llama_memory_clear() is a NO-OP on this build's hybrid/unified KV cache
    // (it does not reset the per-sequence length counter). We MUST use
    // llama_memory_seq_rm(0, 0, n_ctx) to actually empty sequence 0 and reset its
    // length, otherwise the next completion decodes on top of stale KV and the model
    // degenerates from round 2 onward.
    void resetContext() {
        if (context != nullptr) {
            llama_memory_seq_rm(llama_get_memory(context), 0, 0, (llama_pos)llama_n_ctx(context));
        }
        if (mtp_ctx != nullptr) {
            llama_memory_seq_rm(llama_get_memory(mtp_ctx), 0, 0, (llama_pos)llama_n_ctx(mtp_ctx));
        }
        if (dspark_ctx != nullptr) {
            llama_memory_seq_rm(llama_get_memory(dspark_ctx), 0, 0, (llama_pos)llama_n_ctx(dspark_ctx));
        }
        kv_position = 0;
        prev_prompt_tokens.clear();
        have_prev_kv = false;
        rs_ckp_data.clear();      rs_ckp_data.shrink_to_fit();
        rs_ckp_tokens.clear();    rs_ckp_tokens.shrink_to_fit();
        rs_ckp_valid = false;
        LOGI("resetContext(): KV cache cleared (seq_rm), kv_position=0 (new conversation)");
    }

    // ------------------------------------------------------------------
    // Tokenize prompt
    // ------------------------------------------------------------------
    std::vector<llama_token> tokenize(const char *text, bool add_bos) {
        int n_chars = text == nullptr ? 0 : (int)strlen(text);
        // Allocate extra space: llama_tokenize may need more than char count for multi-byte chars
        std::vector<llama_token> tokens(n_chars + 16);
        int n = llama_tokenize(vocab, text, n_chars, tokens.data(), tokens.size(), add_bos, true);
        if (n < 0) {
            // n is negative: |n| = required buffer size
            tokens.resize(-n);
            // Retry with correct size
            n = llama_tokenize(vocab, text, n_chars, tokens.data(), tokens.size(), add_bos, true);
        }
        if (n < 0) {
            LOGE("tokenize() failed: %d", n);
            return {};
        }
        tokens.resize(n);
        LOGI("tokenize(): '%s' -> %d tokens (add_bos=%d)", text, (int)tokens.size(), add_bos);
        return tokens;
    }

    // ------------------------------------------------------------------
    // Vision completion — self-contained mtmd flow.
    // 1. Decode all media files to bitmaps (mtmd_helper; one entry per
    //    image/audio path). Long screenshots are sliced upstream into
    //    several images, so media_paths may carry MANY images per turn.
    // 2. Format chatml template, injecting ONE media marker per decoded
    //    bitmap into the LAST (current) user message (mtmd_tokenize maps
    //    markers to bitmaps by order — counts must match).
    // 3. mtmd_tokenize -> TEXT/IMAGE chunks.
    // 4. mtmd_helper_eval_chunks: text chunks -> llama_decode, image chunks ->
    //    mtmd encode + embedding decode. Tracks n_past into kv_position.
    // 5. Plain autoregressive generation (MTP is disabled on the vision path).
    // The text path in completion() is left 100% untouched; this is a separate
    // branch used only when mmproj is loaded AND media is provided.
    // ------------------------------------------------------------------
    std::string completion_with_media(
        const std::vector<llama_chat_message> &history,
        const std::vector<std::string> &media_paths,
        int max_tokens,
        float temperature,
        float top_p,
        std::function<bool(const std::string &)> on_token) {

        // 1. Decode every media file first (image OR audio — mtmd_helper
        //    auto-detects by magic bytes). Marker count must equal the number
        //    of SUCCESSFULLY decoded bitmaps, so decode before building the
        //    prompt. Partial decode failures are skipped (logged), all-fail
        //    errors out like before.
        std::vector<mtmd_bitmap *> owned_bitmaps;
        for (const auto &mp : media_paths) {
            // b11267 的 mtmd helper 有 init_opt 形参（视频采样选项），补回
            // mtmd_helper_init_opt_default()。
            struct mtmd_helper_bitmap_wrapper wrap =
                mtmd_helper_bitmap_init_from_file(mmproj, mp.c_str(), /*placeholder=*/false,
                                                  mtmd_helper_init_opt_default());
            if (!wrap.bitmap) {
                LOGW("vision: failed to decode media %s", mp.c_str());
                continue;
            }
            owned_bitmaps.push_back(wrap.bitmap);
        }
        if (owned_bitmaps.empty()) {
            LOGW("vision: no media decoded out of %zu path(s)", media_paths.size());
            return "[ERROR: 媒体文件解码失败]";
        }

        // 2. Chatml template with one media marker per decoded bitmap on the
        //    last user message.
        std::vector<llama_chat_message> chat_vec = history;
        std::string last_with_marker;
        {
            const char *marker = mtmd_get_marker(mmproj);
            const std::string m = (marker && marker[0]) ? std::string(marker) : "<__media__>";
            std::string suffix;
            for (size_t i = 0; i < owned_bitmaps.size(); ++i) {
                suffix += "\n";
                suffix += m;
            }
            last_with_marker = std::string(chat_vec.back().content) + suffix;
            chat_vec.back().content = last_with_marker.c_str();
        }

        // 动态扩容渲染（同 plain 路径：16KB 栈缓冲会被大系统提示撑爆）。
        std::string formatted_prompt =
            apply_chat_template_grown(chat_vec, true, "vision");
        if (!formatted_prompt.empty()) {
            // Qwen3 thinking suppression (same rule as the text path).
            const char *mtmpl = llama_model_chat_template(model, nullptr);
            const bool supports_think =
                mtmpl && std::string(mtmpl).find("think") != std::string::npos;
            const std::string asst_marker = "assistant\n";
            if (!enable_thinking.load() &&
                formatted_prompt.size() >= asst_marker.size() &&
                formatted_prompt.compare(formatted_prompt.size() - asst_marker.size(),
                                         asst_marker.size(), asst_marker) == 0) {
                formatted_prompt += " thinking\n\n response\n\n";
            }
        } else {
            LOGW("vision: chatml template failed -> abort");
            for (auto *b : owned_bitmaps) mtmd_bitmap_free(b);
            return "[ERROR: 模板生成失败]";
        }
        LOGI("vision formatted_prompt (%zu chars): %.*s",
             formatted_prompt.size(),
             (int)std::min((size_t)300, formatted_prompt.size()),
             formatted_prompt.c_str());

        // 3. Tokenize text + all bitmaps into chunks（标记与位图按序一一对应）。
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        mtmd_input_text text{ formatted_prompt.c_str(), formatted_prompt.size(),
                              /*add_special=*/add_bos, /*parse_special=*/true };
        mtmd_input_chunks *chunks = mtmd_input_chunks_init();
        std::vector<const mtmd_bitmap *> bms(owned_bitmaps.begin(),
                                             owned_bitmaps.end());
        int32_t res = mtmd_tokenize(mmproj, chunks, &text, bms.data(),
                                    (int32_t)bms.size());
        if (res != 0) {
            LOGW("vision: mtmd_tokenize failed res=%d (%zu bitmaps)",
                 res, bms.size());
            mtmd_input_chunks_free(chunks);
            for (auto *b : owned_bitmaps) mtmd_bitmap_free(b);
            return "[ERROR: 图像预处理失败]";
        }
        const size_t n_prompt_tokens = mtmd_helper_get_n_tokens(chunks);
        LOGI("vision: %zu chunks, %zu prompt tokens",
             mtmd_input_chunks_size(chunks), n_prompt_tokens);

        // 4. Full KV clear — vision + token-based incremental prefill don't mix.
        llama_memory_seq_rm(llama_get_memory(context), 0, 0, (llama_pos)llama_n_ctx(context));
        kv_position = 0;

        // 5. Eval all chunks (text -> llama_decode, media -> encode + decode).
        //    手动遍历 chunks，单独累计「图像编码」(识图) 与「音频编码」(听音)
        //    耗时 t_vision_ms / t_audio_ms —— 媒体编码是多媒体回复的主要耗时。
        auto t_start = std::chrono::high_resolution_clock::now();
        t_vision_ms = 0.0;
        t_audio_ms  = 0.0;
        llama_pos n_past = 0;
        {
            const size_t n_chunks = mtmd_input_chunks_size(chunks);
            for (size_t i = 0; i < n_chunks; i++) {
                auto chunk = mtmd_input_chunks_get(chunks, i);
                const bool chunk_logits_last = (i == n_chunks - 1);
                auto s = std::chrono::high_resolution_clock::now();
                res = mtmd_helper_eval_chunk_single(mmproj, context, chunk, n_past,
                                                    /*seq_id=*/0,
                                                    (int32_t)ctx_params.n_batch,
                                                    chunk_logits_last, &n_past);
                auto e = std::chrono::high_resolution_clock::now();
                const auto ctype = mtmd_input_chunk_get_type(chunk);
                if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    t_vision_ms += std::chrono::duration<double, std::milli>(e - s).count();
                } else if (ctype == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
                    t_audio_ms += std::chrono::duration<double, std::milli>(e - s).count();
                }
                if (res != 0) break;
            }
        }
        kv_position = n_past;
        auto t_end = std::chrono::high_resolution_clock::now();
        t_prompt_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        LOGI("vision: eval chunks done, n_past=%lld, prompt %.0fms, 识图 %.0fms, 听音 %.0fms",
             (long long)n_past, t_prompt_ms, t_vision_ms, t_audio_ms);

        mtmd_input_chunks_free(chunks);
        for (auto *b : owned_bitmaps) mtmd_bitmap_free(b);

        if (res != 0) {
            LOGW("vision: mtmd_helper_eval_chunks failed res=%d", res);
            return "[ERROR: 图像编码失败]";
        }

        // 6. Plain autoregressive generation (MTP disabled on vision path).
        std::string result;
        std::string gen_utf8_buf;
        std::string flush_buf;
        bool gen_stopped = false;
        const llama_token eos = llama_vocab_eos(vocab);
        std::vector<llama_token> gen_tokens;
        const size_t kFlushBatchSize = 8;
        n_gen = 0;
        t_gen_ms = 0;

        auto emit_token = [&](llama_token tok) -> bool {
            char tbuf[256];
            int tn = llama_token_to_piece(vocab, tok, tbuf, sizeof(tbuf), 0, false);
            if (tn <= 0) return true;
            gen_tokens.push_back(tok);
            gen_utf8_buf.append(tbuf, tn);
            size_t consumed = 0;
            while (consumed < gen_utf8_buf.size()) {
                int adv = utf8_seq_len(gen_utf8_buf, consumed);
                if (adv == 0) break;
                if (adv < 0) { consumed += 1; continue; }
                std::string one = gen_utf8_buf.substr(consumed, adv);
                consumed += adv;
                sp_space_to_ascii(one);
                result += one;
                flush_buf += one;
                if (flush_buf.size() >= kFlushBatchSize) {
                    if (on_token && !on_token(flush_buf)) {
                        gen_stopped = true;
                        flush_buf.clear();
                        return false;
                    }
                    flush_buf.clear();
                }
            }
            gen_utf8_buf.erase(0, consumed);
            return !gen_stopped;
        };

        struct llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        struct llama_sampler * smpl_chain = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(smpl_chain, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.1f, 0.0f, 0.0f));
        llama_sampler_chain_add(smpl_chain, llama_sampler_init_top_k(128));
        llama_sampler_chain_add(smpl_chain, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl_chain, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(smpl_chain, llama_sampler_init_dist((uint32_t)llama_time_us()));

        while (n_gen < max_tokens && !should_stop) {
            // Safe sampling (see sample_token_safe): vision path has no known
            // recovery token (chunks may end in a media embedding) -> graceful
            // stop on missing logits.
            llama_token new_token = sample_token_safe(context, smpl_chain,
                                                      -1, -1, "vision");
            if (new_token < 0) { LOGE("vision: no token sampled, graceful stop"); break; }
            if (new_token == eos) { LOGI("vision: EOS at gen=%d", n_gen); break; }
            if (!emit_token(new_token)) { gen_stopped = true; break; }
            const int32_t decode_pos = kv_position + n_gen;
            if (decode_pos >= (int32_t)llama_n_ctx(context)) {
                LOGW("vision: decode_pos %d >= n_ctx, stop", decode_pos);
                break;
            }
            auto s2 = std::chrono::high_resolution_clock::now();
            llama_batch token_batch = llama_batch_init(1, 0, 1);
            token_batch.n_tokens    = 1;
            token_batch.token[0]    = new_token;
            token_batch.pos[0]      = decode_pos;
            token_batch.n_seq_id[0] = 1;
            token_batch.seq_id[0][0]= 0;
            token_batch.logits[0]   = true;
            int32_t dec_ret = safe_decode(context, token_batch);
            llama_batch_free(token_batch);
            if (dec_ret != 0) { LOGE("vision: gen decode failed ret=%d", dec_ret); break; }
            n_gen++;
            auto e2 = std::chrono::high_resolution_clock::now();
            t_gen_ms += std::chrono::duration<double, std::milli>(e2 - s2).count();
        }
        llama_sampler_free(smpl_chain);

        kv_position += n_gen;

        if (!flush_buf.empty()) { if (on_token) on_token(flush_buf); flush_buf.clear(); }
        if (!gen_stopped && !gen_utf8_buf.empty()) {
            size_t consumed = 0;
            while (consumed < gen_utf8_buf.size()) {
                int adv = utf8_seq_len(gen_utf8_buf, consumed);
                if (adv <= 0) break;
                std::string one = gen_utf8_buf.substr(consumed, adv);
                consumed += adv;
                sp_space_to_ascii(one);
                result += one;
                if (on_token) on_token(one);
            }
            gen_utf8_buf.clear();
        }

        // Vision leaves image embeddings in the KV — no clean token prefix for
        // incremental prefill. Force a full clear on the next turn.
        have_prev_kv = false;
        prev_prompt_tokens.clear();
        rs_ckp_valid = false;   // image embeds sit after the checkpoint boundary too

        is_running = false;

        // 媒体路径也必须回写 g_last_stats，否则 Dart 读到的是上一次（或默认 0）
        // stats → UI 的 tok/s 一直显示 0.0。
        g_last_stats.n_gen       = n_gen;
        g_last_stats.t_gen_ms    = t_gen_ms;
        g_last_stats.t_prompt_ms = t_prompt_ms;
        g_last_stats.t_vision_ms = t_vision_ms;
        g_last_stats.t_audio_ms  = t_audio_ms;
        // Prefill 吞吐（气泡「Prefill N tok/s」）的分子同样要回写：视觉路径
        // 不走 token-LCP（上面刚 full clear），前缀复用恒 0。漏写会留着**上一轮
        // 文本回合**的 n_prompt/lcp_prefix，带图回合就报出一个凭空的速率。
        g_last_stats.n_prompt    = (int)n_prompt_tokens;
        g_last_stats.lcp_prefix  = 0;
        LOGI("vision generation done: %d tokens, %.1f tok/s (prompt %.0fms, gen %.0fms, 识图 %.0fms, 听音 %.0fms)",
             n_gen, t_gen_ms > 0 ? (n_gen * 1000.0 / t_gen_ms) : 0.0,
             t_prompt_ms, t_gen_ms, t_vision_ms, t_audio_ms);
        return result;
    }

    // ------------------------------------------------------------------
    // Synchronous completion (blocking, used by JNI)
    // ------------------------------------------------------------------
    std::string completion(
        const char *prompt,
        int max_tokens = 2048,
        float temperature = 0.7f,
        float top_p = 0.9f,
        // callback: called for each generated token; return false to stop
        std::function<bool(const std::string &)> on_token = nullptr,
        // Optional chat history to apply template before tokenization.
        // If non-empty, the template is applied and 'prompt' is used as the
        // final user message appended to history.  Empty history falls back
        // to raw prompt (backward compatible).
        const std::vector<llama_chat_message> *history = nullptr,
        // Optional on-disk media path (image OR audio, mmproj must be loaded).
        // When set, completion routes to the mtmd media path. Audio is only
        // accepted if the loaded mmproj ships an audio encoder (mtmd_support_audio).
        // image_path may hold MULTIPLE image paths separated by '\n'
        // (long-screenshot slices / multi-image upload) — each becomes one
        // marker + one bitmap in the vision prompt.
        const char *image_path = nullptr,
        const char *audio_path = nullptr
    ) {
        const int ctx_val = static_cast<int>(n_ctx.load());
        LOGI("completion() ENTER: model=%p context=%p n_ctx=%d is_running=%d",
             (void*)model, (void*)context, ctx_val, (int)is_running.load());
        LOGI("===== TongYiLite JNI unified-kv+ubatch512(CPU/GPU)+no-fa+penalty+accept BUILD 20261213 V0.4.1 =====");
        // Hold the lock for the ENTIRE duration of completion to prevent unload()
        // from running concurrently and destroying model/context mid-inference.
        std::lock_guard<std::mutex> lock(mtx);
        LOGI("completion() LOCK ACQUIRED: model=%p context=%p n_ctx=%d",
             (void*)model, (void*)context, ctx_val);

        if (!is_loaded()) {
            LOGE("completion() aborted INSIDE LOCK: no model loaded");
            return "[ERROR: No model loaded]";
        }

        // ================================================================
        // Media path — mmproj loaded + media file(s) this turn (image/audio).
        // Routes to completion_with_media() (self-contained mtmd flow).
        // image_path 可能是 '\n' 分隔的多个路径（上游长图切块/多图上传）；
        // 单路径无换行 → 与旧行为完全一致。
        // ================================================================
        std::vector<std::string> media_paths;
        bool media_is_audio = false;
        if (audio_path && audio_path[0] != '\0') {
            if (!audio_loaded) {
                LOGW("media path: audio requested but mmproj has NO audio encoder -> reject");
                return "[ERROR: 当前模型不支持语音理解，请加载 Gemma 4 E2B 或开启语音的模型]";
            }
            media_paths.emplace_back(audio_path);
            media_is_audio = true;
        } else if (image_path && image_path[0] != '\0') {
            const std::string img_join(image_path);
            size_t start = 0;
            while (start <= img_join.size()) {
                const size_t nl = img_join.find('\n', start);
                std::string tok = (nl == std::string::npos)
                    ? img_join.substr(start)
                    : img_join.substr(start, nl - start);
                if (!tok.empty()) media_paths.push_back(std::move(tok));
                if (nl == std::string::npos) break;
                start = nl + 1;
            }
        }
        if (mmproj && vision_loaded && !media_paths.empty() && history && !history->empty()) {
            is_running = true;
            should_stop = false;
            LOGI("media completion path (mmproj=%p %s n=%zu first=%s)", (void*)mmproj,
                 media_is_audio ? "audio" : "image", media_paths.size(),
                 media_paths.front().c_str());
            try {
                std::string res = completion_with_media(
                    *history, media_paths, max_tokens, temperature, top_p, on_token);
                is_running = false;
                return res;
            } catch (const std::exception &e) {
                LOGE("media completion exception: %s", e.what());
                is_running = false;
                return std::string("[ERROR: media completion failed]");
            }
        }

        try {
            is_running  = true;
            should_stop = false;

            // Multi-turn strategy: KEEP the single context created at load().
            // KV clearing is now DEFERRED until after tokenization+truncation so
            // we can do cross-turn INCREMENTAL prefill: keep the common prefix of
            // the previous turn's prompt (saving the re-prefill of all history)
            // and only wipe/prefill the newly-added suffix. See the block after
            // "Prompt: %d tokens" below. When no prefix can be reused we fall back
            // to the previous full-wipe behavior (llama_memory_seq_rm + clear).
            // NOTE: per-turn llama_init_from_model was abandoned — on this build the
            // re-inited context's KV was NOT pristine for longer (multi-turn)
            // prompts and produced flat/garbage logits ("coln魔魔魔").
            if (context == nullptr) {
                LOGE("completion(): context is null (model not loaded?)");
                is_running = false;
                return "[ERROR: Context not initialized]";
            }

            const int ctx_val2 = static_cast<int>(n_ctx.load());
            LOGI("completion() running: model=%p context=%p n_ctx=%d",
                 (void*)model, (void*)context, ctx_val2);

            // --- Apply chatml template if history is provided ---
            std::string formatted_prompt;
            // Bailing V3（Ling 3.x）模板把生成期思考开启器渲染进 prompt 尾部
            // （"<role>ASSISTANT</role>\n<think>"，模板默认 detailed thinking
            // on）。在模板应用后检测（见下方处理块）；此标志在生成期用于把
            // "<think>" 前置进输出流（思考开启时 opener 在 prompt 里、输出流
            // 没有 opener，Dart 思考状态机不启动 → 推理文本泄漏进可见回答）。
            bool bailing_think_opener_in_prompt = false;
            if (history && !history->empty()) {
                // NOTE: Dart's completionWithMessages already includes the current
                // user message as the LAST element of messagesJson/history, so we
                // must NOT append `prompt` again here. Doing so duplicated the
                // turn-2 prompt ("... user:你会什么, user:你会什么") and corrupted
                // the chatml template, driving the model into a degenerate loop.
                // Use the history vector as-is (its last entry is the live prompt).
                std::vector<llama_chat_message> chat_vec = *history;

                // dllm-CLOVER-APP-G（2026-10-30 真机 830 定罪）：Clover 此前走
                // 内置 chatml 回退模板 + Qwen3 式空 think 块注入 → 偏离训练分布
                // → 首 token 即 EOS（空回答）或中英碎片乱码（用户两轮实锤）。
                // CLI --jinja（GGUF 内嵌模板，common_chat_templates_* 同一
                // mini-jinja 引擎）同模型同采样双通道全干净（ledger E/F）。
                // Clover 改走 CLI 同路径；enable_thinking 直通模板变量；渲染
                // 失败才回退 chatml。其余模型保持 chatml 原路径完全不动。
                bool jinja_rendered = false;
                // dllm-CLOVER-APP-J：岔路留痕——此前 v25 取证只见「无 jinja 日志行」
                // 但无法区分是 is_clover=false / 内嵌模板 NULL / tmpls init 失败 /
                // 渲染空 四条静默回退中的哪一条。此处把岔路决策全部显式打点。
                {
                    const char *emb_tmpl = llama_model_chat_template(model, nullptr);
                    LOGI("[clover-tmpl] fork: is_clover=%d history=%zu embedded_template=%s thinking=%d",
                         (int)is_clover_model, history->size(),
                         emb_tmpl ? "present" : "NULL", (int)enable_thinking.load());
                    if (emb_tmpl) {
                        LOGI("[clover-tmpl] embedded template head: %.120s", emb_tmpl);
                    }
                }
                // [ling-garble 2026-11-07] apply_chat_template_grown 默认
                // tmpl="chatml"：非 clover 模型一律按 ChatML 渲染，内嵌模板被
                // 无视。Qwen 族恰好 ChatML 兼容故无恙；Ling 3.x（Bailing V3
                // Jinja，<role>HUMAN</role> 标记系）收 ChatML prompt → 推理
                // 乱码（740/830 实锤；[lingprobe] tokenize head=<|im_start|>user）。
                // 内嵌模板含 Bailing 标记 → 一并走 CLI --jinja 同路径
                // （common_chat_templates_* 求值内嵌 Jinja）；其余模型 chatml
                // 原路径零变化。
                const char *emb_tmpl_gate = llama_model_chat_template(model, nullptr);
                const bool emb_is_bailing = emb_tmpl_gate &&
                    strstr(emb_tmpl_gate, "<role>ASSISTANT</role>") != nullptr;
                // [nanbeige-garble 2026-11-09] nanbeige4.x 与 ling 同症同修：
                // 内嵌模板（ChatML 外壳 + think 开启器 + 工具协议）必须由
                // jinja 求值，chatml 裸渲染 → 乱码（真机 fuxi 实锤）。
                if ((is_clover_model || emb_is_bailing || is_nanbeige_model ||
                     is_minicpm5_model) && emb_tmpl_gate) {
                    common_chat_templates_inputs cinputs;
                    for (const auto & m : chat_vec) {
                        common_chat_msg msg;
                        msg.role    = m.role    ? m.role    : "";
                        msg.content = m.content ? m.content : "";
                        cinputs.messages.push_back(std::move(msg));
                    }
                    cinputs.add_generation_prompt = true;
                    cinputs.use_jinja             = true;
                    cinputs.enable_thinking       = enable_thinking.load();
                    common_chat_templates_ptr tmpls =
                        common_chat_templates_init(model, "");
                    if (tmpls) {
                        common_chat_params cparams =
                            common_chat_templates_apply(tmpls.get(), cinputs);
                        std::string rendered = cparams.prompt.str();
                        if (!rendered.empty()) {
                            formatted_prompt = std::move(rendered);
                            jinja_rendered   = true;
                            LOGI("clover jinja template applied (CLI --jinja parity): %d chars thinking=%d",
                                 (int)formatted_prompt.size(), (int)enable_thinking.load());
                        } else {
                            LOGW("[clover-tmpl] jinja rendered EMPTY -> fallback chatml");
                        }
                    } else {
                        LOGW("[clover-tmpl] common_chat_templates_init FAILED -> fallback chatml");
                    }
                }

                // 动态扩容渲染（旧 16KB 栈缓冲被智能体系统提示撑爆 →
                // "returned 18880, falling back" → 空 prompt → 空响应）。
                if (!jinja_rendered) {
                    formatted_prompt =
                        apply_chat_template_grown(chat_vec, true, "gen");
                }

                // [minicpm5-garble 2026-12-04 探针] 打印渲染后 prompt 全文（截 512），
                // 供 host llama-cli -p 逐字节复现，隔离「模板渲染」与「设备侧
                // 计算/专家流式」两类根因；只读日志，不影响推理。
                {
                    std::string probe = formatted_prompt;
                    if (probe.size() > 512) probe = probe.substr(0, 512);
                    for (auto & ch : probe) {
                        if (ch == '\n') ch = '|';
                        if (ch == '\r') ch = '~';
                    }
                    LOGI("[tmpl-probe] rendered(%zu chars): [%s]",
                         formatted_prompt.size(), probe.c_str());
                }

                // Bailing V3（Ling 3.x）：生成提示以 "<think>" 结尾（模板
                // 渲染的思考开启器，默认 detailed thinking on）。
                //  - 思考关闭 → 把尾部 "<think>" 改写为 "<think></think>"
                //    （官方 documented 关闭触发；不改写模型必然思考，
                //    端侧小模型思考失控会烧光生成预算）。
                //  - 思考开启 → prompt 尾部 opener 保留，但生成流里没有
                //    "<think>"（opener 在 prompt 不在输出）→ Dart 侧思考
                //    状态机不启动、推理文本泄漏进可见回答直到 "</think>"。
                //    置标志，生成开始时把 "<think>" 作为首个流片段前置。
                // [ling-garble 2026-11-07] 本块从 legacy 分支提升到 jinja/
                // legacy 两路共用处：jinja 路落地后 ling 的 prompt 尾同样以
                // "<think>" 收口（thinking on 时 opener 在 prompt），chatml
                // 渲染尾部是 "assistant\n"，条件不命中，零变化。
                if (!formatted_prompt.empty()) {
                    const std::string think_open_tag = "<think>";
                    // [nanbeige-garble 2026-11-09] 判定容忍尾随空白：nanbeige
                    // 内嵌模板 opener 自带尾随 "\n"（"…<think>\n"），Clover/
                    // Bailing 是裸 "<think>" 收口；不修剪会把开启器漏判成
                    // "无 opener"，开启器改写与流前置标志双双失灵。
                    std::string tail = formatted_prompt;
                    while (!tail.empty() && (tail.back() == '\n' || tail.back() == '\r' ||
                                             tail.back() == ' '  || tail.back() == '\t')) {
                        tail.pop_back();
                    }
                    if (tail.size() >= think_open_tag.size() &&
                        tail.compare(tail.size() - think_open_tag.size(),
                                     think_open_tag.size(), think_open_tag) == 0) {
                        if (!enable_thinking.load()) {
                            // erase 从**修剪后**长度定位开启器起点：带尾随换行时
                            // 按原 size-7 会把换行当开启器字符留下半个标签。
                            formatted_prompt.erase(tail.size() - think_open_tag.size());
                            formatted_prompt += "<think></think>";
                            LOGI("bailing-v3 style prompt: trailing think opener "
                                 "closed (<think></think>), thinking disabled");
                        } else {
                            bailing_think_opener_in_prompt = true;
                            LOGI("bailing-v3 style prompt: think opener in "
                                 "prompt -> will prepend <think> to stream");
                        }
                    }
                }

                if (!jinja_rendered && !formatted_prompt.empty()) {
                    // The built-in chatml template with add_ass=true already
                    // appends "<|im_start|>assistant\n", which is the correct
                    // generation trigger for Qwen2.5 / Qwen3. Do NOT inject an
                    // extra "<|im_end|>" here: doing so creates a malformed
                    // prompt (an empty assistant turn followed by a second
                    // assistant marker) that drives the model into a degenerate
                    // loop emitting a single special token (151935) forever.
                    // Qwen3 "thinking" models emit a long <think>...</think> chain
                    // before the real answer; at on-device speeds that makes the UI
                    // spin for a very long time. When the user has NOT enabled
                    // thinking (enable_thinking == false) and the model is
                    // thinking-capable (its embedded chat template references
                    // "think"), append an empty think block so the model answers
                    // directly and stops. If the user enabled thinking, leave the
                    // prompt as-is so the model reasons first.
                    // Do NOT rely on llama_model_chat_template() for detection —
                    // some GGUF exports omit the embedded template (returns nullptr)
                    // and the empty think block would never be appended. The empty
                    // think block is the documented Qwen3 no-think trigger and is
                    // harmless for non-thinking chatml models, so append it whenever
                    // the user has thinking disabled and the prompt ends with the
                    // assistant generation marker.
                    const char *mtmpl = llama_model_chat_template(model, nullptr);
                    bool supports_think = false;
                    if (mtmpl) { supports_think = std::string(mtmpl).find("think") != std::string::npos; }
                    const std::string asst_marker = "assistant\n";  // 10 chars (9 + '\n')
                    if (!enable_thinking.load() &&
                        formatted_prompt.size() >= asst_marker.size() &&
                        formatted_prompt.compare(formatted_prompt.size() - asst_marker.size(),
                                                 asst_marker.size(), asst_marker) == 0) {
                        formatted_prompt += "<think>\n\n</think>\n\n";
                        LOGI("thinking disabled (user toggle, model_think_tpl=%d) -> empty think block appended",
                             (int)supports_think);
                    } else if (enable_thinking.load()) {
                        LOGI("thinking enabled (user toggle) -> model will reason before answering");
                    }
                    LOGI("chatml template applied: %d chars, %zu history msgs",
                         (int)formatted_prompt.size(), history->size());
                } else if (!jinja_rendered) {
                    LOGW("chat template render failed -> falling back to raw prompt");
                    formatted_prompt = prompt;
                }
            } else {
                formatted_prompt = prompt;
                LOGI("[clover-tmpl] no history -> raw prompt used (no template path), %zu chars",
                     strlen(prompt));
            }

            // 1. Tokenize formatted prompt
            bool add_bos = llama_vocab_get_add_bos(vocab);
            prompt_tokens = tokenize(formatted_prompt.c_str(), add_bos);
            n_prompt = (int)prompt_tokens.size();
            LOGI("Tokenized: %d tokens, add_bos=%d", n_prompt, add_bos);
            // DIAG: dump the actual prompt the model will see (truncated) so we
            // can confirm the user message really made it into the context.
            LOGI("formatted_prompt (%zu chars): %.*s%s",
                 formatted_prompt.size(),
                 (int)std::min((size_t)500, formatted_prompt.size()),
                 formatted_prompt.c_str(),
                 formatted_prompt.size() > 500 ? "..." : "");
            // DIAG: hex dump of the first 160 prompt bytes so the exact prompt
            // content is visible even when it contains non-ASCII (the console
            // mangles UTF-8, but hex is unambiguous).
            {
                std::string phex;
                char tmp[4];
                size_t lim = std::min((size_t)160, formatted_prompt.size());
                for (size_t i = 0; i < lim; ++i) { snprintf(tmp, sizeof(tmp), "%02X ", (unsigned char)formatted_prompt[i]); phex += tmp; }
                LOGI("prompt hex[0..%zu): %s", lim, phex.c_str());
            }

            if (ctx_val2 <= 0 || context == nullptr) {
                LOGE("completion() aborted: invalid state n_ctx=%d", ctx_val2);
                is_running = false;
                return "[ERROR: Invalid context]";
            }

            // Reserve room for generation: the prompt must leave at least
            // `max_tokens` cells free in the KV cache. Otherwise the decode loop
            // below will push decode_pos past n_ctx and llama.cpp aborts the
            // whole process (ggml_abort -> abort -> SIGABRT). This is the root
            // cause of the "send a few chat messages then crash" reports.
            const int gen_budget = std::max(1, ctx_val2 - max_tokens - 4);
            if (n_prompt > gen_budget) {
                LOGW("Prompt (%d tokens) + max_tokens (%d) would exceed context (%d); "
                     "dropping %d oldest tokens, keeping the most recent context.",
                     n_prompt, max_tokens, ctx_val2, n_prompt - gen_budget);
                // Drop the OLDEST tokens. The latest user turn and the assistant
                // continuation prefix live at the END of the formatted prompt,
                // so keeping the tail preserves the active conversation.
                prompt_tokens.erase(prompt_tokens.begin(),
                                    prompt_tokens.begin() + (n_prompt - gen_budget));
                n_prompt = gen_budget;
            }

            LOGI("Prompt: %d tokens", n_prompt);

            // ================================================================
            // Cross-turn KV INCREMENTAL prefill. Compute the common prefix of the
            // previous turn's cached prompt and this turn's prompt; keep the prefix
            // KV (double-write to context + mtp_ctx, which share the KV buffer but
            // maintain separate sequence views) and wipe only the divergent suffix.
            // When no prefix can be reused we fall back to a full wipe (old behavior).
            // ================================================================
            auto full_clear = [&]() {
                llama_memory_seq_rm(llama_get_memory(context), 0, 0, (llama_pos)ctx_val2);
                if (mtp_ctx)    llama_memory_seq_rm(llama_get_memory(mtp_ctx),    0, 0, (llama_pos)ctx_val2);
                if (dspark_ctx) llama_memory_seq_rm(llama_get_memory(dspark_ctx), 0, 0, (llama_pos)ctx_val2);
                kv_position = 0;
                have_prev_kv = false;
                rs_ckp_valid = false;   // KV no longer matches the checkpoint's token prefix
                LOGI("KV full clear for new completion");
            };

            // Incremental reuse only pays off when a meaningful prefix survives.
            // In practice the chatml template's assistant trigger ("thinking\n\n response")
            // diverges from the re-rendered reply right after "<|im_start|>assistant\n",
            // so the cross-turn LCP rarely spans the whole history (it stops at the last
            // trigger). We still require a small floor (16) to skip degenerate tiny
            // prefixes; the unified-KV memory-slot decode failure that a tiny kept
            // prefix used to trigger (empty replies on alternating turns) is now
            // handled by the decode-fail -> full-clear retry below, so the floor no
            // longer needs to be 128. A floor that high silently disabled incremental
            // prefill on every short/medium conversation (LCP < 128 -> full clear),
            // which is why multi-turn TTFT never improved.
            const int MIN_INCREMENTAL_PREFIX = 16;
            int prefix_len = 0;
            if (have_prev_kv && !prev_prompt_tokens.empty() && !prompt_tokens.empty()) {
                prefix_len = longest_common_prefix(prev_prompt_tokens, prompt_tokens);
                if (prefix_len >= MIN_INCREMENTAL_PREFIX && prefix_len < n_prompt) {
                    // keep [0, prefix_len), drop [prefix_len, end). CHECK the return
                    // value now: on hybrid (recurrent-cell) archs without RS slots a
                    // partial seq_rm is a SILENT no-op — ignoring the false used to
                    // leave stale cells in KV and trip the position-consistency
                    // check on the very next decode ("inconsistent sequence
                    // positions"), forcing a 30s full re-prefill every turn.
                    bool kept = llama_memory_seq_rm(llama_get_memory(context), 0, prefix_len, (llama_pos)ctx_val2);
                    if (mtp_ctx)    kept = llama_memory_seq_rm(llama_get_memory(mtp_ctx),    0, prefix_len, (llama_pos)ctx_val2) && kept;
                    if (dspark_ctx) kept = llama_memory_seq_rm(llama_get_memory(dspark_ctx), 0, prefix_len, (llama_pos)ctx_val2) && kept;
                    if (kept) {
                        kv_position = prefix_len;   // critical: do NOT reset to 0
                        LOGI("KV incremental: kept prefix=%d, will prefill %d tokens (saved %d)",
                             prefix_len, n_prompt - prefix_len, prefix_len);
                    } else if (rs_ckp_valid
                               && (int)rs_ckp_tokens.size() >= MIN_INCREMENTAL_PREFIX
                               && prefix_len >= (int)rs_ckp_tokens.size()
                               && mtp_ctx == nullptr && dspark_ctx == nullptr
                               && llama_state_seq_set_data(context, rs_ckp_data.data(),
                                                           rs_ckp_data.size(), 0) == rs_ckp_data.size()) {
                        // Hybrid-safe path: partial seq_rm is unavailable (no RS
                        // slots), so restore the prefill-boundary snapshot instead.
                        // state_seq_set_data fully REPLACES seq 0 (cells + recurrent
                        // state; state_read_meta does seq_rm(-1,-1) first), which
                        // also wipes the previous turn's generated tokens for free.
                        // Resume prefill from the checkpoint boundary B: everything
                        // in [B, prefix_len) is re-prefilled (<= n_batch waste).
                        const int B = (int)rs_ckp_tokens.size();
                        const int lcp = prefix_len;
                        kv_position = B;
                        prefix_len  = B;
                        LOGI("KV incremental (ckpt restore): B=%d, LCP=%d, will prefill %d tokens (saved %d)",
                             B, lcp, n_prompt - B, B);
                    } else {
                        LOGW("incremental reuse unavailable (seq_rm=false, ckpt_valid=%d, LCP=%d) -> full clear",
                             (int)rs_ckp_valid, prefix_len);
                        prefix_len = 0;
                        full_clear();
                    }
                } else {
                    // LCP < MIN_INCREMENTAL_PREFIX（或 >= n_prompt）：不值得
                    // 增量。full_clear 后必须把 prefix_len 归零——它是 prefill
                    // 起点（cur_pos/i），其余 full-clear 路径都显式清零，唯独
                    // 这里漏了：空 KV 上从 LCP 位置起步 → 首 decode 必被 KV
                    // 一致性检查打回、走 attempt=1 全量重灌（白烧一次 decode）。
                    prefix_len = 0;
                    full_clear();
                }
            } else {
                full_clear();
            }

            // B5 telemetry: prefix-reuse ratio for the Dart-side "KV 复用"
            // readout (kept prefix over full prompt; -1 means unmeasured).
            g_last_stats.lcp_prefix = prefix_len;
            g_last_stats.n_prompt   = n_prompt;

            LOGI("eos token id = %d, n_vocab = %d",
                 (int)llama_vocab_eos(vocab), (int)llama_vocab_n_tokens(vocab));

            // ================================================================
            // MTP speculative setup — must run BEFORE prefill so the driver can
            // mirror the target hidden states into the MTP context during prompt
            // decoding (common_speculative_process), and so its ctor call to
            // llama_set_embeddings_nextn(ctx_tgt,...) is in effect for prefill.
            // ================================================================
            common_speculative *mtp_spec = nullptr;
            struct common_sampler *mtp_smpl = nullptr;
            llama_tokens mtp_prompt_tgt;      // all prompt tokens EXCEPT the last
            llama_token  mtp_id_last = 0;
            int mtp_n_past = 0;
            if ((mtp_enabled || dspark_enabled || clover_self_enabled) && n_prompt > 1) {
                common_params_speculative spec_params;
                // Clover: masked-block self-speculation inside the target ctx
                // (DRAFT_SELF, PR #31306 commit 2). MTP: head lives inside the
                // target model; DSpark: independent draft model (DFlash + Markov
                // head). The three are mutually exclusive at load.
                if (clover_self_enabled) {
                    spec_params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SELF };
                } else if (mtp_enabled) {
                    spec_params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
                } else {
                    spec_params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
                }
                spec_params.draft.n_max   = n_draft_max;
                spec_params.draft.n_min   = 1;   // always draft at least one token
                // p_min semantics differ between the two drivers:
                // - MTP (draft-mtp): early-stop drafting once confidence drops, so we
                //   avoid spending a verify batch on garbage drafts (per-token draft
                //   cost is real, so 0.3 is the biggest lever against negative gain).
                // - DSpark (draft-dspark): the WHOLE noise block is decoded in one
                //   forward pass regardless of p_min, so truncation only shortens the
                //   draft (fewer verified tokens per fixed-cost forward) without
                //   saving the forward itself -> keep 0 (draft the full block and let
                //   the target verification decide acceptance).
                // - Clover (draft-self): same reasoning as DSpark — the masked block
                //   is decoded in one non-causal forward; keep 0.
                spec_params.draft.p_min   = mtp_enabled ? 0.3f : 0.0f;
                spec_params.draft.ctx_tgt = context;
                // DRAFT_SELF drafts in the TARGET context (it restores the state
                // itself via the checkpoint mechanism), so it has no draft ctx.
                spec_params.draft.ctx_dft =
                    clover_self_enabled ? nullptr : (mtp_enabled ? mtp_ctx : dspark_ctx);
                mtp_spec = common_speculative_init(spec_params, /*n_seq=*/1);
                if (!mtp_spec) {
                    LOGW("Speculative init failed -> falling back to plain decoding");
                    reportLoadingLog("投机解码初始化失败 → 回退普通推理");
                    mtp_enabled = false;
                    dspark_enabled = false;
                    clover_self_enabled = false;
                } else {
                    reportLoadingLog(clover_self_enabled ? "块扩散草稿引擎已接上 (draft-self)"
                                       : mtp_enabled       ? "投机解码已接上草稿引擎 (MTP)"
                                                           : "投机解码已接上草稿引擎 (dspark)");
                    // Target-side sampler for the verification step. Mirrors the
                    // raw llama_sampler_chain in the plain path below: repeat
                    // penalty (critical against repetition loops) + top_k + top_p
                    // + temperature; common_sampler_init appends the dist sampler.
                    common_params_sampling sparams;
                    sparams.seed = (uint32_t)llama_time_us();
                    sparams.penalty_last_n = 64;
                    sparams.penalty_repeat = 1.1f;
                    sparams.penalty_freq   = 0.0f;
                    sparams.penalty_present= 0.0f;
                    sparams.top_k = 128;
                    sparams.top_p = top_p;
                    sparams.temp  = temperature;
                    sparams.samplers = { COMMON_SAMPLER_TYPE_PENALTIES,
                                         COMMON_SAMPLER_TYPE_TOP_K,
                                         COMMON_SAMPLER_TYPE_TOP_P,
                                         COMMON_SAMPLER_TYPE_TEMPERATURE };
                    if (clover_self_enabled) {
                        // Entropy-gated acceptance for the masked-block drafts:
                        // spec_accept_ratio >= 0 switches common_sampler_sample_
                        // and_accept_n from greedy match to the raw-logit entropy
                        // rule p >= min(ratio, delta*exp(-H)). 0.9/0.6 is the
                        // lab-validated draft-self setting (README of
                        // examples/speculative-simple, --spec-accept-ratio 0.9
                        // --spec-accept-delta 0.6).
                        sparams.spec_accept_ratio = 0.9f;
                        sparams.spec_accept_delta = 0.6f;
                        // Hard gate in common_sampler_init: entropy acceptance
                        // "requires unconstrained greedy host sampling" — any
                        // penalty, temp != 0 or non-empty sampler chain throws
                        // std::invalid_argument (uncaught in JNI = abort). The
                        // Clover GGUF itself ships general.sampling.penalty_repeat
                        // = 1.05, so the CLI needs explicit overrides too; the app
                        // builds sparams directly (no GGUF override pass), so we
                        // simply pin the greedy configuration here.
                        sparams.penalty_repeat  = 1.0f;
                        sparams.penalty_freq    = 0.0f;
                        sparams.penalty_present = 0.0f;
                        sparams.temp            = 0.0f;
                        sparams.samplers        = {};   // pure argmax host
                        LOGI("clover draft-self: host sampler forced to greedy "
                             "(temp=0, no penalties, empty chain)");
                    }
                    mtp_smpl = common_sampler_init(model, sparams);
                    mtp_prompt_tgt.assign(prompt_tokens.begin(), prompt_tokens.end() - 1);
                    mtp_id_last = prompt_tokens.back();
                    mtp_n_past  = n_prompt - 1;
                }
            }

            // 2. Decode the prompt in batches. We now feed up to n_batch (512) tokens
            // per llama_decode call, and the unified KV buffer lets llama.cpp process
            // them in large physical ubatches (512) for fast prefill with BLAS.
            // (Previously this loop used n_ubatch=16, which forced 16-token physical
            // passes and made TTFT 10-30x slower than necessary.)
            t_prompt_ms = 0;
            t_gen_ms = 0;
            n_gen = 0;
            // With incremental prefill we continue from the kept prefix's end rather
            // than position 0; otherwise (full clear) this is 0 as before.
            llama_pos cur_pos = (llama_pos)prefix_len;

            auto t_start = std::chrono::high_resolution_clock::now();
            const int32_t n_batch = (int32_t)ctx_params.n_batch;   // 512: large, fast prefill
            int i = prefix_len;   // skip the already-prefilled prefix
            // Decode the prompt. On the FIRST attempt we may be resuming from a kept
            // prefix (incremental). If that decode is rejected by the unified KV cache
            // (memory-slot error — observed as empty replies on alternating turns),
            // fall back to a full wipe and redo the whole prompt from position 0.
            // On the MTP path we keep the LAST prompt token OUT of the KV cache:
            // it is decoded as `id_last` at the start of every speculative iteration
            // (see speculative-simple.cpp). Prefill therefore fills [prefix_len,
            // n_prompt-1) and leaves position n_prompt-1 free for id_last. The plain
            // path prefills the whole prompt as before.
            const int prefill_end = (mtp_spec != nullptr) ? n_prompt - 1 : n_prompt;

            bool done = false;
            bool ckpt_captured_this_turn = false;   // refreshed the cross-turn checkpoint?
            // [tongyi 2026-11-07] prefill 停止响应：n_batch(512) 大块内一次 safe_decode
            // 无法打断——830 上 bonsai-2-27b 首 prompt 曾一次 14-token decode 卡 104s，
            // 用户 6 次停止全部无效。改成 ≤32 token 一块，块间查 should_stop，中断时
            // 按 decode 失败同款语义销账 KV 信任并直接返回（下一轮走 full clear 重灌）。
            bool prefill_aborted = false;
            // [tongyi R7 2026-12-17] cap 由 loadModel 按卸载形态定（全 GPU=引擎
            // ubatch 512；退路=32）；env TONGYI_PREFILL_CHUNK 覆写。stop 语义不变：
            // 仍是块间查 should_stop，只是全 GPU 下块更大、单块 GPU 时间更长。
            int32_t prefill_chunk_cap = g_prefill_chunk_cap;
            if (const char * pc = getenv("TONGYI_PREFILL_CHUNK")) {
                const int v = atoi(pc);
                if (v >= 1 && v <= 2048) prefill_chunk_cap = v;
            }
            for (int attempt = 0; attempt < 2 && !done; ++attempt) {
                bool failed = false;
                while (i < prefill_end) {
                    const int32_t chunk = std::min((int32_t)n_batch,
                        std::min(prefill_chunk_cap, prefill_end - i));
                    // Cross-turn checkpoint: snapshot seq-0 state exactly AT the
                    // final chunk boundary (cur_pos == a multiple of n_batch).
                    // The next turn's LCP sits a few tokens BEFORE prompt end
                    // (chatml re-renders the assistant trigger), so a snapshot at
                    // prompt end could never be reused; the boundary below it can.
                    // Plain path only — the speculative path has n_rs_seq > 0 and
                    // keeps its own seq_rm-based rollback working.
                    if (mtp_spec == nullptr && cur_pos > 0
                        && cur_pos % n_batch == 0 && i + chunk >= prefill_end) {
                        capture_kv_checkpoint(context, prompt_tokens, i);
                        ckpt_captured_this_turn = true;
                        LOGI("KV checkpoint captured at boundary %d (%.1f MiB)",
                             (int)cur_pos, (double)rs_ckp_data.size() / 1048576.0);
                    }
                    llama_batch tok_batch = llama_batch_init(chunk, 0, 1);
                    tok_batch.n_tokens = chunk;
                    for (int32_t j = 0; j < chunk; ++j) {
                        tok_batch.token[j] = prompt_tokens[i + j];
                        tok_batch.pos[j]   = cur_pos + j;
                        tok_batch.n_seq_id[j]  = 1;
                        tok_batch.seq_id[j][0] = 0;
                        tok_batch.logits[j] = (i + j == prefill_end - 1) ? 1 : 0;
                    }
                    if (safe_decode(context, tok_batch) != 0) {
                        llama_batch_free(tok_batch);
                        if (attempt == 0 && prefix_len > 0) {
                            // incremental prefix keep rejected -> full clear and retry once
                            LOGW("incremental prefill decode failed at token %d (pos=%d) -> full clear retry",
                                 i, (int)cur_pos);
                            full_clear();
                            cur_pos = 0;
                            i = 0;
                            failed = true;
                            break;
                        }
                        LOGE("llama_decode() failed on prompt batch starting at token %d (pos=%d)", i, (int)cur_pos);
                        is_running = false;
                        have_prev_kv = false;   // KV is now partially populated -> don't trust cache
                        rs_ckp_valid = false;
                        return "[ERROR: Prompt decode failed]";
                    }
                    // MTP: mirror the target hidden states (t_h_nextn) into the MTP
                    // context so the draft head can predict from the full prompt.
                    if (mtp_spec) {
                        if (!common_speculative_process(mtp_spec, legacy_to_common_batch(tok_batch))) {
                            LOGE("common_speculative_process() failed on prefill batch %d", i);
                            llama_batch_free(tok_batch);
                            is_running = false;
                            have_prev_kv = false;   // KV may be inconsistent -> don't trust cache
                            rs_ckp_valid = false;
                            return "[ERROR: MTP process failed]";
                        }
                    }
                    llama_batch_free(tok_batch);
                    cur_pos += chunk;
                    i += chunk;
                    // [tongyi 2026-11-07] 块间停止检查：中断即销账 KV 信任
                    //（部分 prompt 已入 KV，与 decode 失败路径同款处置），直接
                    // 返回空结果——gen 循环本也过不了 should_stop，这里提前退。
                    if (should_stop.load(std::memory_order_relaxed)) {
                        LOGI("prefill aborted by stop at token %d (pos=%d)", i, (int)cur_pos);
                        have_prev_kv = false;
                        rs_ckp_valid = false;
                        prefill_aborted = true;
                        failed = false;
                        break;
                    }
                }
                done = !failed;
            }
            if (prefill_aborted) {
                kv_position = cur_pos;
                auto t_end2 = std::chrono::high_resolution_clock::now();
                t_prompt_ms = std::chrono::duration<double, std::milli>(t_end2 - t_start).count();
                g_last_stats.t_prompt_ms = t_prompt_ms;
                is_running = false;
                return "";
            }
            // If no boundary was crossed this turn (tiny prompt or a resume that
            // never hit a multiple of n_batch), the stored checkpoint describes a
            // token prefix that no longer matches what will be in KV — drop it.
            if (!ckpt_captured_this_turn && rs_ckp_valid) {
                LOGI("KV checkpoint dropped (no prefill boundary crossed this turn)");
                rs_ckp_valid = false;
            }
            // Plain path: == n_prompt (full prompt in KV). MTP path: == n_prompt-1
            // (last prompt token is left out of the cache; the speculative loop
            // decodes it as id_last at n_prompt-1 and continues from there).
            kv_position = cur_pos;

            // MTP: tell the driver the full prompt is now in the target context.
            if (mtp_spec) {
                common_speculative_begin(mtp_spec, /*seq_id=*/0, mtp_prompt_tgt);
            }

            auto t_end = std::chrono::high_resolution_clock::now();
            t_prompt_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

            // 3. Auto-generate tokens
            std::string result;
            std::string gen_utf8_buf;   // raw token bytes; forwarded only as complete UTF-8
            std::string flush_buf;      // batches complete UTF-8 sequences before calling on_token
            // Bailing V3（Ling 3.x）：思考开启时 opener 在 prompt 里，输出流
            // 需要前置 "<think>" 让 Dart 思考状态机正常路由（推理进思考通道、
            // "</think>" 后正文进可见回答）。作为首个 flush 片段发出。
            if (bailing_think_opener_in_prompt) {
                const char opener[] = "<think>";
                result += opener;
                flush_buf += opener;
            }
            bool gen_stopped = false;
            const llama_token eos = llama_vocab_eos(vocab);
            // Tokens generated this turn (both the MTP and plain loops append via
            // the shared emit_token lambda). Written back at turn end so the NEXT
            // turn's incremental prefill can find the common prefix through the
            // assistant reply and stop at the new user message.
            std::vector<llama_token> gen_tokens;
            // Batch size for on_token callbacks — accumulating characters
            // before crossing the JNI/EventChannel boundary reduces per-token
            // overhead from the C++→JNI→Dart round-trip.
            // 8 bytes ≈ 2 CJK chars: small enough to feel character-by-character
            // streaming, big enough to avoid a JNI hop per byte. (64 was too
            // coarse: ~21 chars per chunk read like block output.)
            const size_t kFlushBatchSize = 8;

            // Shared token-emit helper (used by the MTP loop; the plain loop below
            // keeps its own inline copy to stay untouched). Converts a token piece
            // to text, buffers only COMPLETE UTF-8 sequences (so a multi-byte char
            // is never split across JNI calls), batches them into flush_buf before
            // calling on_token, and renders SentencePiece's "▁" as a space. Returns
            // false if the UI callback asked to stop (user pressed stop).
            auto emit_token = [&](llama_token tok) -> bool {
                char buf[256];
                // special=true（2026-09-30）：MiniCPM5/Hunyuan 系工具调用标记
                // （<tool_call>/<function>/<parameter>）是特殊 token，此前
                // special=false 整段渲染为空 → Dart 侧只收到 " name=..." 碎片，
                // 工具协议解析永远失败（真机实锤）。EOS/EOG 停止在调用方先行
                // 判定（plain 循环 new_token==eos / EOG 检查，MTP 循环 hit_eos），
                // 不会走到这里。
                int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
                if (n <= 0) return true;
                gen_tokens.push_back(tok);   // for the next turn's incremental prefill
                gen_utf8_buf.append(buf, n);
                size_t consumed = 0;
                while (consumed < gen_utf8_buf.size()) {
                    int adv = utf8_seq_len(gen_utf8_buf, consumed);
                    if (adv == 0) break;          // incomplete tail; wait for more bytes
                    if (adv < 0) { consumed += 1; continue; }  // invalid byte -> drop
                    std::string one = gen_utf8_buf.substr(consumed, adv);
                    consumed += adv;
                    sp_space_to_ascii(one);
                    result += one;
                    flush_buf += one;
                    if (flush_buf.size() >= kFlushBatchSize) {
                        if (on_token && !on_token(flush_buf)) {
                            gen_stopped = true;
                            flush_buf.clear();
                            return false;
                        }
                        flush_buf.clear();
                    }
                }
                gen_utf8_buf.erase(0, consumed);
                return !gen_stopped;
            };

            if (mtp_spec) {
                // ============================================================
                // MTP speculative decoding loop (model has a NextN head)
                // ============================================================
                // Each iteration decodes [id_last, draft0..draftN-1] in ONE forward
                // pass. The MTP head drafts N cheap tokens (common_speculative_draft);
                // the target model then verifies them all at once, and we accept the
                // longest matching prefix (common_sampler_sample_and_accept_n).
                // Rejected drafts are rolled back via the RS mechanism (n_rs_seq on
                // the main context), so no state checkpoints are needed — this is the
                // speculative-simple RS path, with the MTP process() hook keeping the
                // draft context in sync (see llama.cpp server-context.cpp).
                const char *driver_tag = mtp_enabled ? "MTP" : "dspark";
                LOGI("%s generation start: n_draft_max=%d", driver_tag, n_draft_max);
                reportSpecLog("%s generation start: n_draft_max=%d", driver_tag, n_draft_max);
                // Per-completion: reset the adaptive window and start at the full budget.
                mtp_accept_sum   = 0;
                mtp_draft_sum    = 0;
                mtp_adaptive_max = n_draft_max;
                // 收益门：每 completion 全新评估（域不同结论不同）；仅 dspark 路启用
                // （MTP 恒 n_draft_max=1 无门控空间）。
                rg_enabled   = !mtp_enabled && getenv("TONGYILITE_SPEC_REVENUE_GATE") != nullptr;
                rg_off = false; rg_off_steps = 0; rg_win_steps = 0;
                rg_n = 0; rg_sx = rg_sxx = rg_sy = rg_sxy = rg_sz = rg_tok = rg_step = 0;
                // Draft context that must be kept in sync with the target batch:
                // the MTP head ctx, or the independent dspark draft ctx.
                llama_context * dft_ctx = mtp_enabled ? mtp_ctx : dspark_ctx;
                llama_tokens draft;
                struct llama_batch batch_tgt = llama_batch_init(llama_n_batch(context), 0, 1);
                const llama_seq_id seq_id = 0;
                t_gen_ms = 0;
                while (n_gen < max_tokens && !should_stop) {
                    // Wall-clock per speculative iteration starts HERE (2026-09-27
                    // tok/s fix): the timer must cover draft forward + verify
                    // decode + draft-context process + sampling + accept.
                    // Previously only the verify decode was timed, so the draft
                    // model cost was invisible and tok/s was hugely inflated
                    // (e.g. Vulkan+dspark showed ~100 tok/s while the real wall
                    // speed matched plain OpenCL). The UI emit callback below is
                    // the only excluded segment (same convention as the plain
                    // path's decode-only timer, whose excluded sampler/emit cost
                    // is negligible).
                    t_start = std::chrono::high_resolution_clock::now();
                    // 门0 分相账时点（声明提在循环顶：draft 段有条件跳过，
                    // 变量若声明在 if 内则 verify/sample 相跨作用域不可见）
                    std::chrono::high_resolution_clock::time_point
                        t_ph0 = t_start, t_ph1 = t_start, t_ph2 = t_start, t_ph3 = t_start;
                    // 1) generate a fresh draft from the MTP head
                    // （mtp_spec_dead：草稿引擎连续空产已被判死，跳过整个
                    // draft+seq_rm 段，verify 退化为 n_draft=0 的普通解码。）
                    if (draft.empty() && !mtp_spec_dead && !rg_off) {
                        // Adaptive draft budget: shrink n_draft when the head's recent
                        // acceptance is low so the target verify batch stays small and
                        // we stop paying for drafts that get rejected. Restore the full
                        // budget once the head recovers. (See member docs above.)
                        if (mtp_draft_sum >= 12.0f) {
                            const float rate = mtp_accept_sum / mtp_draft_sum;
                            if (mtp_enabled) {
                                // n_draft_max=1（2026-11-08）下无下调空间，恒为 1；
                                // accept_rate 仍统计并经下方共用 LOGI 打印供判卷。
                                mtp_adaptive_max = n_draft_max;
                            } else {
                                // DSpark decodes the WHOLE noise block per draft
                                // forward regardless of the kept length (the forward
                                // cost is fixed), so shrinking only trims the verify
                                // batch. Keep the block full until acceptance really
                                // collapses, then halve the verify batch instead of
                                // throwing away the paid forward.
                                // 探针（2026-12-20 门0字节账）：conf 里
                                // GGML_DSPARK_FORCE_BUDGET=1 钉住满预算，测
                                // accept@L7 与 verify 行成本弹性，判"固定开销
                                // 主导 vs 行成本主导"。仅诊断用，不参与产品语义。
                                mtp_adaptive_max = getenv("GGML_DSPARK_FORCE_BUDGET") ? n_draft_max :
                                                   (rate >= 0.35f) ? n_draft_max :
                                                   (rate >= 0.20f) ? std::max(2, n_draft_max / 2) : 1;
                            }
                            LOGI("[%s] adaptive n_draft=%d (accept_rate=%.2f)", driver_tag,
                                 mtp_adaptive_max, rate);
                        }
                        // Clamp n_max to the remaining KV budget so we never decode
                        // past n_ctx (same overflow guard as the plain path).
                        const int n_max = std::max(1, std::min(mtp_adaptive_max,
                            (int)((int32_t)llama_n_ctx(context) - mtp_n_past - 1)));
                        common_speculative_get_draft_params(mtp_spec, seq_id) = {
                            /*.drafting =*/ true,
                            /*.n_max    =*/ n_max,
                            /*.n_past   =*/ mtp_n_past,
                            /*.id_last  =*/ mtp_id_last,
                            /*.prompt   =*/ &mtp_prompt_tgt,
                            /*.result   =*/ &draft,
                        };
                        t_ph0 = std::chrono::high_resolution_clock::now();
                        common_speculative_draft(mtp_spec);
                        t_ph1 = std::chrono::high_resolution_clock::now();
                        LOGI("[%s] drafted %zu tokens", driver_tag, draft.size());
                        reportSpecLog("[%s] drafted %zu tokens", driver_tag, draft.size());
                        if (draft.empty()) {
                            // 空草稿连击判定：adaptive 退避依赖 drafted>=12 的
                            // 窗口，草稿恒空时永远凑不齐 → 这里独立判死。
                            if (++mtp_empty_streak >= kSpecDeadStreak && !mtp_spec_dead) {
                                mtp_spec_dead = true;
                                LOGW("[%s] 连续 %d 次 drafted 0（草稿引擎空转，"
                                     "accept 恒 0）→ 本会话禁用投机，省去每 token "
                                     "草稿前向", driver_tag, mtp_empty_streak);
                                reportSpecLog("投机已自动关闭：草稿引擎连续 %d 轮 0 产出（疑似 dflash 头加载异常），已切换为纯解码", mtp_empty_streak);
                            }
                        } else {
                            mtp_empty_streak = 0;
                        }
                        if (!draft.empty() && dft_ctx) {
                            // Trim the draft context back to the pre-draft base. The
                            // draft stage decoded id_last at mtp_n_past plus the draft
                            // tokens after it; we must wipe ALL of that (>= mtp_n_past)
                            // so the subsequent common_speculative_process() re-decodes
                            // id_last at mtp_n_past as a fresh position. Keeping id_last
                            // here made that re-decode collide with an already-filled KV
                            // slot, so process() returned false and produced an empty
                            // reply. (DRAFT_SELF needs no trim: the impl restores the
                            // target state itself; dft_ctx is null on that path.)
                            llama_memory_seq_rm(llama_get_memory(dft_ctx), seq_id, mtp_n_past, -1);
                        }
                    }

                    // 2) evaluate [id_last, draft0..N] on the target model
                    batch_tgt.n_tokens = 0;
                    {
                        auto mtp_add_tok = [&](llama_token id_, llama_pos pos_) {
                            const int32_t t = batch_tgt.n_tokens++;
                            batch_tgt.token[t] = id_;
                            batch_tgt.pos[t] = pos_;
                            batch_tgt.n_seq_id[t] = 1;
                            batch_tgt.seq_id[t][0] = seq_id;
                            batch_tgt.logits[t] = true;
                        };
                        mtp_add_tok(mtp_id_last, mtp_n_past++);
                        for (size_t k = 0; k < draft.size(); ++k) {
                            mtp_add_tok(draft[k], mtp_n_past + k);
                        }
                    }
                    // [M0 seat-verify] verify 改派：NPU verify 席开启时，verify 批量
                    // （k>=1 实桶）在第三（HTP）上下文上跑；产品 ctx 一行不动——prefill、
                    // k=0 保底、base decode 全留产品 ctx（k=0 步 = M=1 行，NPU 绝对最差
                    // 形状，L186 张力④，归 GPU base 带）。共享 KV（ctx_other）使两席彼此
                    // 透明——KV 写入落同一组 cells，位置覆写模式与现状逐字相同（目标侧
                    // 回滚=位置覆写，seq_rm 只作用于草稿 ctx）。席不可用或草稿为空时
                    // 回落 context，行为=改派前。
                    llama_context * const ctx_verify =
                        (verify_npu_seat && verify_ctx && !draft.empty()) ? verify_ctx : context;
                    LOGI("[%s] verify batch: id_last=%d n_past=%d n_draft=%zu seat=%d",
                         driver_tag, mtp_id_last, mtp_n_past - 1, draft.size(),
                         (int)(ctx_verify != context));
                    const int dec_ret = safe_decode(ctx_verify, batch_tgt);
                    t_ph2 = std::chrono::high_resolution_clock::now();
                    t_end = std::chrono::high_resolution_clock::now();
                    if (dec_ret != 0) {
                        LOGE("[%s] llama_decode failed ret=%d at n_past=%d", driver_tag, dec_ret, mtp_n_past - 1);
                        break;
                    }

                    // 3) keep the MTP context in sync with the target batch. Only when
                    //    a non-empty draft exists: p_min early-stop can make the head
                    //    produce an empty draft, and process() would fail because the
                    //    draft context never decoded anything for this batch. In that
                    //    case this iteration degrades to a plain single-token step
                    //    (verify decodes [id_last] alone) and the next loop iteration
                    //    re-drafts from the trimmed base — same as official speculative
                    //    empty-draft fallback.
                    if (!draft.empty()) {
                        const bool proc_ok = common_speculative_process(mtp_spec, legacy_to_common_batch(batch_tgt));
                        LOGI("[%s] process ok=%d", driver_tag, (int)proc_ok);
                        if (!proc_ok) {
                            LOGE("[%s] common_speculative_process failed", driver_tag);
                            break;
                        }
                    }

                    // 4) sample the target logits, accept as many drafts as match.
                    // [M0 seat-verify] 采样随 verify decode 同席改派：logits 在 ctx_verify
                    // 的输出缓冲（verify 批量全部行 logits=true）。common_sampler 本身
                    // ctx 无关（common_sampler_init(model, sparams)），vocab 取自所传 ctx
                    // 的 model——verify_model 与产品同文件，vocab 逐字相同。
                    auto ids = common_sampler_sample_and_accept_n(mtp_smpl, ctx_verify, draft);
                    {
                        // 门0 分相账：一轮 = draft前向 + verify批量 + 采样接受，
                        // 三相毫秒各打一份，判 885ms/轮 花在哪相。
                        t_ph3 = std::chrono::high_resolution_clock::now();
                        char d0p[24] = "", t0p[24] = "";
                        if (!draft.empty()) {
                            int n = llama_token_to_piece(vocab, draft[0], d0p, sizeof(d0p), 0, true);
                            if (n < 0) snprintf(d0p, sizeof(d0p), "<ctl:%d>", draft[0]);
                        }
                        if (!ids.empty()) {
                            int n = llama_token_to_piece(vocab, ids[0], t0p, sizeof(t0p), 0, true);
                            if (n < 0) snprintf(t0p, sizeof(t0p), "<ctl:%d>", ids[0]);
                        }
                        LOGI("[%s] phase-ms: draft=%lld verify=%lld sample=%lld n_draft=%zu cmp: d0='%s'(id=%d) t0='%s'(id=%d) hit=%d",
                             driver_tag,
                             (long long)std::chrono::duration_cast<std::chrono::milliseconds>(t_ph1 - t_ph0).count(),
                             (long long)std::chrono::duration_cast<std::chrono::milliseconds>(t_ph2 - t_ph1).count(),
                             (long long)std::chrono::duration_cast<std::chrono::milliseconds>(t_ph3 - t_ph2).count(),
                             draft.size(), d0p, draft.empty() ? -1 : draft[0], t0p, ids.empty() ? -1 : ids[0],
                             (!draft.empty() && !ids.empty() && draft[0] == ids[0]) ? 1 : 0);
                    }
                    LOGI("[%s] sampled ids.size=%zu draft.size=%zu", driver_tag, ids.size(), draft.size());
                    if (ids.empty()) break;
                    common_speculative_accept(mtp_spec, seq_id, (uint16_t)(ids.size() - 1));
                    LOGI("[%s] accepted %zu/%zu draft tokens", driver_tag, ids.size() - 1, draft.size());
                    reportSpecLog("[%s] accepted %zu/%zu draft tokens", driver_tag, ids.size() - 1, draft.size());

                    // 收益门评估（2026-12-22 止血件）：拟合 verify_ms = b1 + s·n（最小二乘），
                    // 截距 b1≈no-spec 单步 verify 成本；spec 窗口吞吐净亏于 plain 估速即关断，
                    // 关断期走空草稿 fallback（普通解码），每 24 步重新探针开窗。
                    if (rg_enabled) {
                        const double draft_ms  = std::chrono::duration_cast<std::chrono::microseconds>(t_ph1 - t_ph0).count() / 1000.0;
                        const double verify_ms = std::chrono::duration_cast<std::chrono::microseconds>(t_ph2 - t_ph1).count() / 1000.0;
                        const double sample_ms = std::chrono::duration_cast<std::chrono::microseconds>(t_ph3 - t_ph2).count() / 1000.0;
                        const double step_ms   = std::chrono::duration_cast<std::chrono::microseconds>(t_ph3 - t_start).count() / 1000.0;
                        const double ni = (double) draft.size();
                        (void) draft_ms; // 拟合只取 (n, verify_ms)：draft 相波动经 tok/step 计入吞吐侧
                        rg_n++; rg_sx += ni; rg_sxx += ni * ni; rg_sy += verify_ms; rg_sxy += ni * verify_ms; rg_sz += sample_ms;
                        rg_tok += (double) ids.size(); rg_step += step_ms;
                        if (++rg_win_steps >= 8) {
                            double b1 = -1.0;
                            if (rg_n >= 4) {
                                const double den = (double) rg_n * rg_sxx - rg_sx * rg_sx;
                                if (den > 1e-9) {
                                    b1 = (rg_sy * rg_sxx - rg_sx * rg_sxy) / den;
                                    if (b1 < 1.0) b1 = -1.0;                    // 拟合不可信（斜率病态）
                                } else if (rg_sx == 0) {
                                    b1 = rg_sy / rg_n;                           // 关断期全是 n=0 步：均值即截距
                                }
                            }
                            if (rg_off) {                                        // 关断必须可退出（自审：防锁死）
                                if (++rg_off_steps >= 24) {
                                    rg_off = false; rg_off_steps = 0;
                                    LOGI("[%s] revenue-gate: re-probe open (b1=%.1fms)", driver_tag, b1);
                                }
                            } else if (b1 > 0 && rg_step > 0) {
                                const double tps_spec  = 1000.0 * rg_tok / rg_step;
                                const double tps_plain = 1000.0 / (b1 + rg_sz / rg_n);
                                if (tps_spec < 0.95 * tps_plain) {
                                    rg_off = true; rg_off_steps = 0;
                                    LOGI("[%s] revenue-gate: OFF spec=%.2f < 0.95*plain_est=%.2f (b1=%.1fms n=%d) -> plain steps",
                                         driver_tag, tps_spec, tps_plain, b1, rg_n);
                                    reportSpecLog("[%s] revenue-gate OFF spec=%.2f plain_est=%.2f", driver_tag, tps_spec, tps_plain);
                                }
                            }
                            rg_win_steps = 0; rg_n = 0; rg_sx = rg_sxx = rg_sy = rg_sxy = rg_sz = rg_tok = rg_step = 0;
                        }
                    }

                    // Feed the running acceptance window (draft.size() is captured
                    // here before the vector is cleared below).
                    mtp_accept_sum += (float)(ids.size() - 1);
                    mtp_draft_sum  += (float)draft.size();

                    // tok/s honest denominator (2026-09-27): close the iteration
                    // timer AFTER draft+verify+process+sample+accept, BEFORE the
                    // UI emit loop. See the t_start comment at the top of the
                    // loop body for why verify-only timing inflated tok/s.
                    t_end = std::chrono::high_resolution_clock::now();
                    t_gen_ms += std::chrono::duration<double, std::milli>(t_end - t_start).count();

                    // 5) commit accepted tokens: ids[0] is the new sampled token,
                    //    ids[1..] are the verified draft tokens.
                    bool hit_eos = false;
                    for (size_t k = 0; k < ids.size(); ++k) {
                        const llama_token tok = ids[k];
                        if (tok == eos || llama_vocab_is_eog(vocab, tok)) { hit_eos = true; break; }
                        if (n_gen >= max_tokens) break;
                        if (n_gen < 6) {
                            char pbuf[64];
                            int pn = llama_token_to_piece(vocab, tok, pbuf, sizeof(pbuf), 0, false);
                            std::string phex; char tmp[4];
                            for (int x = 0; x < pn && x < 32; ++x) { snprintf(tmp, sizeof(tmp), "%02X ", (unsigned char)pbuf[x]); phex += tmp; }
                            LOGI("[%s] gen#%d token=%d piece_hex: %s", driver_tag, n_gen, tok, phex.c_str());
                        }
                        mtp_prompt_tgt.push_back(mtp_id_last);
                        mtp_id_last = tok;
                        n_gen++;
                        if (!emit_token(tok)) { break; }
                    }
                    // n_past advances by the number of accepted tokens (ids.size()-1)
                    // on top of the id_last slot consumed above (mtp_n_past already
                    // incremented once in the batch add).
                    mtp_n_past += (int)ids.size() - 1;
                    draft.clear();

                    // 6) roll back any unaccepted draft tokens (RS) on BOTH contexts
                    llama_memory_seq_rm(llama_get_memory(context), seq_id, mtp_n_past, -1);
                    // DRAFT_SELF has no separate draft ctx — the masked block was
                    // decoded inside the target and already restored by the impl's
                    // own checkpoint (load_tgt + seq_rm), so only the target needs
                    // the rollback here. (dft_ctx is null on the clover path.)
                    if (dft_ctx) {
                        llama_memory_seq_rm(llama_get_memory(dft_ctx), seq_id, mtp_n_past, -1);
                    }

                    if (hit_eos)  { LOGI("[%s] EOS at gen=%d", driver_tag, n_gen); break; }
                    if (gen_stopped) { LOGI("[%s] stopped by callback at gen=%d", driver_tag, n_gen); break; }
                }
                llama_batch_free(batch_tgt);
                {
                    const float rate = (mtp_draft_sum > 0) ? (mtp_accept_sum / mtp_draft_sum) : 0.0f;
                    LOGI("%s generation done: %d tokens, accept_rate=%.3f, adaptive_n_draft=%d",
                         driver_tag, n_gen, rate, mtp_adaptive_max);
                     reportSpecLog("%s generation done: %d tokens, accept_rate=%.3f, adaptive_n_draft=%d",
                          driver_tag, n_gen, rate, mtp_adaptive_max);
                }
            } else {
                // ============================================================
                // Plain single-token autoregressive loop (no NextN head)
                // ============================================================
                // Create the sampler chain once and reuse it for every generated token.
            // This replaces the per-token O(vocab) allocation of 150k+
            // llama_token_data entries with the built-in llama.cpp sampler
            // which reuses internal buffers across calls.
            struct llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
            struct llama_sampler * smpl_chain = llama_sampler_chain_init(sparams);
            llama_sampler_chain_add(smpl_chain, llama_sampler_init_penalties(
                llama_vocab_n_tokens(vocab), // n_vocab: vocab size for penalty normalization
                64,                    // penalty_last_n: penalize the last 64 tokens
                1.1f,                  // penalty_repeat: 1.0 = disabled, >1 penalizes repeats
                0.0f,                  // penalty_freq
                0.0f));                // penalty_present
            // CRITICAL: repeat penalty is what prevents degenerate repetition loops.
            // Without it (previous builds), a model that drifts toward one token in a
            // later turn (e.g. 100893/47384 on a 2nd-turn prompt) would repeat that
            // token forever, never hitting EOS. The official llama.android example
            // (ai_chat.cpp) also relies on a penalty-equipped sampler for this reason.
            llama_sampler_chain_add(smpl_chain, llama_sampler_init_top_k(128));
            llama_sampler_chain_add(smpl_chain, llama_sampler_init_top_p(top_p, 1));
            llama_sampler_chain_add(smpl_chain, llama_sampler_init_temp(temperature));
            // CRITICAL: the chain MUST end with a sampling sampler (dist) that
            // actually draws the token and sets cur_p.selected. penalties /
            // top_k / top_p / temp only re-rank or re-weight candidates — without
            // dist, llama_sampler_sample() hits GGML_ASSERT(cur_p.selected >= 0)
            // at llama-sampler.cpp:870 and aborts the process (SIGABRT) in debug
            // builds (verified via tombstone + disassembly). Seed from time so
            // successive generations differ.
            // [P4 2026-12-07] TONGYI_SEED=<n>: 固定 RNG 种子（默认仍随时间）。
            // 用途：输出不变性 A/B 自测（预测器开/关两臂同种子同 prompt，
            // 逐 token 比对）；非性能旋钮，默认行为不变。
            const char * seed_env = getenv("TONGYI_SEED");
            const uint32_t seed = (seed_env && seed_env[0] != '\0')
                ? (uint32_t)strtoul(seed_env, nullptr, 10)
                : (uint32_t)llama_time_us();
            llama_sampler_chain_add(smpl_chain, llama_sampler_init_dist(seed));

            // Token most recently decoded (for the safe sampler's logits
            // recovery re-decode): last prompt token before the first
            // generated token, then the previous generated token.
            llama_token prev_gen_token = 0;
            while (n_gen < max_tokens && !should_stop) {
                llama_token new_token = 0;

                // Safe sampling (2026-10-07): llama_sampler_sample() can
                // SIGABRT the whole app on null logits / degenerate chain
                // output (field tombstone). Recovery token/pos = the token
                // most recently decoded (last prompt token on the first
                // iteration, the previous generated token afterwards).
                const llama_token prev_tok = (n_gen == 0)
                    ? (prompt_tokens.empty() ? (llama_token)-1 : prompt_tokens.back())
                    : prev_gen_token;
                const llama_pos  prev_pos = kv_position + n_gen - 1;
                new_token = sample_token_safe(context, smpl_chain,
                                              prev_tok, prev_pos, "gen");
                if (new_token < 0) {
                    LOGE("generation stopped: sampler returned no token "
                         "(logits unavailable), graceful stop");
                    break;
                }
                prev_gen_token = new_token;
                // NOTE: sample_token_safe() already fed the token back via
                // llama_sampler_accept() — accepting again would double-count
                // every token in the repeat-penalty history.

                if (n_gen == 0) {
                    LOGI("[DIAG] chosen new_token=%d (sampler chain, n_vocab=%d)",
                         new_token, (int)llama_vocab_n_tokens(vocab));
                }

                // [TONGYI-LITE 2026-10-29] Logit-shape probe for the ling q4_0
                // "every token is 127" case. Set TONGYI_DIAG_LOGITS=1 (pushable
                // through /sdcard/TongYiLite/vk_flags.conf, no rebuild needed) to
                // dump, for the first few steps, whether the logits are NaN/inf,
                // finite-but-degenerate, or a plausible distribution. Read-only:
                // it touches nothing, and is fully off unless the env is set.
                {
                    static const bool diag_logits = [] {
                        const char * e = getenv("TONGYI_DIAG_LOGITS");
                        return e && e[0] == '1';
                    }();
                    if (diag_logits && n_gen < 6) {
                        const float * lg = llama_get_logits_ith(context, -1);
                        const int nv = (int)llama_vocab_n_tokens(vocab);
                        if (!lg) {
                            LOGE("[DIAGLOGITS] gen#%d logits == NULL", n_gen);
                        } else {
                            float vmin = 0.0f, vmax = 0.0f, sum = 0.0f;
                            long n_nan = 0, n_inf = 0, n_fin = 0;
                            int top_id[5] = {-1,-1,-1,-1,-1};
                            float top_v[5] = {0,0,0,0,0};
                            for (int i = 0; i < nv; ++i) {
                                const float v = lg[i];
                                if (std::isnan(v)) { ++n_nan; continue; }
                                if (std::isinf(v)) { ++n_inf; continue; }
                                if (n_fin == 0) { vmin = vmax = v; }
                                if (v < vmin) vmin = v;
                                if (v > vmax) vmax = v;
                                sum += v;
                                ++n_fin;
                                for (int k = 0; k < 5; ++k) {
                                    if (top_id[k] < 0 || v > top_v[k]) {
                                        for (int j = 4; j > k; --j) { top_v[j] = top_v[j-1]; top_id[j] = top_id[j-1]; }
                                        top_v[k] = v; top_id[k] = i;
                                        break;
                                    }
                                }
                            }
                            char tops[128]; tops[0] = '\0';
                            int off = 0;
                            for (int k = 0; k < 5 && top_id[k] >= 0; ++k)
                                off += snprintf(tops + off, sizeof(tops) - (size_t)off,
                                                "%s%d:%.4f", k ? " " : "", top_id[k], top_v[k]);
                            LOGI("[DIAGLOGITS] gen#%d chosen=%d n=%d finite=%ld nan=%ld inf=%ld "
                                 "min=%.5f max=%.5f mean=%.6f top5=[%s]",
                                 n_gen, (int)new_token, nv, n_fin, n_nan, n_inf,
                                 vmin, vmax, n_fin ? sum / (float)n_fin : 0.0f, tops);
                        }
                    }
                }

                // DIAG: decode the first few generated tokens to their raw piece
                // bytes so we can see exactly what the model is emitting (e.g.
                // whether 151935 is a real character or an empty/padding token).
                if (n_gen < 6) {
                    char pbuf[64];
                    int pn = llama_token_to_piece(vocab, new_token, pbuf, sizeof(pbuf), 0, false);
                    std::string phex; char tmp[4];
                    for (int i = 0; i < pn && i < 32; ++i) { snprintf(tmp, sizeof(tmp), "%02X ", (unsigned char)pbuf[i]); phex += tmp; }
                    LOGI("[DIAG] gen#%d token=%d piece_len=%d piece_hex: %s", n_gen, new_token, pn, phex.c_str());
                }

                if (new_token == eos || llama_vocab_is_eog(vocab, new_token)) {
                    // EOG 全集判定（2026-09-30，配合 emit_token special=true）：
                    // 特殊 token 现在会渲染为可见文本，必须把 <im_end>/<end_of_turn>
                    // 等 EOG 家族全部挡在 emit 之前，否则会漏进回答正文。
                    LOGI("EOS/EOG at gen=%d", n_gen);
                    break;
                }

                // Emit via the shared helper (also records gen_tokens for the next
                // turn's incremental prefill). Stops the loop if the UI callback
                // asked to halt. Same UTF-8 buffering/streaming semantics as the
                // inline code it replaces (see the emit_token lambda above).
                if (!emit_token(new_token)) {
                    gen_stopped = true;
                    break;
                }

                // Decode at correct position (append after the prompt we just fed).
                // NOTE: n_gen is still the INDEX of the token we just sampled (it is
                // incremented AFTER the decode below). So this token belongs at
                // kv_position + n_gen — e.g. the first generated token goes at
                // position n_prompt, not n_prompt+1. Incrementing n_gen before the
                // decode produced a 1-position gap in the KV cache, which made
                // llama_decode() fail on the very next token (ret=-1) and truncated
                // every reply to a single token.
                const int32_t decode_pos = kv_position + n_gen;
                // Belt-and-suspenders: never decode beyond the KV cache, or
                // llama.cpp aborts the process. (Prompt budgeting above already
                // guarantees this, but guard against any off-by-one / future
                // change in n_ctx.)
                if (decode_pos >= (int32_t)llama_n_ctx(context)) {
                    LOGW("decode_pos %d >= n_ctx %d, stopping generation to avoid overflow.",
                         decode_pos, (int)llama_n_ctx(context));
                    break;
                }
                LOGI("gen token #%d: new_token=%d pos=%d n_ctx=%d", n_gen, new_token, decode_pos, (int)n_ctx.load());
                t_start = std::chrono::high_resolution_clock::now();
                llama_batch token_batch = llama_batch_init(1, 0, 1);
                // CRITICAL: llama_batch_init only allocates buffers; the actual
                // token count for THIS batch must be set explicitly, otherwise
                // llama_decode() sees n_tokens=0 and returns -1 (decode fails on
                // the very first generated token, so generation stops at 1 token).
                token_batch.n_tokens    = 1;
                token_batch.token[0]   = new_token;
                token_batch.pos[0]     = decode_pos;
                token_batch.n_seq_id[0]= 1;
                token_batch.seq_id[0][0]= 0;
                token_batch.logits[0]  = true;
                int32_t dec_ret = safe_decode(context, token_batch);
                if (dec_ret != 0) {
                    LOGE("llama_decode() failed on gen token #%d: ret=%d pos=%d n_ctx=%u",
                         n_gen, dec_ret, decode_pos, llama_n_ctx_seq(context));
                    llama_batch_free(token_batch);
                    break;
                }
                llama_batch_free(token_batch);
                n_gen++;   // advance AFTER decoding so decode_pos stays contiguous
                t_end = std::chrono::high_resolution_clock::now();
                t_gen_ms += std::chrono::duration<double, std::milli>(t_end - t_start).count();
            }
            llama_sampler_free(smpl_chain);
            } // end else (plain loop)

            // Free MTP driver + sampler if the speculative path was set up.
            if (mtp_smpl) { common_sampler_free(mtp_smpl); mtp_smpl = nullptr; }
            if (mtp_spec) { common_speculative_free(mtp_spec); mtp_spec = nullptr; }

            // Extend the persistent KV cursor to include this turn's generated tokens
            // so the NEXT completion continues the conversation seamlessly.
            kv_position += n_gen;

            // Flush whatever remains. Incomplete trailing bytes at EOS are dropped
            // (better a missing char than a "�" box); valid sequences are still
            // forwarded so mid-stream text is never lost.
            // Also flush any accumulated on_token batch buffer.
            if (!flush_buf.empty()) {
                if (on_token) on_token(flush_buf);
                flush_buf.clear();
            }
            if (!gen_stopped && !gen_utf8_buf.empty()) {
                size_t consumed = 0;
                while (consumed < gen_utf8_buf.size()) {
                    int adv = utf8_seq_len(gen_utf8_buf, consumed);
                    if (adv <= 0) break;   // incomplete or invalid -> stop, drop rest
                    std::string one = gen_utf8_buf.substr(consumed, adv);
                    consumed += adv;
                    sp_space_to_ascii(one);
                    result += one;
                    if (on_token) on_token(one);
                }
                gen_utf8_buf.clear();
            }

            is_running = false;

            double tok_per_sec = n_gen > 0 ? (n_gen / (t_gen_ms / 1000.0)) : 0.0;
            // Surface real stats to Dart so the UI's tok/s matches this log line.
            g_last_stats.n_gen       = n_gen;
            g_last_stats.t_gen_ms    = t_gen_ms;
            g_last_stats.t_prompt_ms = t_prompt_ms;
            // 文本回复无图像编码，识图时间清零避免残留上次视觉回复的值。
            g_last_stats.t_vision_ms = 0.0;
            {
                std::string hex;
                char tmp[4];
                for (unsigned char c : result) { snprintf(tmp, sizeof(tmp), "%02X ", c); hex += tmp; }
                LOGI("result hex (%zu bytes): %s", result.size(), hex.c_str());
            }
            LOGI("Generation done: %d tokens, %.1f tok/s (prompt %.0fms, gen %.0fms)",
                 n_gen, tok_per_sec, t_prompt_ms, t_gen_ms);

            // NOTE: conversation history is supplied fresh by the Dart side on every
            // turn (via the messages JSON), so we do not accumulate it natively here.
            // The previous code stored { role, result.c_str() } into the member
            // chat_history, but those pointers dangled the moment completion()
            // returned (result is a local) — and the member was never read for
            // templating anyway. Removed to avoid the use-after-free.

            // Write back the cached prompt for NEXT turn's incremental prefill:
            // this turn's (post-truncation) prompt + this turn's generated tokens.
            // The next turn's prompt = template(all history + new user msg), whose
            // common prefix with this cache stops exactly at the new user message,
            // so only that suffix needs to be prefilled.
            prev_prompt_tokens = prompt_tokens;
            prev_prompt_tokens.insert(prev_prompt_tokens.end(),
                                      gen_tokens.begin(), gen_tokens.end());
            have_prev_kv = true;
            LOGI("Cached prev prompt for incremental prefill: %zu tokens (+%zu gen)",
                 prompt_tokens.size(), gen_tokens.size());

            return result;
        } catch (const std::exception &e) {
            LOGE("completion() caught C++ exception: %s", e.what());
            is_running = false;
            throw; // Re-throw so JNI layer can propagate to Java as a real exception.
        } catch (...) {
            LOGE("completion() caught unknown C++ exception");
            is_running = false;
            throw std::runtime_error("Unknown C++ exception in completion()");
        }
    }

    void stop() {
        should_stop = true;
    }

    // ------------------------------------------------------------------
    // Memory & device info
    // ------------------------------------------------------------------
    int64_t get_model_size_bytes() const {
        // Report the real mmap'd file size when known; fall back to the
        // (heavily over-estimated) params*4 figure only if stat() failed.
        if (model_file_size_bytes_ > 0) return model_file_size_bytes_;
        if (!model) return 0;
        return llama_model_n_params(model) * sizeof(float); // approximate
    }

    // KV-cache allocation size (bytes). llama.cpp does not expose a direct
    // "kv_cache_total_bytes" API in this vendored build, so compute it from
    // the context/model dimensions. This matches the actual pre-allocated KV
    // buffer (default f16) and is non-zero as soon as the context is created.
    // Current KV-cache usage: positions actually filled by the active
    // conversation (kv_position cursor). 0 = no model / fresh conversation.
    // Exposed to Dart so the top context-usage bar can show a real percentage
    // for LOCAL models (window = llama_n_ctx, used = kv_position).
    int64_t get_kv_used_positions() const { return (int64_t)kv_position; }

    // KV-cache allocation size (bytes). llama.cpp does not expose a direct
    // "kv_cache_total_bytes" API in this vendored build, so compute it from
    // the context/model dimensions. This matches the actual pre-allocated KV
    // buffer (default f16) and is non-zero as soon as the context is created.
    int64_t get_kv_cache_bytes() const {
        if (!model || !context) return 0;
        const int n_embd    = llama_model_n_embd(model);
        const int n_head    = llama_model_n_head(model);
        const int n_head_kv = llama_model_n_head_kv(model);
        const int n_layer   = llama_model_n_layer(model);
        const uint32_t n_ctx = llama_n_ctx(context);
        if (n_head <= 0 || n_ctx == 0) return 0;

        // Head dimension. For GQA, n_head_kv < n_head; for MHA they are equal.
        const int head_dim = n_embd / n_head;
        // One layer's K (or V) buffer = n_ctx positions * n_head_kv heads * head_dim * f16.
        const int64_t kv_per_layer = (int64_t)n_ctx * n_head_kv * head_dim * sizeof(uint16_t);
        return 2LL * n_layer * kv_per_layer; // K + V
    }
};

// ============================================================================
// Global engine instance
// ============================================================================
static InferenceEngine g_engine;
static JavaVM *g_jvm = nullptr;

// ============================================================================
// JNI Helpers
// ============================================================================

static JNIEnv *get_env() {
    JNIEnv *env = nullptr;
    g_jvm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6);
    return env;
}

static std::string jstring_to_std(JNIEnv *env, jstring jstr) {
    if (!jstr) return "";
    const char *cstr = env->GetStringUTFChars(jstr, nullptr);
    std::string result(cstr);
    env->ReleaseStringUTFChars(jstr, cstr);
    return result;
}

// ============================================================================
// JNI Methods
// ============================================================================

extern "C" {

// --- VULKAN_DEBUG: apply GGML_VK_* feature flags from a conf file at startup ---
// Purpose: toggle Vulkan backend feature switches without rebuilding the .so.
// Format: one KEY=VALUE per line; '#' starts a comment; a bare KEY means "1".
// The Vulkan device is created during llama_backend_init(), so this has to run first.
static void applyVkFlagsConf(const char *path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        return;
    }
    std::string line;
    int applied = 0;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t b = line.find_first_not_of(" \t");
        if (b == std::string::npos) {
            continue;
        }
        line = line.substr(b);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::string key = line;
        std::string val = "1";
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
            key = line.substr(0, eq);
            val = line.substr(eq + 1);
        }
        if (key.empty()) {
            continue;
        }
        setenv(key.c_str(), val.c_str(), 1);
        LOGI("vk flag applied: %s=%s", key.c_str(), val.c_str());
        applied++;
    }
    if (applied > 0) {
        LOGI("vk flags conf loaded from %s (%d entries)", path, applied);
    }
}

static void loadVkFlagsConf() {
    // RESEARCH(vendor fix): Adreno 825 (0800.71) defaults, verified via
    // test-backend-ops / CHECK_RESULTS on device (2026-09-26):
    //  - NO_SUBGROUP: the subgroup-reduction mul_mat_vec pipeline variants fail
    //    to create/link on this driver -> force SHMEM reduction.
    //  - DISABLE_FUSION: the fused add+rms kernel returns an all-zero buffer.
    //  - NO_MMV: route n==1 (decode) to MMQ too; some mul_mat_vec NCOLS variants
    //    cannot be created on this driver.
    //  - DISABLE_INTEGER_DOT_PRODUCT: dp4a (int8 dot) paths are numerically
    //    wrong on this driver (avg_err > 1.0).
    // A vk_flags.conf entry overrides any of these (e.g. to A/B test).
    static const char * defaults[] = {
        "GGML_VK_NO_SUBGROUP=1",
        "GGML_VK_DISABLE_FUSION=1",
        "GGML_VK_NO_MMV=1",
        "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1",
    };
    for (const char * d : defaults) {
        std::string kv(d);
        size_t eq = kv.find('=');
        if (getenv(kv.substr(0, eq).c_str()) == nullptr) {
            setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
            LOGI("vk flag default: %s", d);
        }
    }

    // RESEARCH(vendor fix): the stock 0800.71 driver stays numerically broken for
    // hybrid-SSM models (Qwen3.5 / LFM2.5) even with the flags above - the GDN /
    // ssm_scan pipelines bypass every one of those workarounds (2026-09-27 probe:
    // 24/24 tokens decode empty on stock driver, coherent 5.4 t/s on Turnip).
    // The out-of-tree Turnip driver is bundled as jniLibs/arm64-v8a/
    // libturnip_freedreno.so -> wire GGML_VK_TURNIP to the extracted native lib dir
    // (located via /proc/self/maps: first '/' in the maps line starts the pathname).
    // A vk_flags.conf entry (e.g. "GGML_VK_TURNIP=" to force the stock driver) overrides.
    {
        std::string turnip;
        FILE * f = fopen("/proc/self/maps", "r");
        if (f != nullptr) {
            char line[512];
            while (fgets(line, sizeof(line), f) != nullptr) {
                const char * path = strchr(line, '/');
                if (path != nullptr && strstr(path, "libtongyilite_jni.so") != nullptr) {
                    const char * slash = strrchr(path, '/');
                    if (slash != nullptr && slash != path) {
                        turnip.assign(path, slash - path);
                        turnip += "/libturnip_freedreno.so";
                    }
                    break;
                }
            }
            fclose(f);
        }
        if (!turnip.empty() && getenv("GGML_VK_TURNIP") == nullptr) {
            struct stat st {};
            if (stat(turnip.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                setenv("GGML_VK_TURNIP", turnip.c_str(), 1);
                LOGI("vk flag default: GGML_VK_TURNIP=%s", turnip.c_str());
            }
        }
    }

    static const char * candidates[] = {
        "/data/data/com.dgxspark.tongyilite/app_flutter/vk_flags.conf",
        "/sdcard/TongYiLite/vk_flags.conf",
        "/storage/emulated/0/TongYiLite/vk_flags.conf",
    };
    for (const char * p : candidates) {
        struct stat st {};
        if (stat(p, &st) == 0 && S_ISREG(st.st_mode)) {
            applyVkFlagsConf(p);
        }
    }
}

// fix(review#5, 问题5): 加载期 llama/ggml 日志尾档 —— FASTRPC_WALL 判定的进程内唯一
// 「加载日志」来源（fork 的 fastrpc 诊断全走 GGML_LOG_ERROR/throw，本回调是唯一漏斗）。
// 定长尾截（64 KiB 封顶，超限保尾 32 KiB），跨线程读写用私有 mutex，与加载锁 mtx 无交叉。
static std::mutex g_ggml_log_tail_mtx;
static std::string g_ggml_log_tail;

static void reset_ggml_log_tail() {
    std::lock_guard<std::mutex> lock(g_ggml_log_tail_mtx);
    g_ggml_log_tail.clear();
}

static bool ggml_log_tail_has_fastrpc_wall() {
    std::lock_guard<std::mutex> lock(g_ggml_log_tail_mtx);
    // 特征串（fork 现网文案，2026-12-26 grep 核实于 ggml/src/ggml-hexagon/ggml-hexagon.cpp）：
    //   "fastrpc_mmap failed"      :622（throw，被 llama 捕获后归 null）
    //   "fastrpc wall hit"         :2311（GGML_LOG_ERROR）
    //   "fastrpc wall active"      :2927（GGML_LOG_ERROR）
    //   "buffer too large to map"  :555（IOVA 耗尽/映射拒绝侧证）
    // 「待真机定罪」：特征取自源码文案，真机日志复验前不外溢到非 hexagon 后端（调用点已限）。
    return g_ggml_log_tail.find("fastrpc") != std::string::npos
        || g_ggml_log_tail.find("failed to map") != std::string::npos
        || g_ggml_log_tail.find("too large to map") != std::string::npos;
}

// --- VULKAN_DEBUG: bridge llama/ggml logs to logcat ---
// ggml's default log callback writes to stderr, which an Android app does not surface,
// so every "ggml_vulkan: ..." error was invisible in logcat. Forward them.
static void ggmlLogToLogcat(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (text == nullptr) {
        return;
    }
    // fix(review#5, 问题5): 顺带留档给 FASTRPC_WALL 指纹（开销 = 一次 append + 尺寸检查，µs 级）。
    {
        std::lock_guard<std::mutex> lock(g_ggml_log_tail_mtx);
        g_ggml_log_tail.append(text);
        if (g_ggml_log_tail.size() > 65536) {
            g_ggml_log_tail.erase(0, g_ggml_log_tail.size() - 32768);
        }
    }
    int prio = ANDROID_LOG_INFO;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_DEBUG: prio = ANDROID_LOG_DEBUG; break;
        default:                   prio = ANDROID_LOG_INFO;  break;
    }
    __android_log_print(prio, "llama", "%s", text);
}

JNIEXPORT jint JNI_OnLoad(JavaVM *vm, void *) {
    g_jvm = vm;
    LOGI("JNI_OnLoad");
    return JNI_VERSION_1_6;
}

// --- Lifecycle ---

// [TONGYI-LITE 2026-10-29] Forward native stderr into logcat.
// The llama.cpp fork's whole diagnostic layer writes to stderr — the per-node audit
// "[nd] <name> op=… rms=… max=…" behind GGML_OPENCL_NODEDUMP (ggml-opencl.cpp:10237),
// "[vkh-optime]", "[IDLE] ticks" and friends. In a zygote-spawned app fd 2 goes to
// /dev/null, so those lines were unreachable and the per-node NaN hunt was blind.
// A dedicated drain thread keeps the pipe empty so no writer can ever block on it.
static void * stderr_logcat_drain(void * arg) {
    const int fd = (int) (intptr_t) arg;
    std::string line;
    char buf[4096];
    for (;;) {
        const ssize_t n = read(fd, buf, sizeof(buf));
        if (n <= 0) break;
        for (ssize_t i = 0; i < n; ++i) {
            const char c = buf[i];
            if (c == '\n') {
                if (!line.empty()) {
                    __android_log_write(ANDROID_LOG_INFO, "TongYiLite-stderr", line.c_str());
                    line.clear();
                }
            } else if (line.size() < 8000) {
                line.push_back(c);
            }
        }
    }
    if (!line.empty()) {
        __android_log_write(ANDROID_LOG_INFO, "TongYiLite-stderr", line.c_str());
    }
    close(fd);
    return nullptr;
}

static void redirect_stderr_to_logcat_once(void) {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    int fds[2];
    if (pipe(fds) != 0) {
        LOGE("stderr redirect: pipe() failed (errno=%d)", errno);
        return;
    }
    if (dup2(fds[1], STDERR_FILENO) < 0) {
        LOGE("stderr redirect: dup2() failed (errno=%d)", errno);
        close(fds[0]);
        close(fds[1]);
        return;
    }
    close(fds[1]);   // the write side is now fd 2
    std::thread(stderr_logcat_drain, (void *) (intptr_t) fds[0]).detach();
    fprintf(stderr, "[TongYiLite] stderr redirected to logcat tag TongYiLite-stderr\n");
}

JNIEXPORT jboolean JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeInit(JNIEnv *env, jobject) {
    LOGI("nativeInit: initializing llama backend");
    loadVkFlagsConf();
    redirect_stderr_to_logcat_once();
    llama_log_set(ggmlLogToLogcat, nullptr);
    llama_backend_init();
    return JNI_TRUE;
}

// Global ref for the loading callback object (set via nativeSetLoadingCallback, used during load)
static jobject g_loading_callback_obj = nullptr;
// Last loading-log message, surfaced to the user when loadModel() returns
// false. Without this the UI could only show a generic "模型加载失败" while
// the actual reason (e.g. the oom-guard refusal with numbers) was buried in
// the log tab. Reset at the start of every load attempt.
static char g_last_loading_msg[640] = {0};

// fix(review#5, 问题5): 结构化加载失败码。字段固定：
//   {"backend":"<effective 后端名>","gpuLayers":<int>,"reason":"<枚举>"}
//   枚举 = OK / UNKNOWN / HTP_UNAVAILABLE / OOM_PRE / OOM_POST / LOAD_FAIL / FASTRPC_WALL / WARMUP_FAIL
// 写侧全部在 load()（Kotlin 侧 nativeLoadModel 走 InferenceEngine 的单线程 executor，天然
// 单加载线程）；读侧 nativeGetLastLoadInfo 可能来自 UI 线程 → mutex 保护，读窗纳秒级无争用。
static std::mutex g_last_load_info_mtx;
static std::string g_last_load_info_json = "{\"reason\":\"UNKNOWN\"}";

static void set_last_load_info(const std::string & backend, int gpu_layers, const char * reason) {
    char buf[160];
    snprintf(buf, sizeof(buf), "{\"backend\":\"%s\",\"gpuLayers\":%d,\"reason\":\"%s\"}",
             backend.c_str(), gpu_layers, reason);
    std::lock_guard<std::mutex> lock(g_last_load_info_mtx);
    g_last_load_info_json = buf;
}

static std::string get_last_load_info() {
    std::lock_guard<std::mutex> lock(g_last_load_info_mtx);
    return g_last_load_info_json;
}

// Inline helper — calls onLoadingLog() on the Kotlin callback if it is set.
static void reportLoadingLog(const char *message) {
    if (message) {
        snprintf(g_last_loading_msg, sizeof(g_last_loading_msg), "%s", message);
    }
    if (!g_loading_callback_obj) return;
    JNIEnv *env = get_env();
    if (!env) return;
    jclass cls = env->GetObjectClass(g_loading_callback_obj);
    jmethodID mid = env->GetMethodID(cls, "onLoadingLog", "(Ljava/lang/String;)V");
    jstring jmsg = env->NewStringUTF(message);
    env->CallVoidMethod(g_loading_callback_obj, mid, jmsg);
    env->DeleteLocalRef(jmsg);
    env->DeleteLocalRef(cls);
}

// Speculative-decode loop logs: these MUST reach the in-app "推理引擎日志"
// screen (which only reads reportLoadingLog), not just logcat. Without this
// helper the [MTP]/[dspark] proof (drafted/accepted tokens, accept_rate) would
// be invisible in the UI. This is the printf-style variant of reportLoadingLog.
static void reportSpecLog(const char *fmt, ...) {
    if (!g_loading_callback_obj) return;
    va_list args;
    va_start(args, fmt);
    char buf[256];
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    reportLoadingLog(buf);
}

JNIEXPORT jboolean JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeLoadModel(
    JNIEnv *env, jobject, jstring jpath, jint n_ctx, jboolean j_enable_gpu, jint j_gpu_layers,
    jstring j_gpu_backend, jboolean j_enable_mtp, jstring j_mmproj_path,
    jstring j_draft_path, jint j_n_ubatch, jboolean j_vk_no_subgroup,
    jstring j_moe_manifest, jint j_moe_bank, jlong j_moe_slot_bytes,
    jlong j_moe_experts_bytes,
    jlong j_moe_resident_bytes
) {
    std::string path = jstring_to_std(env, jpath);
    std::string gpu_backend = j_gpu_backend ? jstring_to_std(env, j_gpu_backend) : "auto";
    std::string mmproj_path = j_mmproj_path ? jstring_to_std(env, j_mmproj_path) : "";
    std::string draft_path = j_draft_path ? jstring_to_std(env, j_draft_path) : "";
    std::string moe_manifest = j_moe_manifest ? jstring_to_std(env, j_moe_manifest) : "";

    // [冷启 warmup 实验 2026-11-13 判死备案] 曾在此 setenv GGML_OPENCL_KERNEL_CACHE_DIR
    //（fork cl-program-cache 默认路径在 Android 静默失效→每次冷启 warmup 恒付 ~25s
    // clBuildProgram）实测：cache MISS 全编路径可完成（218 .clbin，24.7s），但后续冷启
    // **HIT 路径死锁**（293 bin 后 4 分钟零进展零日志，warmup 行不出，App 挂在 safe_decode）
    // ——本机 Adreno 740 驱动对 clCreateProgramWithBinary 后的 dispatch 不可靠，优化判死回滚。
    // 冷启 25s 是当前可接受代价；再攻此点须先在 shell 域用 llama-simple 复现并定位
    // cl-program-cache 的 HIT 分支（换 clLink 或 binary 类型判别），勿直接上 App。

    // Fresh failure-reason slate per attempt (see g_last_loading_msg above).
    g_last_loading_msg[0] = '\0';

    // GPU fault mitigation (2026-10-07 小米13 Adreno 740 条纹/闪退案)：持续
    // 满血 prefill burst 触发 GPU 挂死（Adreno-GSL snapshot + device lost）。
    // 缓解 = 拆小计算块（TONGYI_UBATCH，load() 每次 getenv）+ 可选禁用
    // subgroup（GGML_VK_NO_SUBGROUP，turnip 在 a740 的挂死经典嫌疑源；
    // 注意该 env 在 vulkan 设备首次初始化时读取，中途切换需重启 app 生效）。
    // 2026-10-16: CPU 档 ubatch=16 强制已废除（旧 GEMM garbage 故障证伪，
    // 见 n_ubatch 注释），设置项对任意后端生效。
    if (j_n_ubatch >= 32) {
        // [测量通道 2026-10-30 · 决策档 §12.17] 滑条在 UI(settings_screen max:512) 与
        // notifier(settings_provider clamp(32,512)) 两处硬夹 512 ⇒ K-0a 枪榜第一档 2048
        // 只能走 vk_flags.conf；而下面的 setenv(...,1) 按「App 显式 > conf」把它覆盖回
        // 滑条值（1030 06:51 真机实证：conf=2048 -> n_ubatch=512, pp bs=512）。
        // 故加显式开关：conf 里写 TONGYI_UBATCH_CONF_WINS=1 才让 conf 赢。
        // **没这个键时与出货逐字一致**，普通用户优先级不变。
        const char * conf_wins = getenv("TONGYI_UBATCH_CONF_WINS");
        const char * conf_ub   = getenv("TONGYI_UBATCH");
        if (conf_wins && conf_wins[0] == '1' && conf_ub && conf_ub[0]) {
            LOGI("tuning: conf-wins 生效，保留 TONGYI_UBATCH=%s（滑条 %d 让位）",
                 conf_ub, (int)j_n_ubatch);
        } else {
            char buf[16];
            snprintf(buf, sizeof(buf), "%d", (int)j_n_ubatch);
            setenv("TONGYI_UBATCH", buf, 1);
            LOGI("tuning: TONGYI_UBATCH=%d (%s backend)", (int)j_n_ubatch,
                 j_enable_gpu == JNI_TRUE ? "GPU" : "CPU");
        }
    } else {
        // [tongyi 2026-10-25 A3/R-003] App「自动」(nUbatch=0) 时保留 vk_flags.conf
        // 注入的 TONGYI_UBATCH（测量/调试通道），不再 unsetenv 抹掉——A3 腿实测
        // conf=128 被清回 512（n_ubatch 日志实证）。优先级：App 显式 > conf > 默认 512。
    }
    if (j_vk_no_subgroup == JNI_TRUE) {
        setenv("GGML_VK_NO_SUBGROUP", "1", 1);
        LOGI("gpu tuning: GGML_VK_NO_SUBGROUP=1");
    } else {
        unsetenv("GGML_VK_NO_SUBGROUP");
    }

    // Mali（天玑/麒麟等 ARM GPU）驱动的 Vulkan 后端对部分 compute 特性
    // dispatch 有缺陷（社区已知：llama.cpp #16881、Gio #274、ppsspp #17426）：
    //   - bufferDeviceAddress 上报 true 但 vkGetBufferDeviceAddress 调用崩（已在 ggml-vulkan 内禁用）
    //   - integer dot product / FP16 shader 首次 submit 时驱动内部空指针崩溃
    // Mali（天玑）驱动的真实崩溃根因是 vkGetDeviceQueue2 返回坏 queue（已在
    // ggml-vulkan 内改用 vkGetDeviceQueue 修复），与 FP16/integer-dot 无关。
    // 崩溃修复后不再禁用任何特性——Mali-G68（天玑 900）的 FP16 是量化
    // matmul 的加速路径，禁用会掉到 FP32 慢路径（实测 tok/s 只有 CPU 1/3）。
    // PR #18493 的"强制 FP32"结论仅针对 Mali G720 架构，不适用于本机。
    if (gpu_backend == "vulkan") {
        // 无额外禁用：全部特性走默认路径（integer-dot/FP16/async 均开启）
        LOGI("vulkan backend: all features enabled (no Mali-safe disables)");
    }

    // [M1-FIX-004 2026-12-24] JNI 边界 catch-all：load() 里逃出来的任何 std::exception
    // （reload 时 unload 的 llama_free 抛、ggml-hex fastrpc_mmap 失败等）原先直接越过
    // JNI 边界 -> std::terminate -> SIGABRT，Java 侧连栈都看不到。现在落到 ok=false +
    // 加载日志，UI 拿到的是可见的失败原因而不是进程横死。
    bool ok = false;
    try {
        ok = g_engine.load(path.c_str(), n_ctx,
                           j_enable_gpu == JNI_TRUE, (int)j_gpu_layers,
                           gpu_backend.c_str(), j_enable_mtp == JNI_TRUE,
                           mmproj_path.c_str(), draft_path.c_str(),
                           moe_manifest.c_str(), (int)j_moe_bank,
                           (int64_t)j_moe_slot_bytes,
                           (int64_t)j_moe_experts_bytes,
                           (int64_t)j_moe_resident_bytes);
    } catch (const std::exception & e) {
        LOGE("nativeLoadModel: load() THREW: %s -> reporting failure to UI", e.what());
        reportLoadingLog((std::string("加载异常：") + e.what()).c_str());
        // fix(review#5, 问题5): 逃逸异常也计加载失败 —— fastrpc 墙会 throw 绕过 null 判
        // （ggml-hexagon.cpp:622）。引擎内 effective 后端名已不可得，按 Kotlin 请求参数记。
        set_last_load_info(gpu_backend, (int)j_gpu_layers,
            (gpu_backend == "hexagon" && ggml_log_tail_has_fastrpc_wall()) ? "FASTRPC_WALL" : "LOAD_FAIL");
        ok = false;
    } catch (...) {
        LOGE("nativeLoadModel: load() threw unknown exception -> reporting failure to UI");
        reportLoadingLog("加载异常（未知类型）");
        // fix(review#5, 问题5): 同上，未知异常保守归 LOAD_FAIL。
        set_last_load_info(gpu_backend, (int)j_gpu_layers,
            (gpu_backend == "hexagon" && ggml_log_tail_has_fastrpc_wall()) ? "FASTRPC_WALL" : "LOAD_FAIL");
        ok = false;
    }

    // Cleanup callback ref after load completes (success or failure)
    if (g_loading_callback_obj) {
        env->DeleteGlobalRef(g_loading_callback_obj);
        g_loading_callback_obj = nullptr;
    }

    return ok ? JNI_TRUE : JNI_FALSE;
}

// Called from Kotlin to register the loading callback before invoking nativeLoadModel.
JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeSetLoadingCallback(
    JNIEnv *env, jobject, jobject jcallback
) {
    if (g_loading_callback_obj) {
        env->DeleteGlobalRef(g_loading_callback_obj);
        g_loading_callback_obj = nullptr;
    }
    if (jcallback != nullptr) {
        g_loading_callback_obj = env->NewGlobalRef(jcallback);
    }
}

// Last loading-log message (set by reportLoadingLog, cleared per load attempt).
// Kotlin reads this when nativeLoadModel returns false so the UI can show the
// real refusal reason instead of a generic "模型加载失败".
JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeGetLastLoadingMessage(
    JNIEnv *env, jobject
) {
    return env->NewStringUTF(g_last_loading_msg);
}

// fix(review#5, 问题5): 结构化加载失败码 —— Kotlin/Dart 在 nativeLoadModel 返回后读
// JSON {backend,gpuLayers,reason}（枚举与落值点见 set_last_load_info 注释块）。
JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeGetLastLoadInfo(
    JNIEnv *env, jobject
) {
    return env->NewStringUTF(get_last_load_info().c_str());
}

// fix(review#6a, 问题6a): NPU 能力探测 —— 扫 ggml 设备注册表找 HTP/Hexagon 设备。
// 判据与 load() 内 hexagon_dev 扫描（:862-868 段）一致：dev 名含 "HTP"（原样大小写，避免
// "http" 误命中）或含 "hexagon"（大小写不敏感）；另按任务要求加 reg 名含 "hexagon"（大小写
// 不敏感）的兜底判据。仅用 ggml-backend 核心枚举 API（ggml_backend_dev_count/get/name、
// ggml_backend_dev_backend_reg、ggml_backend_reg_name，均 ggml/include/ggml-backend.h 声明），
// 不引用任何 ggml-hexagon 符号 —— GGML_HEXAGON=OFF 构建同样可编译链接，无该设备时恒 false。
// 需在 nativeInit（llama_backend_init 注册后端）之后调用才有真值。
JNIEXPORT jboolean JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeHasHtpDevice(
    JNIEnv *, jobject
) {
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr) continue;
        const char * dn = ggml_backend_dev_name(dev);
        const std::string raw = dn ? dn : "";
        std::string lower = raw;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        bool hit = raw.find("HTP") != std::string::npos ||
                   lower.find("hexagon") != std::string::npos;
        if (!hit) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            const char * rn = reg ? ggml_backend_reg_name(reg) : nullptr;
            if (rn != nullptr) {
                std::string rlower = rn;
                std::transform(rlower.begin(), rlower.end(), rlower.begin(),
                               [](unsigned char c) { return (char) std::tolower(c); });
                hit = rlower.find("hexagon") != std::string::npos;
            }
        }
        if (hit) {
            return JNI_TRUE;
        }
    }
    return JNI_FALSE;
}

// OOM guard settings from the in-app UI (设置→推理引擎→内存守卫, 2026-09-27).
// Pushed as env vars so the getenv-based helpers (oom_guard_disabled /
// oom_headroom_bytes) pick them up at every load attempt without changing the
// nativeLoadModel signature. UI defaults keep the guard ON with the same
// headroom constants the C++ side would use on its own.
JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeSetOomGuardParams(
    JNIEnv *, jobject, jboolean j_enabled, jint j_pre_mb, jint j_post_mb
) {
    const bool guard_on = (j_enabled == JNI_TRUE);
    setenv("TONGYILITE_NO_OOM_GUARD", guard_on ? "0" : "1", 1);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%d", (int)j_pre_mb);
    setenv("TONGYILITE_OOM_PRE_HEADROOM_MB", buf, 1);
    std::snprintf(buf, sizeof(buf), "%d", (int)j_post_mb);
    setenv("TONGYILITE_OOM_POST_HEADROOM_MB", buf, 1);
    LOGI("nativeSetOomGuardParams: guard=%s pre=%dMB post=%dMB",
         guard_on ? "on" : "OFF(risk: hard reboot)", (int)j_pre_mb, (int)j_post_mb);
}

// KV cache precision from the UI (设置→推理引擎→KV 精度). "q4_0" (default) or
// "q8_0". Applied at the next model load (ctx params are fixed per context).
// [R-012 ling/MLA] Whitelist note: for MLA models (bailingmoe3) q8_0/q4_0 are
// VALID and apply to the compressed K (ck) cache directly — those layers have
// no independent V cache (has_v == false), so ctx creation mirrors type_v =
// type_k (see loadModel) and llama-context's quantized-V gate is MLA-exempt.
// For non-MLA models the old rule still holds: K quantized per setting, V
// stays F16 with FA off. Caveat unchanged for hybrid archs with GPU offload:
// quantized K can push the attention chain onto CPU islands (placement
// concern only — correctness is unaffected).
JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeSetKvCacheType(
    JNIEnv * env, jobject, jstring j_type
) {
    // v: 0=q4_0, 1=q8_0, 2=f16 (unquantized K — GPU-offload placement on hybrid
    // archs: quantized K forces the attention chain onto CPU islands).
    // For MLA (bailingmoe3) all three values are whitelisted: quantized selects
    // the MLA ck cache format, f16 = no quantization.
    int v = 0;
    if (j_type) {
        const char * s = env->GetStringUTFChars(j_type, nullptr);
        if (s) {
            if (std::strcmp(s, "q8_0") == 0) v = 1;
            else if (std::strcmp(s, "f16") == 0) v = 2;
        }
        if (s) env->ReleaseStringUTFChars(j_type, s);
    }
    g_kv_cache_type.store(v, std::memory_order_relaxed);
    LOGI("nativeSetKvCacheType: type_k=%s (type_v stays f16 except MLA: mirrors "
         "type_k, flash-attn off)",
         v == 1 ? "q8_0" : (v == 2 ? "f16" : "q4_0"));
}

// [dspark 2026-10-14] P1: flash attention opt-in from the UI. Applied at the
// next model load (ctx params are fixed per context). Hybrid archs force it
// off at ctx creation until FA-after-checkpoint-restore is verified there.
JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeSetFlashAttn(
    JNIEnv *, jobject, jboolean enabled
) {
    g_flash_attn.store(enabled ? 1 : 0, std::memory_order_relaxed);
    LOGI("nativeSetFlashAttn: %s (takes effect on next model load)",
         enabled ? "ON" : "off");
}

JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeUnloadModel(JNIEnv *, jobject) {
    // [TongYi-Lite 2026-11-09 缺口收口] unload() 自 reload 竞态修复（a84dcfdb）起会**拒绝**
    // 释放：在飞 decode 排不空时它一个指针都不动、返回 false。原先这里把返回值丢掉，
    // Kotlin 侧（InferenceEngine.kt 的 executor.submit + future 超时）与 Dart 一概以为卸载成功。
    // 不改 JNI 签名（void→jboolean 要连动 Kotlin 的 external fun 与调用点，本轮无编译条件，
    // 不为一条错误路径拉大爆炸半径）：is_loaded() 只看 model/context/n_ctx，拒绝路径没清空
    // 任何指针，所以 Dart 再问「装没装」仍拿到真话；本行只把「拒绝」显式落到日志，
    // 否则线上只会看到「点了卸载但内存没降」，无任何线索可查。
    // [M1-FIX-004 2026-12-24] unload() 不只会「拒绝」，还会**抛**：墙毒化 context 上的
    // llama_free 在 ~llama_context 里重试映射 -> "ggml-hex: fastrpc_mmap failed"。该异常
    // 原先逃出这个 void JNI 函数 -> std::terminate -> 卸载时刻 SIGABRT（tombstone_27/28）。
    // 边界 catch；unload() 内部已自行置空指针，状态保持一致。
    try {
        if (!g_engine.unload("jni:nativeUnloadModel")) {
            LOGE("nativeUnloadModel: unload() REFUSED — model still resident, is_loaded() stays true; "
                 "a following nativeLoadModel will fail again at load()'s unload(\"load:pre\") gate "
                 "(see reload-race note near InferenceEngine::unload)");
        }
    } catch (const std::exception & e) {
        LOGE("nativeUnloadModel: unload() THREW: %s (caught at JNI boundary; no SIGABRT)", e.what());
    } catch (...) {
        LOGE("nativeUnloadModel: unload() threw unknown exception (caught; no SIGABRT)");
    }
}

JNIEXPORT jboolean JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeIsLoaded(JNIEnv *, jobject) {
    return g_engine.is_loaded() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeStop(JNIEnv *, jobject) {
    g_engine.stop();
}

// User-facing toggle for Qwen3-style thinking. Called from Dart whenever the
// setting changes (and once after model load) so completion() knows whether to
// suppress the <think> chain.
JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeSetEnableThinking(
    JNIEnv *, jobject, jboolean jenable
) {
    g_engine.enable_thinking.store(jenable == JNI_TRUE);
    LOGI("nativeSetEnableThinking: enable_thinking=%d", (int)g_engine.enable_thinking.load());
}

// Start a brand-new conversation: clear the persistent KV cache so a previous
// chat does not bleed into the new one (multi-turn append-only caching).
JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeResetContext(
    JNIEnv *, jobject
) {
    g_engine.resetContext();
}

JNIEXPORT void JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeDestroy(JNIEnv *, jobject) {
    // [TongYi-Lite 2026-11-09 缺口收口] 原先无条件 llama_backend_free()：当 unload() 因在飞
    // decode 排不空而**拒绝**释放时（见 InferenceEngine::unload），context 还活着、decode 还在
    // 用 ggml 后端（llama_backend_init() 建的 Vulkan 设备/OpenCL 平台资源，见 3662 行），此时
    // 拆后端与它本想防的 use-after-free 同类——只是从 context 挪到了 backend。
    // 故：拒绝时跳过 llama_backend_free()。Android 进程退出由系统回收，泄漏优于必崩。
    // [M1-FIX-004 2026-12-24] 与 nativeUnloadModel 同样的边界 catch（unload/llama_free
    // 可能抛 ggml-hex fastrpc_mmap 失败；llama_backend_free 同理）。
    try {
        if (g_engine.unload("jni:nativeDestroy")) {
            llama_backend_free();
        } else {
            LOGE("nativeDestroy: unload() REFUSED (decode still in flight) — SKIPPING llama_backend_free() "
                 "on purpose; freeing the ggml backend under a running decode is the same use-after-free "
                 "class this fix exists to prevent");
        }
    } catch (const std::exception & e) {
        LOGE("nativeDestroy: unload/backend-free THREW: %s (caught at JNI boundary)", e.what());
    } catch (...) {
        LOGE("nativeDestroy: unknown exception (caught at JNI boundary)");
    }
    LOGI("nativeDestroy");
}

// --- Inference ---

JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeCompletion(
    JNIEnv *env, jobject,
    jstring jprompt,
    jint max_tokens,
    jfloat temperature,
    jfloat top_p,
    jobject jcallback  // InferenceCallback interface
) {
    const int eng_n_ctx = static_cast<int>(g_engine.n_ctx.load());
    LOGI("nativeCompletion ENTER: is_loaded=%d model=%p context=%p n_ctx=%d",
         g_engine.is_loaded(), (void*)g_engine.model, (void*)g_engine.context, eng_n_ctx);
    if (!g_engine.is_loaded()) {
        LOGE("nativeCompletion ABORT: no model loaded at JNI entry");
        return env->NewStringUTF("[ERROR: No model loaded]");
    }

    // Save callback object for token streaming. Keep a local ref copy so it stays alive
    // during the entire completion call (avoids GC between the global ref and its use).
    jobject cb_copy = env->NewLocalRef(jcallback);

    std::string prompt = jstring_to_std(env, jprompt);

    std::string result;
    try {
        result = g_engine.completion(
            prompt.c_str(),
            max_tokens,
            temperature,
            top_p,
            [cb_copy](const std::string &token) -> bool {
                if (!g_jvm || !cb_copy) return true;

                // Ensure we have a valid JNIEnv for this thread.
                JNIEnv *local_env = nullptr;
                int status = g_jvm->GetEnv(reinterpret_cast<void **>(&local_env), JNI_VERSION_1_6);
                bool need_detach = false;

                if (status == JNI_EDETACHED) {
                    if (g_jvm->AttachCurrentThread(&local_env, nullptr) != 0) return true;
                    need_detach = true;
                } else if (status != JNI_OK) {
                    return true;
                }

                // Use NewLocalRef on the copy to avoid GC during callback execution.
                jobject safe_cb = local_env->NewLocalRef(cb_copy);
                jclass cls = local_env->GetObjectClass(safe_cb);
                if (!cls) {
                    local_env->DeleteLocalRef(safe_cb);
                    if (need_detach) g_jvm->DetachCurrentThread();
                    return true;
                }

                jmethodID mid = local_env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)Z");
                if (!mid) {
                    local_env->DeleteLocalRef(safe_cb);
                    local_env->DeleteLocalRef(cls);
                    if (need_detach) g_jvm->DetachCurrentThread();
                    return true;
                }

                jstring jtoken = utf8_to_jstring(local_env, token);
                jboolean should_continue = local_env->CallBooleanMethod(safe_cb, mid, jtoken);
                local_env->DeleteLocalRef(jtoken);
                local_env->DeleteLocalRef(safe_cb);
                local_env->DeleteLocalRef(cls);

                if (need_detach) g_jvm->DetachCurrentThread();
                return (should_continue != JNI_FALSE);
            }
        );
    } catch (const std::exception &e) {
        LOGE("nativeCompletion caught C++ exception: %s", e.what());
        result = std::string("[ERROR: ") + e.what() + "]";
    } catch (...) {
        LOGE("nativeCompletion caught unknown C++ exception");
        result = "[ERROR: Unknown C++ exception in completion()]";
    }

    // Release callback refs (always, even on error)
    env->DeleteLocalRef(cb_copy);

    return utf8_to_jstring(env, result);
}

// ============================================================================
// JSON helper — minimal parser for message array from Kotlin side
// Format: [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]
// ============================================================================
// Parse the JSON messages array into llama_chat_message entries. The role/content
// strings are moved into `store` (a caller-owned deque) so the const char* pointers
// handed to llama_chat_message remain valid for the entire completion call.
// Previously the pointers referenced local std::strings that were destroyed on
// return -> dangling pointers -> the chat template read freed memory as garbage.
// Minimal JSON helpers for parseMessagesJson.

static void json_skip_ws(const std::string &s, size_t &i) {
    while (i < s.size()) {
        char c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i;
        else break;
    }
}

// Parse a JSON string literal starting at s[i] == '"', decoding escapes
// (\" \\ \/ \b \f \n \r \t \uXXXX incl. surrogate pairs) into UTF-8 bytes.
// Returns false on malformed input; on success i points past the closing quote.
static bool json_parse_string(const std::string &s, size_t &i, std::string &out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i];
        if (c == '"') { ++i; return true; }
        if (c != '\\') { out += c; ++i; continue; }

        ++i;
        if (i >= s.size()) return false;
        char e = s[i++];
        switch (e) {
            case '"':  out += '"';  break;
            case '\\': out += '\\'; break;
            case '/':  out += '/';  break;
            case 'b':  out += '\b'; break;
            case 'f':  out += '\f'; break;
            case 'n':  out += '\n'; break;
            case 'r':  out += '\r'; break;
            case 't':  out += '\t'; break;
            case 'u': {
                if (i + 4 > s.size()) return false;
                unsigned int cp = 0;
                for (int k = 0; k < 4; ++k) {
                    char h = s[i + (size_t)k];
                    unsigned int v;
                    if (h >= '0' && h <= '9')      v = (unsigned int)(h - '0');
                    else if (h >= 'a' && h <= 'f') v = (unsigned int)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') v = (unsigned int)(h - 'A' + 10);
                    else return false;
                    cp = (cp << 4) | v;
                }
                i += 4;
                // Surrogate pair: high surrogate followed by \uDCxx-\uDFFF —
                // combine into one code point before UTF-8 encoding.
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() &&
                    s[i] == '\\' && s[i + 1] == 'u') {
                    unsigned int lo = 0;
                    bool ok = true;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[i + 2 + (size_t)k];
                        unsigned int v;
                        if (h >= '0' && h <= '9')      v = (unsigned int)(h - '0');
                        else if (h >= 'a' && h <= 'f') v = (unsigned int)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') v = (unsigned int)(h - 'A' + 10);
                        else { ok = false; break; }
                        lo = (lo << 4) | v;
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        i += 6; // consume the low surrogate's \uXXXX
                    }
                }
                if (cp < 0x80) {
                    out += (char) cp;
                } else if (cp < 0x800) {
                    out += (char)(0xC0 | (cp >> 6));
                    out += (char)(0x80 | (cp & 0x3F));
                } else if (cp < 0x10000) {
                    out += (char)(0xE0 | (cp >> 12));
                    out += (char)(0x80 | ((cp >> 6) & 0x3F));
                    out += (char)(0x80 | (cp & 0x3F));
                } else {
                    out += (char)(0xF0 | (cp >> 18));
                    out += (char)(0x80 | ((cp >> 12) & 0x3F));
                    out += (char)(0x80 | ((cp >> 6) & 0x3F));
                    out += (char)(0x80 | (cp & 0x3F));
                }
                break;
            }
            default: return false;
        }
    }
    return false; // unterminated string literal
}

static std::vector<llama_chat_message> parseMessagesJson(JNIEnv *env, jstring jjson,
                                                         std::deque<std::string> &store) {
    std::vector<llama_chat_message> msgs;
    if (!jjson) return msgs;
    std::string json = jstring_to_std(env, jjson);

    // Structural parser for [{"role":"...","content":"..."}, ...]. The previous
    // find('}')-based extractor silently emptied any message whose content
    // contained '{'/'}' (pasted code/JSON), left \n and \" escapes undecoded so
    // multi-line prompts reached the model as literal "\n", and mis-detected
    // quotes preceded by a backslash. Object boundaries are now tracked
    // structurally and strings are decoded per the JSON spec. On any malformed
    // input we return whatever was parsed so far instead of guessing.
    size_t i = 0;
    json_skip_ws(json, i);
    if (i >= json.size() || json[i] != '[') return msgs;
    ++i;

    while (true) {
        json_skip_ws(json, i);
        if (i >= json.size() || json[i] == ']') break;
        if (json[i] != '{') return msgs; // unexpected token: keep what we have
        ++i;

        std::string role, content;
        bool have_role = false;

        json_skip_ws(json, i);
        if (i < json.size() && json[i] == '}') {
            ++i; // empty object
        } else {
            while (true) {
                json_skip_ws(json, i);
                std::string key;
                if (!json_parse_string(json, i, key)) return msgs;
                json_skip_ws(json, i);
                if (i >= json.size() || json[i] != ':') return msgs;
                ++i;
                json_skip_ws(json, i);
                if (i >= json.size()) return msgs;
                // role/content must be strings; the Dart producer
                // (chat_provider messagesForTemplate) never emits other types.
                if (json[i] != '"') return msgs;
                std::string value;
                if (!json_parse_string(json, i, value)) return msgs;
                if (key == "role") { role = std::move(value); have_role = true; }
                else if (key == "content") { content = std::move(value); }

                json_skip_ws(json, i);
                if (i < json.size() && json[i] == ',') { ++i; continue; }
                if (i < json.size() && json[i] == '}') { ++i; break; }
                return msgs;
            }
        }

        if (have_role) {
            // Move into the caller-owned backing store so the pointers
            // stay alive; deque never invalidates element references on
            // push_back, so these c_str() pointers are stable.
            store.push_back(std::move(role));
            store.push_back(std::move(content));
            const std::string &r = store[store.size() - 2];
            const std::string &c = store[store.size() - 1];
            msgs.push_back({ r.c_str(), c.c_str() });
        }

        json_skip_ws(json, i);
        if (i < json.size() && json[i] == ',') { ++i; continue; }
        if (i >= json.size() || json[i] == ']') break;
        return msgs;
    }
    return msgs;
}

// --- Completion with chat history (JSON messages array) ---

JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeCompletionWithMessages(
    JNIEnv *env, jobject,
    jstring jprompt,
    jstring jmessages_json,   // JSON array of {role, content} pairs
    jint max_tokens,
    jfloat temperature,
    jfloat top_p,
    jobject jcallback,
    jstring j_image_path,    // optional on-disk image path for vision
    jstring j_audio_path     // optional on-disk audio path for speech (Gemma E2B)
) {
    const int eng_n_ctx = static_cast<int>(g_engine.n_ctx.load());
    LOGI("nativeCompletionWithMessages ENTER: is_loaded=%d n_ctx=%d image=%s audio=%s",
         g_engine.is_loaded(), eng_n_ctx, j_image_path ? "set" : "null",
         j_audio_path ? "set" : "null");
    if (!g_engine.is_loaded()) {
        LOGE("nativeCompletionWithMessages ABORT: no model loaded");
        return env->NewStringUTF("[ERROR: No model loaded]");
    }

    jobject cb_copy = env->NewLocalRef(jcallback);
    std::string prompt   = jstring_to_std(env, jprompt);
    std::string image_path = j_image_path ? jstring_to_std(env, j_image_path) : "";
    std::string audio_path = j_audio_path ? jstring_to_std(env, j_audio_path) : "";
    // Backing store for history role/content strings; must outlive the completion
    // call so the llama_chat_message pointers stay valid.
    std::deque<std::string> history_store;
    auto history = parseMessagesJson(env, jmessages_json, history_store);
    LOGI("nativeCompletionWithMessages: prompt='%s', %zu history messages", prompt.c_str(), history.size());

    std::string result;
    try {
        result = g_engine.completion(
            prompt.c_str(), max_tokens, temperature, top_p,
            [cb_copy](const std::string &token) -> bool {
                if (!g_jvm || !cb_copy) return true;
                JNIEnv *local_env = nullptr;
                int status = g_jvm->GetEnv(reinterpret_cast<void **>(&local_env), JNI_VERSION_1_6);
                bool need_detach = false;
                if (status == JNI_EDETACHED) {
                    if (g_jvm->AttachCurrentThread(&local_env, nullptr) != 0) return true;
                    need_detach = true;
                } else if (status != JNI_OK) {
                    return true;
                }
                jobject safe_cb = local_env->NewLocalRef(cb_copy);
                jclass cls = local_env->GetObjectClass(safe_cb);
                if (!cls) {
                    local_env->DeleteLocalRef(safe_cb);
                    if (need_detach) g_jvm->DetachCurrentThread();
                    return true;
                }
                jmethodID mid = local_env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)Z");
                if (!mid) {
                    local_env->DeleteLocalRef(safe_cb);
                    local_env->DeleteLocalRef(cls);
                    if (need_detach) g_jvm->DetachCurrentThread();
                    return true;
                }
                jstring jtoken = utf8_to_jstring(local_env, token);
                jboolean should_continue = local_env->CallBooleanMethod(safe_cb, mid, jtoken);
                local_env->DeleteLocalRef(jtoken);
                local_env->DeleteLocalRef(safe_cb);
                local_env->DeleteLocalRef(cls);
                if (need_detach) g_jvm->DetachCurrentThread();
                return (should_continue != JNI_FALSE);
            },
            &history,   // pass history to completion() for chatml template application
            image_path.empty() ? nullptr : image_path.c_str(),  // image path (optional)
            audio_path.empty() ? nullptr : audio_path.c_str()   // audio path (optional)
        );
    } catch (const std::exception &e) {
        LOGE("nativeCompletionWithMessages caught C++ exception: %s", e.what());
        result = std::string("[ERROR: ") + e.what() + "]";
    } catch (...) {
        LOGE("nativeCompletionWithMessages caught unknown C++ exception");
        result = "[ERROR: Unknown C++ exception in completion()]";
    }

    env->DeleteLocalRef(cb_copy);

    LOGI("nativeCompletionWithMessages done, result len=%zu", result.length());
    return utf8_to_jstring(env, result);
}

// --- Audio capability (surfaced to Dart so the mic button can be gated) ---

JNIEXPORT jboolean JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeSupportsAudio(JNIEnv *env, jobject) {
    return g_engine.audio_loaded ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeGetAudioSampleRate(JNIEnv *env, jobject) {
    return (jint)g_engine.audio_sample_rate;
}

// --- Last generation stats (surfaced to Dart for accurate tok/s) ---

JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeGetLastStats(JNIEnv *env, jobject) {
    char buf[256];
    // kv_used = KV 缓存已占用位置数（当前会话），kv_ctx = 上下文窗口 n_ctx，
    // 供本地模型顶部状态栏「上下文/KV 占比」细条使用（0 = 无模型/新会话）。
    snprintf(buf, sizeof(buf),
             "{\"n_gen\":%d,\"t_gen_ms\":%.1f,\"t_prompt_ms\":%.1f,\"t_vision_ms\":%.1f,\"t_audio_ms\":%.1f,\"kv_used\":%lld,\"kv_ctx\":%d,\"lcp_prefix\":%d,\"n_prompt\":%d}",
             g_last_stats.n_gen, g_last_stats.t_gen_ms, g_last_stats.t_prompt_ms,
             g_last_stats.t_vision_ms, g_last_stats.t_audio_ms,
             (long long)g_engine.get_kv_used_positions(), (int)g_engine.n_ctx.load(),
             g_last_stats.lcp_prefix, g_last_stats.n_prompt);
    return utf8_to_jstring(env, buf);
}

// --- Benchmark ---

JNIEXPORT jdoubleArray JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeBenchmark(
    JNIEnv *env, jobject,
    jstring jprompt,
    jint n_repeats
) {
    if (!g_engine.is_loaded()) {
        jdoubleArray arr = env->NewDoubleArray(3);
        jdouble vals[] = {0, 0, 0};
        env->SetDoubleArrayRegion(arr, 0, 3, vals);
        return arr;
    }

    std::string prompt = jstring_to_std(env, jprompt);

    // Warm-up run
    g_engine.completion(prompt.c_str(), 32, 0.7f, 0.9f, nullptr);

    double total_prompt_ms = 0;
    double total_gen_ms = 0;
    int total_gen = 0;

    for (int i = 0; i < n_repeats; i++) {
        g_engine.completion(prompt.c_str(), 128, 0.7f, 0.9f, nullptr);
        total_prompt_ms += g_engine.t_prompt_ms;
        total_gen_ms  += g_engine.t_gen_ms;
        total_gen     += g_engine.n_gen;
    }

    double avg_prompt_ms = total_prompt_ms / n_repeats;
    double avg_gen_ms   = total_gen_ms / n_repeats;
    double tok_per_sec  = total_gen > 0 ? (total_gen / (total_gen_ms / 1000.0)) : 0.0;

    LOGI("Benchmark (%d runs): prompt=%.0fms gen=%.0fms %.1f tok/s",
         n_repeats, avg_prompt_ms, avg_gen_ms, tok_per_sec);

    jdoubleArray arr = env->NewDoubleArray(3);
    jdouble vals[] = {tok_per_sec, avg_prompt_ms, avg_gen_ms};
    env->SetDoubleArrayRegion(arr, 0, 3, vals);
    return arr;
}

// --- Memory info ---

JNIEXPORT jlong JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeGetModelSizeBytes(JNIEnv *, jobject) {
    return g_engine.get_model_size_bytes();
}

JNIEXPORT jlong JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeGetKvCacheBytes(JNIEnv *, jobject) {
    return g_engine.get_kv_cache_bytes();
}

JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeGetModelInfo(JNIEnv *env, jobject) {
    if (!g_engine.is_loaded()) {
        return env->NewStringUTF("{}");
    }
    char buf[512];
    const int eng_ctx = static_cast<int>(g_engine.n_ctx.load());
    snprintf(buf, sizeof(buf),
             "{\"n_params\":%lld,\"n_ctx\":%d,\"n_embd\":%d,\"n_layer\":%d,\"n_vocab\":%d}",
             (long long)llama_model_n_params(g_engine.model),
             eng_ctx,
             llama_model_n_embd(g_engine.model),
             llama_model_n_layer(g_engine.model),
             llama_vocab_n_tokens(g_engine.vocab));
    return env->NewStringUTF(buf);
}

// ============================================================================
// [M1 D2 2026-12-28] D2 accuracy-gate instrumentation.
//
// M1_prereg D2 gate judges the production KV recipe against an f16-KV reference
// on: (1) per-layer min cos >= 0.98, (2) top-6 token agreement on >= 3 golden
// prompts, (3) reference independence (host/HF side). These two native methods
// produce the device-side half of (1) and (2).
//
// nativeDumpKvCache(outDir, seqId):
//   Reads every valid cell of one sequence straight out of the KV storage
//   tensors (ggml_backend_tensor_get works on the HTP and host buffers alike),
//   dequantizes each K/V row to f32 (Q4_0/Q8_0/F16 — the only types the KV
//   switch can produce) and writes
//     <outDir>/kv_<base|swa|plain|attn>_k.bin / _v.bin   f32, cell-major rows
//     <outDir>/meta.json                                 layout + positions + cells
//   The host aligns cells across the recipe/reference arms by position and
//   computes per-layer cos. D2 comparison commands run maxTokens=1 + temp=0,
//   so both arms' KV = prompt cells + the first generated cell.
//
//   Memory-type dispatch (both M1 models covered):
//     spark2_5 (swa_type=STANDARD + mixed sliding_window_pattern) ->
//       llama_kv_cache_iswa: base cache (non-SWA layers) + window cache (SWA
//       layers) [llama-model.cpp create_memory default case].
//     qwen3.5-4b (hybrid: GDN recurrent + attention layers) ->
//       llama_memory_hybrid{_iswa}::get_mem_attn(); the recurrent-layer state
//       is NOT KV and is not dumped (meta.json says so).
//     plain non-SWA models -> llama_kv_cache.
//
// nativeTopKFromPrompt(prompt, topK):
//   Standalone prefill pass (full KV clear + chunked re-decode) returning the
//   top-k of the logits at the last prompt position — the first-token
//   distribution the product would sample from. Raw tokenization (no chat
//   template): the reference side tokenizes the same golden text with the same
//   GGUF vocab, keeping the comparison symmetric. This CLEARS the KV — the
//   caller must restore a clean state (resetContext) afterwards.
// ============================================================================

// Dequantize one KV row (n elements of the tensor's storage type) into out[n].
// The app's KV switch produces exactly Q4_0 / Q8_0 / F16 (see the KV cache
// type switch in load()); anything else means an unexpected type -> report it.
static bool kv_row_dequant(const ggml_tensor * t, const void * raw, int64_t n, float * out) {
    switch (t->type) {
        case GGML_TYPE_F16:
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw, out, n);
            return true;
        case GGML_TYPE_Q8_0:
            if (n % QK8_0 != 0) return false;
            dequantize_row_q8_0((const block_q8_0 *) raw, out, n);
            return true;
        case GGML_TYPE_Q4_0:
            if (n % QK4_0 != 0) return false;
            dequantize_row_q4_0((const block_q4_0 *) raw, out, n);
            return true;
        default:
            return false;
    }
}

JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeDumpKvCache(
    JNIEnv *env, jobject,
    jstring joutDir,
    jint jseq
) {
    if (!g_engine.is_loaded() || g_engine.context == nullptr) {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"no_model_loaded\"}");
    }
    const std::string out_dir = jstring_to_std(env, joutDir);
    if (out_dir.empty()) {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"empty_out_dir\"}");
    }
    const llama_seq_id seq = (llama_seq_id) jseq;

    llama_memory_t mem = llama_get_memory(g_engine.context);
    if (mem == nullptr) {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"no_memory_module\"}");
    }

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        return utf8_to_jstring(env,
            ("{\"ok\":false,\"error\":\"mkdir_failed:" + ec.message() + "\"}").c_str());
    }

    const int64_t t0 = ggml_time_ms();
    std::string caches_json;      // meta.json "caches" array contents
    std::string files_json;       // meta.json "files" array contents
    std::string type_k_name, type_v_name;
    std::string note;             // coverage note (hybrid archs)
    std::string error;
    long long n_cells_total = 0;

    // Dump one sub-cache (base / swa / plain / attn) into kv_<name>_{k,v}.bin
    // and append its per-layer meta entries. On failure `error` is set.
    auto dump_one_cache = [&](llama_kv_cache * kv, const char * name) -> bool {
        const std::vector<uint32_t> layer_ids = kv->get_layer_ids();
        const llama_kv_cells & cells = kv->get_cells(seq);
        const auto & pos_cells = cells.seq_pos_get(seq);   // (pos, cell), position order

        const std::string k_path = out_dir + "/kv_" + std::string(name) + "_k.bin";
        const std::string v_path = out_dir + "/kv_" + std::string(name) + "_v.bin";
        std::ofstream fk(k_path, std::ios::binary | std::ios::trunc);
        std::ofstream fv(v_path, std::ios::binary | std::ios::trunc);
        if (!fk || !fv) { error = std::string("open_failed:") + name; return false; }

        std::vector<char> raw_k, raw_v;
        std::vector<float> row;
        size_t k_off = 0, v_off = 0;   // float offsets within this cache's blobs
        std::string layers_json;

        // [tongyi F3 2026-12-24] V storage layout: with v_trans=true (non-FA layout) the
        // storage holds V[pos][embd] at linear index pos + embd*kv_size (cpy_v writes
        // per-head-element rows; llama-kv-cache.cpp set_input_v_idxs v_trans branch), so a
        // position row must be read with stride kv_size, NOT as a contiguous nb[1] row.
        // Reading it blindly (the pre-F3 behaviour) yielded a COLUMN (fixed embd=cell across
        // positions) - silently wrong for the hybrid f16 arm, which runs v_trans=true because
        // the jni forces flash_attn off for hybrid archs. K storage is always row-major.
        const bool v_trans_layout = kv->is_v_trans();

        for (const uint32_t il : layer_ids) {
            ggml_tensor * kt = kv->get_k_storage((int32_t) il);
            ggml_tensor * vt = kv->get_v_storage((int32_t) il);
            if (kt == nullptr) { error = "null_k_storage"; return false; }
            if (type_k_name.empty()) {
                type_k_name = ggml_type_name(kt->type);
                type_v_name = (vt != nullptr) ? ggml_type_name(vt->type) : std::string("none");
            }
            const int64_t row_k = kt->ne[0];
            const int64_t row_v = (vt != nullptr) ? vt->ne[0] : 0;
            const size_t bytes_k = ggml_row_size(kt->type, row_k);
            const size_t bytes_v = (vt != nullptr) ? ggml_row_size(vt->type, row_v) : 0;

            raw_k.assign(bytes_k, 0);
            if (vt != nullptr) raw_v.assign(bytes_v, 0);
            row.assign((size_t) std::max(row_k, row_v), 0.0f);

            std::string pos_json, cell_json;
            long long n_cells = 0;
            for (const auto & pc : pos_cells) {
                const uint32_t cell = pc.second;
                ggml_backend_tensor_get(kt, raw_k.data(), (size_t) cell * kt->nb[1], bytes_k);
                if (!kv_row_dequant(kt, raw_k.data(), row_k, row.data())) {
                    error = std::string("unsupported_k_type_l") + std::to_string(il) + ":" + ggml_type_name(kt->type);
                    return false;
                }
                fk.write((const char *) row.data(), (std::streamsize) (row_k * sizeof(float)));
                if (vt != nullptr) {
                    if (v_trans_layout) {
                        // strided read: V[cell][m] = storage linear element (cell + m*kv_size)
                        const size_t tsz     = ggml_type_size(vt->type);
                        const int64_t kv_size = vt->ne[1];
                        for (int64_t m = 0; m < row_v; ++m) {
                            ggml_backend_tensor_get(vt, raw_v.data() + (size_t) m * tsz,
                                    ((size_t) cell + (size_t) m * (size_t) kv_size) * tsz, tsz);
                        }
                    } else {
                        ggml_backend_tensor_get(vt, raw_v.data(), (size_t) cell * vt->nb[1], bytes_v);
                    }
                    if (!kv_row_dequant(vt, raw_v.data(), row_v, row.data())) {
                        error = std::string("unsupported_v_type_l") + std::to_string(il) + ":" + ggml_type_name(vt->type);
                        return false;
                    }
                    fv.write((const char *) row.data(), (std::streamsize) (row_v * sizeof(float)));
                }
                if (!pos_json.empty()) { pos_json += ","; cell_json += ","; }
                pos_json += std::to_string((long long) pc.first);
                cell_json += std::to_string(cell);
                ++n_cells;
            }

            layers_json += layers_json.empty() ? "" : ",";
            layers_json += "{\"il\":" + std::to_string(il) +
                           ",\"row_len_k\":" + std::to_string((long long) row_k) +
                           ",\"row_len_v\":" + std::to_string((long long) row_v) +
                           ",\"n_cells\":" + std::to_string(n_cells) +
                           ",\"k_off\":" + std::to_string((long long) k_off) +
                           ",\"v_off\":" + std::to_string((long long) v_off) +
                           ",\"positions\":[" + pos_json + "],\"cells\":[" + cell_json + "]}";

            k_off += (size_t) n_cells * (size_t) row_k;
            v_off += (size_t) n_cells * (size_t) row_v;
            n_cells_total += n_cells;
        }

        fk.close();
        fv.close();

        files_json += files_json.empty() ? "" : ",";
        files_json += "\"kv_" + std::string(name) + "_k.bin\",\"kv_" + std::string(name) + "_v.bin\"";
        caches_json += caches_json.empty() ? "" : ",";
        caches_json += "{\"name\":\"" + std::string(name) + "\",\"file_k\":\"kv_" + std::string(name) +
                       "_k.bin\",\"file_v\":\"kv_" + std::string(name) + "_v.bin\",\"layers\":[" + layers_json + "]}";
        return true;
    };

    // ISWA pair (base = non-SWA layers, swa = window layers): spark2_5 direct,
    // or the attention KV inside a hybrid-iswa wrapper (qwen3.5-4b).
    auto dump_iswa_pair = [&](llama_kv_cache_iswa * kv_iswa) {
        if (llama_kv_cache * base = kv_iswa->get_base()) {
            dump_one_cache(base, "base");
        }
        if (error.empty()) {
            if (llama_kv_cache * swa = kv_iswa->get_swa()) {
                dump_one_cache(swa, "swa");
            }
        }
    };

    if (llama_kv_cache_iswa * kv_iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        dump_iswa_pair(kv_iswa);
    } else if (llama_memory_hybrid_iswa * hyb = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        note = "hybrid arch: recurrent-layer state (GDN) is not KV and is not dumped";
        if (llama_kv_cache_iswa * attn = hyb->get_mem_attn()) {
            dump_iswa_pair(attn);
        } else {
            error = "hybrid_iswa_no_mem_attn";
        }
    } else if (llama_kv_cache * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        dump_one_cache(kv, "plain");
    } else if (llama_memory_hybrid * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        note = "hybrid arch: recurrent-layer state (GDN) is not KV and is not dumped";
        if (llama_kv_cache * attn = hyb->get_mem_attn()) {
            dump_one_cache(attn, "attn");
        } else {
            error = "hybrid_no_mem_attn";
        }
    } else {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"unsupported_memory_type\"}");
    }

    if (!error.empty()) {
        return utf8_to_jstring(env, ("{\"ok\":false,\"error\":\"" + error + "\"}").c_str());
    }

    // meta.json — single ctx_params -> all sub-caches share type_k/type_v;
    // the names above were captured from the first dumped layer.
    const int64_t t_dump = ggml_time_ms() - t0;
    std::string meta = "{";
    meta += "\"ok\":true,\"seq\":" + std::to_string((int) seq) + ",";
    meta += "\"kv_type_k\":\"" + type_k_name + "\",\"kv_type_v\":\"" + type_v_name + "\",";
    meta += "\"n_ctx\":" + std::to_string((int) g_engine.n_ctx.load()) + ",";
    if (!note.empty()) {
        meta += "\"note\":\"" + note + "\",";
    }
    meta += "\"layout\":\"f32 rows; per cache: layers in get_layer_ids order, cells in position order, row_len floats per cell; k_off/v_off are float offsets into the .bin files\",";
    meta += "\"caches\":[" + caches_json + "],";
    meta += "\"files\":[" + files_json + "],";
    meta += "\"n_cells_total\":" + std::to_string(n_cells_total) + ",";
    meta += "\"t_dump_ms\":" + std::to_string((long long) t_dump);
    meta += "}";

    std::ofstream fm(out_dir + "/meta.json", std::ios::trunc);
    if (fm) { fm << meta; fm.close(); }

    LOGI("[kv-dump] seq=%d n_cells_total=%lld t=%lldms -> %s",
         (int) seq, n_cells_total, (long long) t_dump, out_dir.c_str());

    std::string ret = "{\"ok\":true,\"dir\":\"" + out_dir + "\",\"n_cells_total\":" +
                      std::to_string(n_cells_total) + ",\"files\":[" + files_json + "]}";
    return utf8_to_jstring(env, ret.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_dgxspark_tongyilite_InferenceEngine_nativeTopKFromPrompt(
    JNIEnv *env, jobject,
    jstring jprompt,
    jint jtopk
) {
    if (!g_engine.is_loaded() || g_engine.context == nullptr) {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"no_model_loaded\"}");
    }
    const int topk = (jtopk > 0) ? (int) jtopk : 6;
    const std::string prompt = jstring_to_std(env, jprompt);
    if (prompt.empty()) {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"empty_prompt\"}");
    }

    // Raw tokenization, add_bos like the completion path. No chat template:
    // the reference side feeds the same tokens, so top-k comparison is
    // symmetric (see the header comment above).
    std::vector<llama_token> tokens = g_engine.tokenize(prompt.c_str(), true);
    if (tokens.empty()) {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"tokenize_failed\"}");
    }

    const int64_t t0 = ggml_time_ms();

    // Full KV clear: this pass must see exactly the prompt's own cells.
    llama_memory_seq_rm(llama_get_memory(g_engine.context), 0, 0,
                        (llama_pos) llama_n_ctx(g_engine.context));

    const int32_t n_batch = llama_n_batch(g_engine.context);
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::string error;
    const int32_t n_prompt = (int32_t) tokens.size();
    for (int32_t i = 0; i < n_prompt; ) {
        const int32_t chunk = std::min(n_batch, n_prompt - i);
        batch.n_tokens = chunk;
        for (int32_t j = 0; j < chunk; ++j) {
            batch.token[j]     = tokens[i + j];
            batch.pos[j]       = i + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = (i + j == n_prompt - 1) ? 1 : 0;
        }
        const int32_t ret = safe_decode(g_engine.context, batch);
        if (ret != 0) {
            error = "decode_failed_rc" + std::to_string(ret) + "_at_tok" + std::to_string(i);
            break;
        }
        i += chunk;
    }
    llama_batch_free(batch);

    if (!error.empty()) {
        return utf8_to_jstring(env, ("{\"ok\":false,\"error\":\"" + error + "\"}").c_str());
    }

    const float * logits = llama_get_logits_ith(g_engine.context, -1);
    if (logits == nullptr) {
        return utf8_to_jstring(env, "{\"ok\":false,\"error\":\"no_logits\"}");
    }

    // Greedy ranking by logit value (no sampling): partial sort of the top-k.
    const int n_vocab = llama_vocab_n_tokens(g_engine.vocab);
    std::vector<int> idx(n_vocab);
    for (int t = 0; t < n_vocab; ++t) idx[t] = t;
    const int k = std::min(topk, n_vocab);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });

    std::string out = "{\"ok\":true,\"n_prompt\":" + std::to_string(n_prompt) + ",\"topk\":[";
    for (int t = 0; t < k; ++t) {
        if (t) out += ",";
        out += "{\"id\":" + std::to_string(idx[t]) +
               ",\"logit\":" + std::to_string(logits[idx[t]]) + "}";
    }
    const int64_t t_prefill = ggml_time_ms() - t0;
    out += "],\"t_prefill_ms\":" + std::to_string((long long) t_prefill) + "}";

    LOGI("[kv-dump] topKFromPrompt: n_prompt=%d topk=%d t=%lldms",
         n_prompt, k, (long long) t_prefill);
    return utf8_to_jstring(env, out.c_str());
}

} // extern "C"
