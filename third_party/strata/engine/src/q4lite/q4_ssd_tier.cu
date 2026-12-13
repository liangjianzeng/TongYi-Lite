// src/q4lite/q4_ssd_tier.cu - see q4_ssd_tier.hpp.
// The SSD tier of the non-elastic expert load: the coldest experts stay in the model file and are read into a pinned ring when a MoE layer selects them.
// Mirrors the elastic tier's stage() (q4_elastic.cu) and ring setup, but with NO virtual memory / card-prefix machinery, so it runs on Android/OpenCL.
#include "q4_ssd_tier.hpp"

#include "strata/platform/direct_file.hpp"

#ifdef STRATA_BACKEND_OPENCL
#include "strata_cl_dispatch.hpp"   // ring cl_reg_host_buf → cl_mem; opencl builds only
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace strata::q4lite {

namespace {
std::string cu_msg(cudaError_t e, const char* what) { return std::string(what) + ": " + cudaGetErrorString(e); }
}  // namespace

struct SsdTier::Impl {
    GpuModel* m = nullptr;
    const uint8_t** d_tab = nullptr;           // device slab table (model.d_slab_ptrs); an SSD expert's entry is repointed at its ring slot
    const uint8_t** h_tab = nullptr;           // its pinned host mirror
    std::vector<uint8_t> is_ssd;               // [k = il * n_exp + eid]: 1 = this expert stays in the model file
    size_t n = 0;
    int n_ssd = 0, n_exp = 0;
    std::vector<uint64_t> file_off;            // [k]: offset of the slab inside Section 4
    uint64_t file_base = 0;                    // Section 4's offset in the file
    platform::DirectFile df;
    uint32_t align = 4096;
    uint8_t* ring = nullptr;                   // pinned ring: slots * stride bytes, slot s at ring + s * stride
    size_t stride = 0;
    int slots = 0, hand = 0;
    std::vector<int32_t> slot_owner, slot_of;  // slot_owner[slot] = the expert key in it or -1; slot_of[key] = its slot or -1
    std::vector<uint64_t> slot_stamp;          // slot_stamp[slot] = the tick it was last filled (one layer may not fill one slot twice)
    uint64_t tick = 0;
    int* ridx_host = nullptr;                  // pinned routing read-back
    size_t ridx_cap = 0;
    uint64_t st_reads = 0, st_bytes = 0, st_hits = 0, st_calls = 0;
    double st_wait_s = 0;
    bool quiet = false;
};

SsdTier::SsdTier() : p_(new Impl()) {}

SsdTier::~SsdTier() { release(); }

void SsdTier::release() {
    if (!p_) return;
    Impl& I = *p_;
    if (I.ring) { cudaFreeHost(I.ring); I.ring = nullptr; }
    if (I.h_tab) { cudaFreeHost(reinterpret_cast<void*>(I.h_tab)); I.h_tab = nullptr; }
    if (I.ridx_host) { cudaFreeHost(I.ridx_host); I.ridx_host = nullptr; I.ridx_cap = 0; }
    // the DirectFile closes in its own destructor
}

bool SsdTier::setup(GpuModel& model, const std::vector<uint64_t>& file_off, const std::vector<uint8_t>& is_ssd, int n_exp, uint64_t sec4_base,
                    const SsdTierOptions& opt, std::string& err) {
    Impl& I = *p_;
    I.m = &model;
    I.file_off = file_off;
    I.is_ssd = is_ssd;
    I.n = is_ssd.size();
    I.n_exp = n_exp;
    I.file_base = sec4_base;
    I.quiet = opt.quiet;
    I.n_ssd = 0;
    uint64_t max_body = 0;
    for (size_t k = 0; k < I.n; ++k) {
        if (is_ssd[k]) {
            ++I.n_ssd;
            const uint64_t b = static_cast<uint64_t>(model.experts[k].body_bytes);
            if (b > max_body) max_body = b;
        }
    }
    if (I.n_ssd == 0) return true;   // everything fitted the RAM budget: no tier to run
    // open the drive first: its sector size decides the ring stride and the alignment of the ring and of every read
    if (!I.df.open(opt.path, err)) { err = "the SSD tier cannot open " + opt.path + ": " + err; return false; }
    I.align = std::max<uint32_t>(4096, I.df.sector_alignment());
    I.stride = static_cast<size_t>((max_body + I.align - 1) / I.align) * I.align;   // one slot holds the largest cold slab, a whole number of sectors
    I.slots = std::max<int>(n_exp, opt.ring_slots > 0 ? opt.ring_slots : 512);      // a layer selects at most n_exp distinct experts; more slots keep earlier tokens' experts
    if (I.stride % I.align != 0) { err = "the ring stride is not a multiple of the drive's sector size"; return false; }
    cudaError_t e = cudaMallocHost(reinterpret_cast<void**>(&I.ring), I.stride * static_cast<size_t>(I.slots));
    if (e != cudaSuccess) { err = cu_msg(e, "cudaMallocHost (SSD ring)"); return false; }
    if (reinterpret_cast<uintptr_t>(I.ring) % I.align != 0) { err = "the pinned ring is not sector aligned"; return false; }
#ifdef STRATA_BACKEND_OPENCL
    // ring registration for the OpenCL MoE triad (scout-pairtab §5): the ring is the third arena (arena=2).
    // Registered host pointer → cl_mem so the .cl kernels' ring arg resolves; stage() fills slab_off = slot*stride.
    ::strata::q4lite::clrt::cl_reg_host_buf(I.ring, I.stride * static_cast<size_t>(I.slots));
    ::strata::q4lite::clrt::g_moe_ring = I.ring;   // the triad .cl kernels read ring by pointer (scout-pairtab §5)
#endif
    void* hp = nullptr;
    e = cudaMallocHost(&hp, I.n * sizeof(void*));
    if (e != cudaSuccess) { err = cu_msg(e, "cudaMallocHost (SSD slab mirror)"); return false; }
    I.h_tab = static_cast<const uint8_t**>(hp);
    std::memset(I.h_tab, 0, I.n * sizeof(void*));
    // d_slab_ptrs is const uint8_t* const*; stage() writes table entries through d_tab, so the inner const must go: hop via void* then const_cast
    I.d_tab = reinterpret_cast<const uint8_t**>(const_cast<void*>(static_cast<const void*>(model.d_slab_ptrs)));
    I.slot_owner.assign(static_cast<size_t>(I.slots), -1);
    I.slot_of.assign(I.n, -1);
    I.slot_stamp.assign(static_cast<size_t>(I.slots), 0);
    I.hand = 0;
    I.tick = 0;
    if (!I.quiet)
        std::printf("q4lite ssd tier: %d of %zu experts stay in the model file; a pinned ring of %d slots x %zu KiB (%.1f MiB) serves them\n",
                    I.n_ssd, I.n, I.slots, I.stride >> 10, static_cast<double>(I.stride) * static_cast<double>(I.slots) / (1024.0 * 1024.0));
    return true;
}

bool SsdTier::stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) {
    Impl& I = *p_;
    if (I.n_ssd == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (static_cast<size_t>(n_pairs) > I.ridx_cap) {
        if (I.ridx_host) cudaFreeHost(I.ridx_host);
        I.ridx_cap = static_cast<size_t>(std::max(n_pairs, 4096));
        if (cudaMallocHost(reinterpret_cast<void**>(&I.ridx_host), I.ridx_cap * sizeof(int)) != cudaSuccess) { I.ridx_host = nullptr; I.ridx_cap = 0; err = "pinned routing buffer"; return false; }
    }
    cudaError_t e = cudaMemcpyAsync(I.ridx_host, d_ridx, static_cast<size_t>(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) { err = cu_msg(e, "SSD tier: routing read-back"); return false; }
    const int E = I.n_exp;
    ++I.tick;
    ++I.st_calls;
    std::vector<uint8_t> seen(static_cast<size_t>(E), 0);
    std::vector<uint32_t> miss;
    for (int i = 0; i < n_pairs; ++i) {
        const int ex = I.ridx_host[i];
        if (ex < 0 || ex >= E || seen[static_cast<size_t>(ex)]) continue;
        seen[static_cast<size_t>(ex)] = 1;
        const uint32_t k = static_cast<uint32_t>(il) * static_cast<uint32_t>(E) + static_cast<uint32_t>(ex);
        if (!I.is_ssd[k]) continue;
        if (I.slot_of[k] >= 0) { I.slot_stamp[static_cast<size_t>(I.slot_of[k])] = I.tick; ++I.st_hits; }
        else miss.push_back(k);
    }
    if (miss.empty()) return true;
    std::vector<uint32_t> changed;
    for (uint32_t k : miss) {
        int slot = -1;
        for (int t = 0; t < I.slots; ++t) {
            const int c = (I.hand + t) % I.slots;
            if (I.slot_stamp[static_cast<size_t>(c)] != I.tick) { slot = c; break; }
        }
        if (slot < 0) { err = "SSD tier: more experts selected by one layer than ring slots"; return false; }
        I.hand = (slot + 1) % I.slots;
        const int32_t old = I.slot_owner[static_cast<size_t>(slot)];
        if (old >= 0) { I.slot_of[static_cast<size_t>(old)] = -1; I.h_tab[static_cast<size_t>(old)] = nullptr; changed.push_back(static_cast<uint32_t>(old)); if (I.m && static_cast<size_t>(old) < I.m->slab_arena.size()) I.m->slab_arena[static_cast<size_t>(old)] = 0xFF; }   // pair-slab: evicted owner back to null until the next stage-in
        I.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(k);
        I.slot_of[static_cast<size_t>(k)] = slot;
        I.slot_stamp[static_cast<size_t>(slot)] = I.tick;
        uint8_t* dst = I.ring + static_cast<size_t>(slot) * I.stride;
        I.h_tab[static_cast<size_t>(k)] = dst;
        if (I.m && static_cast<size_t>(k) < I.m->slab_arena.size()) { I.m->slab_arena[static_cast<size_t>(k)] = 2; I.m->slab_off[static_cast<size_t>(k)] = static_cast<uint64_t>(slot) * static_cast<uint64_t>(I.stride); }   // pair-slab: arena=2 (ring), offset = slot*stride
        changed.push_back(k);
        const uint64_t len = (static_cast<uint64_t>(I.m->experts[k].body_bytes) + I.align - 1) / I.align * I.align;
        std::string serr;
        if (!I.df.submit(I.file_base + I.file_off[k], dst, static_cast<uint32_t>(len), static_cast<uint64_t>(slot), serr)) { err = "SSD tier: " + serr; return false; }
        ++I.st_reads;
        I.st_bytes += len;
    }
    // every read of the layer is in flight at once; wait for all of them before the slab table points at the ring
    size_t done = 0;
    std::vector<platform::Completion> comp(64);
    while (done < miss.size()) {
        const int r = I.df.wait(comp.data(), static_cast<int>(comp.size()), 20000);
        if (r <= 0) { err = "SSD tier: a read did not complete within 20 s"; return false; }
        for (int i = 0; i < r; ++i) {
            if (comp[static_cast<size_t>(i)].tag == platform::DirectFile::WAKE_TAG) continue;
            const int slot = static_cast<int>(comp[static_cast<size_t>(i)].tag);
            const int32_t owner = I.slot_owner[static_cast<size_t>(slot)];
            if (!comp[static_cast<size_t>(i)].ok || owner < 0 || comp[static_cast<size_t>(i)].bytes < static_cast<uint32_t>(I.m->experts[static_cast<size_t>(owner)].body_bytes)) { err = "SSD tier: a read of an expert failed or was short"; return false; }
            ++done;
        }
    }
    for (uint32_t k : changed) {
        if (I.m && k < I.m->rdna23_host_slabs.size()) I.m->rdna23_host_slabs[k] = I.h_tab[k];
        e = cudaMemcpyAsync(I.d_tab + k, I.h_tab + k, sizeof(void*), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) { err = cu_msg(e, "SSD tier: table update"); return false; }
    }
    I.st_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SsdTier::has_ssd() const { return p_ != nullptr && p_->n_ssd > 0; }

uint64_t SsdTier::pinned_bytes() const {
    if (!p_) return 0;
    const Impl& I = *p_;
    return I.stride * static_cast<size_t>(I.slots) + I.n * sizeof(void*);
}

std::string SsdTier::report() const {
    if (!p_ || p_->n_ssd == 0) return "ssd tier: none";
    const Impl& I = *p_;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "ssd tier: %d experts on the drive, ring %d slots x %zu KiB (%.1f MiB pinned), %llu hits / %llu reads / %.1f MiB read, %.2f s waiting on reads",
                  I.n_ssd, I.slots, I.stride >> 10, static_cast<double>(pinned_bytes()) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(I.st_hits), static_cast<unsigned long long>(I.st_reads),
                  static_cast<double>(I.st_bytes) / (1024.0 * 1024.0), I.st_wait_s);
    return buf;
}

}  // namespace strata::q4lite