// src/q4lite/q4_ssd_tier.hpp - the SSD tier of the NON-elastic Qwen4 .strata host (lane Q4-SSD, the Android/OpenCL port).
//
// GpuModel::load_experts (q4_tier.cu) packs the routed experts (Section 4) hottest-first into a RAM pool.  On a phone the pool does not fit (a 10.7 GiB expert set against ~7 GiB of
// MemAvailable) and loading all of it thrashes ZRAM.  This tier keeps the coldest experts in the model file instead: when a MoE layer routes into one, stage() reads that slab from the
// drive into a pinned ring and repoints the slab table at it - the same contract the elastic tier fulfils (ExpertStager, q4_model.hpp), so the engine, the KEXP kernels and the graph-off
// rule are untouched.  Unlike q4_elastic.cu it uses NO virtual memory / card-prefix machinery (vmm is unavailable on Android/OpenCL): a pinned ring, slot bookkeeping and pread, nothing else.
// Default-off: nothing changes unless load_experts builds one (plan.ssd) and sets GpuModel::stager.
#pragma once

#include "q4_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

struct SsdTierOptions {
    std::string path;                // the model file the cold experts are read from (the .strata being loaded)
    int ring_slots = 512;            // slots of the pinned ring (0 -> 512); one slot holds one expert slab (up to ~1.7 MB)
    bool quiet = false;
};

// Reads the experts that stayed on the drive into a pinned ring, one MoE layer at a time (ExpertStager).  vmm-free: ring + slot bookkeeping + pread only.
class SsdTier : public ExpertStager {
public:
    SsdTier();
    ~SsdTier() override;
    SsdTier(const SsdTier&) = delete;
    SsdTier& operator=(const SsdTier&) = delete;

    // `model` must already carry its expert tables (load_experts has set d_slab_ptrs, rdna23_host_slabs and experts[].body_bytes).  file_off[k] is expert k's offset inside Section 4, is_ssd[k]
    // marks the experts that stay on the drive, n_exp is experts per layer, sec4_base is Section 4's offset in the file.  On success the caller sets model.stager = this; the ring is pinned now,
    // the reads happen in stage().  Returns false + err without touching the model.
    bool setup(GpuModel& model, const std::vector<uint64_t>& file_off, const std::vector<uint8_t>& is_ssd, int n_exp, uint64_t sec4_base,
               const SsdTierOptions& opt, std::string& err);
    void release();

    // ExpertStager: the experts of layer il selected by d_ridx that live on the drive are read into the pinned ring and the slab table points at them (synchronises s)
    bool stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) override;
    bool has_ssd() const;
    std::string report() const;             // ring depth, pinned bytes, hits/reads/bytes so far
    uint64_t pinned_bytes() const;          // pinned RAM the ring holds (for the memory budget)

private:
    struct Impl;
    Impl* p_ = nullptr;
};

}  // namespace strata::q4lite