// MiniCPM5-15B-A2.5B (minicpm5_moe) — ported from upstream llama.cpp
// src/models/minicpm5-moe.cpp (b12951-era impl), adapted to the vendored fork:
//   * graph ctor takes (model, params) like grovemoe (llm_graph_context has no
//     `model` member in this tree);
//   * build_attn/build_ffn calls use the fork's wider signatures;
//   * routed experts support the split-MoE slot runtime (in-place full-gguf
//     preadv or packed bins) via the qwen35moe/lfm2moe scheme — three families
//     (gate/up/down), grouped per (family x bytes_per_expert), decode windows.
#include "models.h"

#include "ggml-backend.h"
#include "ggml-opencl.h"   // ggml_backend_opencl_svm_buft (GPU slot bank)
#include "llama-moe-slot.h"
#include "llama-moe-experts.h"

#include <algorithm>
#include <cstdlib>

void llama_model_minicpm5_moe::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_embd_head_k_full != hparams.n_embd_head_v_full) {
        throw std::runtime_error("MiniCPM5 MoE requires equal key and value head sizes");
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);

    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_minicpm5_moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    // ---- split-moe: routed experts as slot tensors (same scheme as lfm2moe /
    // qwen35moe; in-place full-gguf mode synthesizes entries from the gguf
    // tensor table itself, packed mode from the experts manifest) -------------
    const bool moe_slot = moe_slot_bank_enabled();
    ggml_backend_buffer_type_t moe_slot_buft = nullptr;
    if (moe_slot) {
        // LLAMA_MOE_BANK_GPU=1: slot bank in OpenCL FGSVM memory (GPU-addressable,
        // still CPU-writable for preadv). Fall back to CPU on any miss.
        static const bool bank_gpu = [] {
            const char * e = getenv("LLAMA_MOE_BANK_GPU");
            return e && e[0] == '1';
        }();
        if (bank_gpu) {
            // fix(review#3, 问题3): 改调统一入口 llama_moe_slot_bank_buft —— 旧代码
            // ggml_backend_dev_by_type(GPU) 只试第一台 GPU，多 GPU/混注册表机器上第一台无
            // FGSVM 时误降 CPU bank；helper 还会遍历其余全部 GPU 型设备，CPU 兜底时自带
            // LLAMA_LOG_WARN（见 llama-moe-slot.cpp）。env 名与「CPU 兜底」语义不变。
            bool bank_on_gpu = false;
            moe_slot_buft = llama_moe_slot_bank_buft(&bank_on_gpu);
            if (bank_on_gpu) {
                LLAMA_LOG_INFO("%s: split-moe slot bank on GPU FGSVM (LLAMA_MOE_BANK_GPU=1)\n", __func__);
            }
        }
        if (!moe_slot_buft) {
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            GGML_ASSERT(cpu_dev && "split-moe requires a CPU device");
            moe_slot_buft = ggml_backend_dev_buffer_type(cpu_dev);
        }
    }

    // ---- split-moe grouping + decode windows --------------------------------
    // One physical base per group (family x quant); members become views:
    //   base ne[2] = prefill capacity + sum(per-layer decode widths)
    //     |- prefill view (shared in-group): offset 0, ne[2] = prefill capacity
    //     |- decode view (per layer):        offset after prefill + prev widths
    const int64_t dec_c = moe_slot ? moe_decode_window() : 0;
    const int64_t k_pf  = moe_slot ? moe_prefetch_slots() : 0;
    const int64_t moe_base = (int64_t) hparams.n_layer_dense_lead;
    const std::vector<int32_t> layer_c = moe_slot ? moe_layer_windows() : std::vector<int32_t>();
    const bool dec_enabled = dec_c > 0 && !layer_c.empty();
    auto width_of = [&](int il) -> int64_t {
        const int64_t mi = (int64_t) il - moe_base;
        if (!dec_enabled || mi < 0 || mi >= (int64_t) layer_c.size()) {
            return 0;
        }
        return (int64_t) layer_c[(size_t) mi] + k_pf;
    };
    const int64_t prefill_cap = moe_slot ? moe_slot_bank_size() : 0;

    // [layer-isolated 2026-12-07] 每层独占槽切片：shared base 只作分配容器，
    // 每层视图落在自己的 [j*prefill_cap, (j+1)*prefill_cap) 段内；跨层覆盖消失，
    // 运行时缓存得以跨 token 存活（LLAMA_MOE_LAYER_ISOLATED=1）。
    // 与 decode 窗口互斥（dec 窗口偏移假设共享布局）。
    const bool iso = moe_slot && !dec_enabled && [] {
        const char * e = std::getenv("LLAMA_MOE_LAYER_ISOLATED");
        return e && *e && *e != '0';
    }();

    const llm_tensor fam_ids[3] = {
        LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_UP_EXPS, LLM_TENSOR_FFN_DOWN_EXPS,
    };
    // family -> (bytes_per_expert -> layer indices, ascending)
    std::map<size_t, std::vector<int>> moe_groups[3];
    if (moe_slot) {
        for (int il = 0; il < n_layer; ++il) {
            for (int fi = 0; fi < 3; ++fi) {
                const auto * e = moe_experts_entry(tn(fam_ids[fi], "weight", il).str().c_str());
                if (e) {
                    moe_groups[fi][e->bytes_per_expert].push_back(il);
                }
            }
        }
    }
    // group leader (the layer that really allocates) -> allocated slot count.
    std::map<std::string, int64_t> group_slots;
    if (moe_slot) {
        for (int fi = 0; fi < 3; ++fi) {
            for (const auto & kv : moe_groups[fi]) {
                int64_t group_total = 0;
                for (int il : kv.second) {
                    group_total += width_of(il);
                }
                group_slots[tn(fam_ids[fi], "weight", kv.second.front()).str()] =
                    dec_enabled ? (prefill_cap + group_total)
                    : (iso ? (int64_t) kv.second.size() * prefill_cap : prefill_cap);
            }
        }
    }
    auto slots_for = [&](const std::string & name) -> int64_t {
        const auto it = group_slots.find(name);
        return it == group_slots.end() ? prefill_cap : it->second;
    };
    auto create_routed_exps = [&](llm_tensor fam, int il, const std::initializer_list<int64_t> & dims, int flags) -> ggml_tensor * {
        const std::string name = tn(fam, "weight", il).str();
        if (!moe_slot) {
            return create_tensor(tn(fam, "weight", il), dims, flags);
        }
        const auto * entry = moe_experts_entry(name.c_str());
        ggml_tensor * tensor = nullptr;
        if (entry) {
            // synthesize at n_expert width, then retarget to the group's slot
            // capacity (prefill_cap, or prefill_cap + per-layer decode windows)
            tensor = ml.create_tensor_expert_alloc(hparams, moe_slot_buft, name, dims, entry->type);
            if (ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) hparams.n_expert) {
                throw std::runtime_error(format(
                    "split-moe: expert tensor '%s' byte size mismatch: tensor=%zu experts=%zu (check dims ordering)",
                    name.c_str(), (size_t) ggml_nbytes(tensor),
                    entry->bytes_per_expert * (size_t) hparams.n_expert));
            }
            ml.virtualize_expert_tensor(tensor, hparams.n_expert, slots_for(name), entry->type, entry->bytes_per_expert);
        } else if (!(flags & TENSOR_NOT_REQUIRED)) {
            throw std::runtime_error(format(
                "split-moe: routed tensor '%s' in neither the gguf nor the experts manifest", name.c_str()));
        }
        return tensor;
    };

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == nullptr) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    const int64_t n_ff_exp   = hparams.n_ff_exp();
    const int64_t n_ff_shexp = n_ff_exp * std::max(1u, (uint32_t) hparams.n_expert_shared);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // attention pre-normalization
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        // attention projections (separate wq/wk/wv in the GGUF)
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        // sigmoid attention gate (applied to attn output before o_proj)
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), { n_embd, n_embd_head_k * n_head }, 0);

        // FFN pre-normalization
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);

        if ((uint32_t) i >= hparams.n_layer_dense_lead) {
            // MoE layers
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), { n_embd, n_expert }, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), { n_expert }, 0);
            // [P4 2026-12-07] LES 训练预测器（官方 LCO 件自带，标准件可选）：
            // 与 ffn_gate_inp 同形 [n_embd, n_expert]；只进预取路径不进计算图
            // 主路 -> 输出不变。TENSOR_NOT_REQUIRED：无预测器的件照常跑。
            layer.ffn_gate_inp_pred = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_PRED, "weight", i), { n_embd, n_expert }, TENSOR_NOT_REQUIRED);
            // [P3 2026-12-07] LCO 件自带的 _prev 是训练态张量，推理图不用：
            // 显式声明 SKIP（同 exaone4 MTP 惯例），让 done_getting_tensors 计数对齐。
            create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_PRED_PREV, "weight", i), { n_embd, n_expert }, TENSOR_NOT_REQUIRED | TENSOR_SKIP);

            // routed experts (slot tensors when split-moe is on)
            layer.ffn_gate_exps = create_routed_exps(LLM_TENSOR_FFN_GATE_EXPS, i, { n_embd, n_ff_exp, n_expert }, 0);
            layer.ffn_up_exps   = create_routed_exps(LLM_TENSOR_FFN_UP_EXPS,   i, { n_embd, n_ff_exp, n_expert }, 0);
            layer.ffn_down_exps = create_routed_exps(LLM_TENSOR_FFN_DOWN_EXPS, i, { n_ff_exp, n_embd, n_expert }, 0);

            // shared expert (dense, always resident)
            if (hparams.n_expert_shared > 0) {
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), { n_embd, n_ff_shexp }, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), { n_embd, n_ff_shexp }, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), { n_ff_shexp, n_embd }, 0);
            }
        } else {
            // dense lead layer(s)
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        }
    }

    // ---- split-moe grouping post-pass ---------------------------------------
    // Names matter: the runtime binds expert tensors by name, so prefill views
    // keep the original GGUF name; decode views get a `.dec` suffix that
    // moe_experts_entry() strips before lookup.
    if (moe_slot) {
        struct fam_t {
            ggml_tensor * llama_layer::* pf;
            ggml_tensor * llama_layer::* pf_dec;
        };
        const fam_t fams[3] = {
            { &llama_layer::ffn_gate_exps, &llama_layer::ffn_gate_exps_dec },
            { &llama_layer::ffn_up_exps,   &llama_layer::ffn_up_exps_dec   },
            { &llama_layer::ffn_down_exps, &llama_layer::ffn_down_exps_dec },
        };

        size_t resident = 0;
        int n_win = 0;
        int n_grp = 0;

        for (int fi = 0; fi < 3; ++fi) {
            for (const auto & kv : moe_groups[fi]) {
                const std::vector<int> & members = kv.second;
                if (members.empty()) {
                    continue;
                }
                const int first = members.front();
                ggml_tensor * base = layers[first].*fams[fi].pf;
                if (!base) {
                    continue;
                }
                const auto * e = moe_experts_entry(ggml_get_name(base));
                if (!e || e->bytes_per_expert == 0) {
                    throw std::runtime_error(format(
                        "MoE base '%s' has no usable experts entry", ggml_get_name(base)));
                }
                if (e->bytes_per_expert != kv.first) {
                    throw std::runtime_error(format(
                        "MoE group for '%s' has inconsistent expert bytes", ggml_get_name(base)));
                }
                resident += ggml_nbytes(base);
                n_grp++;

                // non-leader members become plain views of the base first —
                // otherwise they would each really allocate their slot memory.
                for (size_t j = 1; j < members.size(); ++j) {
                    ggml_tensor * t = layers[members[j]].*fams[fi].pf;
                    if (t) {
                        ml.alias_expert_slot_tensor(t, base);
                        if (iso) {
                            // 移到本层独占切片（字节偏移），不再与 leader 共享 [0, prefill_cap)
                            t->view_offs = (size_t) j * prefill_cap * (size_t) e->bytes_per_expert;
                        }
                    }
                }

                // the leader IS the base (ne[2] may exceed prefill capacity):
                // rename it `.base` and point the layer at a prefill window view.
                for (size_t j = 0; j < members.size(); ++j) {
                    auto & L = layers[members[j]];
                    if (j == 0) {
                        const std::string orig = ggml_get_name(base);
                        ggml_set_name(base, (orig + ".base").c_str());
                        L.*fams[fi].pf = ml.window_expert_slot_tensor(
                            ml.expert_ctx_for_buft(hparams, moe_slot_buft),
                            orig.c_str(), base, 0, prefill_cap, e->bytes_per_expert);
                    }
                    n_win++;
                    if (dec_enabled) {
                        // offset = after the prefill segment + widths of the
                        // preceding members (per-layer widths may differ).
                        int64_t off = prefill_cap;
                        for (size_t k2 = 0; k2 < j; ++k2) {
                            off += width_of(members[k2]);
                        }
                        const int64_t wj = width_of(members[j]);
                        if (wj > 0) {
                            const std::string n2 = format("%s.dec", ggml_get_name(L.*fams[fi].pf));
                            L.*fams[fi].pf_dec = ml.window_expert_slot_tensor(
                                ml.expert_ctx_for_buft(hparams, moe_slot_buft),
                                n2.c_str(), base, off, wj, e->bytes_per_expert);
                        }
                    }
                }
            }
        }

        LLAMA_LOG_INFO(
            "%s: MoE bank %d groups (family x quant), %.2f MiB resident; %d prefill windows%s\n",
            __func__, n_grp, resident / 1024.0 / 1024.0, n_win,
            dec_enabled ? format(", %d decode windows (c=%d, per-layer widths %s)",
                                 n_win, (int) dec_c,
                                 getenv("LLAMA_MOE_LAYER_WINDOWS") ? "on" : "off").c_str()
                        : " (no decode windows)");
    }
}

std::unique_ptr<llm_graph_context> llama_model_minicpm5_moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// [v1.1.1 适配 D2=a] fork 原 ctor 为 (const llama_model & model, const llm_graph_params & params)，
// 因 v0.9.0 时代 llm_graph_context 无 model 成员。v1.1.1 的 llm_graph_context 自带 model
// 成员（构造经 *params.model 初始化，见 llama-graph.cpp:1881），故对齐上游/clover 约定改为
// params-only；体内 model.tok_embd / model.layers[il] 等改为引用继承的 model 成员（同一模型，
// 行为不变）。split-MoE slot runtime（moe_slots/lookahead）逻辑原样保留。
llama_model_minicpm5_moe::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // attention pre-normalization (pre)
        cur = build_norm(inpL,
                model.layers[il].attn_norm, nullptr,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // compute gate from input
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Qcur, "Qcur_rope", il);

            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Kcur, "Kcur_rope", il);

            cur = build_attn(inp_attn,
                    nullptr, nullptr,  // wo applied manually after gating；[P4] v1.1.1 attn_kv 重载删 wo_s（12→11 参）
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            // attention gating: attn_out * sigmoid(gate) BEFORE o_proj
            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            // now apply output projection
            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // FFN pre-normalization (pre)
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, nullptr,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // [minicpm5-prefetch 2026-12-05] LES 式 lookahead 预读：qwen35moe.cpp 已有
        // 的挂点，minicpm5 移植时漏接 set_lookahead_pred → lookahead_pred 恒 null →
        // arm() 永不发 → 预读 worker 空转（实测 pfpredict=0 pfread=0），decode 每
        // token 全量冷读 527MB。补接：本层 FFN 输入 hidden 过**下一层** router 取
        // top-k 作预测，提前一层发 UFS 读。守卫与 qwen35moe 同源（单 token 或
        // decode 阶段），且下一层须是 MoE 层。
        if (moe_slots && moe_slots->lookahead_prefetch_enabled() &&
            (ubatch.n_tokens == 1 || moe_decode_phase) &&
            (int) il + 1 < n_layer &&
            (uint32_t) il + 1 >= hparams.n_layer_dense_lead &&
            model.layers[il + 1].ffn_gate_inp != nullptr) {
            // [P4 2026-12-07] 有训练预测器就用它做跨层预测源（官方实测预取命中
            // +11%）；无则回落 本层 hidden × 下一层 router 的启发式。两路都只
            // 决定预取集合，计算仍走模型自身路由 -> 输出不变。
            // LLAMA_MOE_USE_PREDICTOR=0：强制回退启发式路由预测，供输出不变性
            // A/B 自测（预测器只改预取集合，两臂 greedy 输出应逐 token 相同）。
            const bool use_pred = [] {
                const char * e = std::getenv("LLAMA_MOE_USE_PREDICTOR");
                return !(e && e[0] == '0');
            }();
            ggml_tensor * prefetch_router =
                (use_pred && model.layers[il + 1].ffn_gate_inp_pred != nullptr)
                    ? model.layers[il + 1].ffn_gate_inp_pred
                    : model.layers[il + 1].ffn_gate_inp;
            ggml_tensor * prefetch_router_logits = build_lora_mm(prefetch_router, cur);
            cb(prefetch_router_logits, "prefetch_router_logits", il);
            ggml_tensor * lookahead_next = ggml_cont(ctx0, ggml_argsort_top_k(
                ctx0, prefetch_router_logits, moe_slots->lookahead_prefetch_depth()));
            cb(lookahead_next, "prefetch_topk", il);
            ggml_build_forward_expand(gf, lookahead_next);
            moe_slots->set_lookahead_pred(lookahead_next);
        }

        // MoE or dense FFN
        if ((uint32_t) il >= hparams.n_layer_dense_lead) {
            // [minicpm5-dec-window-fix 2026-12-31] MoE-SSD 阶段选张量（对齐
            // qwen35moe.cpp build_layer_ffn :715-718 与 lfm-base.cpp :112-114）：
            // decode 用每层独立的窗口张量（base 上的 .dec 视图，ne[2]=c+K），
            // prefill 用共享视图（ne[2]=prefill_cap）。两者 ne[2] 不同、在 base 上
            // 偏移不同，必须由 moe_decode_phase 决定，不能共用。
            //
            // 此前 minicpm5 恒传 prefill 张量：窗口模式下运行侧（llama-moe-slot
            // dec_bindings）把专家写进 .dec 段（base offset=prefill_cap），图侧
            // matmul 却仍读 prefill 段（offset 0）→ 读错区，decode 首步起输出错乱
            // （#0 来自 prefill 路故正确，#1 起分叉；mi13 m2w/m2q 实锤，各窗口配置
            // 错 token 互异因 slot id 随 DW/PF 而变）。decode_window 未开时 .dec 为
            // null，恒走 prefill，baseline 行为逐字节不变。
            const auto & L = model.layers[il];
            ggml_tensor * p_up   = moe_decode_phase && L.ffn_up_exps_dec   ? L.ffn_up_exps_dec   : L.ffn_up_exps;
            ggml_tensor * p_gate = moe_decode_phase && L.ffn_gate_exps_dec ? L.ffn_gate_exps_dec : L.ffn_gate_exps;
            ggml_tensor * p_down = moe_decode_phase && L.ffn_down_exps_dec ? L.ffn_down_exps_dec : L.ffn_down_exps;
            ggml_tensor * moe_out = build_moe_ffn(cur,
                    L.ffn_gate_inp,
                    p_up,
                    p_gate,
                    p_down,
                    L.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU,
                    hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);
            cb(moe_out, "ffn_moe_out", il);

            // shared expert
            if (hparams.n_expert_shared > 0) {
                // [P4] v1.1.1 build_ffn 删 up/gate/down_s（14→11 参）；原 3 个 _s 实参均为 nullptr，语义等价
                ggml_tensor * ffn_shexp = build_ffn(cur,
                        model.layers[il].ffn_up_shexp,   nullptr,
                        model.layers[il].ffn_gate_shexp, nullptr,
                        model.layers[il].ffn_down_shexp, nullptr,
                        nullptr,
                        LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(ffn_shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(cur, "ffn_out", il);
            } else {
                cur = moe_out;
            }
        } else {
            // dense layer
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   nullptr,
                    model.layers[il].ffn_gate, nullptr,
                    model.layers[il].ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, nullptr,
            LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}