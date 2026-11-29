// requant_experts.cpp — G2 三元精度探针的专家重打包工具（F-2 的第一块）
//
// 读 split-MoE manifest 形态的专家目录（manifest.json + layer_NNN.bin，expert-major），
// 把指定层的 ffn_{gate,up,down}_exps 矩阵从其 quant_type 反量化到 f32，
// 再按目标类型（ptq1_0 / q2_K / q8_0 / q4_0 …）重量化，写出到新目录的 layer bin。
// 布局（layer_major_expert）：expert e 槽内 = gate@+0、up@+bpe、down@+2*bpe，
// 新槽 stride = 3 × 新 bpe。量化统一走 ggml_quantize_chunk（与 quantize_ptq1_0
// 的 staging 完全同源，禁止在工具侧重实现打包）。
//
// 用法：
//   requant_experts --experts <dir> --out <dir> --type ptq1_0 [--layers all|0,1,20] [--verify]
//                   [--imatrix <llama-imatrix GGUF>]
//
// 输出：
//   <out>/layer_NNN.bin（--layers 未覆盖的层原样拷贝）
//   <out>/requant_summary.json（每 family 新旧字节、每层 NMSE，供 manifest 重建脚本与判卷用）
//
// [G2 2026-11-04] 决策档 docs/全GPU卸载_设备切分与三元量化_决策档_2026-10-29.md §6 枪 G2。
// [WP-A2 2026-11-29] --imatrix（P1 质量钥匙）：吃 llama-imatrix 的新版 GGUF 格式
//   （<name>.in_sum2 [K,nmat] + <name>.counts [1,nmat]，MUL_MAT_ID 收集本就是
//   分专家桶——见 tools/imatrix/imatrix.cpp collect 的 values+ex*ne0 分桶），
//   归一化与 tools/quantize/quantize.cpp load_imatrix 同式（逐桶 sums/counts，
//   零计数桶置 1），逐专家量化时取第 e_i 桶做 imatrix。桶数与 manifest E 不一致
//   或缺该张量条目 ⇒ 该 family 整体回退无 imatrix 并告警（宁缺毋错）。

#include "ggml.h"
#include "ggml-quants.h"
#include "imatrix-loader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

ggml_type parse_type_name(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    for (int v = 0; v < GGML_TYPE_COUNT; ++v) {
        const auto t = (ggml_type) v;
        const char * n = ggml_type_name(t);
        if (!n) continue;
        std::string cand(n);
        std::transform(cand.begin(), cand.end(), cand.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        if (cand == name) return t;
    }
    fprintf(stderr, "unknown quant type '%s'\n", name.c_str());
    exit(1);
}

struct entry {
    int layer;
    std::string family;
    std::string tensor_name;
    std::string repacked_file;
    size_t repacked_offset;
    size_t bytes_per_expert;
    size_t expert_stride;
    size_t exact_byte_length;
    int64_t ne0, ne1, ne2;      // K, M, E
    ggml_type src_type;
};

// 层内 family 固定顺序 gate/up/down（与源 manifest 的 repacked_offset 顺序一致）
size_t family_rank(const std::string & f) {
    if (f == "ffn_gate_exps") return 0;
    if (f == "ffn_up_exps")   return 1;
    if (f == "ffn_down_exps") return 2;
    fprintf(stderr, "unsupported tensor_family '%s'\n", f.c_str());
    exit(1);
}

std::vector<int> parse_layers(const std::string & spec) {
    std::vector<int> out;
    if (spec == "all") return out;  // 空 = 全部
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) out.push_back(atoi(tok.c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::string experts_dir, out_dir, type_name = "ptq1_0", layers_spec = "all", imatrix_file;
    bool verify = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--experts") experts_dir = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--type") type_name = next();
        else if (a == "--layers") layers_spec = next();
        else if (a == "--imatrix") imatrix_file = next();
        else if (a == "--verify") verify = true;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (experts_dir.empty() || out_dir.empty()) {
        fprintf(stderr, "usage: requant_experts --experts <dir> --out <dir> --type <ptq1_0|q2_K|q8_0|...> [--layers all|0,1,20] [--verify] [--imatrix imatrix.gguf]\n");
        return 1;
    }
    std::error_code fs_ec;
    std::filesystem::create_directories(out_dir, fs_ec);
    if (fs_ec) { fprintf(stderr, "cannot create out dir %s: %s\n", out_dir.c_str(), fs_ec.message().c_str()); return 1; }

    const ggml_type dst_type = parse_type_name(type_name);

    nlohmann::json manifest;
    {
        std::ifstream f(experts_dir + "/manifest.json");
        if (!f) { fprintf(stderr, "cannot open %s/manifest.json\n", experts_dir.c_str()); return 1; }
        f >> manifest;
    }
    if (manifest.value("schema_version", 0) != 1) {
        fprintf(stderr, "unsupported manifest schema_version\n");
        return 1;
    }

    // 收集 entries（只处理三个 routed family）
    std::vector<entry> entries;
    for (const auto & item : manifest.at("entries")) {
        entry e;
        e.layer           = item.at("layer").get<int>();
        e.family          = item.at("tensor_family").get<std::string>();
        if (e.family != "ffn_gate_exps" && e.family != "ffn_up_exps" && e.family != "ffn_down_exps") continue;
        e.tensor_name     = item.at("tensor_name").get<std::string>();
        e.repacked_file   = item.at("repacked_file").get<std::string>();
        e.repacked_offset = item.at("repacked_offset").get<size_t>();
        e.bytes_per_expert  = item.at("bytes_per_expert").get<size_t>();
        e.expert_stride     = item.at("expert_stride").get<size_t>();
        e.exact_byte_length = item.at("exact_byte_length").get<size_t>();
        e.ne0 = item.at("shape").at(0).get<int64_t>();
        e.ne1 = item.at("shape").at(1).get<int64_t>();
        e.ne2 = item.at("shape").at(2).get<int64_t>();
        e.src_type = parse_type_name(item.at("quant_type").get<std::string>());
        entries.push_back(e);
    }
    if (entries.empty()) { fprintf(stderr, "no routed expert entries\n"); return 1; }

    // [WP-A2] imatrix 装载：GGUF 新版（分桶=分专家）与 legacy dat 两式都收，
    // 归一化同 tools/quantize/quantize.cpp load_imatrix（逐桶 sums/counts，零桶置 1）。
    std::unordered_map<std::string, std::vector<float>> imx;
    if (!imatrix_file.empty()) {
        common_imatrix loaded;
        if (!common_imatrix_load(imatrix_file, loaded)) {
            fprintf(stderr, "cannot load imatrix from %s\n", imatrix_file.c_str());
            return 1;
        }
        if (!loaded.is_legacy && !loaded.has_metadata) {
            fprintf(stderr, "imatrix %s: missing metadata\n", imatrix_file.c_str());
            return 1;
        }
        for (const auto & [name, entry] : loaded.entries) {
            auto & out = imx[name];
            out.resize(entry.sums.size());
            if (!loaded.is_legacy) {
                const int64_t ncounts = (int64_t) entry.counts.size();
                if (ncounts <= 0 || entry.sums.size() % (size_t) ncounts != 0) {
                    fprintf(stderr, "imatrix %s: bad bucket layout, entry dropped\n", name.c_str());
                    imx.erase(name);
                    continue;
                }
                const int64_t ne0 = (int64_t) entry.sums.size() / ncounts;
                for (int64_t j = 0; j < ncounts; ++j) {
                    const float c = (float) entry.counts[j];
                    if (c > 0.0f) {
                        for (int64_t i = 0; i < ne0; ++i) out[(size_t)(j*ne0+i)] = entry.sums[(size_t)(j*ne0+i)] / c;
                    } else {
                        fprintf(stderr, "imatrix %s: bucket %lld of %s has 0 routed tokens (uniform fallback)\n",
                                imatrix_file.c_str(), (long long) j, name.c_str());
                        for (int64_t i = 0; i < ne0; ++i) out[(size_t)(j*ne0+i)] = 1.0f;
                    }
                }
            } else {
                const float ncall = entry.counts.empty() ? 0.0f : (float) entry.counts[0];
                for (size_t i = 0; i < entry.sums.size(); ++i) out[i] = ncall > 0.0f ? entry.sums[i] / ncall : entry.sums[i];
            }
        }
        printf("imatrix: %zu entries loaded from %s (%s format)\n",
               imx.size(), imatrix_file.c_str(), loaded.is_legacy ? "legacy" : "gguf");
    }

    // 新布局：逐 family 新 bpe（ffn_down_exps 是转置形状 [M_attn? K↔M 互换]，K 不同但
    // K×M 相同；块格式下三 family 每专家字节恰好一致——仍按各自 K 精确计算，不猜）。
    const int64_t K = entries[0].ne0, M = entries[0].ne1, E = entries[0].ne2;
    for (const auto & e : entries) {
        if (e.ne2 != E) {
            fprintf(stderr, "inconsistent E in %s\n", e.tensor_name.c_str());
            return 1;
        }
    }
    // 逐 family 新 bpe（ffn_down_exps 是转置形状，K↔M 互换：K 不同但 K×M 相同；
    // 块格式下三 family 每专家字节恰好一致——仍按各自 K 精确计算，不猜）。
    // ⚠ new_stride = 单层槽内三 family 之和；entries 是 40 层 × 3，绝不能全量累加
    //（2026-11-04 事故：stride 被乘 40，层 bin 写成 6.88 GB/个，268 GB 磁盘写满）。
    std::vector<size_t> fam_new_bpe(3, 0);
    for (const auto & e : entries) {
        fam_new_bpe[family_rank(e.family)] = ggml_row_size(dst_type, e.ne0) * (size_t) e.ne1;
    }
    const size_t new_bpe = fam_new_bpe[0];
    const size_t new_stride = fam_new_bpe[0] + fam_new_bpe[1] + fam_new_bpe[2];
    const size_t new_file_bytes = new_stride * (size_t) E;

    const std::vector<int> layer_filter = parse_layers(layers_spec);
    auto layer_selected = [&](int l) {
        return layer_filter.empty() || std::find(layer_filter.begin(), layer_filter.end(), l) != layer_filter.end();
    };

    // 按 repacked_file 分组
    std::vector<std::string> files;
    for (const auto & e : entries) {
        if (std::find(files.begin(), files.end(), e.repacked_file) == files.end()) files.push_back(e.repacked_file);
    }
    std::sort(files.begin(), files.end());

    nlohmann::json summary;
    summary["type"]        = ggml_type_name(dst_type);
    summary["K"]           = K;
    summary["M"]           = M;
    summary["E"]           = E;
    summary["new_row_bytes"]      = ggml_row_size(dst_type, K);
    summary["new_bytes_per_expert"] = new_bpe;
    summary["new_expert_stride"]    = new_stride;
    summary["new_file_bytes"]       = new_file_bytes;
    // 逐 family 每专家字节与槽内偏移（down 与 gate/up 形状转置，row 字节不同）
    {
        size_t off = 0;
        nlohmann::json fams = nlohmann::json::array();
        const char * fam_names[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
        for (int r = 0; r < 3; ++r) {
            fams.push_back({ {"family", fam_names[r]}, {"bytes_per_expert", fam_new_bpe[r]}, {"offset", off} });
            off += fam_new_bpe[r];
        }
        summary["families"] = fams;
    }
    summary["layers"] = nlohmann::json::array();

    double nmse_worst = 0.0;

    for (const auto & fname : files) {
        // 该文件的 entries（按槽内偏移排序 = family 顺序）
        std::vector<entry> fe;
        for (const auto & e : entries) if (e.repacked_file == fname) fe.push_back(e);
        std::sort(fe.begin(), fe.end(), [](const entry & a, const entry & b) {
            return family_rank(a.family) < family_rank(b.family);
        });
        const int layer = fe[0].layer;
        const bool do_requant = layer_selected(layer);

        const std::string in_path = experts_dir + "/" + fname;
        const std::string out_path = out_dir + "/" + fname;

        if (!do_requant) {
            // 原样拷贝
            std::ifstream in(in_path, std::ios::binary);
            std::ofstream out(out_path, std::ios::binary);
            out << in.rdbuf();
            nlohmann::json jl = { {"layer", layer}, {"mode", "copy"} };
            summary["layers"].push_back(jl);
            continue;
        }

        std::vector<char> src(fe[0].expert_stride * (size_t) E);
        {
            std::ifstream in(in_path, std::ios::binary);
            if (!in) { fprintf(stderr, "cannot open %s\n", in_path.c_str()); return 1; }
            in.read(src.data(), src.size());
            if ((size_t) in.gcount() != src.size()) { fprintf(stderr, "short read %s\n", in_path.c_str()); return 1; }
        }
        std::vector<char> dst(new_file_bytes, 0);

        // 槽内 family 起始偏移（逐 family 累积；与 build_manifest_arm.py 的 fam_rank 一致）
        size_t fam_off[3] = {0, 0, 0};
        for (int r = 1; r < 3; ++r) fam_off[r] = fam_off[r - 1] + fam_new_bpe[r - 1];

        int64_t max_km = 0;
        for (const auto & e : fe) max_km = std::max(max_km, e.ne0 * e.ne1);
        std::vector<float> xf((size_t) max_km);
        std::vector<float> xr((size_t) max_km);
        std::vector<char>  qbuf(new_stride);   // 单专家槽上限

        // [WP-A2] 每 family 的 imatrix 决议（每文件一次）：桶数×桶宽与 manifest
        // 形状精确对齐才启用，否则整 family 回退无 imatrix（宁缺毋错）。
        const std::vector<float> * fam_im[3] = {nullptr, nullptr, nullptr};
        if (!imx.empty()) {
            for (const auto & e : fe) {
                auto it = imx.find(e.tensor_name);
                const int64_t need = E * e.ne0;
                if (it != imx.end() && (int64_t) it->second.size() == need) {
                    fam_im[family_rank(e.family)] = &it->second;
                } else {
                    fprintf(stderr, "imatrix %s: entry for %s absent or size-mismatched (%zu vs %lld) — family falls back to no-imatrix\n",
                            imatrix_file.c_str(), e.tensor_name.c_str(),
                            it == imx.end() ? (size_t) 0 : it->second.size(), (long long) need);
                }
            }
        }

        double sq_err = 0.0, sq_ref = 0.0;

        for (int64_t e_i = 0; e_i < E; ++e_i) {
            for (const auto & e : fe) {
                const int64_t Km = e.ne0 * e.ne1;
                const size_t  rowb = ggml_row_size(dst_type, e.ne0);
                const size_t  ebpe = rowb * (size_t) e.ne1;
                const char * src_m = src.data() + e.expert_stride * (size_t) e_i + e.repacked_offset;
                // 反量化源格式 → f32
                if (e.src_type == GGML_TYPE_Q3_K) {
                    dequantize_row_q3_K((const block_q3_K *) src_m, xf.data(), Km);
                } else if (e.src_type == GGML_TYPE_Q2_K) {
                    dequantize_row_q2_K((const block_q2_K *) src_m, xf.data(), Km);
                } else {
                    fprintf(stderr, "unsupported src type for %s\n", e.tensor_name.c_str());
                    return 1;
                }
                // 重量化目标格式（[WP-A2] 有分专家 imatrix 时取第 e_i 桶）
                const std::vector<float> * fam_vec = fam_im[family_rank(e.family)];
                const float * im_slice = fam_vec ? fam_vec->data() + (size_t) e_i * (size_t) e.ne0 : nullptr;
                ggml_quantize_chunk(dst_type, xf.data(), qbuf.data(), 0, e.ne1, e.ne0, im_slice);
                char * dst_m = dst.data() + new_stride * (size_t) e_i + fam_off[family_rank(e.family)];
                memcpy(dst_m, qbuf.data(), ebpe);

                if (verify) {
                    // 目标格式反量化回来对 f32 原值算 NMSE（混合进总量）
                    if (dst_type == GGML_TYPE_PTQ1_0) {
                        dequantize_row_ptq1_0((const block_ptq1_0 *) qbuf.data(), xr.data(), Km);
                    } else if (dst_type == GGML_TYPE_Q2_K) {
                        dequantize_row_q2_K((const block_q2_K *) qbuf.data(), xr.data(), Km);
                    } else if (dst_type == GGML_TYPE_Q8_0) {
                        dequantize_row_q8_0((const block_q8_0 *) qbuf.data(), xr.data(), Km);
                    } else if (dst_type == GGML_TYPE_Q4_0) {
                        dequantize_row_q4_0((const block_q4_0 *) qbuf.data(), xr.data(), Km);
                    }
                    for (int64_t i = 0; i < Km; ++i) {
                        const double d = (double) xr[i] - (double) xf[i];
                        sq_err += d * d;
                        sq_ref += (double) xf[i] * (double) xf[i];
                    }
                }
            }
        }

        {
            std::ofstream out(out_path, std::ios::binary);
            if (!out) { fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 1; }
            out.write(dst.data(), dst.size());
            if (!out) { fprintf(stderr, "short write %s\n", out_path.c_str()); return 1; }
        }
        const double nmse = verify && sq_ref > 0 ? sq_err / sq_ref : -1.0;
        if (nmse > nmse_worst) nmse_worst = nmse;
        printf("%s layer %d: requant %s -> %s  %zu -> %zu B/expert  NMSE=%.6g\n",
               fname.c_str(), layer, ggml_type_name(fe[0].src_type), ggml_type_name(dst_type),
               fe[0].bytes_per_expert, new_bpe, nmse);
        nlohmann::json jl = {
            {"layer", layer}, {"mode", "requant"},
            {"src_type", ggml_type_name(fe[0].src_type)},
            {"dst_type", ggml_type_name(dst_type)},
            {"old_bytes_per_expert", fe[0].bytes_per_expert},
            {"new_bytes_per_expert", new_bpe},
            {"nmse", nmse},
        };
        summary["layers"].push_back(jl);
    }

    summary["nmse_worst"] = nmse_worst;
    {
        std::ofstream out(out_dir + "/requant_summary.json");
        if (!out) { fprintf(stderr, "cannot write requant_summary.json in %s\n", out_dir.c_str()); return 1; }
        out << summary.dump(2) << std::endl;
    }
    printf("done: %zu layers, worst NMSE %.6g, slot %zu -> %zu B (all %zu layers: %zu -> %zu MiB)\n",
           files.size(), nmse_worst, entries[0].bytes_per_expert * 3, new_stride, files.size(),
           entries[0].bytes_per_expert * 3 * files.size() / (1024 * 1024), new_stride * files.size() / (1024 * 1024));
    return 0;
}
