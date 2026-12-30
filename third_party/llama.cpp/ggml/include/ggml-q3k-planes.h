// ggml-q3k-planes.h —— offline q3_K plane registry（loader ↔ OpenCL 共享）
//
// [tongyi r7 H4 2026-12-30] 背景：tools/q3k_digest.cpp 把 batched-MoE q3_K 的
// 平面（uint q-plane + fp16 se0/se1 scale 平面）离线预计算，随 GGUF 以三个
// carrier 张量嵌入：<name>__plq / <name>__plse0 / <name>__plse1，并以 KV 标记
// tongyi.q3k_planes_embedded == 1 标志。加载时 llama-model-loader 把每个 base
// 张量的三段文件偏移登记到这里；ggml-opencl set_tensor 的 Q3_K 3D MoE 路径据此
// 直接从 mmap 文件段上传平面，跳过宿主 decode —— raw q3_K 段因此从不被解引用，
// 冷置在 page cache（r6 的 lmkd 内存压力主源之一即 raw decode 窗口）。
//
// 登记表存储与 find() 定义在 ggml/src/ggml-opencl/ggml-opencl.cpp（find 的唯一
// 消费者就是那条 set_tensor 路径）；llama-model-loader.cpp 为 GGML_OPENCL=OFF
// 的构建提供 weak 空实现兜底（登记表变 no-op，宿主 decode 仍是唯一填充路径，
// 行为与未嵌入基线逐字节一致）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct q3k_planes_info {
    size_t off_q;    // q 平面段相对 GGUF data 区起点的字节偏移
    size_t len_q;    // 字节数（Ec * n_blk * (Mc/2) * 3 * sizeof(cl_uint)）
    size_t off_se0;  // 偶行 fp16 scale 平面段
    size_t len_se0;
    size_t off_se1;  // 奇行 fp16 scale 平面段
    size_t len_se1;
    const void *ptr_q;   // init_mappings() 对文件 mmap 解析后的指针；解析前为 null
    const void *ptr_se0;
    const void *ptr_se1;
};

struct q3k_planes_entry {
    std::string      name;      // base 张量名（set_tensor 按 tensor->name 查此键）
    uint16_t         file_idx;  // loader files/mappings 下标
    q3k_planes_info  info;
};

// 登记表存储（定义于 ggml-opencl.cpp；weak 兜底见 llama-model-loader.cpp）。
std::vector<q3k_planes_entry> & llama_q3k_planes_entries();

// 按 base 张量名查找；该张量没有离线平面时返回 nullptr。
const q3k_planes_info * llama_q3k_planes_find(const char * name);
