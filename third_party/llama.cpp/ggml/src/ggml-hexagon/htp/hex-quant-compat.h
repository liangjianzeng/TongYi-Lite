// hex-quant-compat.h — 集中补回 skel 侧丢失的 IQ2/IQ3/IQ5_NL 与 IQ*_NL_G16 块布局定义。
//
// 背景：ggml/include/ggml.h:267-271 已登记 GGML_TYPE_IQ2_NL(44) / IQ3_NL(45) /
// IQ2_NL_G16(46) / IQ3_NL_G16(47) / IQ5_NL_G16(48)，htp/get-rows-ops.c 的 dispatch
// （:1174-1178 / :1902-1906 / :1925-1929 / :2616-2620 / :2639-2643）与 htp/hvx-quant.h
// 的 flat/tiled dequant 使用处均已提交，但块结构体与 QK 常量的定义处丢失。
//
// 推导规则（硬约束）：所有常量只从树内使用处反推，逐条锚点如下；无任何猜测值。
//   A. flat 解包循环的 unroll 宽度与位 packing 索引 —— htp/hvx-quant.h:738-810；
//   B. tiled 解包的 tile 内偏移/行宽 —— htp/hvx-quant.h:1572-1704；
//   C. 行宽公式 (ne00/N)*B —— htp/htp-tensor.h:215-219 (htp_tensor_get_row_size)；
//   D. tile 字节数 —— htp/htp-tensor.h:38-47 与 htp/hvx-mm-kernels-tiled.h:5772/6125/6430
//      的注释（g=16、1-byte UE5M3 scale、2.500/3.500/5.500 bpw）；
//   E. kvals 表条目数 —— htp/hvx-quant.h:199 (iq2_nl[4]) / :207 (iq3_nl[8]) /
//      :223 (iq5_nl[32])，决定索引位宽 2/3/5 bit；
//   F. G16 族 d 为 1 字节 UE5M3 —— hvx_ue5m3_to_fp32 (hvx-quant.h:230, uint8 → float)。
// 若某符号无锚可推，停手报告，不猜。
//
// 本头文件只被 htp/hvx-quant.h 包含（其 include 链已先行引入 ggml-common.h 的
// ggml_half 与 static_assert 宏，见 hvx-quant.h:15-19 与 ggml-common.h:76-83）。

#ifndef HEX_QUANT_COMPAT_H
#define HEX_QUANT_COMPAT_H

#include <stdint.h>

// ---------------------------------------------------------------------------
// 旧族：fp16 (ggml_half) scale，GGML_TYPE_IQ2_NL / IQ3_NL（ggml.h:267-268）。
// 与 ggml-common.h:475-480 的 block_iq4_nl（QK4_NL=32，d + qs[QK4_NL/2]）同构。
// ---------------------------------------------------------------------------

// QK2_NL = 32。
//  锚 A：hvx-quant.h:744-749，flat 解包 `for g<8` 遍历 qs[g]，每字节产出 4 个
//        2-bit 值（(b>>0/2/4/6)&3u）→ 8 B × 4 = 32 元素/块。
//  锚 E：hvx_iq2_nl_kvals[4]（:199）→ 2-bit 索引，与 2 bit/值自洽。
//  锚 C：htp-tensor.h:215 行宽 (ne00/32)*10 → 10 B/32 元素 = 2 B d + 8 B qs。
//  锚 D：htp-tensor.h:39 TILE_SIZE_IQ2_NL=640 = 32 行 × (64/32 块) × 10 B。
#define QK2_NL 32
typedef struct {
    ggml_half d;
    uint8_t   qs[QK2_NL/4];    // 2-bit × 32 = 8 B（锚 A 的 qs[g], g<8）
} block_iq2_nl;
static_assert(sizeof(block_iq2_nl) == 10,
        "iq2_nl block must be 10 B (row-size anchor (ne00/32)*10, htp-tensor.h:215)");

// QK3_NL = 32。
//  锚 A：hvx-quant.h:760-763，flat 解包 j<QK3_NL：lo2=qs[j>>2]（2-bit）、
//        hi1=qh[j>>3]（1-bit），kvals 索引 lo2|(hi1<<2) → 3-bit。
//        qs 需覆盖 j>>2≤7、qh 需覆盖 j>>3≤3 → QK3_NL≤32；
//        若取 64 则需 qs[16]+qh[8] → 2+16+8=26 B/64 = 13 B/32 ≠ 锚 C 的 14 → 唯一解 32。
//  锚 E：hvx_iq3_nl_kvals[8]（:207）→ 3-bit 索引（2 lo + 1 hi）。
//  锚 C：htp-tensor.h:216 行宽 (ne00/32)*14 → 14 B/32 = 2 B d + 8 B qs + 4 B qh。
//  锚 D：htp-tensor.h:41 TILE_SIZE_IQ3_NL=896 = 32 行 × 2 half × 14 B（锚 B :1610-1612）。
#define QK3_NL 32
typedef struct {
    ggml_half d;
    uint8_t   qs[QK3_NL/4];    // 2-bit 低位 × 32 = 8 B（锚 A 的 qs[j>>2]）
    uint8_t   qh[QK3_NL/8];    // 1-bit 高位 × 32 = 4 B（锚 A 的 qh[j>>3]）
} block_iq3_nl;
static_assert(sizeof(block_iq3_nl) == 14,
        "iq3_nl block must be 14 B (row-size anchor (ne00/32)*14, htp-tensor.h:216)");

// ---------------------------------------------------------------------------
// G16 族：1 字节 UE5M3 scale（锚 F），GGML_TYPE_IQ2/IQ3/IQ5_NL_G16（ggml.h:269-271）。
// 行宽锚 C：htp-tensor.h:217-219 → (ne00/16)*5 / *7 / *11（即 16 元素/块）。
// tile 锚 D：htp-tensor.h:42-47 → 640 / 896 / 1408 B（32 行 × 4 组 × 上行宽）；
//            hvx-mm-kernels-tiled.h:5772/6125/6430 注释同值（g=16，2.5/3.5/5.5 bpw）。
// 名字语义：G16 = 每组 16 元素一个独立 UE5M3 scale（锚 B :1636/:1661/:1689，
//            sc[qidx*32+row]，每 16 元素一组）。
// ---------------------------------------------------------------------------

// QK2_NL_G16 = 16。
//  锚 A：hvx-quant.h:774-779，flat 解包 `for g<4` 遍历 qs[g]，每字节 4 个 2-bit 值
//        → 4 B × 4 = 16 元素/块；5 B/16 = 1 B d + 4 B qs（锚 C）。
//  锚 B：hvx-quant.h:1635-1644，每 qidx 16 元素（out = dst + qidx*16），
//        in = tile + qidx*128 + 4*row → 每行每 qidx 4 B 量化 + 1 B scale。
#define QK2_NL_G16 16
typedef struct {
    uint8_t   d;                   // UE5M3 1 字节 scale（锚 F）
    uint8_t   qs[QK2_NL_G16/4];    // 2-bit × 16 = 4 B
} block_iq2_nl_g16;
static_assert(sizeof(block_iq2_nl_g16) == 5,
        "iq2_nl_g16 block must be 5 B (row-size anchor (ne00/16)*5, htp-tensor.h:217)");

// QK3_NL_G16 = 16。
//  锚 A：hvx-quant.h:790-793，flat 解包 j<QK3_NL_G16：lo2=qs[j>>2]（2-bit）、
//        hi1=qs[4+(j>>3)]（1-bit）→ 单数组 qs：[0..3] 低位（16×2-bit=4 B）、
//        [4..5] 高位（16×1-bit=2 B）；kvals 索引 lo2|(hi1<<2) → hvx_iq3_nl_kvals[8]。
//        j>>2≤3 且 4+(j>>3)≤5 → QK3_NL_G16=16；7 B/16 = 1 B d + 6 B qs（锚 C）。
//  锚 B：hvx-quant.h:1656-1671，每行每 half：in（4 B 低位，:1662）+ ph（4 B 高位，
//        :1658），2 half × 2 sub × (6 B + 1 B scale) = 28 B/行 = (ne00/16)*7。
#define QK3_NL_G16 16
typedef struct {
    uint8_t   d;                   // UE5M3 1 字节 scale（锚 F）
    uint8_t   qs[6];               // [0..3]=2-bit 低位 ×16，[4..5]=1-bit 高位 ×16（锚 A）
} block_iq3_nl_g16;
static_assert(sizeof(block_iq3_nl_g16) == 7,
        "iq3_nl_g16 block must be 7 B (row-size anchor (ne00/16)*7, htp-tensor.h:218)");

// QK5_NL_G16 = 16。
//  锚 A：hvx-quant.h:804-807，flat 解包 j<QK5_NL_G16：lo4=ql[j>>1]（4-bit）、
//        hi1=qh[j>>3]（1-bit），kvals 索引 lo4|(hi1<<4) → 5-bit →
//        hvx_iq5_nl_kvals[32]（锚 E，:223）；ql[0..7]（8 B）+ qh[0..1]（2 B）；
//        11 B/16 = 1 B d + 8 B ql + 2 B qh（锚 C）。
//  锚 B：hvx-quant.h:1684-1698，每行每 half：lo 区 4×4 B（:1693，8 B/qidx）
//        + ph 区 4 B（:1686，2 B/qidx）+ 1 B scale → 11 B/16 元素。
//  字段名 ql/qh 取自锚 A 的使用处；d 在前与旧族及 ggml-common.h 全部块布局一致。
#define QK5_NL_G16 16
typedef struct {
    uint8_t   d;                   // UE5M3 1 字节 scale（锚 F）
    uint8_t   ql[QK5_NL_G16/2];    // 4-bit 低位 × 16 = 8 B
    uint8_t   qh[QK5_NL_G16/8];    // 1-bit 高位 × 16 = 2 B
} block_iq5_nl_g16;
static_assert(sizeof(block_iq5_nl_g16) == 11,
        "iq5_nl_g16 block must be 11 B (row-size anchor (ne00/16)*11, htp-tensor.h:219)");

#endif // HEX_QUANT_COMPAT_H