// [tongyi P13 2026-12-26] iq3_xxs 专家权重 GPU 友好布局（bit-plane repack）——**格式唯一定义处**。
//
// 立项 = docs/立项_iq3xxs_gpu_repack探针_20261226.md（四节制，G1 n1 面 ≥15% 预注册不许改）。
// 本头是「宿主/设备两侧同源」的锚：
//   * 宿主侧 = 本头的 iq3xxs_plane_repack_block()（**权威参考实现**，纯标量、可单测）；
//   * 设备侧 = kernels/gemv_moe_iq3_xxs_plane.cl 的 kernel_moe_iq3xxs_repack（产品路快路径，
//     98B→104B 的位序搬运在 GPU 上做，装载期 6.8GB 级才够 G3 的 ≤30s 墙钟门）；
//   两者产出的字节必须逐位相同——SO 每次建池都读回首/尾块用本头函数 bytecheck（见
//   ggml_opencl 里 [P13-REPACK]BUILT 行的 bytecheck= 字段），不等即整块弃用并落回现路。
//   探针（_probe/moe_probe/moe_probe13.cpp）与产品走**同一条 SO 路径**（同一 env 闸），
//   所以"两路同源"是结构性的，不靠两份实现互相抄。
//
// ===================== 1. 为什么不是派工单里写的「3bit×三平面」 =====================
// 派工规格 A 假设 block_iq3_xxs 里有一个「每权重 3bit 索引」字段，可拆成 plane0/1/2 各
// 256bit=32B，另有 signs 32B 与 scales（fp16×8）原样保留。**这个字段在 iq3_xxs 里不存在**
// （ggml-common.h:434-439 + ggml-quants.c:2762 dequantize_row_iq3_xxs 实测口径）：
//
//   block_iq3_xxs = { ggml_half d; uint8_t qs[3*QK_K/8]; }  // 98B / 256 权重 = 3.0625 bpw
//     qs[0..63]   64B = **8bit 码本索引**，一个索引管 4 个权重（iq3xxs_grid[idx] 是一个
//                 uint32，装着这 4 个权重的幅值，各 1 字节，实测值域 0x04..0x3e＝6bit）
//     qs[64..95]  32B = 8×aux32，每个 uint32 管 32 个权重：bit31..28 = 4bit 子块 scale，
//                 其后 4 段 7bit = 4 个「8 值组」的**符号码**（7bit 查 ksigns_iq2xs 展开
//                 成 8 个符号位——合法符号图样只有偶校验的 128 种，故 7bit 够用）
//
// 即：每权重 = 2bit（码本索引摊薄）+ 0.875bit（符号码摊薄）+ 0.125bit（scale 摊薄）。
// 「signs 32B + fp16×8 scales」那种字段属于 iq3_s/q3_K 家族，不是 iq3_xxs。
//
// 推论（**诚实前置，不许藏**）：
//   ① 把幅值直接摊平成每权重字段 = 6bit+1sign = 7bit/权重 = 224B/块，对 98B 是 **+129%**，
//      直接违「位宽守恒（总字节 = 原 block ± padding）」并炸 G3 装载内存门（512MiB）——不做。
//   ② 把符号码摊平成 1bit/权重 = 32B（原 28B）+ scale 独立 4B（原与符号混装）→ 全块
//      102B > 98B；为守住「总字节守恒」这一字面门，本格式**不摊平符号、也不拆 aux32**：
//      aux 整字（bit31..28 的 4bit scale ＋ 低 28bit 的 4 段 7bit 符号码）**逐位照搬**进
//      自己的对齐平面，只做**字段级去交错**（gi / aux / d 各归各位 ＋ 对齐 padding）。
//   ③ 因此 plane 态能省的是「字段定位/对齐/码本取字节」的指令，省不掉「码本 uint32 拆字节」
//      以外的位段抽取与符号位判定——逐权重指令账见 §4，估算省 ~25%，**低于派工单 E 条
//      自设的 30% 线** ⇒ G1（≥15% 墙钟）在 ALU 面大概率不可达，本探针的存在意义之一就是
//      把这句话变成实测数字（tiled 面的访存散射是另一个独立因子）。
//
// ===================== 2. 重排格式（iq3xxs-plane-v1，stride 104B） =====================
// 一块 = 256 权重（8 子块 × 32），字段全部按**自然对齐**落到自己的平面上：
//
//   off  0   gi[64]  码本索引平面：与原生 qs[0..63] **同序逐字节照搬**；gi[k] 管权重 [4k,4k+4)
//   off 64   aux[32] 符号码＋子块 scale 平面：8 子块 × uint32，**逐位照搬原生 aux32 整个字**
//                    （bit31..28 = 4bit 子块 scale，bit[7l..7l+6] = 第 l 组的 7bit 符号码）。
//                    现路核在设备上要把这个字**两个 ushort 拼读**（整块只 2B 对齐），plane 态
//                    它 4B/8B 对齐 ⇒ 一次整字读；dequant 侧的取段表达式与现路**逐字符同**
//                    （`(aux >> (7*l)) & 127` 与 `aux >> 28`），故这是纯搬运、零数值面。
//                    【判例 2026-12-26 主机机检】早期版本把 scale 的 4bit 另立 sc[4] 平面、
//                    aux 只留低 28bit：① 那 4bit 被存两遍 ⇒ 有效位宽 98→102B，违「位宽守恒」；
//                    ② sc@92 与 sg[32B]@64 重叠 ⇒ ib=7 的符号码把 sc 冲花（格式契约机检当场
//                    抓出，fails=825025/6.4M 段）。整字照搬版既守字节又去掉一整类拆包 bug。
//   off 96   d[2]    fp16 块 scale：原生 2 字节**逐位照搬**（数值零改动面）
//   off 98   pad[6]  填充（只为把 stride 抬到 104 = 8×13，让块基址恒 8B 对齐）
//
// 字节账（**守恒机检**见 iq3xxs_plane_bytes_ok()）：
//   原生 98B/块（2+64+32） → plane 104B/块（64+32+2+6 padding）＝ +6.12%，**全部是 padding**；
//   有效位宽 64+32+2 = 104-6 = 98B 与原生逐字段等宽（无一位被摊宽、无一位被存两遍）。
//   派工单「总字节 = 原 block 布局 ± padding」＝满足（+6B padding，-0B 位宽）。
//
// ===================== 3. lane 亲和由（位序设计的论证） =====================
// 现路核（gemv_moe_iq3_xxs_batched.cl）几何 = `gws={cols=n_used*n_tok, M}`、`lws={8,4}`：
// **一个 work-item 独占一整行（K 个权重）的点积**，x 方向的 8 lane 是 8 个**不同列**
// （不同 expert×token 组合），不是 8 个权重。⇒「同一 work-item 读的位在同一字节」才是
// 对本核正确的 lane 亲和定义（派工单原文按 8-lane 布局写，语义在此核落在"同字节"上）：
//   * 一个 8 值组（= 一个符号码管的 8 个权重，恰是 dequant 的最小位段单元）的 8 个符号位
//     必须落在**同一 4 字节字**里 → aux[ib] 一个 uint 读出、`(aux>>(7*l))&127` 寄存器取段，
//     零跨字节；原生布局里这 28bit 与 4bit scale 混在一个 aux32，而 aux32 因为整块只有
//     98B（2B 对齐）在设备上还得**两个 ushort 拼读**——plane 态直接 vload1(uint) 免拼。
//   * 一个子块的 8 个码本索引（管 32 个权重）必须落在**同一 8 字节字**里 → gi 按 8 对齐，
//     每子块 1 次 vload8 拿全 8 个索引（原生是 8 次 LD.U8 逐字节 + 每字节一次地址加）。
//   * 码本取幅值免拆位：`iq3_xxs_grid_image` 是 CL_R/UINT32 image，read_imageui 回一个
//     uint32 再 4 次 shift+and 拆 4 个幅值（每 8 权重 14 条）；plane 臂改用**反打包码本**
//     iq3_xxs_grid8（256×8B：低 4B = iq3xxs_grid 原字节逐位照搬，高 4B 补零），
//     vload8 一次拿 4 个幅值当寄存器分量用，14 条拆位归零。码本由设备核从**同一枚
//     backend 常驻 image** 派生（kernel_moe_iq3xxs_pad_grid），不存在第二份表源。
// 行级 tiled 态（第二因子）：tile = 16 个相邻 m 行 × 整行 K，tile 内按 [sb][r] 排布 ⇒
// 同一 expert（同 col）的相邻 m（同 workgroup 的 y 维、跨 y 的相邻 workgroup）读**连续字节**，
// 对照现路那种「相邻 m 相隔 nblk*98B」的行散射。16 个热专家 gather 的跨专家散射是 u 轴本质
// （16 个不同 expert 的同一 m 行），重排救不了——那是 n1ctrl/n1hot 两配置要分开归因的原因。
//
// ===================== 4. 逐权重 unpack 指令账（估，静态数现路核） =====================
// 口径 = 一个 8 值组（8 权重）的稳态指令，含地址加；`现路` = gemv_moe_iq3_xxs_batched.cl
// 逐行（:89-110），`plane` = 本布局的 gemv_moe_iq3_xxs_plane.cl，`tiled` 与 plane 同账
// （只差块基址 1-2 条，已计入）。FMA 心（db*val、*±1、*y、+sum = 4/权重）**两态同量**，
// 立项 L164 的 86-92%「dequant/FMA」里那半壁 FMA 不在本刀射程（本刀只动存储布局）。
//
//   项                          现路/8权重   plane/8权重
//   aux32 拼装(2×LD.U16+SHL+OR)   1.00          0        （整字对齐读，免两个 ushort 拼）
//   scale 段 (SHR+cvt+3 op)       1.25          1.25     （同式同量：aux>>28 寄存器取段）
//   符号码段 (SHR+AND)            0.50          0.50
//   bsigns (POPCNT+AND+SHL+OR)    0.50          0.50
//   码本索引 (LD.U8 + 地址加)      1.00          0.25     （vload8/子块）
//   码本取幅值 (TEX+地址+14 拆位)  3.50          0.50     （vload8 反打包码本）
//   符号位判定 (ISETP+SEL ×8)     2.00          2.00
//   u2f cvt ×8                    1.00          1.00
//   乘加心 ×8（3 mul + 1 add）    4.00          4.00
//   激活 y（2×read_imagef+地址）   1.00          1.00
//   循环/指针归纳                ~ 1.30        ~ 1.30
//   ----------------------------------------------------
//   合计                         ~16.8         ~12.8     ⇒ 省 ~24%（其中 unpack 部分省 ~45%）
//
// ⇒ 派工单 E 条自设的「plane 态每权重指令数省不到 30% 就如实标注」触发：**本刀估算 ~24%，
//   未达 30%**。G1 ≥15% 若兑现，主要靠 (a) 上面 unpack 段在 Adreno 上的真实调度收益、
//   (b) tiled 面的访存局部性——两者都由三态闸分开归因，本头不许在实测前改写任何数字。
#ifndef GGML_OPENCL_MOE_IQ3_XXS_REPACK_H
#define GGML_OPENCL_MOE_IQ3_XXS_REPACK_H

#include <cstdint>
#include <cstddef>
#include <cstring>

// ---- 格式常量（**与 kernels/gemv_moe_iq3_xxs_plane.cl 里的同名常量必须逐值相同**；
//      设备侧由 SO 建池时的 bytecheck 机检兜住，宿主侧由下面 static_assert 兜住）----
#define IQ3XXS_RAW_BLOCK_BYTES   98    // sizeof(block_iq3_xxs) = 2 + 3*QK_K/8
#define IQ3XXS_PLANE_STRIDE      104   // 8×13：块基址恒 8B 对齐
#define IQ3XXS_PLANE_OFF_GI       0    // 64B 码本索引，8B 对齐 ⇒ 每子块 1×vload8
#define IQ3XXS_PLANE_OFF_AUX     64    // 32B aux32 整字照搬（8×uint32），8B 对齐
#define IQ3XXS_PLANE_OFF_D       96    //  2B fp16（原生字节照搬），2B 对齐
#define IQ3XXS_PLANE_PAD_FIRST   98    // pad[98..103]（6B，纯对齐填充）
#define IQ3XXS_PLANE_PAD_BYTES    6
#define IQ3XXS_GRID8_STRIDE       8    // 反打包码本：每索引 8B（低 4B = 原 uint32 的 4 字节）
#define IQ3XXS_SUBBLOCKS          8    // 256 权重 = 8 子块 × 32
#define IQ3XXS_GROUPS_PER_SB      4    // 子块内 4 个 8 值组

static_assert(IQ3XXS_RAW_BLOCK_BYTES == 2 + 3 * 256 / 8, "iq3_xxs block size drifted");
static_assert(IQ3XXS_PLANE_STRIDE == IQ3XXS_PLANE_OFF_D + 2 + IQ3XXS_PLANE_PAD_BYTES, "plane stride layout drifted");
static_assert((IQ3XXS_PLANE_STRIDE % 8) == 0, "plane stride must keep 8B alignment for vload8");
// 字段互不重叠（2026-12-26 机检判例：sg[32B]@64 与 sc@92 重叠 = 静默冲花符号码）
static_assert(IQ3XXS_PLANE_OFF_GI + 64 <= IQ3XXS_PLANE_OFF_AUX, "gi/aux overlap");
static_assert(IQ3XXS_PLANE_OFF_AUX + 32 <= IQ3XXS_PLANE_OFF_D, "aux/d overlap");
static_assert(IQ3XXS_PLANE_OFF_D + 2 <= IQ3XXS_PLANE_PAD_FIRST, "d/pad overlap");
static_assert(IQ3XXS_PLANE_OFF_GI % 8 == 0 && IQ3XXS_PLANE_OFF_AUX % 8 == 0 &&
              IQ3XXS_PLANE_OFF_D % 2 == 0, "plane field alignment drifted");

// 守恒机检：有效位宽（stride 去掉 padding）必须逐字段等于原生块，且不许偷偷变宽。
// 返回 false = 格式被改坏（调用侧打印 [P13-REPACK] BYTES-FAIL 并禁用该臂）。
inline bool iq3xxs_plane_bytes_ok(size_t * raw_bytes, size_t * plane_bytes) {
    const size_t effective = (size_t)IQ3XXS_PLANE_STRIDE - IQ3XXS_PLANE_PAD_BYTES;
    if (raw_bytes)  { *raw_bytes  = (size_t)IQ3XXS_RAW_BLOCK_BYTES; }
    if (plane_bytes){ *plane_bytes = (size_t)IQ3XXS_PLANE_STRIDE; }
    return effective == (size_t)IQ3XXS_RAW_BLOCK_BYTES
        && IQ3XXS_PLANE_OFF_GI  == 0
        && IQ3XXS_PLANE_OFF_AUX - IQ3XXS_PLANE_OFF_GI == 64   // gi 实占 64B
        && IQ3XXS_PLANE_OFF_D   - IQ3XXS_PLANE_OFF_AUX == 32; // aux 实占 32B
}

// tiled 态行布局：tile = 16 个相邻 m 行 × 整行 K；tile 内 [sb][r] 连续。
// 要求 M % 16 == 0（真形状 gateup M=512 / down M=2048 均满足；否则调用侧退回 plane-only）。
inline size_t iq3xxs_plane_block_index(int e, int m, int sb, int M, int nblk, int tiled) {
    // ⚠ 形参是 **tiled 旗（0=plane-only，非0=tiled）**，不是 SO 侧的 mode（1=plane/2=tiled）：
    //   调用侧必须显式换算 `tiled = (mode == 2)`。直传 mode 会把 plane-only 错当 tiled ——
    //   设备核写 plane 序、宿主按 tiled 序取块 → bytecheck 当场破线（安全失败但功能全废）。
    if (tiled == 0) {
        return ((size_t)e * (size_t)M + (size_t)m) * (size_t)nblk + (size_t)sb;
    }
    const int tile = m >> 4;
    const int r    = m & 15;
    return (((size_t)e * (size_t)(M >> 4) + (size_t)tile) * (size_t)nblk + (size_t)sb) * 16u + (size_t)r;
}

// ---- 权威参考实现：一块 98B → 一块 104B（纯标量，宿主可单测；设备核与此逐位同）----
inline void iq3xxs_plane_repack_block(const uint8_t * raw /*98*/, uint8_t * dst /*104*/) {
    std::memset(dst, 0, IQ3XXS_PLANE_STRIDE);
    // d：逐位照搬（数值零改动面）
    dst[IQ3XXS_PLANE_OFF_D + 0] = raw[0];
    dst[IQ3XXS_PLANE_OFF_D + 1] = raw[1];
    // gi：原生 qs[0..63] 同序逐字节照搬
    std::memcpy(dst + IQ3XXS_PLANE_OFF_GI, raw + 2, 64);
    // aux：8 个 aux32 **整字逐位照搬**（只换位置不换内容 ⇒ dequant 读到的字与现路同一个字）
    std::memcpy(dst + IQ3XXS_PLANE_OFF_AUX, raw + 2 + 64, 4 * IQ3XXS_SUBBLOCKS);
}

// 反打包码本参考实现：256×uint32 → 256×8B（低 4B = 原字节，高 4B = 0）。
inline void iq3xxs_grid8_fill(const uint32_t * grid /*256*/, uint8_t * dst /*2048*/) {
    for (int i = 0; i < 256; ++i) {
        std::memcpy(dst + (size_t)i * IQ3XXS_GRID8_STRIDE, &grid[i], sizeof(uint32_t));
        std::memset(dst + (size_t)i * IQ3XXS_GRID8_STRIDE + 4, 0, 4);
    }
}

// bytecheck：设备产出的 plane 块 vs 本头参考实现。返回不一致字节数（0 = 同源成立）。
inline size_t iq3xxs_plane_check_block(const uint8_t * raw /*98*/, const uint8_t * plane_dev /*104*/) {
    uint8_t ref[IQ3XXS_PLANE_STRIDE];
    iq3xxs_plane_repack_block(raw, ref);
    size_t bad = 0;
    for (int i = 0; i < IQ3XXS_PLANE_STRIDE; ++i) {
        bad += (ref[i] != plane_dev[i]) ? 1u : 0u;
    }
    return bad;
}

#endif // GGML_OPENCL_MOE_IQ3_XXS_REPACK_H
