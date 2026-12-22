// q4_hc_up_mix_f_par.cl — decode 融合 hc 读第三核（k_hc_up_mix_f）的**并行转写**（波3·bit 同值硬门）。
// ============================================================================
// 与 q4_hc_up_mix_f_scalar.cl **逐位 bit 同值**（token 零漂移硬门·GEN8 门槛 414 735 220 735 220 735 220 735）；
//   kernel 函数名沿用 scalar 原名 k_hc_up_mix_f_scalar（新文件沿用同名·shim 映射/kNames[28]/rb_mask/r.bx 零改动·
//   K1 router/gemv_sk 与波2 moe gu/dn 先例）。注册接线＝kFiles[28] q4_hc_up_mix_f_scalar.cl → 本文件（lead 动·本波不动）。
// 病理（hc_family_audit.md §3.3 在案）：scalar 1 work-item/位置·全串行——
//   ① trot（silu×256＋FWHT-128×2 slice×7 stage＋kNorm）每 work-item 冗余重算（trot 仅依赖 t·2048 活跃 item 全同值）
//     → 2048× 冗余；② GEMV 每 d 4c×(4g×64 串行 dot) 全串行；③ launch 折叠 262144 work-item 仅 2048 活跃
//     （99.2% 空转调度税）。本核：workgroup=16 位置·trot __local 共享（128× 冗余）＋FWHT slice/stage lane 并行＋
//     GEMV (d,c,g) 维 256 lane 满映射（每 lane 64 串行 MAC·序关键折叠原样保留串行）。
// ----------------------------------------------------------------------------
// 转写来源（逐字镜像 scalar·运算序逐项对照表见 /tmp/ssd_tier_analysis/hcumix_par_design.md）：
//   核体/助手  = q4_hc_up_mix_f_scalar.cl（q4_f16_to_f32/q4_u8_s8_f 两助手**逐字复制** scalar :28-45；
//                silu/FWHT/GEMV/sigmoid 表达式逐字镜像 scalar :52-85）。
//   CUDA 原核  = q4_hc.cu:426-459 k_hc_up_mix_f（grid D/2×block 256·8 warp：warp<2 silu+FWHT-128 进 shared
//                trot[256]·warp2..7 按 dloc/c 做 GEMV·part[] c 升序和·threadIdx<2 写 x）——本核**不镜像 CUDA 的
//                FP 序**（CUDA 8 码 dot＋32-lane 蝶形 vs scalar 64 串行 dot＋g 串行·scalar-vs-CUDA ~1e-6 序异为
//                既有在案面·hc_family_audit.md §5）；bit 同值门对准**注册 scalar 版**·本核镜像 scalar 串行序。
//   FWHT 参照  = q4_fwht128_scalar.cl（蝶形序逐字镜像 CPU oracle q4_moe_cpu.cpp:213-226·≡ dk::fwht128_warp）。
// ----------------------------------------------------------------------------
// 几何契约（host launch 不变·本核只读 get_group_id/get_local_id）：
//   发射面 shim q4_hc.cu.cpp:947（hc_read_fused_f 第三发）：
//     strata_cl_launch("k_hc_up_mix_f", cl_gx(D/2)×3, cl_gx(256)×3, stream,
//                      t, w_up, hn, hc, D, 1.0f/hc, x)   // 7 实参·序＝.cl 签名序
//   grid=D/2、block=256（q4_hc.cu:951 CUDA 面同构）→ r.bx=0 → lbx=bx=256（dispatch :623）。
//   dispatch 1D 折叠（strata_cl_dispatch.hpp:615-629）：**global[0]=1024×256=262144·local[0]=256**·gy/gz 丢弃。
//   并行映射（新·与 scalar 的 gid=d 映射不兼容→另立映射契约·Part 1 §3.2 纪律）：
//     wg=get_group_id(0)∈[0,1024)·lane=get_local_id(0)∈[0,256)
//     pos_local=lane>>4∈[0,16)·cg=lane&15∈[0,16)·c=cg>>2·g=cg&3
//     d=wg*HC_MIX_POS_PER_GROUP+pos_local
//     active=(d<D)·wg<128 全活跃（128×16=2048=D 恰覆盖·**零空转 workgroup 承载位置**）·wg≥128 整组 idle
//     （active 守卫跳过全部计算相·11 barrier 空走即退）。契约：D%16==0（模型闸 D=2048·见头注 barrier 安全）。
//   相位分解（每 workgroup·11 barrier）：
//     P0 silu   ：lane i∈[0,256) 算 sh_trot[i]（t[i]*inv_hc → v/(1+exp(-v))·scalar :55 逐字）→ B1
//     P1 FWHT   ：lane l<128 领 (slice l>>6·pair l&63)·7 stage（hh=1..64）每 stage 1 蝶形对·stage 间 barrier
//                 （stage 内每元素恰一 lane 读写→无 stage 内同步·bit 安全·audit §3.1 同论证）→ B2..B8（7 个）
//     P2 kNorm  ：lane i<256 sh_trot[i]*=kNorm（scalar :66 逐字·逐元素）→ B9
//     P3 GEMV   ：lane (d,c,g) 算 64 串行 dot s＋eff（scalar :71-80 逐字）→ sh_s/sh_eff[lane] → B10
//     P4 g 归约 ：g==0 lane（64 个）按 g 升序 acc+=eff*s（scalar :81 逐字）→sigmoid（:83 前段）→×hn →
//                 sh_part[pos_local*4+c] → B11
//     P5 c 和   ：(g==0&&c==0) lane（16 个）按 c 升序 sum+=（scalar :83 后段）→ x[d]=sum/hc（:85）
//   序关键串行面（保留·量小·audit §3.3）：g 升序 acc 折叠（4 项）＋c 升序 sum 折叠（4 项）＋64 串行 dot——
//     三处均原样保留 scalar 序·不拆（拆之无益且有漂移风险）。
// ----------------------------------------------------------------------------
// 序镜像（bit 同值硬门论证·详见 hcumix_par_design.md 逐项对照表）：
//   scalar 每值运算序（全裸 mul/add/div·**无 fma**·options="" 无收缩·q4_cl_rt.hpp:101）：
//     silu   ：v=t[i]*inv_hc; v/(1.0f+exp(-v))
//     FWHT   ：stage hh=1,2,4,..,64·v[j]=a+c / v[j+hh]=a-c（每元素每 stage 恰一更新·stage 序固定）·末乘 kNorm
//     GEMV   ：eff=Dh*(sbp[2+g]/255.0f); s=Σ_{j=0..63} 串行左折叠 s+=u8*trot; acc+=eff*s（g=0..3 升序）
//     输出   ：sum+=sigmoid(acc)*hn（c=0..3 升序）; x[d]=sum/(float)hc
//   本核：每值由**同一 lane 以同一表达式同一序**计算——FWHT lane 并行只改「谁算」不改「算什么/按什么序」
//     （stage 内元素独立·stage 间 barrier 保序·蝶形对 j=(p/hh)*2hh+p%hh 枚举＝scalar i/j 双重循环枚举的
//     双射·每对恰一 lane）；GEMV lane 领 (d,c,g) 三元组·64 dot 内环串行（=scalar 内环序）·g/c 折叠由
//     单 lane 按升序串行（=scalar 外环序）。sh 存读保真（__local float 32-bit 精确·round-trip 无精度损失）。
//   **裸 mul+add 镜像**：scalar `acc += eff * s` = mul（舍入）+add（舍入）双舍入·本核同式同序（**非** fma·
//     **非**存乘积模板——fma 单舍入≠双舍入·波2 硬约束②同纪律反向应用：scalar 裸乘加→par 必须裸乘加）。
// ----------------------------------------------------------------------------
// sh 尺寸契约：sh_trot[256]＋sh_s[256]＋sh_eff[256]＋sh_part[64] = (256+256+256+64)×4B = **3256B/组**
//   （< 波2 moe_gu sh 2KB×2 同量级·Adreno 本地存安全）。索引界：pos_local<16·c<4·g<4·lane<256·
//   d=wg*16+pos_local 仅 active（d<D）解引用→无越界。
// barrier 安全：11 barrier（B1 silu 后·B2..B8 FWHT 7 stage 各一·B9 kNorm 后·B10 s/eff 后·B11 sh_part 后）
//   全在 active 守卫**外**·无早退·无 lane 分歧分支——计算相（P0/P1/P2/P3）active 守卫、P4/P5 附加 g==0/c==0
//   子集守卫·idle lane/组（d≥D）不写 sh 亦不读·直达 barrier → 全 256 lane 到达无死锁。
//   sh 无未初始化读：①active 组内一致契约（D%HC_MIX_POS_PER_GROUP==0·模型闸 D=2048=128×16 恰整除·wg≤127
//   全 active/wg≥128 全 idle）→ 守卫按组全有全无：active 组 P0 写满 sh_trot[0..255] 后 FWHT/GEMV 读集合
//   全在写集合内（B1/B9/B10/B11 barrier 保跨 lane 可见）；idle 组全相跳过（不写不读）。②若未来 D 变更致
//   D%16≠0 → 混合 active 组会出现 FWHT 读未初始化元素——契约破坏·须重设计（风险项在案）。
//   out 单写者：x[d] 仅 P5 (g==0&&c==0&&active) lane 写·
//   d=wg*16+pos_local 跨组不交·组内 pos_local 唯一→每 d 恰一写者（out-of-place·x 纯写全覆写·rb_mask=1<<6 不变）。
// 可移植性：OpenCL C 1.2 核心——fp16 D 解码用 as_float/位操作 + ldexp；exp 为核心内建（同 scalar :22-23 注）。
//   host NVIDIA（GB10 ICD）与 K90/K40 Adreno 同编同跑。64 位纪律：源码零 long long/uint64_t 类型名·
//   off 合成 size_t（Adreno tier-3 判例·scalar :71 同）。
// ============================================================================

#define HC_MIX_POS_PER_GROUP 16   // 组内位置数（GEMV 相 16d×4c×4g=256 lane 满映射·128 组×16=2048=D 恰覆盖）

// fp16（ushort 位型）→ fp32，位操作 + ldexp，OpenCL 核心函数（无 cl_khr_fp16 依赖）。
// 逐字复制 q4_hc_up_mix_f_scalar.cl:28-39。
static inline float q4_f16_to_f32(ushort h) {
    const uint s = ((uint)h >> 15) & 1u;
    const uint e = ((uint)h >> 10) & 0x1Fu;
    const uint m = (uint)h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s << 31);            // ±0
        const float f = ldexp((float)m, -24);             // 次正规：m * 2^-24（float 内精确）
        return s ? -f : f;
    }
    if (e == 0x1Fu) return as_float((s << 31) | (0xFFu << 23) | (m << 13));   // inf / nan
    return as_float((s << 31) | ((e + 112u) << 23) | (m << 13));              // 正规：指数域 +112（-15+127）
}

// uchar 字节 → int8 值（float），显式符号扩展（规避 char 有义性歧义）。
// 逐字复制 q4_hc_up_mix_f_scalar.cl:42-45。
static inline float q4_u8_s8_f(uchar b) {
    const int v = (int)b;
    return (float)(v < 128 ? v : v - 256);
}

// decode 融合 hc 读第三核（t → silu → FWHT-128 → up GEMV → sigmoid → 分支均值 → x）·并行转写。
//   组＝16 位置×256 lane；trot 组内 __local 共享（FWHT slice/stage lane 并行）；GEMV (d,c,g) 维 lane 并行、
//   g/c 两处序关键折叠由单 lane 按 scalar 升序串行保留。ABI 7 参逐字＝scalar :47-48（shim 实参序逐位一致）。
//   t = 激活 [256]（k_s8_split2f out_a）；wu = up 权 [hc*D, 262B/行]；hn = [hc*D]；x = 输出 [D]。
kernel void k_hc_up_mix_f_scalar(global const float* t, global const uchar* wu, global const float* hn,
                                 int hc, int D, float inv_hc, global float* x) {
    const int wg        = get_group_id(0);      // ∈ [0, 1024)
    const int lane      = get_local_id(0);      // ∈ [0, 256)
    const int pos_local = lane >> 4;            // lane/16 ∈ [0,16)  组内位置号
    const int cg        = lane & 15;            // lane%16 ∈ [0,16)  行内 (c,g) lane 号
    const int c         = cg >> 2;              // ∈ [0,4)
    const int g         = cg & 3;               // ∈ [0,4)
    const int d         = wg * HC_MIX_POS_PER_GROUP + pos_local;
    const int active    = (d < D) ? 1 : 0;      // 越界组 idle（barrier 仍到·无早退·见头注）

    __local float sh_trot[256];                 // FWHT 中转（silu→FWHT→kNorm·组内共享）
    __local float sh_s   [256];                 // GEMV 相 [lane] = (d,c,g) 64-dot 部分和 s
    __local float sh_eff [256];                 // GEMV 相 [lane] = (d,c,g) 有效尺度 eff
    __local float sh_part[64];                  // g 归约相 [pos_local*4+c] = sigmoid(acc)*hn

    // P0 silu（＝scalar :55 逐字·lane i 算元素 i·v=t[i]*inv_hc 裸 mul·v/(1+exp(-v)) 裸 div）
    //   active 守卫：idle wg（wg≥128·D=2048 契约下 active 组内一致）跳过 → 免 896 组×256 浪费 exp。
    if (active) {
        const int i = lane;                     // ∈ [0,256) 恰满映射
        const float v = t[i] * inv_hc;
        sh_trot[i] = v / (1.0f + exp(-v));
    }
    barrier(CLK_LOCAL_MEM_FENCE);               // B1：silu 写后→FWHT 读前（跨 lane 读需同步·idle 组也到达）

    // P1 FWHT-128×2 slice（＝scalar :56-65 蝶形序逐字·lane l<128 领 (slice·pair)·7 stage·stage 间 barrier）
    //   枚举双射：scalar (i=0; i<128; i+=2hh)(j=i; j<i+hh) 对 (j, j+hh) ↔ 本核 p=l&63：
    //   j=(p/hh)*2hh+p%hh（hh 为 2 的幂→整除/取模精确）。stage 内每元素恰属一蝶形对、恰一 lane 读写
    //   （a/c 读先于写·j 与 j+hh 异 lane 写不交）→ stage 内无同步需求；stage 序固定→B2..B8 保 stage 间序。
    for (int hh = 1; hh < 128; hh <<= 1) {
        if (active && lane < 128) {             // active 守卫同 P0（idle wg 不读未初始化 sh_trot）
            const int sl = lane >> 6;           // slice ∈ {0,1}（lane 0..63→sl0·64..127→sl1）
            const int p  = lane & 63;           // pair ∈ [0,64)
            const int j  = (p / hh) * (2 * hh) + (p % hh);
            const float a = sh_trot[sl * 128 + j];
            const float cc = sh_trot[sl * 128 + j + hh];
            sh_trot[sl * 128 + j]        = a + cc;    // ＝scalar :61 同式
            sh_trot[sl * 128 + j + hh]   = a - cc;    // ＝scalar :62 同式
        }
        barrier(CLK_LOCAL_MEM_FENCE);           // B2..B8：stage 间同步（hh=1..64 共 7 stage 各一）
    }

    // P2 kNorm（＝scalar :66 逐字·逐元素 lane i 自读自写·B8（FWHT 末 stage 后 barrier）保 FWHT 写→kNorm 读可见）
    if (active) {
        const float kNorm = 0.08838834764831845f;   // kNorm128, q4_codec.hpp:40
        const int i = lane;                     // ∈ [0,256) 恰满映射
        sh_trot[i] = sh_trot[i] * kNorm;
    }
    barrier(CLK_LOCAL_MEM_FENCE);               // B9：kNorm 写后→GEMV 读前

    // P3 GEMV 点积相（＝scalar :71-80 逐字·lane 领 (d,c,g)·64 串行 dot 内环序＝scalar 内环序）
    if (active) {
        const size_t row = (size_t)c * (size_t)D + (size_t)d;
        const global uchar* sbp = wu + row * 262u;
        const ushort du = (ushort)((ushort)sbp[0] | ((ushort)sbp[1] << 8));   // 小端 fp16 D
        const float Dh = q4_f16_to_f32(du);
        const float eff = Dh * ((float)sbp[2 + g] / 255.0f);                  // ＝scalar :77 同式（裸 div+mul）
        const global uchar* cp = sbp + 6 + g * 64;
        float s = 0.0f;
        for (int j = 0; j < 64; ++j) {                                         // j 串行（＝scalar :80 内环序）
            s += q4_u8_s8_f(cp[j]) * sh_trot[g * 64 + j];                      // ＝scalar :80 同式（裸 mul+add）
        }
        sh_s[lane]   = s;                                                      // 存（__local float 精确·round-trip 保真）
        sh_eff[lane] = eff;
    }
    barrier(CLK_LOCAL_MEM_FENCE);               // B10：s/eff 写后→g 归约读前（全 lane 到·含 idle）

    // P4 g 归约相（＝scalar :81 acc+=eff*s g 升序＋:83 前段 sigmoid×hn·单 lane 串行＝scalar 外环序·裸 mul+add）
    if (active && g == 0) {
        float acc = 0.0f;
        for (int gg = 0; gg < 4; ++gg) {                                        // g 升序（＝scalar :76 外环序）
            acc += sh_eff[lane - g + gg] * sh_s[lane - g + gg];                 // lane-g+gg＝同 (d,c) 的 (g=gg) lane
        }
        const float sig = 1.0f / (1.0f + exp(-acc));                            // ＝scalar :83 sigmoidf 逐字
        sh_part[pos_local * 4 + c] = sig * hn[(size_t)c * (size_t)D + (size_t)d]; // ＝scalar :83 同式（裸 mul）
    }
    barrier(CLK_LOCAL_MEM_FENCE);               // B11：sh_part 写后→c 和读前（全 lane 到·含 idle）

    // P5 c 和相（＝scalar :83 后段 c 升序左折叠＋:85 /hc·单 lane 串行＝scalar 外环序·out 单写者）
    if (active && g == 0 && c == 0) {
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) {                                         // c 升序（＝scalar :70 外环序）
            sum += sh_part[pos_local * 4 + cc];                                  // ＝scalar :83 同式（裸 add）
        }
        x[d] = sum / (float)hc;                                                  // ＝scalar :85 同式（裸 div）
    }
    // 无尾 barrier：P5 后无 sh 读（kernel 末·idle lane 与此 lane 同达此处即退·无竞争面）
}
