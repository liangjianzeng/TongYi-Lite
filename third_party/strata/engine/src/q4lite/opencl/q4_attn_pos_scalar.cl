// ============================================================================
// q4_attn_pos_scalar.cl — a2-attn-kv 批（2026-12-13）：attn 位置/step 记录族三核的标量转写。
// ============================================================================
// 转写来源（CUDA 原核，均 src/q4lite/q4_attn.cu）：
//   [1] decode_pos_kernel   = :885-895（decode step 路：pos[16] 填充 + steps 单记录；
//       launch :916 <<<1, 32>>>。实参序 = (pos, steps, p, budget, ixb)。
//       i = threadIdx.x；i<16 → pos[i]=p；i==0 → steps 四元组 {pos, n_kv, n_bid, width}）。
//   [2] win_pos_kernel      = :974-987（窗口路：pos_q/pos_k/pos_i 三缓冲 + steps 记录；
//       launch :1040 <<<4, 256>>>。实参序 = (s(AttnShape 按值结构体 32B), pos_q, pos_k, pos_i,
//       steps, pos0, n)。i = blockIdx.x*blockDim.x + threadIdx.x ∈ [0,1024)；
//       kAttnVerifyWideMax = 64（q4_attn.hpp:49）→ 界 64*16 = 1024 恰覆盖）。
//       AttnShape（q4_attn.hpp:39-47）布局 = 8 int 顺序：nh, nkv, hd, n_rot, ixh, ixd, ixb,
//       ix_budget（成员函数不入布局；shim 按值拷 32B → .cl 同布局 POD 镜像）。
//   [3] commit_pos_kernel   = :1019-1022（commit 路：posc[t] = t<*keep ? steps[t*4+0] : -1；
//       launch :1143 <<<1, 64>>>。实参序 = (posc, steps, keep, n)；keep = device 指针解引用）。
// 坏核根因（replay）：三核均纯元素级（无 shared/shfl/syncthreads/atomic）——replay 数值正确，
//   注册收益 = GPU 腿性能（3/3/1 miss）。step 记录四元组索引 = qsa.hpp:161-165
//   （kStepPos=0, kStepNKv=1, kStepNBid=2, kStepWidth=3, kStepCount=4）。
// 几何映射（注册后 shim 1D 折叠）：
//   [1] <<<1,32>>> → global=32、local=32 单 workgroup → i = get_local_id(0)；
//   [2] <<<4,256>>> → global=1024、local=256；核内 i 本就是 1D 展开式
//       blockIdx.x*B+threadIdx.x = get_global_id(0)（1:1 精确）；
//   [3] <<<1,64>>> → global=64、local=64 单 workgroup → t = get_local_id(0)。
// 可移植性：OpenCL C 1.2 核心（min 整型面/结构体按值参——无扩展、无 subgroup）。
// ============================================================================

// AttnShape（q4_attn.hpp:39-47）的 POD 镜像：8 int 同序同布局（32B）。
typedef struct {
    int nh;
    int nkv;
    int hd;
    int n_rot;
    int ixh;
    int ixd;
    int ixb;
    int ix_budget;
} q4_a2_AttnShape;

// [1] decode_pos_kernel（q4_attn.cu:885）。
kernel void k_decode_pos_scalar(global int* pos, global int* steps, int p, int budget, int ixb) {
    const int i = (int) get_local_id(0);            // <<<1,32>>>：单 workgroup
    if (i < 16) pos[i] = p;
    if (i == 0) {
        const int n_kv = p + 1;
        steps[0] = p;                               // kStepPos
        steps[1] = n_kv;                            // kStepNKv
        steps[2] = n_kv / ixb;                      // kStepNBid
        steps[3] = min(n_kv, budget + n_kv % ixb);  // kStepWidth
    }
}

// [2] win_pos_kernel（q4_attn.cu:974）。
kernel void k_win_pos_scalar(q4_a2_AttnShape s, global int* pos_q, global int* pos_k, global int* pos_i,
                             global int* steps, int pos0, int n) {
    const int i = (int) get_global_id(0);           // <<<4,256>>> 折叠：blockIdx.x*256+threadIdx.x
    const int wide = 64 * 16;                       // kAttnVerifyWideMax * 16 = 1024（恰覆盖 global）
    if (i < wide) pos_q[i] = pos0 + min(i / s.nh, n - 1);
    if (i < wide) pos_k[i] = pos0 + min(i / s.nkv, n - 1);
    if (i < wide) pos_i[i] = pos0 + min(i / s.ixh, n - 1);
    if (i < n) {
        const int n_kv = pos0 + i + 1;
        int* r = steps + (size_t) i * 4;
        r[0] = pos0 + i;                            // kStepPos
        r[1] = n_kv;                                // kStepNKv
        r[2] = n_kv / s.ixb;                        // kStepNBid
        r[3] = min(n_kv, s.ix_budget + n_kv % s.ixb);   // kStepWidth
    }
}

// [3] commit_pos_kernel（q4_attn.cu:1019）。
kernel void k_commit_pos_scalar(global int* posc, global const int* steps, global const int* keep, int n) {
    const int t = (int) get_local_id(0);            // <<<1,64>>>：单 workgroup
    if (t < n) posc[t] = t < *keep ? steps[(size_t) t * 4 + 0] : -1;
}