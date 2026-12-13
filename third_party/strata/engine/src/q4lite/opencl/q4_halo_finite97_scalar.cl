// q4_halo_finite97_scalar.cl — WP2.3 F1 批次三：serve-loop 有限性检查 k_halo_finite97 的标量变体。
// ============================================================================
// 转写来源（CUDA 原核，逐字镜像）：
//   kernel 体   = src/q4lite/q4_engine.cu:222-226（k_halo_finite97）
//   发射点      = src/q4lite/q4_engine.cu:2332（k_halo_finite97<<<n_logits, 256, 0, s>>>，
//                 STRATA_HALO_Q4：serve loop 对返回 argmax 的行做「每 97 个 logit 查一次」的有限性
//                 检查，免 logits D2H；发射前 cudaMemsetAsync(d_fin, 0, ...) = flag 预 0，:2330-2331）
//   语义        = 对每一行（blockIdx.x = row）的步长 97 子采样集 {t*97 + k*blockDim.x*97}
//                 （t = threadIdx.x ∈ [0,256)，k = 0,1,...）逐元素 isfinite；任一非有限 → flag[0] = 1。
//                 flag 为单 int（全行共享），发射前预 0（host 侧 memset）→ 输出 ∈ {0, 1}。
// CPU oracle（位一致参照）：host 侧对同一子采样集做 std::isfinite 判定（ harness 内联，无既有 cpu:: 体
//   ——有限性检查是控制面而非数学核，oracle = isfinite 语义直译）；判据 = flag 位一致（0/1）。
// 语义保真（逐条）：
//   1. 子采样索引 i = tid*97，步进 bdim*97（bdim = get_local_size(0) = 256，host 端 ndrange local）
//      ——逐字镜像 :224-225 的 for（i = threadIdx.x*97; i < V; i += blockDim.x*97）。
//   2. isfinite(x)：OpenCL C 内建（与 CUDA isfinite 同 IEEE 语义：非 inf 非 nan）。设备声明面 =
//      --probe-math 实跑（host + K40）；若某面 isfinite 无声明路径 → 位检 fallback
//      （(as_uint(x) & 0x7F8000u... 指数全 1 = inf/nan = 非有限）逐元素同判，登记文档 §2 映射）。
//   3. flag[0] = 1 多线程同值写（benign race）：CUDA 原核即非 atomic 同值写（:225），全线程只写 1，
//      结果确定性（任一写者命中 → 1；无写者 → 预 0 的 0）。OpenCL 侧逐字镜像（非 atomic），
//      determinism 腿实证（同参数二次运行位一致）。
// 可移植性：OpenCL C 1.2 核心（isfinite 为内建；无扩展依赖）。几何忠实原核：grid.x = n_logits（行），
//   block.x = 256 → OpenCL 1D ndrange global=(n_logits × 256) / local=(256)：每 workgroup = 256 线程 =
//   1 行，get_group_id(0) = blockIdx.x = 行号，get_local_id(0) = threadIdx.x ∈ [0,256)。CUDA 原核无行
//   界检（grid 精确 = n_logits）；OpenCL ndrange 精确发射同构（global 为 local 整倍数），无尾部 item →
//   无早退/钳位差异面（与批次一 fwht128 的尾部块处理不同：本核 grid 即行数，无 (n+3)/4 型取整）。
// 纪律：不改数学（isfinite 判定 + 同值 flag 写）；不改子采样序（i = tid*97 起、步长 bdim*97）；
//   flag 预 0 由 host 端 buffer 清零承担（镜像 cudaMemsetAsync :2331）。
// ============================================================================

kernel void k_halo_finite97_scalar(global const float* lg, int V, global int* flag) {
    const int row = get_group_id(0);               // = blockIdx.x（行号；1 workgroup = 1 行）
    const int tid = get_local_id(0);               // = threadIdx.x ∈ [0, 256)
    const int bdim = get_local_size(0);            // = blockDim.x = 256（host ndrange local 给定）
    const size_t base = (size_t)row * (size_t)V;   // 行基址（lg 行距 = V，无 padding）
    for (int i = tid * 97; i < V; i += bdim * 97) {
        if (!isfinite(lg[base + (size_t)i])) {
            flag[0] = 1;                           // 同值写（benign race，镜像 :225 非 atomic）
        }
    }
}