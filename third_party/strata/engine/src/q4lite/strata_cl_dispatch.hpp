#pragma once
// strata_cl_dispatch.hpp — WP2.2 engine 集成点（launch 拦截面）最小面（lead 2026-12-12 14:1x）。
// 机制：shim --cl 模式把 launch 面改写为 STRATA_CL_LAUNCH(name, grid, block, stream, args...)；
//   分发规则 = 注册表命中（name → .cl kernel + block 尺寸）且 clrt 已初始化 → cl enqueue 面；
//   否则 host replay 面（_host 实现体，shim --cl 模式同时生成）。
// 指针面 = STRATA_CL_REGISTER_MEM(raw_ptr → cl_mem) 注册表（engine cl 分配面回填；未注册指针 = host 面回退）。
// 注册表 = 手写面（7 件已转写 .cl + 测试件；自动签名提取 = 后续批次裁决面）。
#include "q4_cl_rt.hpp"
#include <cstdint>
#include <unordered_map>
#include <cstdlib>
#include <vector>
#include <type_traits>
#include <utility>

namespace strata::q4lite::clrt {

void strata_cl_stats_dump();   // 前置声明（ClRuntime::init 的 atexit 挂接用；定义见 g_clrt 后）

struct ClKernelReg {
    std::string cl_file;    // .cl 源路径（CLDIR 相对或绝对）
    std::string cl_kernel;  // kernel 名
    size_t bx = 0, by = 0, bz = 0;  // block 尺寸（launch 面给定；0 = 用 launch 传入 block）
    // P1 回读掩码（2026-12-13 lead，用户裁决「dispatch 加可选回读掩码」）：bit i = 1 → 回读指针实参 i；
    //   rb_mask == 0（默认）→ 回读全部注册指针参（既有行为，逐核不变）。triad 只声明输出参 index，
    //   pool/hostblk/ring/pair_tab/e8p + 输入参只读 → 跳其回读（省 sec4 3GiB + ring 404MiB 每次发射 D2H 税）。
    unsigned rb_mask = 0;
};

struct ClRuntime {
    Context ctx;
    bool ready = false;
    // gap2/gap3 覆盖插桩（lead 2026-12-13 agent-41，scout §2.2-2 路线 B 制度化伴侣）：STRATA_CL_DEBUG
    // 环境变量闸（init 期缓存一次，热路零 getenv）。debug=true → strata_cl_launch 每发射按 kernel 名
    // 计 hit（cl enqueue 全腿成功）/ miss（任一 gate 失败落 <name>_host replay）；进程退出时
    // strata_cl_stats_dump（atexit 挂接一次）打全表 → 真机一轮 decode 即见"哪些核真走了 OpenCL、
    // 哪些静默 replay"，不用猜（no_reg/arg_fail 逐发 stderr 行仍在，计数面是汇总视角）。
    bool debug = false;
    bool wb_enable = true;      // F1 写同步面闸（STRATA_CL_NO_WB 关闭 → 回退 P1 前行为，二分崩溃面用）
    size_t max_mem_alloc = 0;   // CL_DEVICE_MAX_MEM_ALLOC_SIZE（init 期查询）；tiering 钳 vram budget（sec4_ 单块 cl_mem 上限）
    struct ClNameStats { unsigned long long hit = 0, miss = 0; };
    std::unordered_map<std::string, ClNameStats> stats;
    std::unordered_map<std::string, ClKernelReg> regs;
    std::unordered_map<std::string, Program> progs;
    std::unordered_map<void*, std::pair<cl_mem, size_t>> mems;  // 裸指针 → (cl_mem, 注册字节数)；字节数 = 回读面用（见下）

    bool init(std::string* err = nullptr) {
        if (!ctx.init(err)) return false;
        ready = true;
        debug = getenv("STRATA_CL_DEBUG") != nullptr;
        wb_enable = getenv("STRATA_CL_NO_WB") == nullptr;
        cl_ulong ma = 0;   // 单块 cl_mem 上限：Adreno 上 sec4_ 3GiB USE_HOST_PTR 实测 CL_INVALID_BUFFER_SIZE(-61)，tiering 须钳到它以下
        clGetDeviceInfo(ctx.dev0(), CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(ma), &ma, nullptr);
        max_mem_alloc = static_cast<size_t>(ma);
        if (debug) fprintf(stderr, "CLDBG cl_max_mem_alloc=%zu MiB\n", max_mem_alloc >> 20);
        if (debug) {   // 退出汇总挂接（一次；单派发线程模型，无锁面）
            static bool hooked = false;
            if (!hooked) { hooked = true; std::atexit(&strata_cl_stats_dump); }
        }
        return true;
    }
    void register_mem(void* p, cl_mem m, size_t bytes) { mems[p] = {m, bytes}; }
    cl_mem find_mem(const void* p) const {
        auto it = mems.find(const_cast<void*>(p));
        return it == mems.end() ? nullptr : it->second.first;
    }
    Program* prog_for(const ClKernelReg& r) {
        auto it = progs.find(r.cl_file);
        if (it != progs.end()) return &it->second;
        FILE* f = fopen(r.cl_file.c_str(), "rb");
        if (!f) return nullptr;
        std::string src;
        char buf[8192];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) src.append(buf, n);
        fclose(f);
        Program p;
        std::string err;
        if (!p.build(ctx, src, &err)) return nullptr;
        auto res = progs.emplace(r.cl_file, std::move(p));
        return &res.first->second;
    }
};

inline ClRuntime& g_clrt() {
    static ClRuntime rt;
    return rt;
}

// per-name 计数面（STRATA_CL_DEBUG 闸；debug=false 时单次 bool 读即返，热路成本可忽略）。
// hit = cl enqueue 全腿成功（含回读+finish）；miss = 任一 gate 失败（not_ready/no_reg/prog_fail/
// make_fail/arg_fail/launch_fail/readback）→ 该发射落 <name>_host replay。
inline void cl_stat(const char* name, bool hit) {
    ClRuntime& rt = g_clrt();
    if (!rt.debug) return;
    auto& s = rt.stats[name];
    if (hit) ++s.hit; else ++s.miss;
}

// 退出汇总（atexit 挂接于 ClRuntime::init，debug 闸内）：全名表 hit/miss 打 stderr。
// 读数语义：miss>0 且 hit=0 = 该核全量静默 replay（注册缺失或 buffer 漏注册）；
// hit>0 且 miss>0 = 部分发射漏（典型 = 某参数指针未注册 → arg_fail 面）；
// 表外名 = 从未进过 strata_cl_launch 的注册核（或 launch 名与注册名不同）。
inline void strata_cl_stats_dump() {
    ClRuntime& rt = g_clrt();
    if (!rt.debug) return;
    fprintf(stderr, "CLDBG stats begin: %zu names (hit=cl-enqueue, miss=replay)\n", rt.stats.size());
    for (const auto& kv : rt.stats)
        fprintf(stderr, "CLDBG stat %-32s hit=%llu miss=%llu\n", kv.first.c_str(), kv.second.hit, kv.second.miss);
    fprintf(stderr, "CLDBG stats end\n");
}

// MoE triad arena bases (scout-pairtab §5): the .cl k_moe_gu/dn/act_scalar kernels address routed experts via
// (pool, hostblk, ring, pair_tab).  pool = sec4_ (registered at the q4_tier.cu alloc site), hostblk = h_sec4_,
// ring = the SSD ring (q4_ssd_tier.cu), pair_tab = the per-layer pair table (q4_engine.cu).  Each registration
// site sets its own base once; the generated shim's triad launch-arg remap (cu_to_cpu_shim.py) reads these so
// the .cl kernels' pool/hostblk/ring/pair_tab args resolve by pointer.  Declared here because strata_cl_force.hpp
// force-includes this header into every TU (including the generated shims).
extern uint8_t* g_moe_hostblk;
extern uint8_t* g_moe_ring;
extern uint32_t* g_moe_pair_tab;

// gap3 分配面回填 helper：把引擎 host buffer 注册为 cl_mem（USE_HOST_PTR；探针实测 Adreno 650/740 可行面，
// 代价 = 驱动拷贝税，留 Stage 2 性能项）。调用点 = 分配面（尺寸已知处）——launch 点 cl_set_arg 只拿裸指针
// 拿不到尺寸，故注册必须落分配面。注册成功 → cl_set_arg find_mem 命中走 cl enqueue；未注册/失败 →
// find_mem 回 nullptr → host 回退（零退化，与既有 replay 面同构）。
inline bool cl_reg_host_buf(void* ptr, size_t bytes) {
    ClRuntime& rt = g_clrt();
    if (!rt.ready || !ptr || bytes == 0) {
        if (rt.debug) fprintf(stderr, "CLDBG reg_skip ptr=%p bytes=%zu ready=%d\n", ptr, bytes, (int)rt.ready);
        return false;
    }
    cl_int e = CL_SUCCESS;
    cl_mem m = clCreateBuffer(rt.ctx.ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, bytes, ptr, &e);
    if (!m || e != CL_SUCCESS) {
        if (rt.debug) fprintf(stderr, "CLDBG reg_fail ptr=%p bytes=%zu err=%d\n", ptr, bytes, e);
        return false;
    }
    rt.register_mem(ptr, m, bytes);
    if (rt.debug) fprintf(stderr, "CLDBG reg_ok ptr=%p bytes=%zu\n", ptr, bytes);
    return true;
}

// 单缓冲 host→device flush（agent-51 GDN 缓冲注册面，2026-12-13，lead 派单批准）：把 ptr 现值显式灌入
//   其注册 cl_mem。用途 = gdn_state_reset（reset()/reset_slot() 中途 host memset，q4_mixers_fn.cu）：
//   cudaMemsetAsync = 纯 host memset（cuda_runtime.h:195）→ 拷贝语义 ICD（K90/Adreno USE_HOST_PTR 面，
//   E1 探针/F1 实证 host 写不自动落 cl_mem）下对 cl_mem 不可见；GDN 核 rb_mask 置 state 位（写同步跳
//   state，见注册表注记）时，中途 reset 后「launch 前 cl_mem state == host state」不变量被破 → 下一
//   发射读旧 state。本 helper 在 reset 后显式恢复该不变量。未注册/未 ready/空 → false（零退化：
//   rb_mask=0 的核写同步面本就覆盖；置位核的唯一 host 写面 = gdn_state_reset）。失败不阻断。
inline bool cl_flush_host_buf(void* ptr, size_t bytes) {
    ClRuntime& rt = g_clrt();
    if (!rt.ready || !ptr || bytes == 0) return false;
    auto it = rt.mems.find(ptr);
    if (it == rt.mems.end()) return false;
    const size_t wb = bytes < it->second.second ? bytes : it->second.second;   // 注册字节数为权威面
    cl_int e = clEnqueueWriteBuffer(rt.ctx.q, it->second.first, CL_TRUE, 0, wb, ptr, 0, nullptr, nullptr);
    if (e != CL_SUCCESS && rt.debug) fprintf(stderr, "CLDBG flush_fail ptr=%p err=%d\n", ptr, (int)e);
    return e == CL_SUCCESS;
}

// 指针实参脱 cv 取注册表键/回读目标（2026-12-12 cl-gap-build）：kernel 实参可为 const volatile int* /
//   const volatile float4* 等非常规指针；reinterpret_cast/static_cast 脱 volatile 非法（编译崩根因），
//   const_cast 脱 volatile/const + static_cast 换 void* 点指针合法。非指针实参不走此面（is_pointer 分支内）。
template <class T>
inline void* cl_arg_key(const T& v) {
    using PT  = typename std::remove_pointer<T>::type;
    using PTc = typename std::remove_const<typename std::remove_volatile<PT>::type>::type;
    return static_cast<void*>(const_cast<PTc*>(v));
}

// 参数面：指针 = cl_mem 查表（未注册 → nullptr → host 回退由调用方判）；标量 = 值拷贝。
// null 指针面（2026-12-13 cl-null-arg agent-35，lead 施工令）：launch 实参可为 null——gdn
//   n_keep/xq（nullptr 字面量 → std::nullptr_t，is_pointer_v=false 走标量支 1 字节 set →
//   CL_INVALID_ARG_SIZE）与 norm_rope mtab（mrope_table() 类型化 const int32_t*，纯文本模型
//   运行值为 null → find_mem(nullptr) miss → arg_fail）。两路皆败 → 整发射落 replay（warp 核坏）。
//   解 = null 指针/nullptr_t → set NULL cl_mem（kernel 侧运行时判空——tier-2 .cl 已按此语义
//   oracle 验证：gdn ALL_OUT/Q 推断、norm_rope mtab/rt.cos 判空，build/gdn_norm_replay_test
//   含 mtab=null plain 路 PASS）。host NVIDIA ICD 实证 set NULL cl_mem 可行（同测试 mz=nullptr
//   路）；Adreno 设备面待集成后实证。cl_readback_arg 对 null 指针天然 null-safe（find miss
//   → skip，:108-109）。未注册**非空**指针行为不变（仍 miss → false → replay）。
template <class T> inline bool cl_set_arg(Kernel& k, cl_uint idx, const T& v) {
    if constexpr (std::is_pointer_v<T>) {
        if (v == nullptr) {                      // 类型化 null 指针 → NULL cl_mem（8B 指针面）
            cl_mem null_m = nullptr;
            return k.set(idx, &null_m, sizeof(cl_mem)) == CL_SUCCESS;
        }
        cl_mem m = g_clrt().find_mem(cl_arg_key(v));
        if (!m) {
            // 2026-12-13 lead 诊断：triad arg_fail 定位面——打首个失败实参的 idx 与裸指针，与上方
            // strata_cl_launch 的 "CLDBG arg_fail <name>" 相邻即得 核名+idx+ptr 三元组。
            if (g_clrt().debug) fprintf(stderr, "CLDBG set_arg_miss idx=%u ptr=%p\n", idx, (const void*)cl_arg_key(v));
            return false;
        }
        return k.set(idx, &m, sizeof(cl_mem)) == CL_SUCCESS;
    } else if constexpr (std::is_same_v<T, std::nullptr_t>) {
        cl_mem null_m = nullptr;                 // nullptr 字面量 → NULL cl_mem（非 1 字节标量面）
        return k.set(idx, &null_m, sizeof(cl_mem)) == CL_SUCCESS;
    } else {
        return k.set(idx, &v, sizeof(T)) == CL_SUCCESS;
    }
}

// USE_HOST_PTR 回读面（2026-12-12 cl-geom-fix host 实证）：host NVIDIA ICD（GB10，nvidia.icd）
//   clCreateBuffer(CL_MEM_USE_HOST_PTR) 实测 = 拷贝语义——kernel 写落 cl_mem 内部副本，host
//   buffer 不回写（调试面：ndrange/finish 均 e=0 但 host buffer 原值不变；clEnqueueReadBuffer
//   回读 = 正确值）。→ enqueue 成功后对命中注册表的指针参数阻塞回读（CL_TRUE 同步，语义 =
//   等 kernel 完成 + D2H，等价 cudaStreamSynchronize 后 host 见值）。未注册指针跳过（理论不可达：
//   cl_set_arg 面已把未注册指针门在 dispatch 外）。真零拷贝 ICD（Adreno UMA 预期面）回读 =
//   同值自拷，正确性无损、带宽税注记 = Stage 2 性能项（与 cl_reg_host_buf 拷贝税注记同面）。
template <class T> inline bool cl_readback_arg(const T& v) {
    if constexpr (std::is_pointer_v<T>) {
        ClRuntime& rt = g_clrt();
        auto it = rt.mems.find(cl_arg_key(v));
        if (it == rt.mems.end()) return true;
        cl_int e = clEnqueueReadBuffer(rt.ctx.q, it->second.first, CL_TRUE, 0, it->second.second,
                                       cl_arg_key(v), 0, nullptr, nullptr);
        if (e != CL_SUCCESS) {
            if (getenv("STRATA_CL_DEBUG")) fprintf(stderr, "CLDBG readback_fail e=%d\n", (int)e);
            return false;
        }
        return true;
    } else {
        return true;
    }
}

// P1 回读掩码面（2026-12-13 lead）：r.rb_mask != 0 → 仅回读 bit 置位的指针实参；r.rb_mask == 0 → 回读全部
//   （既有行为）。idx = 该实参在 launch 实参序中的下标（与 cl_set_arg 的 idx 同序）。triad 注册声明输出参
//   index（gu/dn/act 均 5），其余只读指针参跳回读。标量实参 rb_mask 不敏感（cl_readback_arg 对标量恒 true）。
template <class T> inline bool cl_readback_arg_masked(const T& v, cl_uint idx, const ClKernelReg& r) {
    if (r.rb_mask != 0 && !(r.rb_mask & (1u << idx))) return true;   // 掩码外 → 跳回读
    return cl_readback_arg(v);
}

// ⑤ 根治·host→device 写同步面（2026-12-13 lead，全案唯一待钉环闭环）：与 cl_readback_arg 镜像。
//   USE_HOST_PTR cl_mem 在分配面（buffer 尚 calloc 零）注册后，引擎后续写 host buffer（如 embed_s8k
//   写 I.x），但 strata_cl_launch 只补偿 device→host 回读（cl_readback_arg），launch 前零 host→device
//   同步 → CL 腿读 init 期零快照（EMBEDPREPROBE/EMBEDXPROBE 判别 + agent-50 E1 相干性探针实锤）。
//   解：launch 前对「非输出」指针参做 clEnqueueWriteBuffer（CL_TRUE 阻塞 = launch 前 host 值已灌入
//   cl_mem）。rb_mask 语义复用：rb_mask==0（fwht128 等未声明输出参）→ 全部指针参都写同步（I.x/I.xr
//   皆灌，最保守正确）；rb_mask!=0（triad）→ 仅写非输出参（输出参 idx 置位 = kernel 写目标，host→dev
//   写无益，跳）。标量恒 true。写失败 → false → 整发射落 host replay（与回读面同构，确定性无损）。
template <class T> inline bool cl_writeback_arg_masked(const T& v, cl_uint idx, const ClKernelReg& r) {
    if constexpr (std::is_pointer_v<T>) {
        if (v == nullptr) return true;                                   // 类型化 null 指针：cl_set_arg 已 set NULL cl_mem
        ClRuntime& rt = g_clrt();
        auto it = rt.mems.find(cl_arg_key(v));
        if (it == rt.mems.end()) return true;                            // 未注册：cl_set_arg 已门在 dispatch 外
        if (r.rb_mask != 0 && (r.rb_mask & (1u << idx))) return true;    // 输出参（rb_mask 置位）：kernel 写目标，跳 host→dev 写
        if (rt.debug) fprintf(stderr, "CLDBG wb_pre idx=%u ptr=%p bytes=%zu\n", idx, cl_arg_key(v), it->second.second);
        cl_int e = clEnqueueWriteBuffer(rt.ctx.q, it->second.first, CL_TRUE, 0, it->second.second,
                                        cl_arg_key(v), 0, nullptr, nullptr);
        if (e != CL_SUCCESS) {
            if (rt.debug) fprintf(stderr, "CLDBG writeback_fail e=%d\n", (int)e);
            return false;
        }
        return true;
    } else {
        return true;                                                     // 标量/nullptr_t：cl_set_arg 已值拷贝/NULL 设
    }
}

// 1D launch 面几何提取（2026-12-12 cl-gap-build）：shim --cl 把 grid/block 送进 strata_cl_launch 的
//   gx/gy/gz、bx/by/bz 槽。标量直传；dim3（grid/block 为 dim3 变量或内联 dim3(...)）取 .x。dim3 launch
//   属未注册面（7 件注册核全 1D 标量）→ strata_cl_launch 注册查不到 → 返回 false → 落既有 lane-replay，
//   故 .x 取值不进正确路径，仅为让旧裸 (size_t) 强转面在 dim3 上合法过编译（dim3→size_t 无隐转 = 编译崩根因）。
//   模板两阶段查名：定义点（force-include 顶）dim3 不完整，实例化点（launch 处）dim3 已完整。
template <typename T, typename = void>
struct cl_has_x : std::false_type {};
template <typename T>
struct cl_has_x<T, std::void_t<decltype(std::declval<T&>().x)>> : std::true_type {};

template <typename T>
inline size_t cl_gx(const T& v) {
    if constexpr (cl_has_x<T>::value) {
        return static_cast<size_t>(v.x);
    } else {
        return static_cast<size_t>(v);
    }
}

// STRATA_CL_LAUNCH：注册命中 + clrt ready + 全参数可映射 → cl enqueue（返回 true）；否则 false（host 面）。
template <class... Args>
inline bool strata_cl_launch(const char* name, size_t gx, size_t gy, size_t gz,
                             size_t bx, size_t by, size_t bz, void* /*stream*/,
                             Args... args) {
    ClRuntime& rt = g_clrt();
    if (rt.debug) fprintf(stderr, "CLDBG enter %s\n", name);   // F1 崩溃二分追踪：发射入口（含 no_reg 路）
    if (!rt.ready) { if (getenv("STRATA_CL_DEBUG")) fprintf(stderr, "CLDBG not_ready\n"); return false; }
    auto it = rt.regs.find(name);
    if (it == rt.regs.end()) { if (rt.debug) fprintf(stderr, "CLDBG no_reg %s\n", name); cl_stat(name, false); return false; }
    const ClKernelReg& r = it->second;
    Program* p = rt.prog_for(r);
    if (!p) { if (rt.debug) fprintf(stderr, "CLDBG prog_fail %s\n", name); cl_stat(name, false); return false; }
    Kernel k;
    std::string err;
    if (!k.make(rt.ctx, *p, r.cl_kernel.c_str(), &err)) { cl_stat(name, false); return false; }
    cl_uint idx = 0;
    bool ok = true;
    ((ok = ok && cl_set_arg(k, idx++, args)), ...);
    if (!ok) { if (rt.debug) fprintf(stderr, "CLDBG arg_fail %s\n", name); cl_stat(name, false); return false; }
    // ⑤ 根治·host→device 写同步（2026-12-13 lead F1，与回读面同构同序）：launch 前对非输出指针参
    //   clEnqueueWriteBuffer 灌 host 现值。判别依据 = EMBEDPREPROBE/EMBEDXPROBE/E2 三重证据 + agent-50
    //   E1 相干性探针：USE_HOST_PTR cl_mem 注册后引擎写 host buffer（embed_s8k 写 I.x 等），launch 前
    //   无 host→device 同步 → CL 腿读 init 期零快照 → fwht128 造零 → 全链 ALLZERO。
    //   rb_mask 语义复用：置位 bit = 输出参（kernel 写目标）→ 跳写；rb_mask==0 → 全部指针参写（最保守）。
    //   写失败 → 整发射落 replay（确定性无损）。idx 与 cl_set_arg/cl_readback_arg_masked 同序。
    cl_uint widx = 0;
    bool wb_ok = true;
    if (rt.wb_enable) ((wb_ok = wb_ok && cl_writeback_arg_masked(args, widx++, r)), ...);
    if (!wb_ok) { if (rt.debug) fprintf(stderr, "CLDBG writeback_ab %s\n", name); cl_stat(name, false); return false; }
    // launch 几何映射（2026-12-12 cl-geom-fix）：CUDA launch（G 块 × B 线程/块），核内
    //   i = blockIdx.x*B + threadIdx.x 覆盖 [0, G*B) → OpenCL 1D ndrange 必须 global[0]=G*B、
    //   local[0]=B。旧面把 gx 直当 global_work_size[0]（=G，仅 grid 个 item）→ 元素级核覆盖
    //   只有 1/B，且 block>grid 时 local>global 非法（CL_INVALID_WORK_DIM/WORK_GROUP_SIZE 面）；
    //   group/local 件（finite97/ple_seed）get_group_id/get_local_id 同受涉（行/槽维塌缩）。
    //   调用面契约 = shim --cl 广播（cu_to_cpu_shim.py cl 分支：grid×3、block×3，1D launch 面；
    //   dim3 grid 文本过不了 (size_t) 强转，本 shim 面本就只表达 1D launch）→ 注册 7 件全 1D 同构，
    //   折叠 1D ndrange。local 零维 ICD quirk 注记保留：1D 面 local={lbx}（lbx≥1 由 launch 面给定）。
    size_t lbx = r.bx ? r.bx : bx;
    (void)by; (void)bz; (void)gy; (void)gz;   // 广播面 1D 折叠：y/z 维不参与（契约注记见上）
    cl_int le;
    {
        std::vector<size_t> g1 = {gx * lbx}, l1 = {lbx};
        le = k.launch(rt.ctx, g1, l1);
    }
    if (le != CL_SUCCESS) { if (rt.debug) fprintf(stderr, "CLDBG launch_fail %s e=%d\n", name, (int)le); cl_stat(name, false); return false; }
    // 回读面（cl_readback_arg 注记 + P1 掩码）：USE_HOST_PTR 拷贝语义 ICD 上 kernel 写不落 host buffer →
    //   enqueue 成功后阻塞回读。r.rb_mask==0 → 回读全部命中注册指针参（既有行为）；r.rb_mask!=0 → 仅回读
    //   掩码内置位实参（triad 只回读输出参，跳 pool/ring 大缓冲 D2H 税）。回读失败 → false（shim 面落 host
    //   replay，replay 重算同值覆盖，确定性无损）。ridx 与上方 cl_set_arg 的 idx 同序（实参序下标）。
    bool rb_ok = true;
    cl_uint ridx = 0;
    ((rb_ok = rb_ok && cl_readback_arg_masked(args, ridx++, r)), ...);
    if (!rb_ok) { if (rt.debug) fprintf(stderr, "CLDBG readback_ab %s\n", name); cl_stat(name, false); return false; }
    finish(rt.ctx);
    if (rt.debug) fprintf(stderr, "CLDBG done %s\n", name);   // F1 崩溃二分追踪：全腿成功出口
    cl_stat(name, true);
    return true;
}

// 默认注册面（WP2.2 全 TU 集成批次，2026-12-12 14:2x lead）：6 件 launch kernel（div255 = __device__
// inline 面非 launch 对象注记）。block 尺寸 = 0 面（用 engine launch 几何；各件几何一致性已核 =
// global_id 元素级件 4 + group/local 件 2，finite97/ple 的 block 面由 engine launch 面给定）。
// dir = STRATA_Q4_CL_DIR 环境变量面（host 缺省 = 源码树 opencl/ 绝对路径；device 资产面 = 后续批次）。
inline void strata_cl_register_defaults(const std::string& dir) {
    // gap2 扩（cl-gap2-reg 2026-12-12）：6 → 7 件，+split_idx_kernel（批次六；定义 q4_attn.cu:105，
    //   launch :736/:898/:1042/:1363/:1699 均 block=256 1D 元素级 → bx=0 用 launch 几何，与既有 6 件同构；
    //   launch 参数面 (idx,qi,raw,N,qw,kw) 与 q4_split_idx_scalar.cl:14 kernel 参数面逐件同构 = 可分发）。
    //   【2026-12-13 agent-41 更新】原注"gamma/fill_pos 不注册（.cl 待改）"已过期作废：两件 .cl ABI
    //   已修（q4_gamma_scalar.cl:16 `int n` 镜像 launch 签名 q4_attn.cu:148；q4_fill_pos_scalar.cl:10
    //   参数序 (pos,rows,per,pos0) 镜像 launch 实参序 q4_attn.cu:732/:734/:737），本批补注册（见下
    //   gap2b 扩）。fill_ones 全树无 launch 面（q4_attn.cu:153 仅定义）→ 维持不注册。
    // gap2b 扩（agent-41 2026-12-13，lead 施工令 gap2）：+gamma_kernel/+fill_pos_kernel（落点 = gap8
    //   agent-40 moe 三核之后；合表后注册表容量 25 = 20 + gap8 3 + gap2b 2，循环上限同步）。
    //   gamma = q4_gamma_scalar.cl::k_gamma_scalar（attn_gamma_1pw 发射 q4_attn.cu:658，grid=(n+127)/128
    //     × 128，1D 元素级 → bx=0 用 launch 几何）；参数面 (w,out,n:int) 与 .cl 逐件同构（1+w 位 Exact）。
    //   fill_pos = q4_fill_pos_scalar.cl::k_fill_pos_scalar（发射 q4_attn.cu:732/:734/:737，全 1D
    //     grid=(rows+255)/256 × 256 → bx=0）；参数面 (pos,rows,per,pos0) 同构（纯整数位 Exact）。
    //   设备证据：批次五 pilot45 小米13+K40 跨 GPU 60000/4096 全 0 fail（独立探针对拍）；引擎分发面
    //   （参数映射 + buffer 注册命中）待真机复跑。消费面同步回填（本批，路线 B 按消费面逐点）：
    //   gamma 的 out=gam 子指针（q4_mixers_fn.cu attn 层 gam take 处）+ w=q/k/ix_ln 权重（gap5 块已注册）；
    //   fill_pos 的 pos=sc.pos（q4_attn.cu attn_scratch_assign 处注册，覆盖全部 scratch 调用点）。
    // gap3 扩（cl-gap3-fwht 2026-12-13 agent-34）：7 → 8 件，+fwht128_kernel（ling32 L::fwht128 的发射名，
    //   ling32_kernels.cu:505）。根因：该核是 warp/shfl 版（fwht128_warp 跨 lane 蝶形，ling32_dev.cuh:38），
    //   未注册 → no_reg → CPU 重放 + cpu_compat identity __shfl_xor_sync（cuda_runtime.h:376，"CPU tier has
    //   no lanes"）→ 跨 lane 级退化为 upper=0/lower=2×，每 128 块仅 lane0 的 4 元素存活（×32×kNorm128）、
    //   其余 124 元素清零 → 全模型 xr/rot/trot/shr 算错（有限垃圾）→ il=32 翻车 NaN → ids 退化。
    //   映射到现成 q4_fwht128_scalar.cl::k_fwht128_scalar（WP2.3 F1 批次一，逐字镜像 CPU oracle
    //   q4_moe_cpu.cpp:213-226，K90/K40/host 位一致已验）：参数面 (x,y,n128) 逐件同构；几何兼容——
    //   launch grid=(n128+3)/4、block=128 → shim 1D 折叠 global=(n128+3)/4×128 ≥ n128，scalar 核按
    //   get_global_id 当块号、blk≥n128 即 return，多余 work-item 无害 no-op，每块恰一 work-item 全量标量 FWHT。
    // gap4 扩（cl-wp24-gemv 2026-12-13 agent-34）：8 → 9 件，+k_s8f_split（file-form S8_K GEMV，
    //   q4_gemv.cu:281 warp/shfl 核，no_reg ×363 最频；attn/hc/共享专家/head 投影主路）。根因同 fwht：
    //   warp 核 no_reg 回退重放 + identity shfl → 32-lane 蝶形归约退化（32×本 lane 部分和 ≠ 全 dot）+
    //   WPR>1 跨 warp __shared__ part_sum 线程序竞争 → 有限垃圾。映射到新写 q4_s8f_scalar.cl::k_s8f_split_scalar
    //   （WP2.4 第一梯队，1 work-item 1 输出行、串行 dot、免 warp；262B superblock 解码逐字镜像 q4_gemv.cu:281
    //   + q4_hc.cu:382 ld_s8f 双源）。参数面 (W,rows,K,x,out,out_stride,nv) 与 launch 序逐件同构（生成 shim
    //   q4_gemv.cu.cpp:358 实锤）；几何兼容——launch grid=rows 系、block=128 → 折叠 global=gx*128≥rows，
    //   scalar 核 get_global_id 当行号、row≥rows 即 return no-op，每行恰一 work-item。
    //   gemv2_swiglu_kernel = ling32 gate+up 双矩阵 SwiGLU GEMV 真身（ling32_layers.cu:1506；run22 no_reg ×40）。
    //   核体 row_dot<8,NT,false>（ling32_dev.cuh:110）CODE=8 硬编码 + float act，262B superblock 解码与 k_s8f_split
    //   完全同构（fp16 D@blk[0..1]、eff=D·u[g]/255、int8 码@blk+6、同 lane 结构 g=lane>>3）→ 复用 q4_s8f_scalar.cl
    //   解码 + 双矩阵 Wg/Wu 各一 row_dot + swiglu1(ag,au,lim,post_silu)（ling32_layers.cu:1320；siluf=:28）。
    //   实参全运行（Wg,Wu,rows,K,act,N,lim,post_silu,out,out_stride；生成 shim ling32_layers.cu.cpp 实锤），NT 模板
    //   = token 窗由运行参 N 循环取代。原核 2D grid（blockIdx.y=token 维）折叠后丢失 → scalar 核 1 work-item 1 行、
    //   get_global_id 当行号、row≥rows return no-op、循环 N token，每行恰一 work-item（同 k_s8f_split 几何模板）。
    // gap6 扩（cl-tier2-integrate 2026-12-13 lead 集成 agent-35 tier-2）：10 → 16 件，+六核
    //   gdn_step_norm_multi/ssm_a/gates/conv_l2/conv_hist/norm_rope。根因同 tier-1：warp/几何核 no_reg
    //   回退重放退化。agent-35 审计纠正——ssm_a/gates/conv_hist 实为纯元素级（核体无 shfl/shared/
    //   syncthreads），坏面 = replay blockDim 默认 32（cpu_compat cuda_runtime.h:336）vs launch 128，
    //   grid≥2 时 i=bx*blockDim.x+tx 留空洞（陈旧尾段），非 warp；注册后几何面解此。gdn_step_norm_multi/
    //   norm_rope 为 warp 核（shfl/shared 归约）。六核 .cl 均 host OpenCL（NVIDIA GB10 ICD）实跑 vs
    //   CPU oracle 实证 PASS（agent-35 build/gdn_norm_replay_test，ssm_a 9.5e-7/gates 2.4e-7/conv_hist 0/
    //   conv_l2 6.0e-8/norm_rope 2.4e-7/gdn y 1.4e-6 state 3.0e-8 xq 位精确）。
    //   几何：全 r.bx=0 用 launch 几何；norm_rope 须 launch block=256（row=gid>>8、(gid&255) no-op 映射）；
    //   conv_l2 约束 C/S≤128（flash_next C/S=80 ok，shim 2D gy 丢失经 unit/nblocks 还原）。
    //   null 指针面（gdn n_keep/xq、norm_rope mtab=null 模型实走 plain）——cl_set_arg find_mem miss
    //   落 replay，先不盲修，待设备 arg_fail 实证后改 cl_set_arg（agent-35 候选解备着）。
    //   dflash2.cu:167 同名 norm_rope_kernel（9 参）vs native_rope（16 参）——arg 类型错位安全落 replay。
    // gap7 扩（cl-gap4-gemvsk-tier3 2026-12-13 agent-34，lead 裁断两步基线）：16 → 19 件。
    //   +gemv_sk_kernel（ling32_kernels.cu:57 模板核 gemv_sk_kernel<CODE,NT,Q8>，shim 剥模板参 launch 名 "gemv_sk_kernel"
    //     实锤 cpu_shim/ling32_kernels.cu.cpp:88-89）：单矩阵 S8_K GEMV，(c) 配置特定 CODE=8+Q8=false（halo=0/s8f_skip，
    //     run22/23 实锤）；q4_gemv_sk_scalar.cl 正确索引 act 列=sb*256+g*64+j（row_dot ling32_dev.cuh:131），oracle PASS
    //     （A==B bit-exact、nsb>1 max|A-A_bug| 显著证索引关键）。几何 grid.x=(rows+3)/4→折叠 global≥rows、row=gid no-op。
    //     prefill NT!=1 走 strata_cl_launch 分发（decode NT==1 走 launch_pdl 不分发——另案）；跨配置混用仍需 (a) shim 注入。
    //   +tier-3（agent-36 完工、oracle 21/21 host+Adreno 双验、lead 批直接注册）：k_argmax_par（q4_glue.cu:292，ABI 尾加
    //     int N :292/:345 供标量 .cl 行维消费、核体 blockIdx.y 零回归）→ q4_argmax_par_scalar.cl::k_argmax_par_scalar；
    //     k_bw_block_topk_256k（q4_qsa_bw.cu:72，无 ABI 改动 nq 经 get_num_groups(0)）→ q4_qsa_topk_scalar.cl::k_bw_block_topk_256k_scalar。
    //   +k_router（索引 19，案 B：.cu grid 交换 dim3(N,E/8+1)+加 int N，launch 名 "k_router" 实锤 cpu_shim/q4_router.cu.cpp:316；
    //     lead 裁断第二步 host oracle 闸 PASS）：q4_k_router_scalar.cl::k_router_scalar 串行 per-token（expert logits E 串行 dot +
    //     共享门控 dot + softmax + topk 最低索引胜 tie + guard :109-116 镜像）。oracle TOTAL_FAIL=0（随机 A==cref logits 1.6e-4/
    //     idx_mism=0、tie 最低索引 vs Abug 最高判别、全NaN guard out_idx=0、norm on/off）。4 缓冲注册（q4_engine.cu）：I.ridx(:603) +
    //     moe.gate/sh_gate_w per-layer(:625-628) + I.rctr(:767 直调)；bool fast→.cl char 1 字节。is_last=gridDim.y-1 replay 语义 host 验
    //     （per-token E/8+1 块）；Adreno 面（4 缓冲 per-layer 裸指针 + is_last atomicAdd 精确语义）待设备实证。
    // gap8 扩（cl-moe-codec-wire 2026-12-13 agent-40，lead 施工令）：20 → 23 件，+MoE codec 族三核
    //   k_moe_gu_scalar（q4_moe_gu_scalar.cl；k_gemv<DN=false,Q8=false> 标量转写；发射面 q4_moe.cu:1400 moe_gu float 路）/
    //   k_moe_dn_scalar（q4_moe_dn_scalar.cl；k_gemv<DN=true,Q8=false>；q4_moe.cu:1414 moe_dn float 路）/
    //   k_moe_act_scalar（q4_moe_act_scalar.cl；k_act<false>；q4_moe.cu:1406 moe_act float 路）。
    //   寻址面 = scout-pairtab 设计（/tmp/agent_pair_tab_design.md）：.cl 实参 = (pool,hostblk,ring,pair_tab,
    //   数据/输出,e8p,P,rows,...)，取代 idx/desc/sec4/d.off 消费面。发射名接线在 cu_to_cpu_shim.py
    //   （q4_moe.cu 三元 callee 首标识符提取 = "lut_mode" 已知局限面，按 callee 内容改名为注册名；
    //   Q8=true 分支不接线——.cl 转写面 = Q8=false float 路，Q8 路 keep no_reg → replay）。
    //   如实注记：host 侧 pair_tab 重建 + arena（sec4_/h_sec4_/ring）cl_reg_host_buf 注册面属后续批次
    //   （本批只落注册 + 发射名接线）；现状 launch 实参序（sec4,desc,layer_base,idx,...）与 .cl 实参序
    //   不同构 → cl_set_arg 必败（未注册指针/类型错位）→ 整发射落 host replay，零退化；hit→OpenCL 面
    //   在 pair_tab 基础设施落地后自然接通。几何：全 r.bx=0 用 launch 几何（gu/dn grid.x 行块系、
    //   act grid=P*(I/128) 块系；scalar 核 get_global_id 当行/块号、越界 no-op，同既有模板）。
    static const char* kNames[] = {
        "k_fwht128", "k_quant_q8", "k_swiglu_mul", "k_sum_z", "k_halo_finite97", "k_halo_ple_seed_dequant",
        "split_idx_kernel", "fwht128_kernel", "k_s8f_split", "gemv2_swiglu_kernel",
        "gdn_step_norm_multi_kernel", "ssm_a_kernel", "gates_kernel",
        "conv_l2_kernel", "conv_hist_kernel", "norm_rope_kernel",
        "gemv_sk_kernel", "k_argmax_par", "k_bw_block_topk_256k",
        "k_router",
        "k_moe_gu_scalar", "k_moe_dn_scalar", "k_moe_act_scalar",
        "gamma_kernel", "fill_pos_kernel",
        "moe_merge_kernel",
        // agent-51 次级缺陷 ③（2026-12-13，§4.2-3）：decode 融合 hc 读三核（no_reg ×567 → replay + 跨块陈旧
        //   part[]）。发射名 = shim 提取的核标识符（q4_hc.cu:884/944/945）；标量 .cl 转写见各文件头注。
        //   k_hc_norm_rot / k_s8_split2f 本批给 CUDA 核尾加 int ntok / int rows_b（shim 1D 广播丢 grid.y 与
        //   grid 几何 → .cl 腿的组数/行数上界来源）；k_hc_up_mix_f 无 ABI 改动（K=256 经行距 262B 隐含）。
        "k_hc_norm_rot", "k_s8_split2f", "k_hc_up_mix_f",
        // agent-51 后续件 2（2026-12-13，lead 派单 ← agent-52 审计 Item2）：decode 融合 moe_merge+hc_inject
        //   两核（STRATA_Q4_D_MI=true 默认路，q4_engine.cu f_inject → q4_glue.cu:314/:318 发射；未注册 → 全 replay）。
        //   发射名 = shim 提取的核标识符；标量 .cl 转写见 q4_moe_merge_inject{,_n}_scalar.cl 头注。
        //   moe_merge_inject_n_kernel 本批给 CUDA 核尾加 int N（shim 1D 广播丢 grid.y → token 维来源，
        //   q4_glue.cu 2 行）；moe_merge_inject_kernel N=1 固定、无 ABI 改动。
        "moe_merge_inject_kernel", "moe_merge_inject_n_kernel",
        // gdn-cl 批（2026-12-13，lead 派单 B 最小验证）：GDN decode 融合两核（fused_gdn.cu；未注册 →
        //   no_reg ×2070 全 replay + warp/shfl 核 replay 坏 = 垃圾输出直接因）。发射名 = shim 剥模板/
        //   提取的核标识符（build/android-opencl/cpu_shim/fused_gdn.cu.cpp 实锤，全 shim 树唯一发射源）：
        //   31 gdn_step_norm_kernel（template <bool SILU> 两实例共用一名；q4lite decode 只发射
        //      sigmoid 实例 fused_gdn_step_norm=q4_gdn.cu:707，.cl 只镜像 SILU=false 支，回报在案）
        //   32 gdn_conv_l2_kernel（fused_gdn_conv_l2 的 decode N==1 专用核，t=0 隐含、hist 原位 RMW）
        "gdn_step_norm_kernel", "gdn_conv_l2_kernel",
        // a1-hc 批（2026-12-13，lead 统装 ← a1-hc host parity 72/72 PASS）：HC 族五核＋route_topk（索引 33-38）。
        //   发射名＝shim 提取核标识符（q4_glue.cu 签名 :62/73/83、发射 :261-263）；hc_mix/inject/repeat ABI 尾 int N。
        "hc_inject_kernel", "route_topk_kernel", "hc_mix_kernel", "hc_down_act_kernel", "hc_norm_kernel", "hc_repeat_kernel",
        // a3-route-gemv 批（2026-12-13，lead 统装 ← a3 host parity 42/42 PASS）：路由/GEMV 族八核（索引 39-46）。
        //   发射名＝shim 提取核标识符（gate 为 native_qsa shim :161 实锤名）；k_gemv_pair 经案 B 施工后（q4_router.cu:345 发射/:127 核体）。
        "set_keep_kernel", "steps_kernel", "gate", "embed_s8k_kernel", "gemv_f32_kernel",
        "k_gemv_pair", "k_route", "block_topk_reg_kernel",
        // a2-attn append 批（2026-12-13，lead 统装 ← a2 host parity 49/49 PASS）：QSA indexer append 族四核（索引 47-50）。
        //   发射名＝shim 提取基名（模板参剥离；native_qsa_indexer.cu.cpp shim :301/:413/:424/:430 实锤 strata_cl_launch("append"/"append_first"/"append_blocks"/"append_tail")）。
        //   append_first/append_blocks 系 template<bool TAB>（TAB=mtab 路），文本子集 mtab=null 走 <false>，单 .cl 运行时判空覆盖双实例。
        "append", "append_first", "append_blocks", "append_tail",
        // a2-attn block_scores 批（2026-12-14，lead 统装 ← attn-critpath 关键路勘察 :421）：QSA 块评分 decode 默认核（索引 51）。
        //   发射名＝shim 提取核标识符（build/android-opencl/cpu_shim/qsa_select.cu.cpp:3286/:3376 实锤 strata_cl_launch("block_scores_multi_kernel")）。
        //   scores_multi_on 默认开＋nq≤MQ=8 → decode（q4_attn.cu:1000 active_blocks_cap=-1≤0）走本核；1D 折叠无损（nq 系运行实参、1..8 全正确）。
        //   block_scores_kernel（prefill/decode-LSA active>0 路）暂缓：nq=1 约束（blockIdx.y 折叠丢 y 维只算 query 0）＋转写件头注「仅 decode 到达」vs 勘察「prefill 亦用」表述有出入＋prefill nq 实测面未定，澄清前勿注册。
        "block_scores_multi_kernel",
        // 2026-12-14 attn_chunk 批（agent-56 转写 ← lead 施工令）：QSA 注意力体 decode 默认核（索引 52，0/72 主因修复）。
        //   发射名＝shim remap（cu_to_cpu_shim.py :333-336 STRATA_ATTN_CHUNK_SEL(M=0)→k_attn_chunk_scalar；M=1/2/3 留宏名→no_reg→replay 正确 fallback）。
        //   发射点 qsa_decode_attn.cu:1208（kv_mode=0 fp16 默认路）；shim 1D 折叠 gx=n_chunks、kvh/z 核内恢复（.cl 取 n_head/n_q 运参还原）。
        "k_attn_chunk_scalar"};
    static const char* kFiles[] = {
        "q4_fwht128_scalar.cl", "q4_quant_q8_scalar.cl", "q4_swiglu_mul_scalar.cl",
        "q4_sum_z_scalar.cl", "q4_halo_finite97_scalar.cl", "q4_halo_ple_seed_dequant_scalar.cl",
        "q4_split_idx_scalar.cl", "q4_fwht128_scalar.cl", "q4_s8f_scalar.cl", "q4_gemv2_swiglu_scalar.cl",
        "q4_gdn_step_norm_multi_scalar.cl", "q4_ssm_a_scalar.cl", "q4_gates_scalar.cl",
        "q4_conv_l2_scalar.cl", "q4_conv_hist_scalar.cl", "q4_norm_rope_scalar.cl",
        "q4_gemv_sk_scalar.cl", "q4_argmax_par_scalar.cl", "q4_qsa_topk_scalar.cl",
        "q4_k_router_scalar.cl",
        "q4_moe_gu_scalar.cl", "q4_moe_dn_scalar.cl", "q4_moe_act_scalar.cl",
        "q4_gamma_scalar.cl", "q4_fill_pos_scalar.cl",
        "q4_moe_merge_scalar.cl",
        "q4_hc_norm_rot_scalar.cl", "q4_hc_s8_split2f_scalar.cl", "q4_hc_up_mix_f_scalar.cl",
        "q4_moe_merge_inject_scalar.cl", "q4_moe_merge_inject_n_scalar.cl",
        "q4_gdn_step_norm_fused_scalar.cl", "q4_gdn_conv_l2_fused_scalar.cl",
        // a1-hc 批：索引 33-38 → q4_glue_hc_scalar.cl（HC 五核 33/35/36/37/38）／q4_route_topk_scalar.cl（route_topk 34）。
        "q4_glue_hc_scalar.cl", "q4_route_topk_scalar.cl", "q4_glue_hc_scalar.cl",
        "q4_glue_hc_scalar.cl", "q4_glue_hc_scalar.cl", "q4_glue_hc_scalar.cl",
        // a3-route-gemv 批：索引 39-46 各对应 q4_*_scalar.cl（序对齐 kNames/kKernels）。
        "q4_set_keep_scalar.cl", "q4_steps_scalar.cl", "q4_gate_scalar.cl", "q4_embed_s8k_scalar.cl",
        "q4_gemv_f32_scalar.cl", "q4_gemv_pair_scalar.cl", "q4_k_route_scalar.cl", "q4_block_topk_reg_scalar.cl",
        // a2-attn append 批：索引 47-50 同指 q4_qsa_indexer_append_scalar.cl（同文件四 .cl 核函数，序对齐 kNames/kKernels）。
        "q4_qsa_indexer_append_scalar.cl", "q4_qsa_indexer_append_scalar.cl",
        "q4_qsa_indexer_append_scalar.cl", "q4_qsa_indexer_append_scalar.cl",
        // a2-attn block_scores 批：索引 51 → q4_block_scores_scalar.cl（与 block_scores_kernel 同文件，本批只注册 multi 核）。
        "q4_block_scores_scalar.cl",
        // 2026-12-14 attn_chunk 批：索引 52 → q4_attn_chunk_scalar.cl（agent-56 转写，k_attn_chunk_scalar 单核）。
        "q4_attn_chunk_scalar.cl"};
    static const char* kKernels[] = {
        "k_fwht128_scalar", "k_quant_q8_scalar", "k_swiglu_mul_scalar",
        "k_sum_z_scalar", "k_halo_finite97_scalar", "k_halo_ple_seed_dequant_scalar",
        "k_split_idx_scalar", "k_fwht128_scalar", "k_s8f_split_scalar", "k_gemv2_swiglu_scalar",
        "k_gdn_step_norm_multi_scalar", "k_ssm_a_scalar", "k_gates_scalar",
        "k_conv_l2_scalar", "k_conv_hist_scalar", "k_norm_rope_scalar",
        "k_gemv_sk_scalar", "k_argmax_par_scalar", "k_bw_block_topk_256k_scalar",
        "k_router_scalar",
        "k_moe_gu_scalar", "k_moe_dn_scalar", "k_moe_act_scalar",
        "k_gamma_scalar", "k_fill_pos_scalar",
        "k_moe_merge_scalar",
        "k_hc_norm_rot_scalar", "k_hc_s8_split2f_scalar", "k_hc_up_mix_f_scalar",
        "k_moe_merge_inject_scalar", "k_moe_merge_inject_n_scalar",
        "k_gdn_step_norm_fused_scalar", "k_gdn_conv_l2_fused_scalar",
        // a1-hc 批：索引 33-38 的 .cl kernel 函数名（序对齐 kNames/kFiles）。
        "k_hc_inject_scalar", "k_route_topk_scalar", "k_hc_mix_scalar",
        "k_hc_down_act_scalar", "k_hc_norm_scalar", "k_hc_repeat_scalar",
        // a3-route-gemv 批：索引 39-46 的 .cl kernel 函数名（序对齐 kNames/kFiles）。
        "k_set_keep_scalar", "k_steps_scalar", "k_gate_scalar", "k_embed_s8k_scalar",
        "k_gemv_f32_scalar", "k_gemv_pair_scalar", "k_route_scalar", "k_block_topk_reg_scalar",
        // a2-attn append 批：索引 47-50 的 .cl 核函数名（序对齐 kNames/kFiles）。
        "k_append_scalar", "k_append_first_scalar", "k_append_blocks_scalar", "k_append_tail_scalar",
        // a2-attn block_scores 批：索引 51 的 .cl 核函数名（序对齐 kNames/kFiles）。
        "k_block_scores_multi_scalar",
        // 2026-12-14 attn_chunk 批：索引 52 的 .cl 核函数名（序对齐 kNames/kFiles）。
        "k_attn_chunk_scalar"};
    ClRuntime& rt = g_clrt();
    for (int i = 0; i < 53; ++i) {   // 注册表容量（gap2b 合表 23 + 2 = 25 + moe_merge = 26 + agent-51 次级缺陷③ 3 = 29 + agent-51 后续件2 moe_merge_inject 2 = 31 + gdn-cl 批 GDN decode 融合 2 = 33 + a1-hc 批 HC 五核＋route_topk 6 = 39 + a3-route-gemv 批 路由/GEMV 族 8 = 47 + a2-attn append 批 QSA indexer append 族 4 = 51 + a2-attn block_scores 批 QSA 块评分 decode 默认核 1 = 52 + attn_chunk 批 QSA 注意力体 decode 默认核 1 = 53；数组增长时同步改此上限）
        ClKernelReg r;
        r.cl_file = dir + "/" + kFiles[i];
        r.cl_kernel = kKernels[i];
        r.bx = r.by = r.bz = 0;
        // P1 回读掩码：MoE triad（k_moe_gu/dn/act_scalar，索引 20-22）只写输出参（index 5：gu/ye/act），
        //   pool/hostblk/ring/pair_tab/e8p + 输入 x/act/gu 只读 → 跳其回读（省 sec4 3GiB + ring 404MiB 每次
        //   发射 D2H 税）。其余核 rb_mask=0 → 回读全部注册指针参（既有行为，逐核不变）。
        if (i >= 20 && i <= 22) r.rb_mask = 1u << 5;
        if (i == 25) r.rb_mask = 1u << 6;   // moe_merge 输出参 = y（index 6）；ye/w/sh/sg 只读跳回读
        // agent-51 GDN 缓冲注册面（2026-12-13，lead 派单批准）：GDN 管线 7 核输出参位（rb_mask 置位 =
        //   回读 + 写同步跳）。此七核缓冲原走 take() arena 雕刻（绕 dalloc 自动注册）→ set_arg_miss →
        //   全 replay（shared-mem+shuffle 易碎面 = RUN G layer-0 pj_y NaN 直接因）；缓冲注册落地
        //   （q4_gdn.cu gdn_scratch_assign/gdn_verify_assign + q4_mixers_fn.cu assign_gdn_s/hist/ssm_a/
        //   clreg_mx 投影面）后 CL 腿可达，rb_mask 按输出参位声明（idx = launch 实参序，含标量占位——
        //   与 cl_set_arg/cl_readback_arg_masked/cl_writeback_arg_masked 的 widx 同序）。
        //   10 gdn_step_norm_multi_kernel(state=0, h=1, C, gate=3, beta=4, z=5, gamma=6, eps, y=8, ...)
        //      输出 state=0（RMW：回读 + 写同步跳；reset() 中途 host memset 面由 cl_flush_host_buf 在
        //      gdn_state_reset 内补灌，保「launch 前 cl_mem == host」不变量）/ y=8（pj_y_ 回读 =
        //      gdnprobe stage2 探针可见面）。16 参 gdn_step_norm_groups/q8 发射（末参 GdnGroups 结构体）
        //      与 15 参 .cl 参数数不符 → clSetKernelArg 越界 → arg_fail → replay（.cl 头注在案，零回归）。
        //   11 ssm_a_kernel(A_log=0, ssm_a=1, hv)                       输出 ssm_a=1
        //   12 gates_kernel(a=0, b=1, dt_bias=2, ssm_a=3, gate=4, beta=5, hv, total)  输出 gate=4/beta=5
        //   13 conv_l2_kernel(hist=0, qkv=1, conv=2, h=3, C, qk_heads, eps)  输出 h=3（hist=0 只读输入：
        //      写同步灌 host 新值——hist 的写者 = conv_hist（其回读面））
        //   14 conv_hist_kernel(hist=0, qkv=1, N, C)                    输出 hist=0（RMW 写）
        //   15 norm_rope_kernel(x=0, in_stride, gamma=2, out=3, ..., positions=13, mtab=14, rt=15)
        //      输出 out=3（x/gamma/positions 注册写同步；mtab=null 面见 cl_set_arg 注记；12 次 miss
        //      若注册后仍在 → rt 结构体尺寸面或 dflash2 9 参发射面，见回报）
        //   16 gemv_sk_kernel(W=0, rows, K, act=3, N, out=5, out_stride, accumulate)
        //      输出 out=5（pj_* 投影面 = gdn/attn 投影 gemv_sk out 实参；W/act 写同步灌新值）
        //   fwht128_kernel(7)/gemv2_swiglu(9) 等维持 rb_mask=0（全回读覆盖输出；选择掩码 = Stage-2 减税面）。
        if (i == 10) r.rb_mask = (1u << 0) | (1u << 8);
        if (i == 11) r.rb_mask = 1u << 1;
        if (i == 12) r.rb_mask = (1u << 4) | (1u << 5);
        if (i == 13) r.rb_mask = 1u << 3;
        if (i == 14) r.rb_mask = 1u << 0;
        if (i == 15) r.rb_mask = 1u << 3;
        if (i == 16) r.rb_mask = 1u << 5;
        // agent-51 次级缺陷 ③ 三核（索引 26-28）：rb_mask 置位 = 输出参（kernel 写目标）→ lead F1 写同步面跳
        //   host→dev 写、回读面只回读输出。实参序（与 launch 序同构）：
        //   26 k_hc_norm_rot_scalar(h, w, hc, D, eps, hn, rot, ntok)      输出 hn=5 / rot=6
        //   27 k_hc_s8_split2f_scalar(wa, rows_a, wb, K, x, out_a, out_b, rows_b)  输出 out_a=5 / out_b=6
        //   28 k_hc_up_mix_f_scalar(t, wu, hn, hc, D, inv_hc, x)          输出 x=6
        if (i == 26) r.rb_mask = (1u << 5) | (1u << 6);
        if (i == 27) r.rb_mask = (1u << 5) | (1u << 6);
        if (i == 28) r.rb_mask = 1u << 6;
        // agent-51 后续件 2 两核（索引 29-30）：h 为 RMW 输出参（h[c*D+d] += ...）→ rb_mask 置 h 位
        //   （回读 h、F1 写同步跳 h；前提 = 层内读 h 的 CL 注册核先行经写同步面汇流 host→cl_mem，
        //   与 moe_merge_kernel rb_mask=1<<6 先例同一假设类，详见 .cl 头注）。实参序：
        //   29 k_moe_merge_inject_scalar(ye, w, sh, sg, raw, top_k, D, hc, h)        h=8
        //   30 k_moe_merge_inject_n_scalar(ye, w, sh, sg, raw, top_k, D, hc, h, N)   h=8（N=9 标量）
        if (i == 29 || i == 30) r.rb_mask = 1u << 8;
        // gdn-cl 批两核（索引 31-32）：rb_mask 置位 = 输出/RMW 参（回读 + F1 写同步跳），照索引 10
        //   gdn_step_norm_multi 先例（state RMW 不变量「launch 前 cl_mem == host」，中途 host memset
        //   面由 cl_flush_host_buf 补灌——q4_gdn.cu gdn_state_reset :637/:640 已覆盖 S/hist）。
        //   实参序（与 launch 序同构，shim 广播面实锤 fused_gdn.cu.cpp）：
        //   31 gdn_step_norm_kernel(state=0, q=1, k=2, v=3, gate=4, beta=5, z=6, gamma=7, eps=8,
        //      y=9, h_k=10, h_v=11)   输出 state=0（RMW：回读 + 写同步跳）/ y=9
        //      前提注记（回报在案）：k/v 实参 = sc.h+hk*S / sc.h+2*hk*S arena 子指针，find_mem exact
        //      查表 → 基址 o.h 注册（gdn_scratch_assign q4_gdn.cu:586）不命中偏移 → 需补子指针注册
        //      方达 hit（未补前 arg_fail 落 replay，零退化）。
        //   32 gdn_conv_l2_kernel(hist=0, qkv=1, conv_w=2, h=3, qk_heads=4, eps=5)   输出 hist=0
        //      （RMW：fused 核原位滚动移位，区别于 multi-token conv_l2 的 hist 只读——写者 = 本核 +
        //      prefill conv_hist_kernel + reset memset）/ h=3
        if (i == 31) r.rb_mask = (1u << 0) | (1u << 9);
        if (i == 32) r.rb_mask = (1u << 0) | (1u << 3);
        // a1-hc 批（2026-12-13，lead 统装）：HC 族五核（33/35/36/37/38）＋route_topk（34）。
        //   rb_mask＝输出/RMW 参位（idx＝launch 实参序，含标量占位）；前提＝launch 前 cl_mem==host
        //   （同 moe_merge_inject 29/30、gdn 31 假设类；真机若现 RMW 缓冲陈旧态 → 回退 rb_mask=0 全写同步）。
        //   r.bx：route_topk=1（原发射 grid=N/block=thr；r.bx=1 → global=N、local=1，1 item/token，t=group_id）；余 0（用 launch block 256，hc_norm red[256] 钉死）。
        if (i == 33) r.rb_mask = 1u << 0;                              // hc_inject：h=0 RMW（y/raw 只读，写同步灌）
        if (i == 34) { r.rb_mask = (1u << 4) | (1u << 5); r.bx = 1; }  // route_topk：idx=4/w=5 纯输出；1 item/token
        if (i == 35) r.rb_mask = 1u << 4;                              // hc_mix：x=4 输出（u/hn 只读）
        if (i == 36) r.rb_mask = 1u << 0;                              // hc_down_act：t=0 RMW（total/inv_hc 标量不敏感）
        if (i == 37) r.rb_mask = 1u << 5;                              // hc_norm：hn=5 输出（h/w 只读）
        if (i == 38) r.rb_mask = 1u << 3;                              // hc_repeat：h=3 输出全量覆盖（x 只读）
        // a3-route-gemv 批（2026-12-13，lead 统装）：路由/GEMV 族八核（39-46）。rb_mask＝输出/RMW 参位
        //   （idx＝launch 实参序，含标量占位；.cl 签名已逐件对 a3 报告核验）。前提同 a1-hc 批
        //   （launch 前 cl_mem==host，真机若现陈旧态回退 rb_mask=0 全写同步）。a3 报告 k_route hex 0xF8 系笔误
        //   （应 0x1F8＝bits3-8），本表采表达式位。r.bx：k_route=1（串行单 work-item gid!=0 即 no-op，global=1
        //   避 maxWG<1024 发射失败，a3 明标核不变）；block_topk_reg=0（用 launch block 1024，K90 Adreno 830
        //   maxWG≥1024 大概率；真机若 maxWG 不足回退 r.bx=256，groups 仍 =nq）。余 0（用 launch block）。
        if (i == 39) r.rb_mask = 1u << 0;                              // set_keep：keep=0 输出（keep[0]=n）
        if (i == 40) r.rb_mask = 1u << 0;                              // steps：steps=0 输出
        if (i == 41) r.rb_mask = 1u << 2;                              // gate：output=2（attn/q_full 只读）
        if (i == 42) r.rb_mask = 1u << 3;                              // embed_s8k：x=3 输出（W/ids 只读；tok=get_group_id）
        if (i == 43) r.rb_mask = 1u << 5;                              // gemv_f32：out=5 输出（W/x 只读；row=gid，N 环替 NT 窗）
        if (i == 44) r.rb_mask = (1u << 5) | (1u << 6);                // k_gemv_pair：out_a=5/out_b=6 输出（A/B/x 只读；tok=gid）
        if (i == 45) { r.rb_mask = (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8); r.bx = 1; }   // k_route：perm/tile_e/tile_j/exp_start/exp_cnt/ntiles=3-8 输出（idx 只读灌）；串行 1 work-item
        if (i == 46) r.rb_mask = 1u << 4;                              // block_topk_reg：ids=4 输出（scores/steps 只读）
        // a2-attn append 批（47-50）：rb_mask=0（保守：全写同步＋全回读，a2 报告建议默认批；ix_tail/dead/pooled/
        //   block_pos 系 RMW 持久缓冲，Adreno UMA 零拷贝全同步无损；输出位＝Stage-2 减税备选）。r.bx=0（用 launch block：
        //   append/append_first 单 workgroup 256、append_blocks nblocks×256、append_tail 3×128，shim :301/:413/:424/:430 实锤，1D 可折叠）。
        //   rt（RopeTab 结构体）经 cl_set_arg else 支 sizeof(T) 按值传、mtab=nullptr→NULL cl_mem，均非 hit 障碍；
        //   rope cos/sin 裸指针解引用＝Adreno UMA 零拷贝真机面（a2 §4.4，host ICD 拷贝语义不可测）。
        //   裸 append 的 pos_dev=relative_pos_device 需 steps 系注册（sc.steps 见 q4_attn.cu clreg_sc；d.steps/d.posc 待设备剖面定向）。
        // a2-attn block_scores 批（51）：实参序（与 launch 序同构，shim 广播面实锤 qsa_select.cu.cpp:3286/:3376）：
        //   pooled=0/dead=1/q_idx=2/steps=3/nq=4(int)/max_blocks=5(int64)/out=6/early_exit=7(char) → 输出 out=6（写 out[qi*max_blocks+b] 全量覆盖）。
        //   r.bx=0（用 launch 几何 gx=256·bx=256 → global 65536；.cl 纯 get_global_id(0)/get_global_size(0) 面合，1D 折叠无损 nq 1..8）。
        if (i == 51) r.rb_mask = 1u << 6;                              // block_scores_multi：out=6 输出（pooled/dead/q_idx/steps 只读灌；nq/max_blocks/early_exit 标量）
        // 2026-12-14 attn_chunk 批（52）：实参序（.cl 17 参展平序，q4_attn_chunk_scalar.cl 头注＋shim 参 remap cu_to_cpu_shim.py :368-371）：
        //   q=0/k_pool=1/v_pool=2/page_table=3/ids=4/steps=5/n_kv_heads=6(int)/page_size=7(int)/scale=8(float)/part_acc=9/part_m=10/part_l=11/
        //   n_chunks=12(int)/cap=13(int)/scratch_stride=14(long)/n_head=15(int)/n_q=16(long) → 输出 part_acc=9/part_m=10/part_l=11（核写 partials 全量覆盖）。
        //   q/k_pool/v_pool/page_table/ids/steps 只读灌（上游写、写同步灌 H2D）；n_kv_heads/page_size/scale/n_chunks/cap/scratch_stride/n_head/n_q 标量。
        //   r.bx=0（用 launch block 256；shim 1D 折叠 gx=n_chunks、.cl 核内恢复 kvh/z＋取 n_head/n_q，agent-56 oracle 10/10 已验）。
        //   缓冲注册前提（lead 施工面）：part_m/part_l＝scratch arena 偏移子指针（qsa_decode_attn.cu:1130-1132），find_mem exact
        //   查表基址不命中偏移 → 子指针须各自 cl_reg_host_buf；k_pool/v_pool/page_table/ids/steps/q 同（分配面注册仿 gdn 先例 q4_gdn.cu:585）。
        //   注册未落 → cl_set_arg miss → 整发射 arg_fail 落 replay（零退化、零增益）。
        if (i == 52) r.rb_mask = (1u << 9) | (1u << 10) | (1u << 11);   // attn_chunk：part_acc=9/part_m=10/part_l=11 输出
        rt.regs[kNames[i]] = r;
    }
}

}  // namespace strata::q4lite::clrt

// shim --cl 模式 launch 改写宏面：dispatch(name, grid, block, stream, args) → 命中走 cl，否则 host。
// host 实现体名 = <name>_host（shim 同时生成 __global__ → static void <name>_host(...)）。
#define STRATA_CL_LAUNCH(name, gx, gy, gz, bx, by, bz, stream, ...)                          \
    do {                                                                                      \
        if (!::strata::q4lite::clrt::strata_cl_launch(                                        \
                #name, (size_t)(gx), (size_t)(gy), (size_t)(gz), (size_t)(bx), (size_t)(by),  \
                (size_t)(bz), (void*)(stream), __VA_ARGS__))                                  \
            name##_host(__VA_ARGS__);                                                         \
    } while (0)