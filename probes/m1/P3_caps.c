/* P3_caps.c — Strata 第二引擎 M1 探针包 · P3：能力机读（纯查询 + 冒烟，安全）
 *
 * 出处：docs/性能计划_GPU主导15tps_分期施工_20261215.md §4.1 预注册表 P3 行
 *       （「出机读结论即达标（能力数据进 M3 弹药库）」）＋ §6.2（dp4a/LUT/subgroup/fp16x2 的准入依据）
 *       docs/复盘评估_Strata_OpenCL多轮优化_20261215.md §2·L5「实测到的平台能力没有回流施工纪律」
 *       「G1 探针 12-12 即测出 dp4a/subgroup(64)/fp16 PASS ↔ 施工纪律仍不用（把 K40 老结论外推到 K90）」。
 * 判据（预注册，**唯一正本在 README.md「M1 预注册判据表」**）：出机读结论即达标（无黄/红档）。
 *
 * 覆盖（任务书逐项对应）：
 *   · platform/device 字符串全集 + extension 列表逐项打行（EXT 行，机读可 grep）
 *   · dp4a / int8 系（cl_khr_integer_dot_product + cl_qcom_dot_product8 + cl_khr_int8_*）＋能力查询位
 *   · subgroup（cl_khr_subgroups + KHR 各 op 扩展 + 设备/核级 SUB_GROUP_SIZES + SUPPORTED_OPS 掩码）
 *   · fp16（cl_khr_fp16 + HALF_FP_CONFIG 位 + OpenCL C __opencl_c_fp16* 计算位面）
 *   · CL_DEVICE_MAX_COMPUTE_UNITS + 队列/原子/图像/SVM 能力位
 *   · 零拷贝候选（cl_import_memory_arm / cl_qcom_export_cl_mem_from_memory_android / cl_khr_external_memory 系）
 *   · 命令缓冲（cl_qcom_command_buffers / cl_ext_command_buffers / cl_khr_command_buffer + 入口点可解析性）
 *   · map 缓存行为冒烟（MAP_WRITE→UNMAP→读回一致性；写腿→MAP_READ；RW map 写回三案）
 *   另：树内现成 K90 探针 third_party/mesa-kgsl/tools/{cl_cmdbuf_probe.c, cl_subgroup_probe.c} 由
 *       build_probe.sh 一并交叉编译、run_m1.sh 的 P3 段一并跑（计划 §4.1 P3 行原文要求）。
 *
 * 用法（设备上）：
 *   ./P3_caps                                   全量机读（主设备＝GPU，退化 ALL）
 *   P3_DEV=Adreno ./P3_caps                     按设备名子串选主设备（大小写不敏感）
 *   P3_ALL_DEVICES=1 ./P3_caps                  其余设备也跑同一套摘要
 *   P3_MAP_MIB=8 ./P3_caps                      map 冒烟缓冲大小（默认 4MiB）
 * 退出码：0 出数 / 2 选不到设备 / 4 驱动装载失败
 *
 * 编译：bash build_probe.sh android
 */
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h>
#include <CL/cl_ext.h>

/* ---- 本树 OpenCL-Headers 的可用性缺口：按注册表值本地补（照 cl_subgroup_probe.c:34-38 树内先例
 *      "不引那个头，直接给值（省依赖）"）。补的都是 Khronos 注册表固定值，非自造。 ---- */
#ifndef CL_DEVICE_SUFFIX                                   /* CL 1.2 cl_device_info，本树头未列 */
#define CL_DEVICE_SUFFIX 0x1042
#endif
#ifndef CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR     /* 本树 cl_ext.h 该块被 CL_ENABLE_BETA_EXTENSIONS 门控 */
#define CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR (1 << 0)
#endif
#ifndef CL_COMMAND_BUFFER_CAPABILITY_DEVICE_SIDE_ENQUEUE_KHR
#define CL_COMMAND_BUFFER_CAPABILITY_DEVICE_SIDE_ENQUEUE_KHR (1 << 1)
#endif
#ifndef CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR
#define CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR (1 << 2)
#endif
#ifndef CL_DEVICE_COMMAND_BUFFER_CAPABILITIES_KHR
#define CL_DEVICE_COMMAND_BUFFER_CAPABILITIES_KHR 0x12A9
#endif
#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR
#define CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR 0x1073
#endif
#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_8BIT_KHR
#define CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_8BIT_KHR 0x1074
#endif
#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR
#define CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR 0x1075
#endif
#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR
#define CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR (1 << 0)
#endif
#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_KHR
#define CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_KHR (1 << 1)
#endif

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ===================== OpenCL 装载层（自含副本，与 P1_gpu_bw.c 逐字同源） ===================== */
#define OCLFN(ret, name, args)                      \
    typedef ret(CL_API_ENTRY *fn_##name) args;      \
    static fn_##name p_##name

OCLFN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *));
OCLFN(cl_int, clGetPlatformInfo, (cl_platform_id, cl_platform_info, size_t, void *, size_t *));
OCLFN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *));
OCLFN(cl_int, clGetDeviceInfo, (cl_device_id, cl_device_info, size_t, void *, size_t *));
OCLFN(cl_context, clCreateContext, (const cl_context_properties *, cl_uint, const cl_device_id *,
                                    void (CL_CALLBACK *)(const char *, const void *, size_t, void *), void *, cl_int *));
OCLFN(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_command_queue_properties, cl_int *));
OCLFN(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void *, cl_int *));
OCLFN(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char **, const size_t *, cl_int *));
OCLFN(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id *, const char *,
                               void (CL_CALLBACK *)(cl_program, void *), void *));
OCLFN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *));
OCLFN(cl_kernel, clCreateKernel, (cl_program, const char *, cl_int *));
OCLFN(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void *));
OCLFN(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                       const size_t *, cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clEnqueueWriteBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *,
                                     cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *,
                                    cl_uint, const cl_mem *, cl_event *));
OCLFN(void *, clEnqueueMapBuffer, (cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t,
                                   cl_uint, const cl_mem *, cl_event *, cl_int *));
OCLFN(cl_int, clEnqueueUnmapMemObject, (cl_command_queue, cl_mem, void *, cl_uint, const cl_mem *, cl_event *));
OCLFN(cl_int, clFinish, (cl_command_queue));
OCLFN(cl_int, clReleaseMemObject, (cl_mem));
OCLFN(cl_int, clReleaseKernel, (cl_kernel));
OCLFN(cl_int, clReleaseProgram, (cl_program));
OCLFN(cl_int, clReleaseCommandQueue, (cl_command_queue));
OCLFN(cl_int, clReleaseContext, (cl_context));
OCLFN(void *, clGetExtensionFunctionAddressForPlatform, (cl_platform_id, const char *));
OCLFN(cl_int, clGetKernelSubGroupInfo, (cl_kernel, cl_device_id, cl_kernel_sub_group_info, size_t,
                                        const void *, size_t, size_t *));

static void *g_ocl = NULL;
static const char *g_backend = "(linked)";
static fn_clGetExtensionFunctionAddressForPlatform g_eafp;
static cl_platform_id g_plat = NULL;

static void *ocl_sym(const char *n) {
    void *p = NULL;
#ifdef M1_USE_LINK
    p = dlsym(RTLD_DEFAULT, n);
#endif
    if (!p && g_ocl) p = dlsym(g_ocl, n);
    if (!p && g_eafp && g_plat) p = g_eafp(g_plat, n);
    return p;
}
#define OCL_REQ(name)                                                        \
    do {                                                                     \
        p_##name = (fn_##name) ocl_sym(#name);                               \
        if (!p_##name) { fprintf(stderr, "FATAL: 驱动缺 %s\n", #name); exit(4); } \
    } while (0)
#define OCL_OPT(name)                                                        \
    do {                                                                     \
        p_##name = (fn_##name) ocl_sym(#name);                               \
        if (!p_##name) fprintf(stderr, "NOTE: 驱动无 %s（该面记 not_supported）\n", #name); \
    } while (0)

static int env_int(const char *k, int dflt) {
    const char *v = getenv(k);
    if (!v || !*v) return dflt;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    return (end && end != v) ? (int) n : dflt;
}
static int ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 1;
    size_t hn = strlen(hay), nn = strlen(needle);
    if (nn > hn) return 0;
    for (size_t i = 0; i + nn <= hn; ++i) {
        size_t j = 0;
        for (; j < nn; ++j) {
            char a = hay[i + j], b = needle[j];
            if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
            if (a != b) break;
        }
        if (j == nn) return 1;
    }
    return 0;
}
static void one_line(char *s) {
    for (; *s; ++s) if (*s == '\n' || *s == '\r' || *s == '\t') *s = ' ';
}

/* ------------------------------- 机读打印助手 ------------------------------- */
static const char *g_exts = "";

static void cap_str(cl_device_id d, cl_device_info q, const char *key) {
    char buf[8192];
    size_t need = 0;
    memset(buf, 0, sizeof buf);
    cl_int e = p_clGetDeviceInfo(d, q, sizeof buf - 1, buf, &need);
    if (e == CL_SUCCESS) { one_line(buf); printf("CAP %s=\"%s\"\n", key, buf); }
    else printf("CAP %s rc=%d (查询失败)\n", key, e);
}
static void cap_u64(cl_device_id d, cl_device_info q, const char *key) {
    cl_ulong v = 0;
    cl_int e = p_clGetDeviceInfo(d, q, sizeof v, &v, NULL);
    if (e == CL_SUCCESS) printf("CAP %s=%llu\n", key, (unsigned long long) v);
    else printf("CAP %s rc=%d (查询失败)\n", key, e);
}
static void cap_u32(cl_device_id d, cl_device_info q, const char *key) {
    cl_uint v = 0;
    cl_int e = p_clGetDeviceInfo(d, q, sizeof v, &v, NULL);
    if (e == CL_SUCCESS) printf("CAP %s=%u\n", key, v);
    else printf("CAP %s rc=%d (查询失败)\n", key, e);
}
static void cap_sz(cl_device_id d, cl_device_info q, const char *key) {
    size_t v = 0;
    cl_int e = p_clGetDeviceInfo(d, q, sizeof v, &v, NULL);
    if (e == CL_SUCCESS) printf("CAP %s=%zu\n", key, v);
    else printf("CAP %s rc=%d (查询失败)\n", key, e);
}
static void cap_bool(cl_device_id d, cl_device_info q, const char *key) {
    cl_bool v = 0;
    cl_int e = p_clGetDeviceInfo(d, q, sizeof v, &v, NULL);
    if (e == CL_SUCCESS) printf("CAP %s=%d\n", key, (int) v);
    else printf("CAP %s rc=%d (查询失败)\n", key, e);
}
typedef struct { cl_ulong bit; const char *name; } bitent_t;
static void cap_bits(cl_device_id d, cl_device_info q, const char *key, const bitent_t *bits) {
    cl_ulong v = 0;
    cl_int e = p_clGetDeviceInfo(d, q, sizeof v, &v, NULL);
    if (e != CL_SUCCESS) { printf("CAP %s rc=%d (查询失败)\n", key, e); return; }
    printf("CAP %s=0x%llx", key, (unsigned long long) v);
    for (const bitent_t *b = bits; b && b->name; ++b) printf(" %s=%d", b->name, (v & b->bit) ? 1 : 0);
    printf("\n");
}
static void cap_usizes(cl_device_id d, cl_device_info q, const char *key, int n) {
    size_t v[8] = {0};
    if (n > 8) n = 8;
    cl_int e = p_clGetDeviceInfo(d, q, sizeof(size_t) * (size_t) n, v, NULL);
    if (e != CL_SUCCESS) { printf("CAP %s rc=%d (查询失败)\n", key, e); return; }
    printf("CAP %s", key);
    for (int i = 0; i < n; ++i) printf(" [%d]=%zu", i, v[i]);
    printf("\n");
}
static void cap_u32arr(cl_device_id d, cl_device_info q, const char *key, int n) {
    cl_uint v[32] = {0};
    if (n > 32) n = 32;
    size_t need = 0;
    cl_int e = p_clGetDeviceInfo(d, q, sizeof(cl_uint) * (size_t) n, v, &need);
    if (e != CL_SUCCESS) { printf("CAP %s rc=%d (查询失败)\n", key, e); return; }
    printf("CAP %s bytes=%zu", key, need);
    for (size_t i = 0; i < need / sizeof(cl_uint) && (int) i < n; ++i) printf(" %u", v[i]);
    printf("\n");
}
/* 扩展串逐项打行（任务书"extension 列表逐项打行"） */
static void ext_itemize(const char *exts) {
    static char copy[65536];
    snprintf(copy, sizeof copy, "%s", exts ? exts : "");
    int idx = 0;
    char *save = NULL;
    for (char *tok = strtok_r(copy, " \t\n\r", &save); tok; tok = strtok_r(NULL, " \t\n\r", &save)) {
        printf("EXT idx=%d name=%s\n", idx++, tok);
        if (idx > 4096) break;
    }
    printf("EXT count=%d\n", idx);
}
static int ext_has(const char *exts, const char *name) {
    if (!exts || !name) return 0;
    size_t n = strlen(name);
    const char *p = exts;
    while ((p = strstr(p, name)) != NULL) {
        int left_ok = (p == exts) || p[-1] == ' ' || p[-1] == '\t';
        const char *after = p + n;
        int right_ok = (*after == 0 || *after == ' ' || *after == '\t' || *after == '\n');
        if (left_ok && right_ok) return 1;
        p = after;
    }
    return 0;
}
static void fam(const char *family, const char *name) {
    printf("FAM family=%s ext=%s present=%d\n", family, name, ext_has(g_exts, name) ? 1 : 0);
}
static void fam_multi(const char *family, const char *const *names) {
    for (const char *const *p = names; p && *p; ++p) fam(family, *p);
}

/* ------------------------------- 候选扩展名表（缺席＝present=0，也是数据） ------------------------------- */
static const char *const FAM_DOT[] = {
    "cl_khr_integer_dot_product", "cl_qcom_dot_product8", "cl_khr_int8_base_type",
    "cl_khr_int8_extended", "cl_khr_int16_base_type", "cl_khr_int16_extended",
    "cl_khr_byte_addressable_store", "cl_qcom_integer_dot_product", NULL
};
static const char *const FAM_SGB[] = {
    "cl_khr_subgroups", "cl_khr_subgroup_ballot", "cl_khr_subgroup_shuffle",
    "cl_khr_subgroup_shuffle_relative", "cl_khr_subgroup_clustered_reduce",
    "cl_khr_subgroup_rotate", "cl_khr_subgroup_extended_types",
    "cl_khr_subgroup_non_uniform_vote", "cl_khr_subgroup_non_uniform_arithmetic",
    "cl_khr_subgroup_named_barrier", "cl_qcom_subgroup_shuffle",
    "cl_qcom_reqd_sub_group_size", "cl_intel_subgroups", NULL
};
static const char *const FAM_FP16[] = {
    "cl_khr_fp16", "cl_khr_fp64", "cl_qcom_fp16_compute", NULL
};
static const char *const FAM_QUEUE[] = {
    "cl_khr_command_queue", "cl_qcom_shared_context", "cl_qcom_ocl_lease_requests", NULL
};
static const char *const FAM_ATOMIC[] = {
    "cl_khr_global_int32_base_atomics", "cl_khr_global_int32_extended_atomics",
    "cl_khr_local_int32_base_atomics", "cl_khr_local_int32_extended_atomics",
    "cl_khr_int64_base_atomics", "cl_khr_int64_extended_atomics",
    "cl_qcom_fp32_atomic_operations", "cl_qcom_fp16_atomic_operations", NULL
};
static const char *const FAM_IMG[] = {
    "cl_khr_3d_image_writes", "cl_khr_gl_sharing", "cl_khr_d3d11_sharing", NULL
};
static const char *const FAM_ZC[] = {
    "cl_arm_import_memory", "cl_import_memory_arm", "cl_arm_shared_virtual_memory",
    "cl_qcom_export_cl_mem_from_memory_android", "cl_qcom_create_buffer_from_memory_android",
    "cl_khr_external_memory", "cl_khr_external_memory_opaque_fd", "cl_khr_external_memory_dma_buf",
    "cl_khr_external_semaphore", "cl_khr_external_semaphore_opaque_fd",
    "cl_qcom_android_hardware_buffer", "cl_qcom_android_native_buffer",
    "cl_qcom_system_memory", "cl_qcom_large_buffer", "cl_qcom_onchip_global_memory",
    "cl_qcom_persistent_memory", "cl_qcom_internal_buffer", NULL
};
static const char *const FAM_CMDBUF[] = {
    "cl_khr_command_buffer", "cl_ext_command_buffers", "cl_qcom_command_buffers",
    "cl_khr_command_buffer_mutable_dispatch", "cl_khr_command_buffer_multi_device", NULL
};
static const char *const FAM_MISC[] = {
    "cl_khr_il_programs", "cl_khr_spir", "cl_qcom_progbin", "cl_qcom_offline_compilation",
    "cl_qcom_get_program_binary", "cl_qcom_gpu_clock_control", "cl_qcom_gpu_region_control",
    "cl_qcom_q6", "cl_qcom_extended_api", "cl_qcom_get_kernel_sampling_data",
    "cl_qcom_extension_wrapper_expression", NULL
};

static const bitent_t BITS_ATOMIC[] = {
    {CL_DEVICE_ATOMIC_ORDER_RELAXED, "ORDER_RELAXED"}, {CL_DEVICE_ATOMIC_ORDER_ACQ_REL, "ORDER_ACQ_REL"},
    {CL_DEVICE_ATOMIC_ORDER_SEQ_CST, "ORDER_SEQ_CST"}, {CL_DEVICE_ATOMIC_SCOPE_WORK_ITEM, "SCOPE_WORK_ITEM"},
    {CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP, "SCOPE_WORK_GROUP"}, {CL_DEVICE_ATOMIC_SCOPE_DEVICE, "SCOPE_DEVICE"},
    {CL_DEVICE_ATOMIC_SCOPE_ALL_DEVICES, "SCOPE_ALL_DEVICES"}, {0, NULL}
};
static const bitent_t BITS_QUEUE_ONHOST[] = {
    {CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, "OUT_OF_ORDER"}, {CL_QUEUE_PROFILING_ENABLE, "PROFILING"}, {0, NULL}
};
static const bitent_t BITS_QUEUE_ONDEV[] = {
    {CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, "OUT_OF_ORDER"}, {CL_QUEUE_PROFILING_ENABLE, "PROFILING"},
    {CL_QUEUE_ON_DEVICE, "ON_DEVICE"}, {CL_QUEUE_ON_DEVICE_DEFAULT, "ON_DEVICE_DEFAULT"}, {0, NULL}
};
static const bitent_t BITS_SVM[] = {
    {CL_DEVICE_SVM_COARSE_GRAIN_BUFFER, "COARSE_GRAIN_BUFFER"}, {CL_DEVICE_SVM_FINE_GRAIN_BUFFER, "FINE_GRAIN_BUFFER"},
    {CL_DEVICE_SVM_FINE_GRAIN_SYSTEM, "FINE_GRAIN_SYSTEM"}, {CL_DEVICE_SVM_ATOMICS, "ATOMICS"}, {0, NULL}
};
static const bitent_t BITS_FP[] = {
    {CL_FP_DENORM, "DENORM"}, {CL_FP_INF_NAN, "INF_NAN"}, {CL_FP_ROUND_TO_NEAREST, "ROUND_TO_NEAREST"},
    {CL_FP_ROUND_TO_ZERO, "ROUND_TO_ZERO"}, {CL_FP_ROUND_TO_INF, "ROUND_TO_INF"}, {CL_FP_FMA, "FMA"},
    {CL_FP_SOFT_FLOAT, "SOFT_FLOAT"}, {CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT, "CORRECTLY_ROUNDED_DIVIDE_SQRT"}, {0, NULL}
};
static const bitent_t BITS_DOT[] = {
    {CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR, "INPUT_4x8BIT_PACKED"},
    {CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_KHR, "INPUT_4x8BIT"}, {0, NULL}
};
static const bitent_t BITS_CMD[] = {
    {CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR, "KERNEL_PRINTF"},
    {CL_COMMAND_BUFFER_CAPABILITY_DEVICE_SIDE_ENQUEUE_KHR, "DEVICE_SIDE_ENQUEUE"},
    {CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR, "SIMULTANEOUS_USE"}, {0, NULL}
};
static const bitent_t BITS_EXEC[] = {
    {CL_EXEC_KERNEL, "KERNEL"},
#ifdef CL_EXEC_NATIVE_KERNEL
    {CL_EXEC_NATIVE_KERNEL, "NATIVE_KERNEL"},
#endif
    {0, NULL}
};

/* cl_khr_subgroups 的 SUPPORTED_OPS 掩码：本探针自定义口径＝KHR 家族在场位（位定义正本见 README
 * §「SUPPORTED_OPS 掩码」表；不用厂商私有语义，避免口径漂移）。 */
static cl_ulong sgb_ops_mask(const char *exts) {
    cl_ulong m = 0;
    if (ext_has(exts, "cl_khr_subgroups")) m |= 1ull << 0;
    if (ext_has(exts, "cl_khr_subgroup_ballot")) m |= 1ull << 1;
    if (ext_has(exts, "cl_khr_subgroup_shuffle")) m |= 1ull << 2;
    if (ext_has(exts, "cl_khr_subgroup_shuffle_relative")) m |= 1ull << 3;
    if (ext_has(exts, "cl_khr_subgroup_clustered_reduce")) m |= 1ull << 4;
    if (ext_has(exts, "cl_khr_subgroup_rotate")) m |= 1ull << 5;
    if (ext_has(exts, "cl_khr_subgroup_extended_types")) m |= 1ull << 6;
    if (ext_has(exts, "cl_khr_subgroup_non_uniform_vote")) m |= 1ull << 7;
    if (ext_has(exts, "cl_khr_subgroup_non_uniform_arithmetic")) m |= 1ull << 8;
    if (ext_has(exts, "cl_khr_subgroup_named_barrier")) m |= 1ull << 9;
    if (ext_has(exts, "cl_qcom_subgroup_shuffle")) m |= 1ull << 10;
    return m;
}

/* ------------------------------- map 冒烟 ------------------------------- */
static uint32_t sm_pat(size_t i, int salt) {
    uint64_t x = (uint64_t) i * 0x9E3779B97F4A7C15ull + (uint64_t) salt * 0xBF58476D1CE4E5B9ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27;
    return (uint32_t) (x >> 17);
}
static void map_smoke(cl_context ctx, cl_command_queue q, int mib) {
    const size_t bytes = (size_t) mib * 1024u * 1024u;
    const size_t check = bytes < ((size_t) 4u << 20) ? bytes : ((size_t) 4u << 20);
    cl_int e = CL_SUCCESS;
    printf("MAP_SMOKE_BEGIN bytes=%zu check=%zu\n", bytes, check);
    cl_mem b = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &e);
    if (!b) { printf("MAP_SMOKE stage=alloc err=%d result=skipped\n", e); return; }
    uint32_t *rb = (uint32_t *) malloc(check);
    uint32_t *hb = (uint32_t *) malloc(bytes);
    if (!rb || !hb) { printf("MAP_SMOKE stage=hostbuf err=oom result=skipped\n"); free(rb); free(hb); p_clReleaseMemObject(b); return; }

    /* ① MAP_WRITE 填图案 → UNMAP → 读回比对 */
    e = CL_SUCCESS;
    void *mp = p_clEnqueueMapBuffer(q, b, CL_TRUE, CL_MAP_WRITE, 0, bytes, 0, NULL, NULL, &e);
    if (mp && e == CL_SUCCESS) {
        uint32_t *mw = (uint32_t *) mp;
        for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) mw[i] = sm_pat(i, 1);
        cl_int ue = p_clEnqueueUnmapMemObject(q, b, mp, 0, NULL, NULL);
        printf("MAP_SMOKE case=map_write_then_readback unmap_err=%d\n", ue);
        p_clFinish(q);
        memset(rb, 0, check);
        e = p_clEnqueueReadBuffer(q, b, CL_TRUE, 0, check, rb, 0, NULL, NULL);
        if (e == CL_SUCCESS) e = p_clFinish(q);
        size_t bad = 0, first = 0;
        if (e == CL_SUCCESS)
            for (size_t i = 0; i < check / sizeof(uint32_t); ++i)
                if (rb[i] != sm_pat(i, 1)) { if (!bad) first = i; ++bad; }
        printf("MAP_SMOKE case=map_write_then_readback read_err=%d mismatch=%zu first_idx=%zu consistent=%d\n",
               e, bad, first, (e == CL_SUCCESS && !bad) ? 1 : 0);
    } else {
        printf("MAP_SMOKE case=map_write_then_readback map_err=%d consistent=0\n", e);
    }

    /* ② 写腿 → MAP_READ 直读（map 读腿是否看到写腿现值） */
    for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) hb[i] = sm_pat(i, 2);
    e = p_clEnqueueWriteBuffer(q, b, CL_TRUE, 0, bytes, hb, 0, NULL, NULL);
    if (e == CL_SUCCESS) e = p_clFinish(q);
    printf("MAP_SMOKE case=write_then_map_read write_err=%d\n", e);
    e = CL_SUCCESS;
    void *mp2 = p_clEnqueueMapBuffer(q, b, CL_TRUE, CL_MAP_READ, 0, bytes, 0, NULL, NULL, &e);
    if (mp2 && e == CL_SUCCESS) {
        const uint32_t *v = (const uint32_t *) mp2;
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < check / sizeof(uint32_t); ++i)
            if (v[i] != sm_pat(i, 2)) { if (!bad) first = i; ++bad; }
        printf("MAP_SMOKE case=write_then_map_read mismatch=%zu first_idx=%zu consistent=%d\n",
               bad, first, bad ? 0 : 1);
        cl_int ue = p_clEnqueueUnmapMemObject(q, b, mp2, 0, NULL, NULL);
        printf("MAP_SMOKE case=write_then_map_read unmap_err=%d\n", ue);
        p_clFinish(q);
    } else {
        printf("MAP_SMOKE case=write_then_map_read map_err=%d consistent=0\n", e);
    }

    /* ③ RW map 原地改 → unmap → 读回（写回是否真落到 cl_mem；M2 map 语义/P7 的判据前置） */
    e = CL_SUCCESS;
    void *mp3 = p_clEnqueueMapBuffer(q, b, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, bytes, 0, NULL, NULL, &e);
    if (mp3 && e == CL_SUCCESS) {
        uint32_t *v = (uint32_t *) mp3;
        for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) v[i] = sm_pat(i, 3);
        cl_int ue = p_clEnqueueUnmapMemObject(q, b, mp3, 0, NULL, NULL);
        p_clFinish(q);
        memset(rb, 0, check);
        e = p_clEnqueueReadBuffer(q, b, CL_TRUE, 0, check, rb, 0, NULL, NULL);
        if (e == CL_SUCCESS) e = p_clFinish(q);
        size_t bad = 0, first = 0;
        if (e == CL_SUCCESS)
            for (size_t i = 0; i < check / sizeof(uint32_t); ++i)
                if (rb[i] != sm_pat(i, 3)) { if (!bad) first = i; ++bad; }
        printf("MAP_SMOKE case=rw_map_writeback unmap_err=%d read_err=%d mismatch=%zu first_idx=%zu consistent=%d\n",
               ue, e, bad, first, (e == CL_SUCCESS && !bad) ? 1 : 0);
    } else {
        printf("MAP_SMOKE case=rw_map_writeback map_err=%d consistent=0\n", e);
    }
    free(rb);
    free(hb);
    p_clReleaseMemObject(b);
    printf("MAP_SMOKE_END\n");
}

/* --------------------- 核级 subgroup 查询（含真发一次，永假支无副作用） --------------------- */
typedef cl_int (*fn_sgb_khr)(void *, cl_device_id, cl_int, size_t, const void *, size_t *);
static const char *SG_SRC =
    "#ifdef cl_khr_subgroups\n"
    "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
    "#endif\n"
    "__kernel void k_sgb_probe(__global float *o) {\n"
    "    const size_t i = get_global_id(0);\n"
    "    if (o[0] == 1.2345e38f) o[0] = (float)i;\n"
    "}\n";

static void kernel_subgroup_probes(cl_context ctx, cl_device_id dev, cl_command_queue q, cl_mem sink) {
    cl_int e = CL_SUCCESS;
    cl_program prog = p_clCreateProgramWithSource(ctx, 1, &SG_SRC, NULL, &e);
    if (!prog) { printf("CAP kernel_sgb program_err=%d\n", e); return; }
    const char *opt = "-cl-std=CL3.0";
    e = p_clBuildProgram(prog, 1, &dev, opt, NULL, NULL);
    if (e != CL_SUCCESS) {
        printf("NOTE: subgroup 核带 %s 编译失败 err=%d ⇒ 退回空旗标重试\n", opt, e);
        opt = "";
        e = p_clBuildProgram(prog, 1, &dev, opt, NULL, NULL);
    }
    if (e != CL_SUCCESS) {
        char log[4096];
        size_t got = 0;
        memset(log, 0, sizeof log);
        p_clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log - 1, log, &got);
        log[got] = 0;
        printf("CAP kernel_sgb build_err=%d build_opts=\"%s\"\n", e, opt);
        printf("KERNEL_BUILD_LOG_BEGIN\n%s\nKERNEL_BUILD_LOG_END\n", log);
        p_clReleaseProgram(prog);
        return;
    }
    printf("CAP kernel_sgb build_ok=1 build_opts=\"%s\"\n", opt);
    cl_kernel k = p_clCreateKernel(prog, "k_sgb_probe", &e);
    if (!k) { printf("CAP kernel_sgb create_err=%d\n", e); p_clReleaseProgram(prog); return; }
    p_clSetKernelArg(k, 0, sizeof(cl_mem), &sink);

    size_t gws = 1024;
    if (p_clGetKernelSubGroupInfo) {
        cl_uint v = 0;
        size_t need = 0;
        e = p_clGetKernelSubGroupInfo(k, dev, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof gws, &gws, sizeof v, &need);
        if (e == CL_SUCCESS) printf("CAP kernel_max_sub_group_size_for_ndrange=%u (gws=1024)\n", v);
        else printf("CAP kernel_max_sub_group_size_for_ndrange rc=%d\n", e);
        v = 0; need = 0;
        e = p_clGetKernelSubGroupInfo(k, dev, CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE, sizeof gws, &gws, sizeof v, &need);
        if (e == CL_SUCCESS) printf("CAP kernel_sub_group_count_for_ndrange=%u (gws=1024)\n", v);
        else printf("CAP kernel_sub_group_count_for_ndrange rc=%d\n", e);
        /* CL3.0 核级枚举值（注册表 0x2039/0x203A；本树头未给宏，值在此点名，查不动就如实报 rc） */
        v = 0; need = 0;
        e = p_clGetKernelSubGroupInfo(k, dev, (cl_kernel_sub_group_info) 0x2039, 0, NULL, sizeof v, &need);
        if (e == CL_SUCCESS) printf("CAP kernel_sub_group_info_MAX_SUB_GROUP_SIZE=%u\n", v);
        else printf("CAP kernel_sub_group_info_MAX_SUB_GROUP_SIZE rc=%d\n", e);
        v = 0; need = 0;
        e = p_clGetKernelSubGroupInfo(k, dev, (cl_kernel_sub_group_info) 0x203A, 0, NULL, sizeof v, &need);
        if (e == CL_SUCCESS) printf("CAP kernel_sub_group_info_MAX_NUM_SUB_GROUPS=%u\n", v);
        else printf("CAP kernel_sub_group_info_MAX_NUM_SUB_GROUPS rc=%d\n", e);
    } else {
        printf("CAP kernel_sub_group_info=not_supported (无 clGetKernelSubGroupInfo)\n");
    }
    /* KHR 形态入口（ICD 下地址要向平台要） */
    {
        fn_sgb_khr f = (fn_sgb_khr) ocl_sym("clGetKernelSubGroupInfoKHR");
        if (f) {
            cl_uint v = 0;
            size_t need = 0;
            cl_int r = f((void *) (intptr_t) k, dev, 0x2039, 0, NULL, &need);
            printf("CAP kernel_sgb_infoKHR present=1 probe_rc=%d need=%zu\n", r, need);
            if (r == CL_SUCCESS && need == sizeof v) {
                r = f((void *) (intptr_t) k, dev, 0x2039, 0, NULL, &need);
                (void) v;
                printf("CAP kernel_sgb_infoKHR_max_sub_group_size_query=ok\n");
            }
        } else {
            printf("CAP kernel_sgb_infoKHR present=0\n");
        }
    }
    /* 真发一次（永假支，不改内存）：证明该核可执行，不是只编得过 */
    size_t lws = 0;
    e = p_clEnqueueNDRangeKernel(q, k, 1, NULL, &gws, lws ? &lws : NULL, 0, NULL, NULL);
    printf("CAP kernel_sgb launch_err=%d\n", e);
    if (e == CL_SUCCESS) p_clFinish(q);
    p_clReleaseKernel(k);
    p_clReleaseProgram(prog);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);   /* [lead 2026-12-15] 行缓冲：中途被 kill 也留现场 */
    const char *forced = getenv("PROBE_OCL");
    const char *dev_want = getenv("P3_DEV");
    const int all_devs = env_int("P3_ALL_DEVICES", 0);
    int map_mib = env_int("P3_MAP_MIB", 4);
    if (map_mib < 1) map_mib = 1;
    if (map_mib > 64) map_mib = 64;

#ifndef M1_USE_LINK
    {
        const char *cand[4];
        int n = 0;
        if (forced && *forced) cand[n++] = forced;
        else { cand[n++] = "libOpenCL.so"; cand[n++] = "/vendor/lib64/libOpenCL.so"; cand[n++] = "/system/lib64/libOpenCL.so"; }
        for (int i = 0; i < n; ++i) {
            void *h = dlopen(cand[i], RTLD_NOW | RTLD_GLOBAL);
            if (!h) { fprintf(stderr, "NOTE: dlopen %s: %s\n", cand[i], dlerror()); continue; }
            fn_clGetPlatformIDs gpi = (fn_clGetPlatformIDs) dlsym(h, "clGetPlatformIDs");
            cl_uint np = 0;
            cl_int rc = gpi ? gpi(0, NULL, &np) : -1;
            if (!gpi || rc != CL_SUCCESS || np == 0) {
                fprintf(stderr, "NOTE: %s rc=%d nplatform=%u ⇒ 不认\n", cand[i], rc, np);
                dlclose(h);
                continue;
            }
            g_ocl = h; g_backend = cand[i];
            break;
        }
        if (!g_ocl) { fprintf(stderr, "FATAL: 无可用 OpenCL 驱动（可 PROBE_OCL=<路径> 指定）\n"); return 4; }
    }
#else
    (void) forced;
#endif
    OCL_REQ(clGetPlatformIDs); OCL_REQ(clGetPlatformInfo); OCL_REQ(clGetDeviceIDs); OCL_REQ(clGetDeviceInfo);
    OCL_REQ(clCreateContext); OCL_REQ(clCreateCommandQueue); OCL_REQ(clCreateBuffer);
    OCL_REQ(clCreateProgramWithSource); OCL_REQ(clBuildProgram); OCL_REQ(clGetProgramBuildInfo);
    OCL_REQ(clCreateKernel); OCL_REQ(clSetKernelArg); OCL_REQ(clEnqueueNDRangeKernel);
    OCL_REQ(clEnqueueWriteBuffer); OCL_REQ(clEnqueueReadBuffer);
    OCL_REQ(clEnqueueMapBuffer); OCL_REQ(clEnqueueUnmapMemObject); OCL_REQ(clFinish);
    OCL_REQ(clReleaseMemObject); OCL_REQ(clReleaseKernel); OCL_REQ(clReleaseProgram);
    OCL_REQ(clReleaseCommandQueue); OCL_REQ(clReleaseContext);
    OCL_OPT(clGetExtensionFunctionAddressForPlatform);
    OCL_OPT(clGetKernelSubGroupInfo);

    cl_uint nplat = 0;
    if (p_clGetPlatformIDs(8, NULL, &nplat) != CL_SUCCESS || nplat == 0) { fprintf(stderr, "FATAL: 无 platform\n"); return 2; }
    if (nplat > 8) nplat = 8;
    cl_platform_id plats[8] = {0};
    p_clGetPlatformIDs(nplat, plats, NULL);
    g_plat = plats[0];
    printf("P3_CFG backend=%s nplatform=%u\n", g_backend, nplat);
    static const struct { cl_platform_info q; const char *k; } PS[] = {
        {CL_PLATFORM_PROFILE, "profile"}, {CL_PLATFORM_VERSION, "version"},
        {CL_PLATFORM_NAME, "name"}, {CL_PLATFORM_VENDOR, "vendor"}, {CL_PLATFORM_EXTENSIONS, "extensions"},
    };
    for (cl_uint i = 0; i < nplat; ++i) {
        static char buf[65536];
        size_t need2 = 0;
        for (unsigned t = 0; t < sizeof PS / sizeof PS[0]; ++t) {
            memset(buf, 0, sizeof buf);
            cl_int e = p_clGetPlatformInfo(plats[i], PS[t].q, sizeof buf - 1, buf, &need2);
            if (e != CL_SUCCESS) { printf("PLATFORM i=%u %s rc=%d\n", i, PS[t].k, e); continue; }
            if (strcmp(PS[t].k, "extensions") != 0) { one_line(buf); printf("PLATFORM i=%u %s=\"%s\"\n", i, PS[t].k, buf); }
            else {
                printf("PLATFORM i=%u extensions_len=%zu\n", i, need2);
                static char copy[65536];
                snprintf(copy, sizeof copy, "%s", buf);
                int idx = 0;
                char *save = NULL;
                for (char *tok = strtok_r(copy, " \t\n", &save); tok; tok = strtok_r(NULL, " \t\n", &save))
                    printf("PLATFORM_EXT i=%u idx=%d name=%s\n", i, idx++, tok);
            }
        }
    }

    cl_device_id devs[16] = {0};
    cl_uint ndev = 0;
    cl_int e = p_clGetDeviceIDs(g_plat, CL_DEVICE_TYPE_ALL, 16, devs, &ndev);
    if (e != CL_SUCCESS || ndev == 0) { fprintf(stderr, "FATAL: 无可枚举设备 err=%d\n", e); return 2; }
    if (ndev > 16) ndev = 16;
    cl_device_id main_dev = devs[0];
    int found = 0;
    for (cl_uint i = 0; i < ndev && !found; ++i) {
        char nm[256] = {0};
        p_clGetDeviceInfo(devs[i], CL_DEVICE_NAME, sizeof nm - 1, nm, NULL);
        if (dev_want && *dev_want) {
            if (ci_contains(nm, dev_want)) { main_dev = devs[i]; found = 1; }
        } else {
            cl_device_type t = 0;
            p_clGetDeviceInfo(devs[i], CL_DEVICE_TYPE, sizeof t, &t, NULL);
            if (t & CL_DEVICE_TYPE_GPU) { main_dev = devs[i]; found = 1; }
        }
    }
    printf("P3_CFG ndev=%u main_dev_selected=%s\n", ndev, found ? "yes" : "fallback_idx0");

    /* ---------------- 主设备全量机读 ---------------- */
    static char extbuf[65536];
    size_t need = 0;
    memset(extbuf, 0, sizeof extbuf);
    e = p_clGetDeviceInfo(main_dev, CL_DEVICE_EXTENSIONS, sizeof extbuf - 1, extbuf, &need);
    if (e != CL_SUCCESS) { extbuf[0] = 0; need = 0; }
    one_line(extbuf);
    g_exts = extbuf;

    printf("P3_DEVICE_BEGIN\n");
    {   /* device_type 单独解码 */
        cl_device_type t = 0;
        p_clGetDeviceInfo(main_dev, CL_DEVICE_TYPE, sizeof t, &t, NULL);
        printf("CAP device_type=0x%llx GPU=%d CPU=%d ACCELERATOR=%d\n", (unsigned long long) t,
               (t & CL_DEVICE_TYPE_GPU) ? 1 : 0, (t & CL_DEVICE_TYPE_CPU) ? 1 : 0,
               (t & CL_DEVICE_TYPE_ACCELERATOR) ? 1 : 0);
    }
    cap_str(main_dev, CL_DEVICE_PROFILE, "profile");
    cap_str(main_dev, CL_DEVICE_VERSION, "device_version");
    cap_str(main_dev, CL_DEVICE_NAME, "name");
    cap_str(main_dev, CL_DEVICE_VENDOR, "vendor");
    cap_str(main_dev, CL_DRIVER_VERSION, "driver_version");
    cap_str(main_dev, CL_DEVICE_SUFFIX, "suffix");
    cap_str(main_dev, CL_DEVICE_BUILT_IN_KERNELS, "builtin_kernels");
    cap_str(main_dev, CL_DEVICE_EXTENSIONS, "extensions_head");     /* 串头一份，逐项另见 EXT 行 */
    {   /* OpenCL C features：fp16 / subgroups / dot product / int64 的"计算位"正身 */
        cl_name_version fv[96];
        size_t n2 = 0;
        memset(fv, 0, sizeof fv);
        e = p_clGetDeviceInfo(main_dev, CL_DEVICE_OPENCL_C_FEATURES, sizeof fv, fv, &n2);
        if (e == CL_SUCCESS) {
            printf("CAP opencl_c_features_count=%zu\n", n2 / sizeof(cl_name_version));
            for (size_t i = 0; i < n2 / sizeof(cl_name_version); ++i)
                printf("OPENCL_C_FEATURE idx=%zu name=%s\n", i, fv[i].name);
        } else printf("CAP opencl_c_features rc=%d (驱动不吐 __opencl_c_* 面)\n", e);
    }
    printf("CAP extensions_len=%zu\n", need);
    ext_itemize(extbuf);

    cap_u32(main_dev, CL_DEVICE_MAX_COMPUTE_UNITS, "max_compute_units");
    cap_u32(main_dev, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, "max_work_item_dimensions");
    cap_usizes(main_dev, CL_DEVICE_MAX_WORK_ITEM_SIZES, "max_work_item_sizes", 3);
    cap_sz(main_dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, "max_work_group_size");
    cap_u32(main_dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR, "vec_width_char");
    cap_u32(main_dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_SHORT, "vec_width_short");
    cap_u32(main_dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT, "vec_width_int");
    cap_u32(main_dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_LONG, "vec_width_long");
    cap_u32(main_dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT, "vec_width_float");
    cap_u32(main_dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_DOUBLE, "vec_width_double");
    cap_u32(main_dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF, "vec_width_half");
    cap_u32(main_dev, CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT, "native_vec_width_float");
    cap_u32(main_dev, CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF, "native_vec_width_half");
    cap_u64(main_dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, "max_mem_alloc_size");
    cap_u64(main_dev, CL_DEVICE_GLOBAL_MEM_SIZE, "global_mem_size");
    cap_u64(main_dev, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, "global_mem_cache_size");
    cap_u64(main_dev, CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, "global_mem_cacheline_size");
    cap_u64(main_dev, CL_DEVICE_LOCAL_MEM_SIZE, "local_mem_size");
    cap_u32(main_dev, CL_DEVICE_LOCAL_MEM_TYPE, "local_mem_type");
    cap_u64(main_dev, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, "max_constant_buffer_size");
    cap_u64(main_dev, CL_DEVICE_MEM_BASE_ADDR_ALIGN, "mem_base_addr_align");
    cap_u32(main_dev, CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE, "min_data_type_align");
    cap_u32(main_dev, CL_DEVICE_ADDRESS_BITS, "address_bits");
    cap_bool(main_dev, CL_DEVICE_AVAILABLE, "available");
    cap_bool(main_dev, CL_DEVICE_COMPILER_AVAILABLE, "compiler_available");
    cap_bool(main_dev, CL_DEVICE_LINKER_AVAILABLE, "linker_available");
    cap_bool(main_dev, CL_DEVICE_IMAGE_SUPPORT, "image_support");
    cap_u64(main_dev, CL_DEVICE_IMAGE2D_MAX_WIDTH, "image2d_max_width");
    cap_u64(main_dev, CL_DEVICE_IMAGE2D_MAX_HEIGHT, "image2d_max_height");
    cap_u64(main_dev, CL_DEVICE_IMAGE3D_MAX_WIDTH, "image3d_max_width");
    cap_u64(main_dev, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, "image_max_buffer_size");
    cap_u32(main_dev, CL_DEVICE_MAX_SAMPLERS, "max_samplers");
    cap_u32(main_dev, CL_DEVICE_MAX_PARAMETER_SIZE, "max_parameter_size");
    cap_u32(main_dev, CL_DEVICE_MAX_READ_IMAGE_ARGS, "max_read_image_args");
    cap_u32(main_dev, CL_DEVICE_MAX_WRITE_IMAGE_ARGS, "max_write_image_args");
    cap_u32(main_dev, CL_DEVICE_MAX_READ_WRITE_IMAGE_ARGS, "max_read_write_image_args");
    cap_u32(main_dev, CL_DEVICE_IMAGE_PITCH_ALIGNMENT, "image_pitch_alignment");
    cap_u32(main_dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, "max_clock_frequency");
    cap_u32(main_dev, CL_DEVICE_MAX_ON_DEVICE_QUEUES, "max_on_device_queues");
    cap_u32(main_dev, CL_DEVICE_MAX_ON_DEVICE_EVENTS, "max_on_device_events");
    cap_u32(main_dev, CL_DEVICE_QUEUE_ON_DEVICE_PREFERRED_SIZE, "queue_on_device_preferred_size");
    cap_u32(main_dev, CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE, "queue_on_device_max_size");
    cap_u32(main_dev, CL_DEVICE_MAX_NUM_SUB_GROUPS, "max_num_sub_groups");
    cap_bool(main_dev, CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS, "sub_group_independent_forward_progress");
    cap_sz(main_dev, CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, "preferred_work_group_size_multiple");
    cap_sz(main_dev, CL_DEVICE_PROFILING_TIMER_RESOLUTION, "profiling_timer_resolution");
    /* 核级 SUB_GROUP_SIZES：核心 CL3.0 无设备级此查询，用 INTEL 值 0x4108（本树 cl_ext.h:2986）探一次 */
    cap_u32arr(main_dev, CL_DEVICE_SUB_GROUP_SIZES_INTEL, "sub_group_sizes_0x4108", 32);
    cap_bits(main_dev, CL_DEVICE_EXECUTION_CAPABILITIES, "execution_capabilities", BITS_EXEC);
    cap_bits(main_dev, CL_DEVICE_QUEUE_PROPERTIES, "queue_properties", BITS_QUEUE_ONDEV);
    cap_bits(main_dev, CL_DEVICE_QUEUE_ON_HOST_PROPERTIES, "queue_on_host_properties", BITS_QUEUE_ONHOST);
    cap_bits(main_dev, CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES, "queue_on_device_properties", BITS_QUEUE_ONDEV);
    cap_bits(main_dev, CL_DEVICE_ATOMIC_MEMORY_CAPABILITIES, "atomic_memory_capabilities", BITS_ATOMIC);
    cap_bits(main_dev, CL_DEVICE_ATOMIC_FENCE_CAPABILITIES, "atomic_fence_capabilities", BITS_ATOMIC);
    cap_bits(main_dev, CL_DEVICE_SVM_CAPABILITIES, "svm_capabilities", BITS_SVM);
    cap_bits(main_dev, CL_DEVICE_HALF_FP_CONFIG, "half_fp_config", BITS_FP);
    cap_bits(main_dev, CL_DEVICE_SINGLE_FP_CONFIG, "single_fp_config", BITS_FP);
    cap_bits(main_dev, CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR, "integer_dot_product_capabilities", BITS_DOT);
    cap_u64(main_dev, CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_8BIT_KHR, "dot_product_accel_8bit_raw");
    cap_u64(main_dev, CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR, "dot_product_accel_4x8packed_raw");
    if (ext_has(extbuf, "cl_khr_command_buffer"))
        cap_bits(main_dev, CL_DEVICE_COMMAND_BUFFER_CAPABILITIES_KHR, "command_buffer_capabilities", BITS_CMD);
    else
        printf("CAP command_buffer_capabilities=not_present\n");

    fam_multi("dot_int8", FAM_DOT);
    fam_multi("subgroup", FAM_SGB);
    fam_multi("fp16", FAM_FP16);
    fam_multi("queue", FAM_QUEUE);
    fam_multi("atomic", FAM_ATOMIC);
    fam_multi("image", FAM_IMG);
    fam_multi("zerocopy", FAM_ZC);
    fam_multi("cmdbuf", FAM_CMDBUF);
    fam_multi("misc", FAM_MISC);
    printf("CAP subgroup_supported_ops_mask=0x%llx (位定义正本见 README §SUPPORTED_OPS 掩码)\n",
           (unsigned long long) sgb_ops_mask(extbuf));
    printf("P3_DEVICE_END\n");

    for (cl_uint i = 0; i < ndev; ++i) {
        if (devs[i] == main_dev) continue;
        char nm[256] = {0};
        cl_device_type t = 0;
        p_clGetDeviceInfo(devs[i], CL_DEVICE_NAME, sizeof nm - 1, nm, NULL);
        p_clGetDeviceInfo(devs[i], CL_DEVICE_TYPE, sizeof t, &t, NULL);
        static char ex[8192];
        memset(ex, 0, sizeof ex);
        p_clGetDeviceInfo(devs[i], CL_DEVICE_EXTENSIONS, sizeof ex - 1, ex, NULL);
        one_line(ex);
        printf("OTHERDEV idx=%u type=0x%llx name=\"%s\" ext_head=\"%.200s\"\n", i,
               (unsigned long long) t, nm, ex);
        if (all_devs) {
            const char *save_ext = g_exts;
            static char eb2[65536];
            memset(eb2, 0, sizeof eb2);
            p_clGetDeviceInfo(devs[i], CL_DEVICE_EXTENSIONS, sizeof eb2 - 1, eb2, NULL);
            one_line(eb2);
            g_exts = eb2;
            printf("P3_DEVICE_BEGIN idx=%u\n", i);
            cap_u32(devs[i], CL_DEVICE_MAX_COMPUTE_UNITS, "max_compute_units");
            cap_u64(devs[i], CL_DEVICE_MAX_MEM_ALLOC_SIZE, "max_mem_alloc_size");
            cap_u64(devs[i], CL_DEVICE_GLOBAL_MEM_SIZE, "global_mem_size");
            cap_u32(devs[i], CL_DEVICE_MAX_NUM_SUB_GROUPS, "max_num_sub_groups");
            fam_multi("dot_int8", FAM_DOT);
            fam_multi("subgroup", FAM_SGB);
            fam_multi("fp16", FAM_FP16);
            printf("P3_DEVICE_END idx=%u\n", i);
            g_exts = save_ext;
        }
    }

    /* 命令缓冲入口点可解析性（ICD 下必须向平台要地址；只 dlsym 会误判"没有"——同 cl_cmdbuf_probe.c:53 教训） */
    {
        static const char *cbfns[] = {
            "clCreateCommandBufferKHR", "clFinalizeCommandBufferKHR", "clRetainCommandBufferKHR",
            "clReleaseCommandBufferKHR", "clEnqueueCommandBufferKHR", "clCommandBarrierWithWaitListKHR",
            "clCommandCopyBufferKHR", "clCommandNDRangeKernelKHR", "clCommandFillBufferKHR", NULL
        };
        for (const char **f = cbfns; *f; ++f) {
            void *a = g_eafp && g_plat ? g_eafp(g_plat, *f) : NULL;
            if (!a && g_ocl) a = dlsym(g_ocl, *f);
            if (!a) a = dlsym(RTLD_DEFAULT, *f);
            printf("CMDBUF_FN name=%s resolvable=%d\n", *f, a ? 1 : 0);
        }
    }

    /* 冒烟（都要 context/queue；建不起来也只影响冒烟，机读面已出全） */
    cl_context ctx = p_clCreateContext(NULL, 1, &main_dev, NULL, NULL, &e);
    if (!ctx || e != CL_SUCCESS) {
        printf("P3_SMOKE skipped=1 reason=context_err_%d\n", e);
        printf("P3_RESULT machine_readable=1 map_consistent=unknown sgb_query=unknown\n");
        return 0;
    }
    cl_command_queue q = p_clCreateCommandQueue(ctx, main_dev, 0, &e);
    if (!q || e != CL_SUCCESS) {
        printf("P3_SMOKE skipped=1 reason=queue_err_%d\n", e);
        p_clReleaseContext(ctx);
        printf("P3_RESULT machine_readable=1 map_consistent=unknown sgb_query=unknown\n");
        return 0;
    }
    cl_mem sink = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, 4096, NULL, &e);
    if (sink && e == CL_SUCCESS) kernel_subgroup_probes(ctx, main_dev, q, sink);
    if (sink) p_clReleaseMemObject(sink);
    map_smoke(ctx, q, map_mib);
    p_clReleaseCommandQueue(q);
    p_clReleaseContext(ctx);

    printf("P3_RESULT machine_readable=1 (P3 判据＝出机读结论即达标，正本见 README 预注册表 P3 行)\n");
    printf("P3_DONE\n");
    return 0;
}
