/* Minimal remote.h (host-prebuilt; all symbols dlsym'd from libcdsprpc.so) */
#ifndef REMOTE_H
#define REMOTE_H
#include <AEEStdErr.h>
#include <domain.h>
enum fastrpc_map_flags {
  FASTRPC_MAP_FD = 1,
  FASTRPC_MAP_FD_DELAYED = 2,
  FASTRPC_MAP_FD_REF = 3,
  FASTRPC_MAP_FD_DELAYED_EXTENDED = 4,
  FASTRPC_MAP_FD_EXTENDED = 5,
  FASTRPC_MAP_FD_EXTENDED_DELAYED = 6,
  FASTRPC_MAP_STATIC = 8,      /* kernel uapi order [未钉: K90 校准] */
  FASTRPC_MAP_RESERVED = 9,
};
#include <stdint.h>
#include <stddef.h>
typedef uint64_t remote_handle;
typedef uint64_t remote_handle64;
struct remote_dsp_capability { uint32_t domain; uint32_t attribute_ID; uint32_t capability; };
/* [L286 2026-12-27 K90 CALIBRATED] 原值系公开 SDK 猜测（[未钉] 判例成真）：K90 现场
 * remote_session_control/handle_control 一律 0x14 Unsupported←钮值不在库端 switch。
 * 定罪=对家官方 libggml-hexagon.so 反汇编（objdump bl 前 mov/movk 实参）：
 * handle_control(GET_DSP_INFO)=2；session_control 序列=13,14,2,15（drop 源码调用序
 * domain→unsign→uri→env），legacy 数值空间。库=/vendor/lib64/libcdsprpc.so 同文件。*/
#define DSPRPC_GET_DSP_INFO ((uint32_t)2u)
#define ARCH_VER            ((uint32_t)3u)
typedef struct fastrpc_manage_dsp_lib_path { int32_t effec_domain_id; uint32_t type; char * path; uint32_t pathlen; } fastrpc_manage_dsp_lib_path;
#define FASTRPC_SET_PATH   1u
#define FASTRPC_DEL_PATH   2u
#define FASTRPC_MANAGE_DSP_LIBRARY_PATH ((uint32_t)20u)   /* [L286] 对家 ff6bc/ff6e4 两发实测 */
struct remote_rpc_reserve_new_session { char * domain_name; uint32_t domain_name_len; char * session_name; uint32_t session_name_len; uint32_t session_id; uint32_t effective_domain_id; };
struct remote_rpc_effective_domain_id { char * domain_name; uint32_t domain_name_len; uint32_t session_id; uint32_t effective_domain_id; };
struct remote_rpc_control_unsigned_module { int domain; int enable; };
/* [L286 K90 CALIBRATED] 对家 uri 调用 w2=48；旧定义（含 session_id 头字段）sizeof=56
 * ＝库端 switch 分发按己方 6 字段布局读→0xe。对家真容=无 session_id 的 6 字段版
 * （domain_name,len,module_uri,len,uri,uri_len → 8*3+4*3=36 pad 后 48 对齐 8 系
 *  3 ptr 8B+4 u32*3=12+尾 pad 与对家 w2=48 自洽）。其余 4 struct w2 逐一对账通过。*/
struct remote_rpc_get_uri { char * domain_name; uint32_t domain_name_len; char * module_uri; uint32_t module_uri_len; char * uri; uint32_t uri_len; };
/* [L286 K90 CALIBRATED v2] 对家 libggml-hexagon.so 六发 bl remote_session_control@plt
 * 按 drop 源码调用序（reserve→effective-domain→unsigned→get-uri→manage-lib-path×2）
 * 逐位解码 mov/movk 实参：13, 14, 2, 15, 20, 20。交叉验证：库端 :2923 'Unsigned PD
 * enable %d request' 行与 UNSIGNED=2 自洽。前版误把 13/14/2/15 错位映射（域序差一），
 * 本版系对齐后真值——unsign 钮实为 2。*/
#define FASTRPC_RESERVE_NEW_SESSION      ((uint32_t)13u)   /* 对家 82f30 */
#define FASTRPC_GET_EFFECTIVE_DOMAIN_ID  ((uint32_t)14u)   /* 对家 82fa4 */
#define FASTRPC_GET_URI                  ((uint32_t)15u)   /* 对家 84808 */
struct remote_rpc_control_latency { int enable; };
#define DSPRPC_CONTROL_LATENCY ((uint32_t)0x00000001u)  /* pinned: donor disasm sizeof=8 (handle64 chan) */
typedef union remote_arg {
  struct { void * pv; size_t nLen; } buf;
  struct { int fd; size_t nLen; } fd;
} remote_arg;
#define _FASTRPC_MODE_MASK          0xC0000000u
#define _FASTRPC_MODE_UNIONIZED     0x00000000u
#define _FASTRPC_MODE_POINTER       0x40000000u
#define _FASTRPC_MODE_POINTER_ARRAY 0x80000000u
#define _FASTRPC_MODEScalar         _FASTRPC_MODE_POINTER
#define _FASTRPC_DIR_MASK           0x30000000u
#define _FASTRPC_DIR_OUTPUT         0x00000000u
#define _FASTRPC_DIR_INPUT          0x10000000u
#define _FASTRPC_DIR_OUTPUT_INPUT   0x20000000u
#define _FASTRPC_DIR_INPUT_OUTPUT   _FASTRPC_DIR_OUTPUT_INPUT
#define REMOTE_SCALARS_MAKEX(u, n, a0, a1, a2, a3) \
  ((uint32_t)((((u)&0xFu)<<28)|(((n)&0xFu)<<24)| \
   (((a0)&0xFFu)<<16)|(((a1)&0xFFu)<<8)|(((a2)&0xFFu)<<0)|(((a3)&0x03u)<<30)))
#define REMOTE_SCALARS_LENGTH(sc)   ((((sc)>>24)&0xF)+1)
#define DSPRPC_CONTROL_UNSIGNED_MODULE ((uint32_t)2u)      /* 对家 83020＝:2923 Unsigned PD enable 位 */
#define DSPRPC_ENABLE_SIGNED_MODULES   ((uint32_t)0x01000102u)  /* 对家不调，无实测锚，保留原值 */
#define DSPRPC_CONTROL_CERRORCB        ((uint32_t)0x01000104u)  /* 对家不调，无实测锚，保留原值 */
#ifdef __cplusplus
extern "C" {
#endif
int fastrpc_mmap(int domain, int fd, void * addr, int offset, size_t length, enum fastrpc_map_flags flags);
int fastrpc_munmap(int domain, int fd, void * addr, size_t length);
AEEResult remote_handle64_open(const char * uri, remote_handle64 * ph);
AEEResult remote_handle64_close(remote_handle64 h);
AEEResult remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg * a);
AEEResult remote_handle64_control(remote_handle64 h, uint32_t opcode, void * buf, uint32_t size);
AEEResult remote_handle_control(uint32_t opcode, void * buf, uint32_t size);
AEEResult remote_session_control(uint32_t opcode, void * buf, uint32_t size);
#ifdef __cplusplus
}
#endif
#endif
