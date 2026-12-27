/* Minimal rpcmem.h (host-prebuilt; symbols dlsym'd from libcdsprpc.so) */
#ifndef RPCMEM_H
#define RPCMEM_H
#include <stddef.h>
#include <stdint.h>
/* [L292 K90 CALIBRATED] 自拼 header 第四案：heapid 系猜错真值——vendor libcdsprpc
 * 拒未知 heap（rpcmem_alloc2 返 NULL＝"rpcmem_alloc failed" pinned 判例 14:52）。
 * 对家官方 host 反汇编实锤（8adbc）：mov w0,#0x19(25) / mov w1,#1 —— heapid=25
 * (QCOM_SECURE hemlock 系注册表内合法值), flags=RPCMEM_FLAG_CACHED。*/
#define RPCMEM_DEFAULT_ROOT 25
#define RPCMEM_HEAP_ID_HEAP_1 3
#define RPCMEM_FLAG_UNCACHED 2
#define RPCMEM_FLAG_CACHED   1
#define RPCMEM_HEAP_ID_SYSTEM RPCMEM_DEFAULT_ROOT
#define RPCMEM_DEFAULT_FLAGS  RPCMEM_FLAG_CACHED
#ifdef __cplusplus
extern "C" {
#endif
void   rpcmem_init(void);
void * rpcmem_alloc(int heapid, uint32_t flags, int size);
void * rpcmem_alloc2(int heapid, uint32_t flags, size_t size);
void   rpcmem_free(void * po);
int    rpcmem_to_fd(void * po);
#ifdef __cplusplus
}
#endif
#endif
