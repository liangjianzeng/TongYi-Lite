/* Minimal dspqueue.h (host-prebuilt compile-time types; runtime = dlsym'd libcdsprpc.so.
   Constant bit values follow the public SDK; G-P1 K90 leg verifies (ledger risk-note). */
#ifndef DSPQUEUE_H
#define DSPQUEUE_H
#include <AEEStdErr.h>
#include <stddef.h>
#include <stdint.h>
// [L292 K90 CALIBRATED] 本头系 L251 era 自拼 shim——int32_t 为猜错的真值案：
// vendor dspqueue_create 写入 **64 位指针态句柄**（K90 logcat 实锤
// dspqueue_cpu.c:642 "created Queue 0, 0xb40000799eaaa7d0"），int32 截断+符号扩展
// （0xffffffff9eaaf150）→ dspqueue_export.cfi+4 野 deref SIGSEGV 四轮判例
// （14:26/14:36/14:41/14:46）。公开版 fastrpc dspqueue.h 真值 = uint64_t。
typedef uint64_t dspqueue_t;
#define DSPQUEUE_TIMEOUT_NONE 0u
#define DSPQUEUE_TIMEOUT      100000u
#define DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER       ((uint64_t)1u << 0)
#define DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT ((uint64_t)1u << 1)
struct dspqueue_buffer {
  uint64_t flags;
  int32_t  fd;
  void *   ptr;
  size_t   size;
  size_t   offset;
};
typedef AEEResult (*dspqueue_callback_t)(dspqueue_t queue, void * context);
/* SDK: error callback carries the AEE error alongside context (htp-drv error cb passes a state ptr). */
typedef void    (*dspqueue_error_callback_t)(dspqueue_t queue, AEEResult error, void * context);
#ifdef __cplusplus
extern "C" {
#endif
AEEResult dspqueue_create(int domain, uint32_t flags, uint32_t req_queue_size, uint32_t resp_queue_size,
                          dspqueue_callback_t packet_callback, dspqueue_error_callback_t error_callback,
                          void * callback_context, dspqueue_t * queue);
AEEResult dspqueue_close(dspqueue_t queue);
AEEResult dspqueue_export(dspqueue_t queue, uint64_t * queue_id);
AEEResult dspqueue_write(dspqueue_t queue, uint32_t flags, uint32_t num_buffers,
                         struct dspqueue_buffer * buffers, uint32_t message_length,
                         const uint8_t * message, uint32_t timeout_us);
AEEResult dspqueue_read(dspqueue_t queue, uint32_t * flags, uint32_t max_buffers, uint32_t * num_buffers,
                        struct dspqueue_buffer * buffers, uint32_t max_message_length,
                        uint32_t * message_length, uint8_t * message, uint32_t timeout_us);
#ifdef __cplusplus
}
#endif
#endif
