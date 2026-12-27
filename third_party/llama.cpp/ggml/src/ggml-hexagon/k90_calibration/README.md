# k90_calibration — HEXAGON SDK 头校准副本（版本控制锚）

`~/hexagon/6.7.0.0/incs/remote.h` 系 L251 era 手搓 shim（仓外无版本控制，资产风险判例
L286）。本目录为**权威副本**：真机构建若改 `HEXAGON_SDK_ROOT` 指此处（CMake
`-DHEXAGON_SDK_ROOT=$SRC/ggml/src/ggml-hexagon/k90_calibration/sdk`），需按 incs/ 布局
摆放（本目录 remote.h → 使用时软链/拷贝进 sdk/incs/）。

## L286 K90 CALIBRATED 要点（勿回退）
- session_control 钮值系 **legacy 小整数**（对家官方 so 反汇编逐位实证，非公开 SDK 大数）：
  EFFECTIVE_DOMAIN=14, UNSIGNED=2, GET_URI=15, MANAGE_LIB_PATH=20；handle_control
  GET_DSP_INFO=2。
- `remote_rpc_get_uri` **无 session_id 头字段**（对家 w2=48 实证；旧 7 字段版=uri 0xe）。
- 其余 4 struct datalen 与对家逐一对账（24/8/48/24）。

## L292 追加校准件（同纪律勿回退）
- dspqueue.h：`dspqueue_t` 真值 **uint64_t**（int32 截断＝export 野 deref SIGSEGV 判例；vendor create 句柄系 64 位指针态）。
- rpcmem.h：`RPCMEM_DEFAULT_ROOT=25`、`RPCMEM_DEFAULT_FLAGS=CACHED`（对家 host 反汇编 8adbc `mov w0,#0x19/mov w1,#1` 实证；heapid=1 被 vendor 拒＝alloc NULL）。
