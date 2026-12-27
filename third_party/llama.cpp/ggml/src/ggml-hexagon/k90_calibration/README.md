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

## L301-L307 追加校准件（mi13 v75 战线，同纪律勿回退）
- **start wire 三要素**（对家 78460-784e0 手写字节级对表；我方 QAIC stub 在 vendor 面先天欠备）：
  ① sc 字面 **0x02010000**（对家 13 wrapper 全表在台账 L296/L302——官方同为手写 stub，勿信 QAIC 生成件）
  ② 参数块 **48B 线性**：sess@0 pad dq@8 nvx@16 nhx@20 vtcm@24 vmem@32 pwr@40 pad（static_assert 已锁）
  ③ **pra 必须 3 条目全预归零**（vendor 按 `REMOTE_SCALARS_LENGTH(sc)=(sc>>24&0xF)+1` 读 3 条；
     stub 只备 1 条＝条目 2/3 栈垃圾＝unmarshal 拒＝0x8000040e 判例，wire dump wd21798361658 实锤）。
- **vtcm 传参真值**＝hwinfo 实测（this->vtcm_size，mi13=0x800000）；钮裸值 0 直传＝start 拒判例 L298。
- **queue_id/ctx 组参**：`queue_id` 声明必归零（export 结构化回写 (idx<<32) 系正常，勿当垃圾）；
  `dspqueue_create` ctx 参数对家传非 null（x6=x19）；err_cb/pkt_cb 双 null（L293）。
- **未结案（候 HEXAGON_Tools）**：手拼三要素齐仍 0x8000040e＝method 位域两套语义嫌疑
  （对家 sc bit24 域 vs SDK METHOD=(sc>>16) 读法）——dispatch 常量在 Hexagon 码段，
  本机无 Hexagon 反汇编器（capstone 5.0.9 无后端/llvm-18 无），数据段扫描＝pow2 假阳（L307）。
  **新机型/新 skel 对表先跑本文件三要素＋本条未结案对照，再谈其它假说。**
