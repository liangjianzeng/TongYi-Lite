# jniLibs/arm64-v8a — 随 APK 捆绑的原生库

## libturnip_freedreno.so — Mesa Turnip (Adreno 开源 Vulkan 驱动)

- **来源**: Mesa Turnip `v26.3.0-20260918-r6-A8xx`（The412Banner 的 whitebelyash
  turnip/gen8 A8xx stack，KGSL build，Vulkan 1.4.363），适配 Snapdragon 8 Elite
  (A840/A830/A829/A825/A810)。
- **SHA256**: `7446A2926A716EAACF2F341AA943E496D04C0FB8589EAB632509F88CE6583D7C`
- **为什么入库**: 根 `.gitignore` 全局忽略 `*.so`，本目录经白名单放行。没有这个文件，
  任何机器 clone 后编译出的 APK 都**打不出 Turnip 包**——Bonsai 系 PTQ1_0 在
  原厂 Adreno 驱动 0800.71 上有乱码问题，Turnip 直载是唯一可用路径
  （验证记录：`docs/vulkan_bonsai2_turnip_verify_2026-09-28.md`）。
- **加载机制**: App 启动时由 JNI 解包到 native lib 目录，经 `GGML_VK_TURNIP` 环境变量
  接给 ggml-vulkan 选择该 ICD；`vk_flags.conf` 里设 `GGML_VK_TURNIP=`（空值）可强制
  回原厂驱动。
- **更新方法**: 从上游替换本文件后，务必更新本 README 的来源版本与 SHA256。
  替换属驱动行为变更，需真机跑 MUL_MAT/HADAMARD tbo + e2e 回归再合入。

## libggml-htp-v73.so — HTP 骨架（Hexagon DSP 侧 skel），M1 NPU 线

- **来源**: 本仓 A-line ggml-hexagon `htp/` 源码树在 WSL（Ubuntu-22.04）预构：
  Hexagon SDK 6.7.0.0（amd64-lnx，E:\MyLLM\hexagon\6.7.0.0，HEXAGON_Tools 21.0.04），
  `-DDSP_VERSION=v73 -DCMAKE_BUILD_TYPE=Release`，构建脚本
  `npu-restart/m1/wsl_build_skel.sh`（qairt 之外独立下载的 Qualcomm 社区版 SDK）。
  非 MobiInfer 预构拷贝（供体只作参照对照）。
- **SHA256**: `60440543cb65ead126624db4226da0bcf46338eee9658ddd1082a2a6a91985cd`
  （2,347,816 B，ELF 32-bit QUALCOMM DSP6，SWIV 段已加）。
  **2026-12-29 晚再生（IDL 补表配对）**: 与 v79 同批 `wsl_build_skel.sh v73` 重建，
  htp_iface.idl 追加的 abi_version/capabilities/mmap_extended 进派发表（case 12-14），
  与 host abi8 配对。前件 `31B12CB4…`（1,884,104 B，12/25 构）见 git 历史；
  再前件 `179C40D3…`（1,883,848 B）为 12/25 前入库版。
- **为什么入库**: Android FastRPC 运行时从 app 解包 lib 目录加载 skel
  （`htp_lib_dir()`：GGML_HEXAGON_LIBHTP_DIR → 模块目录 → ../lib；gradle
  `useLegacyPackaging=true` 把 jniLibs 解包到 `/data/app/<pkg>/lib/`）。
  HLOS 侧 `libggml-hexagon.so` 链接不需要 libcdsprpc（htp-drv.cpp 内 16B
  wrapper + dlsym `*_pfn` 运行时解析，MobiInfer APK 的 .so 已验证该模式）；
  skel 无签名要求（`DSPRPC_CONTROL_UNSIGNED_MODULE`）。
- **v73 = 哪台机器**: HTP 架构 v73 = Snapdragon 8 Gen 2（SM8550）一代，
  对应小米13 `<redacted-serial>`。运行时按设备 capability 字节选 skel 文件名
  （ggml-hexagon.cpp `opt_arch`）；车队其他机器（K40/k90）若解出别的 arch
  需另构 v75/v79/v81/v85 补入本目录。
- **再生成**: `wsl -d Ubuntu-22.04 -- bash /mnt/e/DTXY/npu-restart/m1/wsl_build_skel.sh v73`
  （同脚本会顺带用 qaic 再生成 `htp/htp_iface.{h,_stub.c,_skel.c}`——
  那三个文件随 llama.cpp 子模块入库，host-prebuilt 构建模式依赖它们）。

## libggml-htp-v79.so — HTP 骨架 v79（k90 / SM8750），M1-MOE-002

- **现行来源（2026-12-29 换装，产品路配对 v79）**: 本仓 A-line ggml-hexagon `htp/`
  源码树 WSL 自构件（`wsl_build_skel.sh v79`，构建目录 /home/liang/hexagon-m1/skel-v79，
  构建日志 `E:\DTXY\npu-restart\m1\build_skel_v79_r15.log`）。**换装缘由**：L290 时代
  入库的对家供体件属 abi-7 时代（dc1dfa98 把 wire ABI 定为 7），当前 host
  `HTP_IFACE_ABI_VERSION=8`（htp-ops.h:259）；main.c:839-841 ABI 闸拒启不配对件。
  用户路由决策「产品路＋自构配对 v79」＝自构件为产品配对主体，供体降为配对验证参照。
- **SHA256**: `39bc23f718e09443d02091e650b9393b34eadad439bbe6f80d1f4ffc2e3140e7`
  （2,253,864 B，ELF 32-bit QUALCOMM DSP6，htp_iface_abi_version=8）。Android 侧
  `DSPRPC_CONTROL_UNSIGNED_MODULE` 无签名要求（ggml-hexagon/CMakeLists.txt:48），
  jniLibs 直装即生效，无需 .cat 重签（.cat 签名仅 Windows 路径）。
- **2026-12-29 晚二次再生（IDL 补表）**: `htp_iface.idl` 追加 abi_version/capabilities/
  mmap_extended 三条（skel htp/main.c :613/:1383/:1393 早已实现、host ggml-hexagon.cpp
  :927/:6856 仍在调，fc39e964 再生丢表致 host 编不过）；qaic 再生＋重建于 22:28
  （`wsl_build_skel.sh v79`），派发表 case 12-14 进表，既有 case 0-11 方法号不动。
  前件 `4fdfb59d…`（2,253,704 B）见 git 历史 8881673e。
- **历史（L290-L291，2026-12-24 对家供体件）**: v0.5.10 APK 导出
  `19555c05addb43dfbe8adc24ab4954da2c71ce951a0c9a5fe595a9da3e977607`（1,872,696 B），
  K90 同机活体亲测 `Active runtime: NPU_HEXAGON`（_bench/g3_mobi_r1_watch.log 归档）。
  2026-12-29 换装后供体留档参照件 `_bench/ref-donor-v79-abi7/libggml-htp-v79.so`
  （git-ignored，不入仓）。更早自构件备份 `/tmp/skel_v79_mine_backup_979ae395.so`
  （`979ae395ced836…`，1,876,424 B，abi RPC 缺）。
- **配对纪律**: 本 skel 与产品 `libggml-hexagon.so` 配对使用；任何一方单独升级需重验
  `wire ABI negotiated abi=8` 行（:3990 pairing 闸）。自构件与 host 同树构建，ABI 随
  源码演进，天然配对。
- **v79 = 哪台机器**: HTP 架构 v79 = Snapdragon 8 Elite（SM8750）一代，
  对应 k90（M332BF，`ro.soc.model=SM8750`，Android 17）。2026-12-24 k90 首跑
  hexagon 即因本目录只有 v73 而 `failed to open session`（fastrpc 报
  `cannot open libggml-htp-v79.so, errno 2`）——补构入库后验证见账本 M1-MOE-002。
- **注意**: fastrpc/PD 会话建立与 skel 加载是两回事；k90 上 SELinux 对
  `/dev/fastrpc-cdsp` 直开有 avc denied，但 HAL 路径（cdsprpcd）可用，
  属预期，不阻塞。

## libhardware.so — app 命名空间 libhardware 存根（配套 turnip 依赖）

- **为什么存在**: turnip 的 DT_NEEDED 含 `libhardware.so`（Android HAL 库），而
  App 进程 classloader 命名空间不能 dlopen 系统 HAL 库 → ggml-vulkan 按
  `GGML_VK_TURNIP` dlopen turnip 时依赖解析失败，整个 Vulkan 后端不可用、
  回落 CPU。打进同名存根后依赖解析在 app 自己的 lib 目录命中它，dlopen 成功。
- **符号面**: 仅导出 turnip 实际 import 的 `hw_get_module`（返回 -ENOENT；
  gralloc/AHardwareBuffer 导入路径 LLM 推理不走，调用方按返回值优雅跳过）。
  源码 `stub_hardware.c`，NDK clang 编译，SONAME 与系统库同名。
- **注意**: 若后续换上游 turnip 新增 libhardware 符号 import，需同步扩充存根；
  真机验收 = 任意模型 Vulkan 加载不再「Vulkan 不可用，回落 CPU」。
