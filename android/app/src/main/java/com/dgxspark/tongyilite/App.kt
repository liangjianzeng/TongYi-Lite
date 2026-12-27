package com.dgxspark.tongyilite

import android.app.Application
import android.util.Log

/**
 * [L283 2026-12-27] hexagon 启动环境唯一可靠注入点。
 *
 * K90 (A17) 现场链：htp-probe 的 registry 枚举（capability/arch/config）发生在引擎库加载链，
 * Kotlin companion init 存在被更早路径抢先触发的时序坑（12:33 判例：configureFlutterEngine
 * 交棒晚于 companion init → 三件套全哑）。Application.onCreate 是进程内绝对最早的用户代码，
 * 在此落地即与对家「Java 层预注入」姿势对齐（对家 dex 实锤 ADSP_LIBRARY_PATH 注入）。
 *
 * SOFTFAIL / ARCH 系实验钮（版本错位假说：本机 v79 硬件疑拒 v73 skel → uri 0x14；
 * capability err 20 哑火迫降 v73），验证定案后移除。
 */
class App : Application() {
    override fun onCreate() {
        super.onCreate()
        val dir = applicationInfo.nativeLibraryDir
        // 双保险：companion init 若仍被抢先，其注入块以该字段为准（同值幂等）。
        InferenceEngine.nativeLibDir = dir
        runCatching {
            android.system.Os.setenv("ADSP_LIBRARY_PATH", dir, true)
            android.system.Os.setenv("GGML_HEXAGON_UNSIGN_SOFTFAIL", "1", true)
            // [L297] 机型分叉 arch：mi13(2211133C/8Gen2)=HTP v75（对家官方 v75 skel
            // 935c3e62 已入 jniLibs，v79 配对纪律判例同款）；K90(M332BF)=v79。
            // 其它机型走库内 autodetect（不设钮）。
            when (android.os.Build.MODEL) {
                "2211133C" -> android.system.Os.setenv("GGML_HEXAGON_ARCH", "v75", true)
                "M332BF"   -> android.system.Os.setenv("GGML_HEXAGON_ARCH", "v79", true)
                else       -> {}
            }
            // [L292 K90 探针] 我方 htp_opbatch_rsp=192B×2×8opqueue+1024=4096 超 vendor
            // DSP queue 服务配额（create 内 queue-open RPC 0x80000414 拒但返半成品句柄
            // →export 野 deref SIGSEGV 判例 14:36/14:41 两轮）。对家官方同段反汇编
            // (836c0) n=1-2 队列 ~1.4/1.1KB。缩 n=1 验证尺寸闸假说；配额钉死后改正式值。
            // [L296 K90 A/B] OPQUEUE=1（shm_buf=1MiB mapping 0xE 判例位）→回 drop 原生
            // depth=8（shm_buf=8MiB）：验「0xE＝大缓冲映射阈值」假说——对家 create 时
            // shm_buf=8MiB 级（n=2 式）绿态；1MiB 挂而 8MiB 通＝尺寸阈值说死。
            android.system.Os.setenv("GGML_HEXAGON_OPQUEUE", "8", true)
            // [L295 K90 判决主实验] 单变量：pinned→FASTRPC_MAP_FD(1) 系我方增强路径
            // （对家 host mmap(bool) 反汇编 823b0 map_type 恒∈{2,0,3} 永不用 1）。
            // 1MiB ring mapping 0xE 判例 15:22。VTCM_PIN=0 关 pinned＝全走 FD_DELAYED(2)。
            android.system.Os.setenv("GGML_HEXAGON_VTCM_PIN", "0", true)
            Log.i("TongYiLiteApp", "hexagon env preset: ADSP=$dir UNSIGN_SOFTFAIL=1 ARCH=v79")
        }.onFailure {
            Log.w("TongYiLiteApp", "hexagon env preset failed: ${it.message}")
        }
    }
}
