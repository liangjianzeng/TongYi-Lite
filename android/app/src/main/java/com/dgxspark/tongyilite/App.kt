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
            android.system.Os.setenv("GGML_HEXAGON_ARCH", "v79", true)
            Log.i("TongYiLiteApp", "hexagon env preset: ADSP=$dir UNSIGN_SOFTFAIL=1 ARCH=v79")
        }.onFailure {
            Log.w("TongYiLiteApp", "hexagon env preset failed: ${it.message}")
        }
    }
}
