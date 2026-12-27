/**
 * TongYi-Lite Inference Engine
 *
 * Kotlin wrapper around the C++ JNI bridge.
 * Design: direct JNI calls (NO HTTP server), validated against llama.cpp b10173.
 */

package com.dgxspark.tongyilite

import android.content.Context
import android.util.Log
import java.io.File
import java.util.concurrent.Executors
import kotlin.concurrent.thread

/**
 * Token-by-token callback interface.
 * Implemented in Dart via MethodChannel proxy.
 */
interface InferenceCallback {
    /** Called for each generated token. Return false to stop generation. */
    fun onToken(token: String): Boolean
}

/**
 * Model loading progress log callback.
 * Receives human-readable status messages from native C++ during model load.
 */
interface LoadingLogCallback {
    /** Called with a loading status message (e.g. "正在加载 GGUF 模型文件..."). */
    fun onLoadingLog(message: String)
}

/**
 * Thread-safe wrapper for native inference engine.
 */
class InferenceEngine(private val context: Context) {

    companion object {
        private const val TAG = "InferenceEngine"
        private const val DEFAULT_N_CTX = 4096

        // [L283] MainActivity.attachBaseContext 注入（companion 首触早于任何 MethodChannel，
        // 此刻必已就绪）。null 时跳过注入走默认——行为等价旧版。
        @Volatile @JvmStatic var nativeLibDir: String? = null

        init {
            // [L283 2026-12-27] hexagon 启动环境三件套——必须在 loadLibrary 前：htp-probe 的
            // registry 枚举（capability/arch/config）发生在库加载链，晚于 handleLoadModel 的
            // setenv 是死钮（12:11 判例）。对家 dex 实锤 Java 层预注入 ADSP_LIBRARY_PATH；
            // SOFTFAIL/ARCH 为实验钮（验证后移除），攻 A17 上 capability err 20 迫降 v73 →
            // uri 0x14（本机 v79 硬件疑拒 v73 skel）假说。
            nativeLibDir?.let { dir ->
                runCatching {
                    android.system.Os.setenv("ADSP_LIBRARY_PATH", dir, true)
                    android.system.Os.setenv("GGML_HEXAGON_UNSIGN_SOFTFAIL", "1", true)
                    android.system.Os.setenv("GGML_HEXAGON_ARCH", "v79", true)
                    android.util.Log.i(TAG, "hexagon env preset: ADSP=$dir UNSIGN_SOFTFAIL=1 ARCH=v79")
                }.onFailure { android.util.Log.w(TAG, "hexagon env preset failed: ${it.message}") }
            }
            // useLegacyPackaging=true in build.gradle.kts ensures .so files
            // are extracted to /data/app/<pkg>/lib/arm64-v8a/ on install,
            // making System.loadLibrary() work reliably.
            System.loadLibrary("tongyilite_jni")
        }
    }

    private val executor = Executors.newSingleThreadExecutor()
    @Volatile private var initialized = false

    /**
     * 引擎销毁门闩（2026-09-30 审查 P0）：destroy 置位后，所有会触碰 native
     * 的入口快速失败——此前「裸线程跑 completion vs onDestroy 里 nativeDestroy」
     * 无互斥，推理中退出应用可 SIGSEGV。
     */
    @Volatile private var destroyed = false

    private fun checkNotDestroyed() {
        if (destroyed) throw IllegalStateException("engine destroyed")
    }

    /**
     * 引擎单线程调度器访问：把长任务（load/unload/completion）统一入队到
     * 与 destroy 同一个 executor，天然串行化，杜绝并发操作 g_engine。
     */
    fun <T> onEngineThread(block: () -> T): java.util.concurrent.Future<T> =
        executor.submit(block)

    // --- JNI native methods (implemented in tongyilite_jni.cpp) ---

    private external fun nativeInit(): Boolean
    private external fun nativeLoadModel(path: String, nCtx: Int, enableGpu: Boolean, gpuLayers: Int, gpuBackend: String, enableMtp: Boolean, mmprojPath: String?, draftPath: String?, nUbatch: Int, vkNoSubgroup: Boolean, moeManifest: String?, moeBank: Int, moeSlotBytes: Long, moeExpertsBytes: Long, moeResidentBytes: Long): Boolean
    private external fun nativeSetLoadingCallback(callback: LoadingLogCallback?)
    private external fun nativeUnloadModel()
    private external fun nativeIsLoaded(): Boolean
    private external fun nativeStop()
    private external fun nativeSetEnableThinking(enable: Boolean)
    private external fun nativeResetContext()
    private external fun nativeDestroy()
    private external fun nativeCompletion(
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        callback: InferenceCallback
    ): String

    /**
     * Completion with chat history — applies chatml template before tokenization.
     * @param messagesJson JSON array of {role, content} pairs, e.g.
     *   '[{"role":"user","content":"hello"}]'
     */
    private external fun nativeCompletionWithMessages(
        prompt: String,
        messagesJson: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        callback: InferenceCallback,
        imagePath: String?,
        audioPath: String?
    ): String

    /** Whether the currently loaded mmproj ships an audio (speech) encoder. */
    private external fun nativeSupportsAudio(): Boolean

    /** Required microphone sample rate (Hz) for the loaded model; -1 if no audio. */
    private external fun nativeGetAudioSampleRate(): Int

    private external fun nativeBenchmark(
        prompt: String,
        nRepeats: Int
    ): DoubleArray  // [tok_per_sec, prompt_ms, gen_ms]

    private external fun nativeGetModelSizeBytes(): Long
    private external fun nativeGetKvCacheBytes(): Long
    private external fun nativeGetModelInfo(): String
    private external fun nativeGetLastStats(): String
    private external fun nativeGetLastLoadingMessage(): String

    // fix(review#5, 问题5): 结构化加载失败码（照 nativeGetLastLoadingMessage 声明模式）。
    private external fun nativeGetLastLoadInfo(): String

    // fix(review#6a, 问题6a): NPU 能力探测 —— ggml 注册表里是否存在 HTP/Hexagon 设备。
    private external fun nativeHasHtpDevice(): Boolean

    /** Push OOM-guard settings from the UI (设置→推理引擎→内存守卫) into native env. */
    private external fun nativeSetOomGuardParams(enabled: Boolean, preHeadroomMb: Int, postHeadroomMb: Int)
    private external fun nativeSetKvCacheType(type: String)
    private external fun nativeSetFlashAttn(enabled: Boolean)

    // [M1 D2 2026-12-28] D2 accuracy-gate instrumentation (per-layer KV dump +
    // standalone top-k prefill). Both return native status JSON strings.
    private external fun nativeDumpKvCache(outDir: String, seqId: Int): String
    private external fun nativeTopKFromPrompt(prompt: String, topK: Int): String

    // --- Public API ---

    fun init(): Boolean {
        checkNotDestroyed()
        if (initialized) return true
        initialized = nativeInit()
        Log.i(TAG, "init: $initialized")
        return initialized
    }

    fun loadModel(
        modelPath: String,
        nCtx: Int = DEFAULT_N_CTX,
        enableGpu: Boolean = true,
        gpuLayers: Int = 20,
        gpuBackend: String = "auto",
        enableMtp: Boolean = false,
        mmprojPath: String? = null,
        draftPath: String? = null,
        nUbatch: Int = 0,
        vkNoSubgroup: Boolean = false,
        moeManifest: String? = null,
        moeBank: Int = 0,
        moeSlotBytes: Long = 0,
        moeExpertsBytes: Long = 0,
        moeResidentBytes: Long = 0,
        loadingCallback: LoadingLogCallback? = null
    ): Boolean {
        checkNotDestroyed()
        val file = File(modelPath)
        if (!file.exists()) {
            Log.e(TAG, "Model file not found: $modelPath")
            loadingCallback?.onLoadingLog("模型文件不存在：$modelPath")
            return false
        }

        // Set the native-side callback before invoking load (static ref in C++)
        if (loadingCallback != null) {
            nativeSetLoadingCallback(loadingCallback)
        } else {
            nativeSetLoadingCallback(null)
        }

        Log.i(TAG, "loadModel: $modelPath (enableGpu=$enableGpu, gpuLayers=$gpuLayers, gpuBackend=$gpuBackend, enableMtp=$enableMtp, mmproj=$mmprojPath, draft=$draftPath, moe=$moeManifest/$moeBank/$moeSlotBytes/$moeExpertsBytes)")
        val ok = nativeLoadModel(modelPath, nCtx, enableGpu, gpuLayers, gpuBackend, enableMtp, mmprojPath, draftPath, nUbatch, vkNoSubgroup, moeManifest, moeBank, moeSlotBytes, moeExpertsBytes, moeResidentBytes)
        Log.i(TAG, "loadModel result: $ok")

        if (ok) {
            loadingCallback?.onLoadingLog("模型加载成功 ✓")
        } else {
            // Surface the native-side refusal reason (oom-guard numbers, file
            // errors...) instead of a bare "check the logs" line.
            val reason = try { nativeGetLastLoadingMessage() } catch (_: Throwable) { "" }
            loadingCallback?.onLoadingLog(
                if (reason.isNotBlank()) "模型加载失败：$reason" else "模型加载失败，请检查日志"
            )
        }
        return ok
    }

    /**
     * 卸载模型并**等待完成**（带超时）。此前 fire-and-forget 立即返回，
     * Dart 侧以为卸载完成随即 load，native 侧 unload/load 竞态操作 g_engine
     * （2026-09-30 审查 P1）。返回 false = 超时/失败，调用方应报错而非继续。
     */
    fun unloadModel(timeoutSec: Long = 20): Boolean {
        checkNotDestroyed()
        val future = executor.submit { nativeUnloadModel() }
        return try {
            future.get(timeoutSec, java.util.concurrent.TimeUnit.SECONDS)
            true
        } catch (e: Exception) {
            Log.e(TAG, "unloadModel failed/timeout", e)
            false
        }
    }

    fun isLoaded(): Boolean = nativeIsLoaded()

    fun stopGeneration() {
        nativeStop()
    }

    /** Toggle Qwen3-style "thinking" (<think> chain). false = answer directly. */
    fun setEnableThinking(enable: Boolean) {
        nativeSetEnableThinking(enable)
    }

    /**
     * Configure the OOM guard (设置→推理引擎→内存守卫). Called before every
     * model load; native reads these at load time via getenv.
     * @param enabled false = 完全跳过守卫拒绝（风险：整台机器硬死机重启）
     * @param preHeadroomMb  预检余量（加载前判定，默认 768）
     * @param postHeadroomMb 加载后余量（KV/图计算预算，默认 1536）
     */
    fun setOomGuardParams(enabled: Boolean, preHeadroomMb: Int, postHeadroomMb: Int) {
        nativeSetOomGuardParams(enabled, preHeadroomMb, postHeadroomMb)
    }

    /**
     * KV cache 精度（设置→推理引擎→KV 精度）。每次 loadModel 前调用，重载模型后生效。
     * 仅量化 K（"q4_0"/"q8_0"）；V 恒为 F16 —— V 量化要求开启 flash attention，
     * 本 app 保持关闭。不兼容的架构（MLA）原生层会自动回退 F16。
     */
    fun setKvCacheType(type: String) {
        nativeSetKvCacheType(type)
    }

    /**
     * [dspark 2026-10-14] P1: flash attention 开关（设置→推理引擎）。每次 loadModel
     * 前调用，重载模型后生效。开启后 V 跟随 K 的量化格式（OpenCL FA 内核要求 K/V
     * 同格式）；hybrid（recurrent 层）架构原生层会强制关闭并在日志说明。
     */
    fun setFlashAttn(enabled: Boolean) {
        nativeSetFlashAttn(enabled)
    }

    /** Clear the KV cache to start a brand-new conversation (multi-turn append-only). */
    fun resetContext() {
        nativeResetContext()
    }

    /**
     * [M1 D2 2026-12-28] 逐层 KV dump（D2 精度门判据①：逐层 KV cos 红线）。
     * 把 seqId 序列的全部有效 KV cell 从存储张量读出、反量化成 f32，写入
     * outDir/kv_<cache>_{k,v}.bin + outDir/meta.json。调用方保证此时无 decode
     * 在飞（测量口在 send 返回后调用）。返回原生状态 JSON 字符串。
     */
    fun dumpKvCache(outDir: String, seqId: Int = 0): String {
        checkNotDestroyed()
        return nativeDumpKvCache(outDir, seqId)
    }

    /**
     * [M1 D2 2026-12-28] 独立 prefill 通道的首 token logits top-k（D2 判据②：
     * top-6 一致）。裸 tokenize（无 chat 模板）——参照侧用同一 GGUF vocab 对
     * 同一 golden 文本，比较保持对称。此调用会清空 KV，调用方随后应
     * resetContext() 恢复干净状态。返回原生状态 JSON 字符串。
     */
    fun topKFromPrompt(prompt: String, topK: Int): String {
        checkNotDestroyed()
        return nativeTopKFromPrompt(prompt, topK)
    }

    /**
     * Synchronous completion with token streaming.
     * Must be called from a background thread (NOT the UI thread).
     *
     * @return the full generated text
     */
    fun completion(
        prompt: String,
        maxTokens: Int = 2048,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        onToken: ((String) -> Boolean)? = null
    ): String {
        checkNotDestroyed()
        val callback = if (onToken != null) {
            object : InferenceCallback {
                override fun onToken(token: String): Boolean = onToken.invoke(token)
            }
        } else {
            object : InferenceCallback {
                override fun onToken(token: String): Boolean = true
            }
        }
        return nativeCompletion(prompt, maxTokens, temperature, topP, callback)
    }

    /**
     * Completion with chat history — applies chatml template before tokenization.
     * @param messagesJson JSON array of {role, content} pairs for conversation history.
     *   The [prompt] is appended as the final user message before generation.
     */
    fun completionWithMessages(
        prompt: String,
        messagesJson: String,
        maxTokens: Int = 2048,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        imagePath: String? = null,
        audioPath: String? = null,
        onToken: ((String) -> Boolean)? = null
    ): String {
        checkNotDestroyed()
        val callback = if (onToken != null) {
            object : InferenceCallback {
                override fun onToken(token: String): Boolean = onToken.invoke(token)
            }
        } else {
            object : InferenceCallback {
                override fun onToken(token: String): Boolean = true
            }
        }
        return nativeCompletionWithMessages(prompt, messagesJson, maxTokens, temperature, topP, callback, imagePath, audioPath)
    }

    /** Whether the currently loaded mmproj supports speech (audio) input. */
    fun supportsAudio(): Boolean = nativeSupportsAudio()

    /** Required microphone sample rate (Hz) for the loaded model; -1 if unsupported. */
    fun getAudioSampleRate(): Int = nativeGetAudioSampleRate()

    /**
     * Async completion — runs on executor thread, calls back on same thread.
     */
    fun completionAsync(
        prompt: String,
        maxTokens: Int = 2048,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        onToken: ((String) -> Boolean)? = null,
        onComplete: ((String) -> Unit)? = null,
        onError: ((String) -> Unit)? = null
    ) {
        executor.submit {
            try {
                val result = completion(prompt, maxTokens, temperature, topP, onToken)
                onComplete?.invoke(result)
            } catch (e: Exception) {
                Log.e(TAG, "completionAsync error", e)
                onError?.invoke(e.message ?: "Unknown error")
            }
        }
    }

    /**
     * Run a quick benchmark. Returns [tokPerSec, avgPromptMs, avgGenMs].
     */
    fun benchmark(prompt: String = "Hello, how are you?", nRepeats: Int = 3): BenchmarkResult {
        val arr = nativeBenchmark(prompt, nRepeats)
        return BenchmarkResult(
            tokensPerSecond = arr[0],
            promptMs = arr[1],
            generationMs = arr[2]
        )
    }

    fun getModelInfo(): ModelInfo {
        val json = nativeGetModelInfo()
        // Simple JSON parse (no external dependency needed)
        val params = extractLong(json, "n_params")
        val ctx    = extractInt(json, "n_ctx")
        val embd   = extractInt(json, "n_embd")
        val layers = extractInt(json, "n_layer")
        val vocab  = extractInt(json, "n_vocab")
        return ModelInfo(
            paramsBillion = params / 1_000_000_000.0,
            contextSize = ctx,
            embeddingDim = embd,
            layers = layers,
            vocabSize = vocab,
            fileSizeBytes = nativeGetModelSizeBytes()
        )
    }

    /** Returns JSON {n_gen, t_gen_ms, t_prompt_ms} for the last completed generation. */
    fun getLastStats(): String = nativeGetLastStats()

    /**
     * fix(review#5, 问题5): 最近一次 loadModel 的结构化结果 JSON ——
     * `{"backend":"<effective 后端名>","gpuLayers":<int>,"reason":"<OK|UNKNOWN|HTP_UNAVAILABLE|OOM_PRE|OOM_POST|LOAD_FAIL|FASTRPC_WALL|WARMUP_FAIL>"}`。
     * 在 loadModel 返回（尤其 false）之后读。native 未就绪时兜底 UNKNOWN，不外抛。
     */
    fun getLastLoadInfo(): String =
        try { nativeGetLastLoadInfo() } catch (_: Throwable) { "{\"reason\":\"UNKNOWN\"}" }

    /**
     * fix(review#6a, 问题6a): ggml 后端注册表里是否有 HTP（Hexagon NPU）设备。
     * 需在 [init] 之后调用才有真值；UnsatisfiedLinkError 等异常按「本机无 NPU」回 false。
     */
    fun hasHtpDevice(): Boolean =
        try { nativeHasHtpDevice() } catch (_: Throwable) { false }

    /** Model weights size in bytes (0 if no model loaded). Useful for UI memory display. */
    fun getModelSizeBytes(): Long = nativeGetModelSizeBytes()

    /** KV-cache allocation size in bytes (0 when no model loaded). */
    fun getKvCacheBytes(): Long = nativeGetKvCacheBytes()

    fun destroy() {
        if (destroyed) return
        destroyed = true
        // 先置 native 停止标记，尽快结束正在跑的生成，再入队销毁。
        try { stopGeneration() } catch (e: Exception) {
            Log.w(TAG, "destroy: stopGeneration failed", e)
        }
        executor.submit {
            nativeDestroy()
            initialized = false
        }
        executor.shutdown()
    }

    // --- JSON parsing helpers (minimal, no external lib) ---
    private fun extractLong(json: String, key: String): Long {
        val pattern = "\"$key\":(\\d+)".toRegex()
        return pattern.find(json)?.groupValues?.get(1)?.toLongOrNull() ?: 0L
    }
    private fun extractInt(json: String, key: String): Int {
        val pattern = "\"$key\":(\\d+)".toRegex()
        return pattern.find(json)?.groupValues?.get(1)?.toIntOrNull() ?: 0
    }
}

data class BenchmarkResult(
    val tokensPerSecond: Double,
    val promptMs: Double,
    val generationMs: Double
)

data class ModelInfo(
    val paramsBillion: Double,
    val contextSize: Int,
    val embeddingDim: Int,
    val layers: Int,
    val vocabSize: Int,
    val fileSizeBytes: Long
) {
    val fileSizeMB: Double get() = fileSizeBytes / 1_048_576.0
    val displayParams: String get() =
        if (paramsBillion >= 1.0) "%.1fB".format(paramsBillion)
        else "%.0fM".format(paramsBillion * 1000)
}
