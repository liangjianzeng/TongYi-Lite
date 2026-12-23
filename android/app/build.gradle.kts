import java.util.Properties
import java.io.FileInputStream
import com.chaquo.python.ChaquopyExtension

// Kotlin DSL 鑴氭湰缂栬瘧闇€瑕?Chaquopy 绫诲瀷锛堝惁鍒?`python {}` Unresolved reference锛夈€?
buildscript {
    repositories {
        maven { url = uri("https://maven.chaquo.com/maven/") }
        google()
    }
    dependencies {
        classpath("com.chaquo.python:gradle:17.0.0")
    }
}

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("dev.flutter.flutter-gradle-plugin")
    // Chaquopy锛欰ndroid 宓屽叆寮?CPython锛坧ython_exec 宸ュ叿杩愯鏃讹級
    id("com.chaquo.python")
}

android {
    namespace = "com.dgxspark.tongyilite"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.dgxspark.tongyilite"
        minSdk = 33
        targetSdk = 34
        // [MC 设备窗 2026-11-13 实验判例] targetSdk 27（untrusted_app_27 域）
        // 实测 HTP deviceCreate 仍 0x36b1 ⇒ MIUI 对普通 App 两代域（34/27）均
        // 关闭 Hexagon fastrpc（/dev/adsprpc-smd search 都拒、dontaudit 无行）
        // ——App 内 NPU prefill 在本机的域墙定性见计划 §7.6，targetSdk 逃生门
        // 已试并回滚。
        // 版本单一真源 = pubspec.yaml 的 version:（Flutter 构建期注入
        // flutter.versionName / flutter.versionCode）。此前是硬编 31/"0.3.8"，
        // 把 pubspec 的号整个盖掉——0.3.9+32 发出去两个包都自报 0.3.8/31。
        // Dart 侧两处显示常量（about.dart 的 _appVersion、
        // host_capabilities.dart 的 kPluginHostAppVersion）由
        // test/meta/version_consistency_test.dart 钉住与 pubspec 一致。
        versionCode = flutter.versionCode
        versionName = flutter.versionName

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        create("custom") {
            val keyProps = Properties().apply {
                load(FileInputStream(File(rootDir, "key.properties")))
            }
            storeFile = file(keyProps.getProperty("storeFile"))
            storePassword = keyProps.getProperty("storePassword")
            keyAlias = keyProps.getProperty("keyAlias")
            keyPassword = keyProps.getProperty("keyPassword")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            isShrinkResources = false
            signingConfig = signingConfigs["custom"]
        }
        debug {
            isMinifyEnabled = false
            signingConfig = signingConfigs["custom"]
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    // PdfBox-Android 是 Android 库，PDFParser 内部调 android.util.Log.d（stubbed）。
    // isReturnDefaultValues=true 让未 mock 的 Android 方法返回默认值（0）而非抛
    // "Method d in android.util.Log not mocked"，从而可在纯 JVM 单测中跑 PdfBox。
    testOptions {
        unitTests {
            isReturnDefaultValues = true
        }
    }

    // CMake native build
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"  // Use system-installed CMake (4.3.2) or SDK default
        }
    }

    // Force Android to extract .so files to /data/app/<pkg>/lib/ on install.
    // Default (extractNativeLibs=false) keeps .so inside the APK, but Flutter's
    // custom ClassLoader can't find them via System.loadLibrary(). Setting
    // useLegacyPackaging=true ensures .so files are extracted and loadable.
    packaging {
        jniLibs {
            useLegacyPackaging = true
            // CRITICAL: exclude the Vulkan validation layer. A stale
            // libVkLayer_khronos_validation.so got baked into the APK; Android's
            // Vulkan loader auto-injects ANY layer found in the APK's lib dir as
            // a global layer, which wraps vkQueueSubmit and crashes on Mali
            // (MediaTek) drivers at dispatch-table access (fault addr 0x0 in
            // vulkan::api::QueueSubmit). Flutter/Impeller doesn't need it either.
            excludes += "lib/arm64-v8a/libVkLayer_khronos_validation.so"
            // [M1 R1 修订2 2026-12-23] DSP skel 免 strip：libggml-htp-vXX.so 是
            // hexagon-clang 在 WSL 预构的 DSP 侧 ELF，NDK llvm-strip 不是为它设计的——
            // 首机构建实测 strip 改了字节（1,883,848 -> 1,805,988，
            // sha256 179C40D3.. -> 3040D5C6..），破坏与 jniLibs 源件的逐字节同一性
            // （README/台账 sha256 口径）。
            //
            // 坑录（AGP 8.7.0 字节码核实）：顶层 `packaging { doNotStrip += ... }`
            // 不被 StripDebugSymbolsTask 读取——该任务只消费 jniLibs.keepDebugSymbols
            // （SetProperty），pattern 按 java.nio glob 编译（不是 regex），匹配 merged
            // 目录内文件的归一化路径（如 arm64-v8a/libggml-htp-v73.so）。
            // 故必须：glob 语法 + **/ 前缀 + 放在 jniLibs 块内。
            keepDebugSymbols += "**/libggml-htp-*.so"
        }
    }

    // JNI libs from llama.cpp pre-build
    sourceSets["main"].jniLibs.srcDirs("src/main/jniLibs")
}

// Chaquopy锛歱ython_exec 宸ュ叿杩愯鏃躲€傞鏈熶笉瑁呯涓夋柟搴擄紙鏍囧噯搴撹冻澶燂級锛?
// 閬垮厤鏋勫缓缃戠粶渚濊禆锛涘悗缁寜闇€鍦?pip 鍧楀０鏄庯紙requests/numpy 绛夛級銆?
// Kotlin DSL 涓?`python {}` accessor 涓嶅彲闈欐€佽В鏋愶紱Chaquopy 娉ㄥ唽鐨勬墿灞曞悕鏄?
// `chaquopy`锛坉efaultConfig 鍐呴厤缃?Python 杩愯鏃讹級锛屾敼鐢ㄦ樉寮忔墿灞曢厤缃€?
extensions.configure<ChaquopyExtension>("chaquopy") {
    defaultConfig {
        // 17.x 榛樿 3.10锛涙樉寮?3.11 浠ュ尮閰嶄富鏈?buildPython锛?.11锛岀増鏈繀椤讳竴鑷达級銆?
        version = "3.11"
        // 涓绘満 Python 鐢ㄤ簬鏋勫缓鏃朵氦鍙夌紪璇戞爣鍑嗗簱锛氭瀯寤哄懡浠ゆ妸 Python 鍔犲叆 PATH锛?
        // 姝ゅ鐢?"python"锛堣法鏈哄吋瀹癸紱鍏朵粬鏈哄櫒鍙 PATH 閲屾湁 python 鍗冲彲锛夈€?
        buildPython("python")
        pip {
            // 涓嶅０鏄庝换浣曚緷璧栵細CPython 鏍囧噯搴撳嵆鍙窇鑴氭湰锛坖son/re/urllib 绛夛級銆?
        }
    }
}

dependencies {
    // PDF 文本抽取：TomRoush/PdfBox-Android（Apache PDFBox 2.0.27 移植，类包名 com.tom_roush.pdfbox）。
    // 替代原手搓纯 Dart 解析器（2026-09-30 已删）；纯 JVM 依赖，不碰 NDK。
    // 瘦身（2026-10-08）：排除传递依赖 BouncyCastle（bcprov/bcpkix/bcutil）——
    // 仅 PDF 签名验证与加密算法（含 AES-256/PQC）需要它；文本抽取路径零引用。
    // bcprov 自带的 PQC 查表（picnic/sike .properties）压缩后就有 4.2MB。
    // 极端场景（需 BC 的加密 PDF）会抛 NoClassDefFoundError，已由
    // MainActivity.handleExtractPdfText 的 Throwable 兜底转成用户可读错误。
    implementation("com.tom-roush:pdfbox-android:2.0.27.0") {
        exclude(group = "org.bouncycastle")
    }
    // Dev Agent L1：本地 git = JGit 进程内执行（EDL 许可，零 exec —— targetSdk 34
    // W^X 限制下 app 数据目录不可 exec，没有 git 可执行文件可用）。
    implementation("org.eclipse.jgit:org.eclipse.jgit:6.10.0.202406032230-r")
    // PdfExtracter 的 JVM 单测（fixture PDF 在 src/test/resources）。
    testImplementation("junit:junit:4.13.2")
}

flutter {
    source = "../.."
}
//llama.cpp doesn't publish to Maven; we build from source via CMake
