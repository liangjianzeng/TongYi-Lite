// JNI_OnLoad FastRPC open matrix — app-domain (app_lib_file) ignition test, P1 gate.
#include <jni.h>
#include <android/log.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HEXP", __VA_ARGS__)
typedef int32_t AEEResult;
typedef uint64_t remote_handle64;
static AEEResult (*g_open)(const char *, remote_handle64 *) = nullptr;
static AEEResult (*g_close)(remote_handle64) = nullptr;
extern "C" JNIEXPORT jint JNI_OnLoad(JavaVM *, void *) {
    void * h = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!h) { LOGI("dlopen libcdsprpc FAIL"); return JNI_VERSION_1_6; }
    g_open = (AEEResult(*)(const char *, remote_handle64 *))dlsym(h, "remote_handle64_open");
    g_close = (AEEResult(*)(remote_handle64))dlsym(h, "remote_handle64_close");
    auto init = (void(*)())dlsym(h, "rpcmem_init");
    if (init) init();
    if (!g_open) { LOGI("no remote_handle64_open"); return JNI_VERSION_1_6; }
    const char * uris[] = {
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0",
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp",
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0",
    };
    for (size_t i = 0; i < 3; i++) {
        remote_handle64 hh = 0;
        AEEResult err = g_open(uris[i], &hh);
        LOGI("#%zu err=0x%x handle=0x%lx", i, (unsigned)err, (unsigned long)hh);
        if (!err) { LOGI("#%zu IGNITION_OK_OPEN", i); if (g_close) g_close(hh); }
    }
    return JNI_VERSION_1_6;
}
