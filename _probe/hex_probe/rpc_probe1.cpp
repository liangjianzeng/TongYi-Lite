// rpc_probe1 — minimal FastRPC open matrix (no ggml). For each URI variant:
// dlopen libcdsprpc.so -> remote_handle64_open -> print err -> close on success.
#include <cstdio>
#include <cstdint>
#include <dlfcn.h>

typedef int32_t AEEResult;
typedef uint64_t remote_handle64;
struct remote_arg { struct { void * pv; size_t nLen; } buf; struct { int fd; size_t nLen; } fd; };

int main() {
    void * h = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!h) { printf("[RPC] dlopen libcdsprpc FAIL %s\n", dlerror()); return 1; }
    auto open_fn  = (AEEResult(*)(const char *, remote_handle64 *))dlsym(h, "remote_handle64_open");
    auto close_fn = (AEEResult(*)(remote_handle64))dlsym(h, "remote_handle64_close");
    auto init_fn  = (void(*)())dlsym(h, "rpcmem_init");
    if (!open_fn) { printf("[RPC] no remote_handle64_open\n"); return 1; }
    if (init_fn) init_fn();

    const char * uris[] = {
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0",
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp",
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0",
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke",
        "file://libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0",
        "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=adsprpc",
        "package://libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0",
    };
    for (size_t i = 0; i < sizeof(uris) / sizeof(uris[0]); i++) {
        remote_handle64 hh = 0;
        AEEResult err = open_fn(uris[i], &hh);
        printf("[RPC] #%zu err=0x%x handle=0x%lx uri=%s\n", i, (unsigned)err, (unsigned long)hh, uris[i]);
        if (!err && close_fn) close_fn(hh);
        fflush(stdout);
    }
    return 0;
}
