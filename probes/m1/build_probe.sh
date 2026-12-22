#!/usr/bin/env bash
# build_probe.sh — Strata 第二引擎 M1 探针包构建（host 语法自检 + NDK 交叉全产 + md5）
#
# 模式：
#   ./build_probe.sh                ＝ android（默认）
#   ./build_probe.sh check          host 语法自检：gcc/clang -fsyntax-only 逐 .c（含 P1 的 WRITE 变体）
#                                   ＋ 树内探针源同款检查 ＋ 全部 .sh 过 sh -n
#   ./build_probe.sh android        NDK 交叉编全部探针 → dist/（arm64-v8a / android-33 / -O2）
#                                   ＋ 树内现成 K90 探针 cl_subgroup_probe / cl_cmdbuf_probe（计划 §4.1 P3 行
#                                   原文要求"直接跑树内 mesa-kgsl/tools"，本脚本 out-of-tree 编，源零改动）
#                                   ＋ md5/file 清单
#   ./build_probe.sh stub           额外产 dist/stub/libOpenCL.so（现编 third_party/opencl-stub 当链接期桩）
#   ./build_probe.sh link           stub ＋ 以 -DM1_USE_LINK=1 链 libOpenCL.so 的第二形态产物 → dist/link/
#   ./build_probe.sh clean          删 dist/ 与 build-host/
#
# 为什么不是"链接 NDK 自带 libOpenCL.so"（任务书原口径，实测不成立，README §装载策略 有全文）：
#   NDK r28.2.13676358 全树 find 无 libOpenCL*，sysroot/usr/lib/aarch64-linux-android/33/ 里只有
#   libOpenMAXAL/libOpenSLES 等，**没有 libOpenCL 导入桩** ⇒ 默认走 dlopen（只依赖 OpenCL 头 + libc/libdl），
#   并保留 -DM1_USE_LINK=1 + 现编 opencl-stub 的 DT_NEEDED 形态（./build_probe.sh link）。
#
# 环境变量：
#   NDK=/path/to/ndk          覆盖 NDK 路径（默认 /home/jianzengliang/android-sdk/ndk/28.2.13676358）
#   ANDROID_PLATFORM=33       目标 API（任务书口径 33；K90 Android 17 / K40 Android 13 均可跑）
#   HOST_CC=clang             host 语法检查用哪个编译器（默认 gcc，缺则 clang）
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# probes/m1 → TongYi-Lite（内层仓根）→ third_party
ROOT="$(cd "$HERE/../.." && pwd)"                       # .../TongYi-Lite/TongYi-Lite
THIRD="$ROOT/third_party"
CL_HEADERS="${CL_HEADERS:-$THIRD/OpenCL-Headers}"        # 含 CL/cl.h（NDK sysroot 无 CL/，见上）
STUB_SRC="${STUB_SRC:-$THIRD/opencl-stub/opencl_stub.c}"
TREE_TOOLS="$THIRD/mesa-kgsl/tools"
NDK="${NDK:-/home/jianzengliang/android-sdk/ndk/28.2.13676358}"
LLVM="$NDK/toolchains/llvm/prebuilt/linux-x86_64"
SYSROOT="$LLVM/sysroot"
API="${ANDROID_PLATFORM:-33}"
TRIPLE="aarch64-linux-android$API"
DIST="$HERE/dist"
HOSTBUILD="$HERE/build-host"
CL_CFLAGS=(-std=gnu11 -O2 -Wall -Wextra -DCL_TARGET_OPENCL_VERSION=300 -D_GNU_SOURCE "-I$CL_HEADERS")

CS=(P1_gpu_bw.c P2_multiblock.c P3_caps.c T0_skeleton.c P6_ufs_slab.c P8_rss_holder.c)
SH=(run_m1.sh P8_lmk_soak.sh build_probe.sh)
TREE_PROBES=(cl_subgroup_probe cl_cmdbuf_probe)          # 树内现成 K90 能力探针（out-of-tree 编）

die() { echo "BUILD_FAIL: $*" >&2; exit 1; }
need_headers() { [ -f "$CL_HEADERS/CL/cl.h" ] || die "OpenCL 头缺失: $CL_HEADERS/CL/cl.h（可 CL_HEADERS=... 覆盖）"; }

host_cc() {
    local cc="${HOST_CC:-gcc}"
    command -v "$cc" >/dev/null 2>&1 || cc=clang
    command -v "$cc" >/dev/null 2>&1 || die "host 没有 gcc/clang 可做语法检查"
    echo "$cc"
}

mode="${1:-android}"

# ------------------------------------------------------------------ check
do_check() {
    need_headers
    local cc; cc="$(host_cc)" || return 1
    mkdir -p "$HOSTBUILD"
    local rc=0 n=0
    echo "== host 语法自检（$cc -fsyntax-only -Wall -Wextra，头＝$CL_HEADERS）=="
    for f in "${CS[@]}"; do
        n=$((n + 1))
        if "$cc" "${CL_CFLAGS[@]}" -fsyntax-only "$HERE/$f" 2>"$HOSTBUILD/${f%.c}.check.log"; then
            printf '  OK    %-20s\n' "$f"
        else
            rc=1; printf '  FAIL  %-20s（见 %s）\n' "$f" "$HOSTBUILD/${f%.c}.check.log"
            sed -n '1,12p' "$HOSTBUILD/${f%.c}.check.log" | sed 's/^/        /'
        fi
    done
    # 变体：P1 写带宽 ＋ 各文件 DT_NEEDED 链接形态
    for spec in "P1_gpu_bw.c -DWRITE=1" "P1_gpu_bw.c -DM1_USE_LINK=1" "P2_multiblock.c -DM1_USE_LINK=1" \
                "P3_caps.c -DM1_USE_LINK=1" "T0_skeleton.c -DM1_USE_LINK=1"; do
        set -- $spec; local f="$1"; shift
        n=$((n + 1))
        if "$cc" "${CL_CFLAGS[@]}" "$@" -fsyntax-only "$HERE/$f" 2>"$HOSTBUILD/${f%.c}.$(echo "$*" | tr -d ' =-' ).check.log"; then
            printf '  OK    %-20s [%s]\n' "$f" "$*"
        else
            rc=1; printf '  FAIL  %-20s [%s]\n' "$f" "$*"
        fi
    done
    # 树内探针源（只检不编；证明 out-of-tree 复用可行）
    if [ -d "$TREE_TOOLS" ]; then
        for p in "${TREE_PROBES[@]}"; do
            n=$((n + 1))
            if "$cc" "${CL_CFLAGS[@]}" -fsyntax-only "$TREE_TOOLS/$p.c" 2>/dev/null; then
                printf '  OK    %-20s (树内复用源)\n' "$p.c"
            else
                rc=1; printf '  FAIL  %-20s (树内复用源)\n' "$p.c"
            fi
        done
    else
        echo "  NOTE  树内 tools 目录缺席：$TREE_TOOLS（跳过其语法自检）"
    fi
    # 纯 POSIX C（无 OpenCL 头依赖）
    for f in P6_ufs_slab.c P8_rss_holder.c; do
        n=$((n + 1))
        if "$cc" -std=gnu11 -O2 -Wall -Wextra -D_GNU_SOURCE -fsyntax-only "$HERE/$f" 2>/dev/null; then
            printf '  OK    %-20s (POSIX 面)\n' "$f"
        else
            rc=1; printf '  FAIL  %-20s (POSIX 面)\n' "$f"
        fi
    done
    echo "== shell 语法自检（bash 脚本走 bash -n；POSIX 脚本走 sh -n）=="
    echo "   注：本包 .sh 与树内先例 probes/{gpu,io}/build.sh 同为 bash（用数组/PIPESTATUS），"
    echo "       dash 的 sh -n 检不了 bash 数组；bash -n 是本包 shell 的权威语法闸。"
    for f in "${SH[@]}"; do
        n=$((n + 1))
        if head -1 "$HERE/$f" | grep -q bash; then chk=bash; else chk=sh; fi
        if "$chk" -n "$HERE/$f" 2>"$HOSTBUILD/$f.shn.log"; then
            printf '  OK    %-20s (%s -n)\n' "$f" "$chk"
        else
            rc=1; printf '  FAIL  %-20s (%s -n)\n' "$f" "$chk"; sed -n '1,8p' "$HOSTBUILD/$f.shn.log" | sed 's/^/        /'
        fi
    done
    echo "== 自检小结：$n 项，$([ "$rc" = 0 ] && echo 全绿 || echo 有失败) =="
    return "$rc"
}

# ------------------------------------------------------------------ android
ndk_cc() {
    [ -x "$LLVM/bin/clang" ] || die "NDK clang 缺失: $LLVM/bin/clang（NDK=$NDK 可用环境变量覆盖）"
    echo "$LLVM/bin/clang"
}
xbuild() {  # xbuild <src> <out> [extra flags...]
    local src="$1" out="$2"; shift 2
    local cc; cc="$(ndk_cc)"
    mkdir -p "$HOSTBUILD"
    local log="$HOSTBUILD/$(basename "$out").build.log"
    local cflags=(-target "$TRIPLE" --sysroot="$SYSROOT" -fPIE -pie "${CL_CFLAGS[@]}" -fno-omit-frame-pointer "$@")
    if ! "$cc" "${cflags[@]}" "$src" -o "$out" -ldl -lm 2>"$log"; then
        # 需要 pthread 的（P6）自动补 -pthread 重试一次
        if "$cc" "${cflags[@]}" "$src" -o "$out" -ldl -lm -pthread 2>"$log"; then
            rm -f "$log"
            printf '  %-24s ok（-pthread）\n' "$(basename "$out")"
            return 0
        fi
        printf '  %-24s FAIL（见 %s）\n' "$(basename "$out")" "$log"
        sed -n '1,15p' "$log" | sed 's/^/        /'
        return 1
    fi
    rm -f "$log"
    printf '  %-24s ok\n' "$(basename "$out")"
    return 0
}

do_android() {
    need_headers
    local cc; cc="$(ndk_cc)" || return 1
    mkdir -p "$DIST"
    rm -f "$DIST"/P1_gpu_bw "$DIST"/P1_gpu_bw_write "$DIST"/P2_multiblock "$DIST"/P3_caps \
          "$DIST"/T0_skeleton "$DIST"/P6_ufs_slab "$DIST"/P8_rss_holder \
          "$DIST"/cl_subgroup_probe "$DIST"/cl_cmdbuf_probe 2>/dev/null
    local rc=0
    echo "== NDK 交叉（$cc  target=$TRIPLE  -O2  头=$CL_HEADERS）=="
    xbuild "$HERE/P1_gpu_bw.c"      "$DIST/P1_gpu_bw"       || rc=1
    xbuild "$HERE/P1_gpu_bw.c"      "$DIST/P1_gpu_bw_write" -DWRITE=1 || rc=1
    xbuild "$HERE/P2_multiblock.c"  "$DIST/P2_multiblock"   || rc=1
    xbuild "$HERE/P3_caps.c"        "$DIST/P3_caps"         || rc=1
    xbuild "$HERE/T0_skeleton.c"    "$DIST/T0_skeleton"     || rc=1
    xbuild "$HERE/P6_ufs_slab.c"    "$DIST/P6_ufs_slab"     || rc=1
    xbuild "$HERE/P8_rss_holder.c"  "$DIST/P8_rss_holder"   || rc=1
    # 树内现成探针（计划 §4.1 P3 行：直接跑 mesa-kgsl/tools 的两支）——out-of-tree 编，源不动
    if [ -d "$TREE_TOOLS" ]; then
        for p in "${TREE_PROBES[@]}"; do
            [ -f "$TREE_TOOLS/$p.c" ] || { echo "  NOTE  树内探针缺席: $p.c（跳过）"; continue; }
            xbuild "$TREE_TOOLS/$p.c" "$DIST/$p" || rc=1
        done
    else
        echo "  NOTE  树内 tools 目录缺席：$TREE_TOOLS"
    fi
    echo "== 产物清单（md5 / file）=="
    : > "$DIST/MD5SUMS.txt"
    for f in "$DIST"/P1_gpu_bw "$DIST"/P1_gpu_bw_write "$DIST"/P2_multiblock "$DIST"/P3_caps \
             "$DIST"/T0_skeleton "$DIST"/P6_ufs_slab "$DIST"/P8_rss_holder \
             "$DIST"/cl_subgroup_probe "$DIST"/cl_cmdbuf_probe; do
        [ -f "$f" ] || continue
        local m; m="$(md5sum "$f" | awk '{print $1}')"
        printf '  %-24s %s  %sB\n' "$(basename "$f")" "$m" "$(stat -c%s "$f")"
        echo "$m  $(basename "$f")" >> "$DIST/MD5SUMS.txt"
        file "$f" 2>/dev/null | sed 's/^/      /' || true
    done
    echo "== 自检：产物必须是 ELF aarch64（防 host 产物混进去）=="
    local bad=0
    for f in "$DIST"/P*; do
        [ -f "$f" ] || continue
        file "$f" | grep -q 'ELF 64-bit.*ARM aarch64' || { echo "  BAD  $f: $(file -b "$f")"; bad=1; }
    done
    [ "$bad" = 0 ] && echo "  全部产物 = ELF 64-bit ARM aarch64 ✓" || rc=1
    echo "dist=$DIST"
    return "$rc"
}

# ------------------------------------------------------------------ stub / link
do_stub() {
    [ -f "$STUB_SRC" ] || die "opencl-stub 源缺失: $STUB_SRC"
    need_headers
    local cc; cc="$(ndk_cc)"
    mkdir -p "$DIST/stub"
    "$cc" -target "$TRIPLE" --sysroot="$SYSROOT" -shared -fPIC -O2 -Wall \
          -DCL_TARGET_OPENCL_VERSION=300 "-I$CL_HEADERS" "$STUB_SRC" -o "$DIST/stub/libOpenCL.so" -ldl \
        || die "opencl-stub 编译失败（见 $DIST/stub/）"
    printf '  %-24s %s\n' "stub/libOpenCL.so" "$(md5sum "$DIST/stub/libOpenCL.so" | awk '{print $1}')"
    echo "  源：$STUB_SRC（引擎同一支 stub，未改一字节）"
}
do_link() {
    do_stub
    need_headers
    local cc; cc="$(ndk_cc)"
    mkdir -p "$DIST/link"
    echo "== DT_NEEDED 形态（-DM1_USE_LINK=1 ＋ 链 dist/stub/libOpenCL.so）=="
    for f in P1_gpu_bw P2_multiblock P3_caps T0_skeleton; do
        if ! "$cc" -target "$TRIPLE" --sysroot="$SYSROOT" -fPIE -pie -O2 -Wall -Wextra \
                  -DCL_TARGET_OPENCL_VERSION=300 -D_GNU_SOURCE "-I$CL_HEADERS" \
                  -DM1_USE_LINK=1 "$HERE/$f.c" -o "$DIST/link/$f" \
                  -L"$DIST/stub" -lOpenCL -ldl -lm 2>"$DIST/link/$f.build.log"; then
            printf '  %-24s FAIL\n' "link/$f"; sed -n '1,10p' "$DIST/link/$f.build.log" | sed 's/^/        /'; return 1
        fi
        printf '  %-24s ok  %s\n' "link/$f" "$(md5sum "$DIST/link/$f" | awk '{print $1}')"
        rm -f "$DIST/link/$f.build.log"
    done
    echo "  运行期：stub 自己 dlopen 真驱动（$STUB_SRC 的 cl_load），设备侧需把 stub 放在可搜索路径或"
    echo "          以 TONGYILITE_LIBOPENCL=/vendor/lib64/libOpenCL.so 指定（stub 内置候选见其 :76-83）"
}

case "$mode" in
    check)   do_check ;;
    android) do_android ;;
    stub)    do_stub ;;
    link)    do_link ;;
    clean)   rm -rf "$DIST" "$HOSTBUILD"; echo "cleaned: $DIST $HOSTBUILD" ;;
    all)     do_check && do_android ;;
    *)       echo "用法: $0 [check|android|stub|link|all|clean]" >&2; exit 2 ;;
esac
