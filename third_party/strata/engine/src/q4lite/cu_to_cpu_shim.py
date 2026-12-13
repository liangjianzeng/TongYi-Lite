#!/usr/bin/env python3
"""Delta D4: rewrite a .cu into a CPU-buildable .cpp.

Structural changes only:
 1. kernel launch configs `<<<grid, block, smem, stream>>>` are stripped, turning
    `k<<<g,b>>>(args);` into `k(args);` — kernel bodies then compile as plain functions
    under the cpu_compat stubs (empty __global__/__shared__, fake threadIdx/blockIdx,
    no-op __syncthreads).  Launch semantics are lost by design: CPU-tier builds never
    execute device kernels; the host-side orchestration is what q4_main needs.
 2. every non-.cu header in the source directory that contains a launch site (or, since
    round 8, an `extern __shared__` declaration) is copied stripped into the output
    directory as `<stem>_cpu_shim<ext>`, and every `#include`
    of it (in the shim and in the other stripped copies) is rewritten to the copy name,
    so the whole include closure of the translation unit is launch-free.
    Quoted includes resolve the copy first (the shim lives in the output dir).
 3. the `q4_hc_bf16_prefill.cuh` include is wrapped in `#define __CUDA_ARCH__ 0` /
    `#undef` so ling32_dev.cuh's comparison-form guards take their low-arch/host paths
    (register copy, no cp.async asm) while q4_bw.hpp's pure presence checks keep their
    host branches.  The wrap #undefs first (the cpu_compat stub defines __CUDA_ARCH__ 640
    for the whole TU) and restores 640 afterwards, so later includes in the same TU keep
    seeing the CPU-tier marker.
 4. (round 2) `extern __shared__ NAME[]` declarations become `static NAME[Q4_CPU_SMEM_ELEMS]`
    per-function scratch: on the CPU tier an extern declaration alone is an undefined link
    symbol (no launch exists to size a shared pool).
 5. (round 2) the closure's one unguarded PTX asm (q4_qsa_tc_bw.cu's ex2_fast) becomes
    `exp2f(...)` — aarch64 clang/GCC have no 'f' inline-asm constraint.

Usage: cu_to_cpu_shim.py <in.cu> <out.cpp>
"""
import glob
import os
import re
import string
import sys


# 2026-12-12 12:2x (reb12 residual convergence, shape class #7 — comment/string-blind statement
# boundary): the backward scan that locates a launch's statement start stops at the nearest `;{}`,
# but a `;`/`{`/`}`/`:` living INSIDE a comment or string literal is not a statement boundary.
# qsa.cu:680 `// One block, so the launch is already constant; the kernel reads ...` sits one line
# above the qsa.cu:681 launch; the scan stopped on the in-comment `;`, injected the do-opener
# mid-`//` (commenting it out) and left `} } while (0);` dangling -> qsa.cu.cpp:682 "expected
# unqualified-id before 'while'", cascading scope corruption into qsa_select.cu.cpp / kv_q4.cu.cpp.
# Fix: build a scan-shadow where every comment/string span has its ASCII blanked (newlines kept),
# so the shadow shows only true code; the backward scan runs on the shadow, all extraction stays on
# the original text (blanking is 1:1, positions identical).  Blanking ALL ascii (not just `;{}`:)
# also keeps a stray "case"/"default" word inside a comment from tripping the label-boundary regex.
_SCAN_BLANK = str.maketrans({c: " " for c in string.printable if c != "\n"})
_SPAN_RE = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", re.S)


def _mask_for_scan(text: str) -> str:
    out, pos = [], 0
    for m in _SPAN_RE.finditer(text):
        out.append(text[pos:m.start()])
        out.append(m.group().translate(_SCAN_BLANK))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


# 2026-12-12 12:3x (reb12 residual convergence, shape class #8 — braceless `for` body): a launch that
# IS the body of a braceless `for (init; cond; inc)` loop.  The backward statement-boundary scan stops
# at the nearest `;{}`, and a `for` header carries TWO top-level `;` — so the scan halted INSIDE the
# header (kv_q4.cu:221-223 `for (int is_v = 0; is_v < 2; ++is_v)` over `kv_append_q4_batch_kernel<<<…>>>`),
# injecting the do-opener between `is_v < 2;` and `++is_v)` -> kv_q4.cu.cpp:222 "expected primary-
# expression before 'do'".  `while`/`if`/`switch` headers hold no top-level `;`, which is why only
# `for` misfires.  Fix: blank those header `;` in the scan-shadow so the scan runs back past the whole
# header to the real boundary; the `for …` then sits in the callee INSIDE the do-scope, exactly mirroring
# how `while`/`if` launch bodies are already wrapped (the lane loops stay outermost, the control loop
# replays per lane — same (blockIdx, threadIdx, loop-var) execution set as the two GPU launches).
def _blank_for_header_semicolons(scan: str) -> str:
    out = list(scan)
    n = len(scan)
    for m in re.finditer(r"\bfor\s*\(", scan):
        k, depth = m.end() - 1, 0   # k walks the header from its '('
        while k < n:
            c = scan[k]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            elif c == ";" and depth >= 1:
                out[k] = " "
            k += 1
    return "".join(out)


def _split_top(s: str) -> list[str]:
    # 2026-12-12 18:5x cl-gap-build：尖括号深度护模板实例化逗号——launch 配置槽可含
    #   kTcScanSmemBw<1, 8>（q4_gdn_tc.cu:137 共享内存槽），其内逗号旧面被当顶层逗号拆出 `8>` 冒充
    #   stream。但 `<` 兼是比较运算符：uniform 计深会把 `ranges < 32 ? …` 的 `<` 当模板开口、无配对
    #   `>` 致 angle 悬空、后续逗号全吞（qsa_select/verify_kernels 整段配置塞进 cl_gx = 回归）。
    #   判据收紧：`<` 仅当紧邻前字符是标识符（ident< 无空格 = 模板实例化）才计 angle；比较 a < b
    #   （< 前有空格）不计。无模板逗号的旧面 angle 恒 0 行为不变。
    out, depth, angle, cur = [], 0, 0, ""
    prev = ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "<" and (prev.isalnum() or prev == "_"):
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        if ch == "," and depth == 0 and angle == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
        prev = ch
    out.append(cur)
    return [p.strip() for p in out]


# 2026-12-13 (plan #4 / decode NT==1 no-op fix): launch_pdl(kernel, grid, block, smem, stream, args...)
#   is Ling's programmatic-dependent-launch form (ling32_kernels.hpp:30).  On the CPU tier it resolves
#   to cudaLaunchKernelEx, which cpu_compat stubs to a NO-OP (cuda_runtime.h:304 `return cudaSuccess`,
#   discarding config+args) -- the kernel is never run and the launch_pdl path has no replay fallback,
#   so decode NT==1 gemv_sk (ling32_kernels.cu:89) left its output buffer stale.  strip_launches only
#   captures the `<<<...>>>` syntax, so launch_pdl calls passed through untouched.
#   Fix: a pure-syntax normalization pre-pass rewriting each launch_pdl call into the equivalent
#   `kernel<<<grid, block, smem, stream>>>(args);` form.  strip_launches then captures it like any
#   native launch (NAME extraction, cl_gx geometry, strata_cl_launch guard, lane-replay fallback and
#   the if/else/for/while prefix strip all apply unchanged -- zero new capture logic).  Kernel-arg
#   expressions are preserved verbatim, so bool/int/pointer marshalling is identical to the <<<>>> path.
#   `mega_launch_pdl` (q4_sublayer_mega.cuh:648, a distinct function calling cudaLaunchKernelEx directly)
#   is NOT matched: the `\b` boundary requires a non-word char before `launch_pdl`, and `_` is a word
#   char, so `mega_launch_pdl(` does not match.  Files without launch_pdl are byte-identical (no-op).
def _rewrite_launch_pdl(text: str) -> str:
    scan = _mask_for_scan(text)   # comments/strings blanked: match true code only, positions 1:1
    # lead fix 2026-12-13 (agent-34 报 build 失败根因): consume an optional `ns::` qualified prefix so a
    #   QUALIFIED launch_pdl (strata::ling32::gpu::launch_pdl, q4_hc.cu:869-870 hc up/mix nd path) rebuilds
    #   to a bare `K<<<...>>>` instead of leaking the prefix into the kernel name (strip_launches then
    #   extracted NAME="strata" -> "no member named 'k_hc_up_mix_r' in namespace strata::ling32::gpu").
    #   Leading \b still excludes mega_launch_pdl (`_` word char -> no boundary); zero-prefix (unqualified)
    #   call sites are byte-identical to before.
    pat = re.compile(r"(?:[A-Za-z_]\w*\s*::\s*)*\blaunch_pdl\s*\(")
    # 2026-12-13 (agent-34 报 qsa_decode_attn 宏内 launch_pdl 被打散): skip launch_pdl matches that live
    #   INSIDE a #define macro body.  Rewriting them drops `<<<>>>` onto the #define line, which
    #   strip_launches then mis-parses (NAME extraction -> garbage "define"; the whole #define directive
    #   ends up embedded inside a replay loop body -> do/while + paren cascade, "#endif without #if").
    #   Macro-body launch_pdl stays passthrough (= build 28 no-op behavior, zero regression); direct
    #   (non-macro) calls still rewrite -- gemv_sk NT==1 (ling32:89), q4_hc (:869), dflash2 are all direct
    #   calls and are the real plan #4 targets.  Only qsa_decode_attn.cu has macro-internal launch_pdl
    #   (decode-path attention; prefill --gen 1 does not exercise it), so this is scoped-safe.
    _define_lines, _in_def = set(), False
    _def_re = re.compile(r"#\s*define\b")
    for _i, _ln in enumerate(text.split("\n")):
        if _def_re.match(_ln.lstrip()):
            _in_def = True
        if _in_def:
            _define_lines.add(_i)
            if not _ln.rstrip().endswith("\\"):
                _in_def = False
    out, last = [], 0
    for m in pat.finditer(scan):
        if text.count("\n", 0, m.start()) in _define_lines:
            continue   # launch_pdl inside a #define macro body: leave passthrough (build 28 behavior)
        # balanced closing paren (depth scan on the shadow; `()` balance is independent of `<>`)
        depth, k, n, close = 0, m.end() - 1, len(scan), -1
        while k < n:
            c = scan[k]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    close = k
                    break
            k += 1
        if close < 0:
            continue   # unbalanced (defensive); leave unchanged
        parts = _split_top(text[m.end():close])
        if len(parts) < 5:
            continue   # not the launch_pdl kernel-launch shape; leave unchanged
        kern, grid, block, smem, stream = parts[0], parts[1], parts[2], parts[3], parts[4]
        kargs = parts[5:]
        rebuilt = "%s<<<%s, %s, %s, %s>>>()" % (kern, grid, block, smem, stream) if not kargs else \
                  "%s<<<%s, %s, %s, %s>>>(%s)" % (kern, grid, block, smem, stream, ", ".join(kargs))
        out.append(text[last:m.start()])
        out.append(rebuilt)
        last = close + 1
    out.append(text[last:])
    return "".join(out)


def strip_launches(text: str, cl_mode: bool = False, src_base: str = "") -> str:
    # 2026-12-12 11:2x (D4 gap #4 / T-stream degeneration root-cause fix): plain strip left ONE
    # body invocation with threadIdx=0 -> element-wise lane-parallel kernels processed only
    # i % blockDim.x == 0 elements (31/32 of elements stale) -> hidden state collapsed -> decode
    # emitted id 0 forever ("!!!!..." red line).  Wrap each launch site in a lane/block loop that
    # replays the callee per (blockIdx, threadIdx) with mutable stub dim3 globals; __shared__ ->
    # static arrays keep block-shared semantics across the replays (zero-init once, as GPU launch).
    pat = re.compile(r"<<<(.*?)>>>", re.S)
    # shape class #7+#8: statement-boundary scan runs on the comment/string-shadow (see _mask_for_scan)
    # with `for`-header semicolons additionally blanked (see _blank_for_header_semicolons); every
    # `;{}`/`:` below is read off `scan`, while callee/args/cut extraction keep using `text`.
    scan = _blank_for_header_semicolons(_mask_for_scan(text))
    out, last = [], 0
    for m in pat.finditer(text):
        start = m.start()
        while start > 0 and scan[start - 1] not in ";{}":
            start -= 1
            if scan[start] == ":" and re.search(r"\b(case|default)\b[^;]*$", scan[:start + 1]):
                # `case K:` / `default:` label boundary: keep the label OUT of the wrapper block
                # (a case label inside the do-scope crosses the wrapper's initializers).
                start += 1
                break
        end = scan.find(";", m.end())
        if end < 0:
            continue
        end += 1
        parts = _split_top(m.group(1))
        grid = parts[0] if parts else "1"
        block = parts[1] if len(parts) > 1 else "1"
        callee = text[start:m.start()]
        args = text[m.end():end]
        # Dangling-control-flow safety: `if (c) launch; else ...` or `else launch;` — strip leading
        # if/else prefixes off the callee and re-emit them around a do-while (else-safe statement).
        # Preprocessor-boundary safety (2026-12-12 11:1x): if the region [start, launch) straddles
        # an #if/#endif line, a false branch would swallow the do-opener (or the closer) → imbalance
        # after preprocessing.  Start the region after the last directive line before the launch.
        # 2026-12-12 12:0x (reb7-11 residual convergence): re-extract callee AFTER the cut.  The
        # backward scan stops at the `}` that closes the #if block, so head = [}; launch) opens with
        # the #endif closing that block; stepping start over the directive line must drop it from
        # callee too, else the wrapper re-emits it inside the do-scope → a stray "#endif without #if"
        # (q4_hc.cu.cpp:874, q4_moe.cu.cpp:1481/1497).  head carries no `;{}` by construction (the
        # scan stopped at the nearest one), so the recomputed callee is directive-free.
        head = text[start:m.start()]
        cut = 0
        for lm in re.finditer(r"^([ \t]*#[ \t]*[A-Za-z_]+[^\n]*\n)", head, re.M):
            cut = lm.end()
        if cut:
            start += cut
            callee = text[start:m.start()]
        prefix = ""
        lead_comments = ""
        while True:   # leading comments (e.g. trailing comment on the enclosing brace line) must not
            m_c = re.match(r"\s*(//[^\n]*|/\*.*?\*/)", callee, re.S)   # block the if/else prefix strip
            if not m_c:
                break
            lead_comments += m_c.group(1) + "\n"   # trailing newline: a // comment would otherwise swallow the do-opener
            callee = callee[m_c.end():]
        while True:
            stripped = callee.lstrip()
            if stripped.startswith("else"):
                prefix += "else "
                callee = stripped[4:]
                continue
            m_if = re.match(r"if\s*\(", stripped)
            if m_if:
                depth, p = 0, m_if.end() - 1
                while p < len(stripped):
                    if stripped[p] == "(":
                        depth += 1
                    elif stripped[p] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    p += 1
                prefix += stripped[:p + 1] + " "
                callee = stripped[p + 1:]
                continue
            # 2026-12-12 18:4x cl-gap-build：无大括号循环体包 launch（kv_q4.cu:221 `for (int is_v…)
            #   kv_append_q4_batch_kernel<<<…>>>`）——回扫停在前一句 `;`，循环头落入 callee 区，首标识符
            #   被抽成 "for"（cl guard 名错）且 is_v 在 guard 调用点不可见（not declared）。与 if/else 同构：
            #   for/while 头移入 prefix，循环体（do-while guard）成为循环唯一语句 → is_v 回到作用域。
            m_loop = re.match(r"(?:for|while)\s*\(", stripped)
            if m_loop:
                depth, p = 0, m_loop.end() - 1
                while p < len(stripped):
                    if stripped[p] == "(":
                        depth += 1
                    elif stripped[p] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    p += 1
                prefix += stripped[:p + 1] + " "
                callee = stripped[p + 1:]
                continue
            break
        # lane-replay do-while 体（纯体：不带 if/else prefix、不带 lead comments——二者只挂外层语句一次）。
        # 2026-12-12 18:0x cl-gap-build 修复：旧面 cl_mode 把「含 prefix/lead_comments 的整段 wrapper」
        # 再嵌进 guard 的 `if (!launch) { ... }`，prefix（如 `else if (...)`）被二次发出 → guard 块内出现
        # 无归属 else（q4_gemv.cu.cpp:356 / q4_mtp.cu.cpp 的 if/else-if/else launch 链 "expected } before
        # else" / namespace 失配崩根因）。现拆出纯 replay 体，prefix 只在外层出现一次。
        replay = (
            "do { unsigned _gx = _cdim_x(%s), _gy = _cdim_y(%s), _gz = _cdim_z(%s),"
            " _bx = _cdim_x(%s), _by = _cdim_y(%s), _bz = _cdim_z(%s);"
            " for (unsigned _bi = 0; _bi < _gx; _bi++)"
            " for (unsigned _bj = 0; _bj < _gy; _bj++)"
            " for (unsigned _bk = 0; _bk < _gz; _bk++)"
            " for (unsigned _ti = 0; _ti < _bx; _ti++)"
            " for (unsigned _tj = 0; _tj < _by; _tj++)"
            " for (unsigned _tk = 0; _tk < _bz; _tk++) {"
            " threadIdx = CudaDim3Obj{_ti, _tj, _tk};"
            " blockIdx = CudaDim3Obj{_bi, _bj, _bk};"
            "%s%s; } } while (0);" % (grid, grid, grid, block, block, block, callee, args)
        )
        if cl_mode:
            # WP2.2 engine 集成点（launch 拦截面）：cl-prefering guard 包既有 replay 体。
            # 注册命中 + clrt ready + 全参数可映射 → cl enqueue；否则落既有 lane-replay 面（零退化风险）。
            # NAME 提取 = callee 首标识符（模板实参/三元面注记：三元 callee 取首支名 = 已知局限面）。
            _m = re.search(r"[A-Za-z_][A-Za-z0-9_]*", callee)
            _name = _m.group(0) if _m else ""
            # 2026-12-13 cl-moe-codec-wire (agent-40, lead 施工令): q4_moe.cu MoE routed-expert gu/dn/act
            #   float-path launches -> WP2.3 codec-family registered names (strata_cl_dispatch.hpp gap8:
            #   k_moe_gu/dn/act_scalar).  The ternary callee `(lut_mode() != 0 ? k_gemv<..> : k_gemv<..>)`
            #   extracts "lut_mode" as first identifier (known limitation, note above), and k_act sites
            #   extract "k_act" -- neither is registered.  Remap by callee content; ONLY the Q8=false
            #   float path is remapped (the .cl transcriptions cover k_gemv<DN,false>/k_act<false>);
            #   Q8=true branches (act_q8/out_q8) keep their extracted name -> no_reg -> host replay.
            #   Dispatch safety note: launch arg order (sec4,desc,layer_base,idx,...) differs from the
            #   .cl kernel param order (pool,hostblk,ring,pair_tab,...) until the host pair_tab batch
            #   lands -> cl_set_arg fails -> whole launch falls back to replay (zero degradation).
            if src_base == "q4_moe.cu":
                if "k_gemv<false, false" in callee:
                    _name = "k_moe_gu_scalar"
                elif "k_gemv<true, false" in callee:
                    _name = "k_moe_dn_scalar"
                elif "k_act<false" in callee:
                    _name = "k_moe_act_scalar"
            # 2026-12-14 attn_chunk remap (agent-56 转写 ← lead 施工令): qsa_decode_attn.cu 发射点
            #   launch_pdl(STRATA_ATTN_CHUNK_SEL(M, pre), …) —— NAME 提取（:309 首标识符）取宏字面量 "STRATA_ATTN_CHUNK_SEL"
            #   （生成 shim qsa_decode_attn.cu.cpp:1192-1196 实锤）→ no_reg → replay（identity shfl 垃圾＝0/72 主因机制）。
            #   M=0（fp16 池默认路＝attn_chunk_kernel<0>，子集跑正靶）→ remap 注册名 k_attn_chunk_scalar；
            #   M=1/2/3（int8/q8/q4 池）留宏名 → no_reg → replay（＝正确 fallback，.cl 未转写该些模式、agent-56 报告⑨）。
            if src_base == "qsa_decode_attn.cu" and callee.lstrip().startswith("STRATA_ATTN_CHUNK_SEL"):
                _mm = re.search(r"STRATA_ATTN_CHUNK_SEL\s*\(\s*(\d)\s*,", callee)
                if _mm and _mm.group(1) == "0":
                    _name = "k_attn_chunk_scalar"
            _inner = args
            if _inner.startswith("(") and _inner.rstrip().endswith(");"):
                _inner = _inner[1:].rstrip()[:-2]
            _stream = parts[3] if len(parts) > 3 else "0"
            # 空参 launch（verify_kernels gpu_noop 的 noop_kernel<<<1,32,0,s>>>() 面）：_inner 空或仅 "()"，
            # strata_cl_launch 变参面须省略尾参——发 ", " 会留尾逗号悬空（expected primary-expr before ')'）。
            _inner_s = _inner.strip()
            # 2026-12-13 pair-tab-wire (lead): the MoE triad .cl kernels take (pool, hostblk, ring, pair_tab, ...)
            #   while the CUDA launches pass (sec4, desc, layer_base, idx, ..., slab_ptrs, e8p_dev()) in a different
            #   order and with slab_ptrs where the .cl wants pair_tab.  For the three registered triad names, resend
            #   the launch args in .cl order: pool=sec4, hostblk/ring/pair_tab = the registered arena bases
            #   (strata_cl_dispatch.hpp externs, set at their registration sites), e8p=e8p_dev(), and the integer
            #   dims recomputed from the function params (N*top_k, 2*I, D, I).  Q8=true branches are not remapped
            #   (agent-40 leaves their extracted name -> no_reg -> host replay), so this only fires on the float path.
            if src_base == "q4_moe.cu" and _name in ("k_moe_gu_scalar", "k_moe_dn_scalar", "k_moe_act_scalar"):
                _g = "::strata::q4lite::clrt::"
                # 外层括号必须去掉：_inner_s 作为单元素 append 进 _launch_args 后由 ", ".join 拼进
                #   strata_cl_launch(...)（:359/:361）。带括号 → join 出 "(sec4,…,top_k)" 逗号表达式单实参
                #   （只产出末元素）；裸串 → join 出独立实参。对齐非 remap 支（:334 裸串）与提取侧
                #   （:329-330 已剥外层括号）的约定。2026-12-13 K90 CLDBG segfault 修复。
                if _name == "k_moe_gu_scalar":
                    _inner_s = "sec4, %sg_moe_hostblk, %sg_moe_ring, %sg_moe_pair_tab, act, gu, e8p_dev(), N * top_k, 2 * I, D, I, top_k" % (_g, _g, _g)
                elif _name == "k_moe_dn_scalar":
                    _inner_s = "sec4, %sg_moe_hostblk, %sg_moe_ring, %sg_moe_pair_tab, act, ye, e8p_dev(), N * top_k, D, I" % (_g, _g, _g)
                else:
                    _inner_s = "sec4, %sg_moe_hostblk, %sg_moe_ring, %sg_moe_pair_tab, gu, out, lim, post_silu ? 1 : 0, N * top_k, I" % (_g, _g, _g)
            # 2026-12-14 attn_chunk 参 remap (agent-56 转写 ← lead 施工令): .cl k_attn_chunk_scalar 17 参展平序（q4_attn_chunk_scalar.cl 头注）
            #   ≠ CUDA launch 实参序（pools 整体 structs 传）→ 按 .cl 序重发：pools 展平 k_pool/v_pool/page_table 三指针
            #   （QsaAttnPools qsa_decode_attn.hpp:26-34 真成员核实）、尾加 n_head/n_q 两运行参（shim 1D 折叠丢 grid.y/z 维、.cl 核内环恢复需之）。
            #   标识符全在 launch_chunks_batch scope（qsa_decode_attn.cu:1123-1133）；裸逗号串勿带外层括号（同 :344-347 注）。
            #   M=1/2/3 不触发（名未 remap 成 k_attn_chunk_scalar → no_reg → replay）。
            if src_base == "qsa_decode_attn.cu" and _name == "k_attn_chunk_scalar":
                _inner_s = ("q, pools.k_pool, pools.v_pool, pools.page_table, ids, steps, "
                            "(int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, "
                            "n_chunks, (int) cap, stride, (int) s.n_head, (long long) n_q")
            # 2026-12-12 18:2x cl-gap-build：grid/block 经 cl_gx（标量直传、dim3 取 .x）取代裸 (size_t) 强转
            # （dim3→size_t 无隐转 = 编译崩根因）；dim3 launch 属未注册面 → strata_cl_launch false → replay。
            _geo = "::strata::q4lite::clrt::cl_gx(%s)"
            _launch_args = [
                _geo % grid, _geo % grid, _geo % grid,
                _geo % block, _geo % block, _geo % block,
                "(void*)(%s)" % _stream,
            ]
            if _inner_s and _inner_s != "()":
                _launch_args.append(_inner_s)
            wrapper = "%s%sdo { if (!::strata::q4lite::clrt::strata_cl_launch(\"%s\", %s)) { %s } } while (0);" % (
                lead_comments, prefix, _name, ", ".join(_launch_args), replay)
        else:
            wrapper = "%s%s%s" % (lead_comments, prefix, replay)
        out.append(text[last:start])
        out.append(wrapper)
        last = end
    out.append(text[last:])
    return "".join(out)


def cpu_tier_rewrites(text: str) -> str:
    # Round-2 convergence rewrites; see docstring items 4 and 5.  Round 6 adds item 6 (mov.f32).
    # 2026-12-12 03:2x (D4 gap #3): bare `__shared__` arrays = UNINITIALIZED stack arrays on CPU
    # (GPU zeroes shared memory per launch; single-lane CPU fills only srow[threadIdx=0], the rest was
    # stack garbage -> wild pool rows -> SEGV in load_v1).  Rewrite bare __shared__ to `static`
    # (zero-initialized); the `extern __shared__` dynamic form below is exempt (negative lookbehind).
    text = re.sub(r"(?<!extern )\b__shared__\b", "static", text)
    text = re.sub(
        r"extern\s+__shared__\s+((?:__align__\(\d+\)\s+)?(?:unsigned\s+|signed\s+)?[A-Za-z_]\w*)\s+(\w+)\[\];",
        r"static \1 \2[Q4_CPU_SMEM_ELEMS];",
        text,
    )
    text = re.sub(
        r'asm\(\s*"ex2\.approx\.ftz\.f32[^"]*"\s*:\s*"=f"\s*\(\s*(\w+)\s*\)\s*:\s*"f"\s*\(\s*(\w+)\s*\)\s*\);',
        r"\1 = exp2f(\2);",
        text,
    )
    # Round 6: pure register-move asm with 'f' constraints (native_rope.cu's bit-exactness moves,
    # guarded by a bare defined(__CUDA_ARCH__) so they survive this tier's 640 marker): aarch64
    # clang/GCC have no 'f' constraint, and on the CPU tier the move is a no-op anyway.
    text = re.sub(
        r'asm\s+volatile\(\s*"mov\.f32[^"]*"\s*:\s*"=f"\s*\(\s*(\w+)\s*\)\s*:\s*"f"\s*\(\s*\1\s*\)\s*\);',
        r"(void)\1;",
        text,
    )
    # Round 8 (final convergence): the remaining device asm with x86-style 'f'/'l' constraints that
    # aarch64 clang/GCC lack, under guards 640 survives (verify_kernels.cu).  Each rewrite keeps
    # CPU-tier semantics:
    #   div.full.f32        -> IEEE division (the fast-math contract only exists to match
    #                         native_mmvq.cu's --use_fast_math, which is not part of this build)
    #   mov.u64 globaltimer -> 0 (no global timer on the CPU tier; timestamps record zero)
    #   prefetch.global.L2  -> no-op (a cache hint is meaningless in host memory)
    text = re.sub(
        r'asm\(\s*"div\.full\.f32[^"]*"\s*:\s*"=f"\s*\(\s*(\w+)\s*\)\s*:\s*"f"\s*\(\s*(\w+)\s*\)\s*,\s*"f"\s*\(\s*(\w+)\s*\)\s*\);',
        r"\1 = \2 / \3;",
        text,
    )
    text = re.sub(
        r'asm\s+volatile\(\s*"mov\.u64\s+%0,\s*%%globaltimer;"\s*:\s*"=l"\s*\(\s*(\w+)\s*\)\s*\);',
        r"\1 = 0;",
        text,
    )
    text = re.sub(
        r'asm\s+volatile\(\s*"prefetch\.global\.L2\s+\[%0\];"\s*::\s*"l"\s*\(\s*(.+?)\s*\)\s*\);',
        r"(void)0;",
        text,
    )
    # Round 8: STRATA_Q81_FASTMATH_DIV (defined in verify_kernels.cu's main text, the only closure
    # TU that includes q8_1_finite.hpp) selects that header's div.full.f32 asm - but the header
    # has no launch sites, so this script never copies/rewrites it.  Undef the macro here instead:
    # the header's #if then takes its IEEE-division #else branch.  The fast-math contract only
    # exists to match native_mmvq.cu's --use_fast_math division, and native_mmvq.cu is not part
    # of this build, so nothing downstream depends on the approximate quotient here.
    text = text.replace(
        "#define STRATA_Q81_FASTMATH_DIV 1", "#undef STRATA_Q81_FASTMATH_DIV"
    )
    return text


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cl_mode = "--cl" in sys.argv
    if len(args) != 2:
        print("usage: cu_to_cpu_shim.py <in.cu> <out.cpp> [--cl]", file=sys.stderr)
        return 2
    src, dst = args[0], args[1]
    srcdir = os.path.dirname(os.path.abspath(src))
    outdir = os.path.dirname(os.path.abspath(dst))

    with open(src, "r", encoding="utf-8") as fh:
        text = cpu_tier_rewrites(strip_launches(_rewrite_launch_pdl(fh.read()), cl_mode=cl_mode, src_base=os.path.basename(src)))

    # headers with launch sites -> stripped copies in outdir, internal includes rewritten
    # (two passes: every copy must see the full rename set, regardless of sort order).
    # Round 8: headers WITHOUT launch sites but with `extern __shared__` declarations are copied
    # too (q4_gdn_tc.cuh's gsm/gtc_sm): the extern-smem rewrite below turns them into static
    # arrays, but an unrewritten `extern __shared__ NAME[]` is an undefined link symbol on the
    # CPU tier (GNU ld rejects the page-relative relocation against it; see q4_gdn_tc.cu).
    collected = []
    for path in sorted(glob.glob(os.path.join(srcdir, "*"))):
        base = os.path.basename(path)
        if base.endswith(".cu") or base.endswith(".py") or not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            body = fh.read()
        if "<<<" not in body and "extern __shared__" not in body:
            continue
        stem, ext = os.path.splitext(base)
        collected.append((path, base, stem + "_cpu_shim" + ext, body))
    shim_names = {base: shim for _, base, shim, _ in collected}
    for _, base, shim_name, body in collected:
        body = cpu_tier_rewrites(strip_launches(_rewrite_launch_pdl(body)))
        for other_base, other_shim in shim_names.items():
            body = body.replace('#include "%s"' % other_base, '#include "%s"' % other_shim)
        with open(os.path.join(outdir, shim_name), "w", encoding="utf-8") as fh:
            fh.write("// Generated by cu_to_cpu_shim.py (delta D4) from %s.\n" % path)
            fh.write(body)
    for base, shim_name in shim_names.items():
        text = text.replace('#include "%s"' % base, '#include "%s"' % shim_name)

    # ling32 device-asm guards see __CUDA_ARCH__ == 0 for the duration of that include only;
    # the CPU-tier marker (640, see include/strata/cpu_compat/cuda_runtime.h) is restored after.
    hc_name = shim_names.get("q4_hc_bf16_prefill.cuh", "q4_hc_bf16_prefill.cuh")
    text = text.replace(
        '#include "%s"' % hc_name,
        '#ifdef __CUDA_ARCH__\n#undef __CUDA_ARCH__\n#endif\n'
        '#define __CUDA_ARCH__ 0\n#include "%s"\n#undef __CUDA_ARCH__\n'
        '#define __CUDA_ARCH__ 640' % hc_name,
    )

    header = "// Generated by cu_to_cpu_shim.py (delta D4) from %s - CPU-buildable shim.\n" % src
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(header + text)
    print(
        "cu_to_cpu_shim: %d header copy(ies) stripped (%s); launch sites rewritten in %s"
        % (len(shim_names), ", ".join(sorted(shim_names)) or "none", dst)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())