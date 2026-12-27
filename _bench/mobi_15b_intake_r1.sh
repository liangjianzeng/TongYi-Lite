#!/usr/bin/env bash
# [L272] 15B 整包 USB 到货验收（主机侧，跑前把 USB 包拷进/指向 SRC 目录）
# 用法: SRC=/path/to/15b_pack bash _bench/mobi_15b_intake_r1.sh
set -u
SRC="${SRC:-/home/jianzengliang/MyWork/TongYi-Lite/_probe/mobi_model_15b_r1}"
echo "== 验收目录: $SRC"
[ -d "$SRC" ] || { echo "FAIL: 目录不存在"; exit 1; }
BIG=$(find "$SRC" -maxdepth 1 -name "*.gguf" -printf "%s %f\n" 2>/dev/null | sort -rn | head -3)
echo "-- gguf 清单(前3大): $BIG"
[ -f "$SRC/experts-htp-tiled/manifest.json" ] && echo "PASS: experts-htp-tiled/manifest.json 在" || echo "FAIL: manifest.json 缺（对家引擎必拒载形态）"
NT=$(ls "$SRC/experts-htp-tiled"/layer_*.bin 2>/dev/null | wc -l); echo "tile 文件数: $NT（35B 档曾=40；15B 档以包内 manifest 为准，勿预判）"
DS=$(ls "$SRC"/*dspark*.gguf 2>/dev/null | head -1); echo "dspark: ${DS:-缺（无草稿腿可跑，官方 11.79 即无草稿档）}"
SHA=$(ls "$SRC"/SHA256SUMS* 2>/dev/null | head -1)
if [ -n "$SHA" ]; then (cd "$SRC" && sha256sum -c "$(basename "$SHA")" 2>&1 | grep -cv ': OK$' | xargs -I{} echo "sha 不匹配行数: {}"); else echo "WARN: 无 SHA256SUMS，到货完整性靠大小对账"; fi
python3 - "$SRC" <<'PY'
import sys,os,glob
c=glob.glob(sys.argv[1]+"/*.gguf")
big=max(c,key=os.path.getsize) if c else None
if big:
    with open(big,"rb") as f: d=f.read(400)
    import re
    m=re.search(rb"general\.architecture[^\x00-\x08]*([\x00-\xff]{1,20}?)\x08", d)
    print("主 gguf:", os.path.basename(big), "| 含 minicpm5 字样:", b"minicpm5" in d, "| 含 35B/A3B 字样:", b"35B" in d or b"A3B" in d, "（防再次拿错档）")
PY
du -sh "$SRC" 2>/dev/null | cut -f1 | xargs -I{} echo "包体积: {}"
