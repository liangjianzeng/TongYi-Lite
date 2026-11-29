#!/usr/bin/env python3
# merge_standard_experts.py — trunk GGUF + manifest 形态专家 bins → 标准全量 GGUF。
# 动机（2026-11-29 WP-A）：-les 拆分包的 trunk 没有 ffn_{gate,up,down}_exps 标准张量，
# 上游 llama-imatrix 加载直接失败（check_tensor_dims: tensor 'blk.0.ffn_down_exps.weight'
# not found）。把 experts/layer_NNN.bin 按 manifest 槽布局（expert-major：槽内
# gate@+0 / up@+bpe / down@+2bpe）聚合成标准 [ne0,ne1,E] 三维张量写回 GGUF，
# 得到可被上游工具链（imatrix/ppl/quantize）直接消费的全量件——P2/PPL 探针复用。
#
# 布局正确性依据：标准 ggml 三维张量 [ne0,ne1,ne2] 的连续存储 = ne2 为主序、
# 每专家平面 = ne1 行 × rowb 字节 = manifest 的 bytes_per_expert；按 e_i 升序拼接
# 槽内同 family 切片即得。requant_experts.cpp 的反量化路径同一布局假设（11-04 起
# 多轮 NMSE 验证）。
#
# 用法: PYTHONPATH=<llama.cpp>/gguf-py python3 merge_standard_experts.py <trunk.gguf> <experts_dir> <out.gguf>
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[2]
_gguf_py = _repo_root / 'third_party' / 'llama.cpp' / 'gguf-py'
if "NO_LOCAL_GGUF" not in os.environ and _gguf_py.exists():
    sys.path.insert(0, str(_gguf_py))
import numpy as np
import gguf


def main() -> None:
    trunk_path, experts_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    manifest = json.load(open(Path(experts_dir) / 'manifest.json'))
    assert manifest.get('schema_version') == 1, 'unsupported manifest schema'

    # family -> (rows/层聚拢函数) 按 manifest entries 组织
    entries = manifest['entries']
    fam_rank = {'ffn_gate_exps': 0, 'ffn_up_exps': 1, 'ffn_down_exps': 2}
    qt_map = {
        'Q3_K': gguf.GGMLQuantizationType.Q3_K,
        'Q2_K': gguf.GGMLQuantizationType.Q2_K,
        'Q4_K': gguf.GGMLQuantizationType.Q4_K,
        'Q6_K': gguf.GGMLQuantizationType.Q6_K,
        'Q8_0': gguf.GGMLQuantizationType.Q8_0,
        'Q4_0': gguf.GGMLQuantizationType.Q4_0,
    }

    reader = gguf.GGUFReader(trunk_path)
    arch_field = reader.fields.get(gguf.Keys.General.ARCHITECTURE)
    arch_val = arch_field.contents() if arch_field else 'qwen35moe'
    arch = arch_val.decode('utf-8', 'replace') if isinstance(arch_val, (bytes, bytearray)) else str(arch_val)
    writer = gguf.GGUFWriter(out_path, arch=arch)

    # ---- kv 拷贝（跳过 general.architecture：writer 构造时已写）----
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if val is not None:
            writer.add_key_value(field.name, val, val_type, sub_type=sub_type)
    writer.add_key_value('general.description',
                         'trunk from -les split package + routed experts merged back from manifest bins (WP-A 2026-11-29)',
                         gguf.GGUFValueType.STRING)

    # ---- tensor_info 全量先注册（trunk + 三 family × 40 层）----
    for tensor in reader.tensors:
        writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                               tensor.n_bytes, tensor.tensor_type)
    added = set()
    total_expert_bytes = 0
    from gguf.constants import GGML_QUANT_SIZES
    for e in entries:
        if e['tensor_name'] in added:
            continue
        ne0, ne1, ne2 = e['shape']
        nbytes = e['bytes_per_expert'] * ne2
        # gguf-py writer 的 raw_dtype 路径吃「字节形状」：numpy C 序（ne0 在末位）
        # 且末维换算成每行字节数（quants.quant_shape_from_byte_shape 同式）
        block_size, type_size = GGML_QUANT_SIZES[qt_map[e['quant_type']]]
        assert ne0 % block_size == 0, f'{e["tensor_name"]}: ne0 {ne0} not multiple of {block_size}'
        row_bytes = ne0 // block_size * type_size
        assert row_bytes * ne1 * ne2 == nbytes, f'{e["tensor_name"]}: row_bytes*math != manifest bytes'
        writer.add_tensor_info(e['tensor_name'], (ne2, ne1, row_bytes), np.dtype('uint8'),
                               nbytes, qt_map[e['quant_type']])
        added.add(e['tensor_name'])
        total_expert_bytes += nbytes
    print(f'tensors: trunk {len(reader.tensors)} + experts {len(added)} ({total_expert_bytes/2**30:.2f} GiB)')

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # ---- 数据流：trunk 原样 → 专家逐 family 聚拢 ----
    endianess = reader.endianess
    for tensor in reader.tensors:
        writer.write_tensor_data(tensor.data, tensor_endianess=endianess)

    by_layer = {}
    for e in entries:
        by_layer.setdefault(e['layer'], []).append(e)
    import mmap
    for layer in sorted(by_layer):
        fpath = Path(experts_dir) / by_layer[layer][0]['repacked_file']
        with open(fpath, 'rb') as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            for e in sorted(by_layer[layer], key=lambda x: fam_rank[x['tensor_family']]):
                ne0, ne1, ne2 = e['shape']
                bpe, stride = e['bytes_per_expert'], e['expert_stride']
                off = e['repacked_offset']
                buf = bytearray(bpe * ne2)
                for i in range(ne2):
                    s = stride * i + off
                    buf[i * bpe:(i + 1) * bpe] = mm[s:s + bpe]
                writer.write_tensor_data(np.frombuffer(bytes(buf), dtype=np.uint8),
                                         tensor_endianess=endianess)
            mm.close()
        print(f'  layer {layer} written', flush=True)

    writer.close()
    print(f'done: {out_path}')


if __name__ == '__main__':
    main()
