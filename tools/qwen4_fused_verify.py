#!/usr/bin/env python3
"""Find the row layout of the fused tensors in Unsloth's Qwen4-35B-A3B GGUF.

Newer llama.cpp converters store some Qwen4Exp projections fused: attn_qkv_gate
(GDN in_proj_qkv + in_proj_z), ssm_beta_alpha (in_proj_b + in_proj_a) and
hc_{attn,ffn}_down_inject (input_mix_weight_down + block_inject_weight). The plugin
has to split them back into the HF tensors vLLM loads. This reads one layer's fused
tensors from the GGUF and the matching BF16 tensors from Qwen/Qwen4-35B-A3B, both by
HTTP range request (no full download), dequantizes the GGUF rows and matches every
GGUF row to its most similar HF row (cosine similarity). The printout shows, per
block of GGUF rows, which HF tensor and row range it came from.

  uvx --with torch --with numpy --with gguf python tools/qwen4_fused_verify.py [layer]
"""

import json
import struct
import sys
import urllib.request

import gguf
import numpy as np
import torch

GGUF_URL = (
    "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)
HF = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
P = "model.language_model.layers."


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req).read()


def read_gguf_index(url, head_bytes=64 << 20):
    buf = memoryview(get(url, 0, head_bytes - 1))
    pos = 0

    def rd(fmt):
        nonlocal pos
        size = struct.calcsize("<" + fmt)
        out = struct.unpack_from("<" + fmt, buf, pos)
        pos += size
        return out

    def rstr():
        nonlocal pos
        (n,) = rd("Q")
        s = bytes(buf[pos : pos + n]).decode("utf-8", "replace")
        pos += n
        return s

    sizes = {
        0: "B",
        1: "b",
        2: "H",
        3: "h",
        4: "I",
        5: "i",
        6: "f",
        7: "?",
        10: "Q",
        11: "q",
        12: "d",
    }

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            (at,) = rd("I")
            (n,) = rd("Q")
            return [rval(at) for _ in range(n)]
        return rd(sizes[t])[0]

    _, _, n_tensors, n_kv = rd("4sIQQ")
    meta = {}
    for _ in range(n_kv):
        k = rstr()
        (t,) = rd("I")
        meta[k] = rval(t)
    infos = {}
    for _ in range(n_tensors):
        name = rstr()
        (n_dims,) = rd("I")
        dims = list(rd("Q" * n_dims))
        (tt,) = rd("I")
        (off,) = rd("Q")
        infos[name] = (dims, tt, off)
    align = meta.get("general.alignment", 32)
    return meta, infos, (pos + align - 1) // align * align


META, INFOS, DATA0 = read_gguf_index(GGUF_URL)


def gguf_tensor(name):
    """Dequantized GGUF tensor as float32 [rows, cols] (HF orientation)."""
    dims, tt, off = INFOS[name]
    qtype = gguf.GGMLQuantizationType(tt)
    block, type_size = gguf.GGML_QUANT_SIZES[qtype]
    n = int(np.prod(dims))
    nbytes = n // block * type_size
    raw = np.frombuffer(
        get(GGUF_URL, DATA0 + off, DATA0 + off + nbytes - 1), dtype=np.uint8
    )
    rows = n // dims[0]
    values = gguf.quants.dequantize(raw.reshape(rows, -1), qtype)
    return torch.from_numpy(np.asarray(values, dtype=np.float32)).reshape(
        list(reversed(dims))
    ), qtype.name


_index = json.load(urllib.request.urlopen(HF + "model.safetensors.index.json"))[
    "weight_map"
]
_headers = {}


def hf_tensor(name):
    shard = _index[name]
    if shard not in _headers:
        (n,) = struct.unpack("<Q", get(HF + shard, 0, 7))
        _headers[shard] = (json.loads(get(HF + shard, 8, 7 + n)), 8 + n)
    header, base = _headers[shard]
    info = header[name]
    a, b = info["data_offsets"]
    dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[
        info["dtype"]
    ]
    return (
        torch.frombuffer(bytearray(get(HF + shard, base + a, base + b - 1)), dtype=dt)
        .float()
        .reshape(info["shape"])
    )


def match_rows(label, g, parts):
    """Print which HF tensor/row each run of GGUF rows matches best."""
    h = torch.cat([t for _, t in parts], dim=0)
    owner = []
    for pname, t in parts:
        owner += [(pname, r) for r in range(t.shape[0])]
    gn = torch.nn.functional.normalize(g.reshape(g.shape[0], -1), dim=1)
    hn = torch.nn.functional.normalize(h.reshape(h.shape[0], -1), dim=1)
    best_sim, best = [], []
    for i in range(0, gn.shape[0], 1024):
        s = gn[i : i + 1024] @ hn.T
        v, idx = s.max(dim=1)
        best_sim.append(v)
        best.append(idx)
    best_sim, best = torch.cat(best_sim), torch.cat(best)
    hf_shapes = [(n, tuple(t.shape)) for n, t in parts]
    print(f"\n{label}: GGUF {tuple(g.shape)} vs HF {hf_shapes}")
    lo, mid = best_sim.min(), best_sim.median()
    print(f"  cosine of best match: min {lo:.3f}, median {mid:.3f}")
    # summarize per block of GGUF rows: source tensor, first source row, consecutive?
    step = 128 if g.shape[0] >= 512 else max(1, g.shape[0] // 8)
    lines = []
    for g0 in range(0, g.shape[0], step):
        src = [owner[i] for i in best[g0 : g0 + step].tolist()]
        names = {n for n, _ in src}
        rows = [r for _, r in src]
        consecutive = all(b - a == 1 for a, b in zip(rows, rows[1:]))
        lines.append(
            f"  gguf rows {g0:6d}-{g0 + len(src) - 1:6d} <- {'/'.join(sorted(names))} "
            f"rows {rows[0]}..{rows[-1]}{'' if consecutive else ' (not consecutive)'}"
        )
    for line in lines[:48]:
        print(line)
    if len(lines) > 48:
        print(f"  ... {len(lines)} blocks")


if __name__ == "__main__":
    layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    b = f"blk.{layer}."
    lp = f"{P}{layer}."
    g, qt = gguf_tensor(b + "attn_qkv_gate.weight")
    match_rows(
        f"attn_qkv_gate ({qt})",
        g,
        [
            ("in_proj_qkv", hf_tensor(lp + "linear_attn.in_proj_qkv.weight")),
            ("in_proj_z", hf_tensor(lp + "linear_attn.in_proj_z.weight")),
        ],
    )
    g, qt = gguf_tensor(b + "ssm_beta_alpha.weight")
    match_rows(
        f"ssm_beta_alpha ({qt})",
        g,
        [
            ("in_proj_b", hf_tensor(lp + "linear_attn.in_proj_b.weight")),
            ("in_proj_a", hf_tensor(lp + "linear_attn.in_proj_a.weight")),
        ],
    )
    for kind in ("attn", "ffn"):
        hfk = "attn" if kind == "attn" else "mlp"
        g, qt = gguf_tensor(f"{b}hc_{kind}_down_inject.weight")
        match_rows(
            f"hc_{kind}_down_inject ({qt})",
            g,
            [
                (
                    "input_mix_weight_down",
                    hf_tensor(
                        f"{lp}{hfk}_hyper_connection.input_mix_weight_down.weight"
                    ),
                ),
                (
                    "block_inject_weight",
                    hf_tensor(f"{lp}{hfk}_hyper_connection.block_inject_weight.weight"),
                ),
            ],
        )
