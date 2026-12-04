# Handover: Qwen4-35B-A3B GGUFs on 2x RTX 3090 with tensor parallelism

Branch `handover/qwen4-tp-ampere` of JWackerbauer/vllm-gguf-plugin, written 2026-12-04
for whoever picks this up (a person or a coding agent starting cold).

**Goal:** serve Unsloth's Qwen4-35B-A3B GGUF (UD-Q4_K_XL) with vLLM and this plugin on
two RTX 3090s (sm_86, 24 GB each, NVLink) with `--tensor-parallel-size 2`.

**Status:** the model runs in production on one RTX 5090 (sm_120) with this branch:
correct output, MTP speculative decoding, vision, 262k context. **Nothing in the
Qwen4 path has run with tensor parallelism or on Ampere yet.** This document lists
what is known to work, what is expected to break and where, and how to test.

## 1. What is verified (RTX 5090, TP=1, 2026-12-04)

| Item | Result |
| --- | --- |
| Base | stock `vllm/vllm-openai:v0.32.0` + this plugin (no vLLM patches) |
| Weights | Unsloth `UD-Q4_K_XL` (shard 1 24.7 GB trunk + MTP head, shard 2 11.5 GB n-gram table) |
| Loaded | 24.02 GiB on the GPU (24.87 with the vision tower) |
| Answers | arithmetic correct, coherent code, tool call `get_weather({"city": "Vienna", "unit": "c"})`, image described correctly |
| Decode (1500-token answers, temperature 1.0) | code 256, explanation 258, prose 217 tok/s |
| MTP | 3 draft tokens, 0.9-1.2 accepted per step |
| Prefill (109k-token prompt) | 5,300-5,500 tok/s |
| KV cache | fp8, 280,348 tokens at `--gpu-memory-utilization 0.96` with vision |

The working single-GPU setup is `examples/qwen4-35b-a3b/reference-rtx5090.compose.yaml`
(a docker compose service from our deployment; paths are ours).

## 2. Background you need

- **Qwen4 is vLLM's Qwen4Exp.** Qwen4's checkpoint says `qwen4_moe`, which vLLM `main`
  does not have. It is the same architecture as vLLM's native Qwen4Exp
  (Qwen3.8-Flash-Next): Gated DeltaNet + QSA sparse attention every 4th layer,
  hyper-connections, MoE (256 experts, 8 routed + 1 shared), a per-layer n-gram
  (PLE) embedding table on layer 1, a 1-layer MTP head. The GGUF architecture is
  `qwen4exp`. vLLM loads it through an HF config that is Qwen4's own with the model
  types renamed (`examples/qwen4-35b-a3b/make_hf_configs.py` builds it; its output
  has the same content as our working config).
- **Fused tensors.** Unsloth's converter stores three projections fused. The plugin
  splits them before vLLM sees them (`_split_fused` in
  `vllm_gguf_plugin/weights_adapter/qwen4_exp.py`): `attn_qkv_gate = [attn_qkv;
  attn_gate]`, `ssm_beta_alpha = [ssm_beta; ssm_alpha]`, `hc_*_down_inject = [down
  (256 rows); inject (4 rows)]`. Layouts were checked row by row against the BF16
  checkpoint with `tools/qwen4_fused_verify.py` (HTTP range reads, no full download).
- **MTP head inside the model file.** GGUF block 40 is the MTP head. The trunk adapter
  skips it; the drafter (`Qwen4ExpMtpGGUFAdapter`) reads it from the same file:
  `"gguf_draft_weights": <shard 1 path>` in `--speculative-config`.
- **The n-gram table** (`per_layer_token_embd.weight`, 160M rows x 128 values, IQ4_NL,
  10.7 GiB) never goes through the weight iterator. `quantization/qwen4exp_ple.py`
  copies the raw GGUF rows into vLLM's pinned host table (UVA lookups from the GPU)
  and dequantizes looked-up rows on the GPU. `VLLM_GGUF_PLE_STORAGE=file` (memory-
  mapped, CPU gather) exists but halves decode speed and refuses TP; don't use it.
- **Tokenizer** is identical to Qwen3.5/3.8 (248,044 tokens, same ids).
- **Thinking** is per request: `chat_template_kwargs: {"reasoning_effort": ...}` with
  `xhigh`, `high` (default), `low`, `off`. Parsers: `qwen3_xml` (tools), `qwen3`
  (reasoning).

## 3. What is in this branch

| Commit / file | What |
| --- | --- |
| `5e52206` | fused-tensor split, MTP block handling, file-backed PLE option |
| `6a86a7d` | vision tower from an mmproj (same tensors as Qwen3.5's) |
| `examples/qwen4-35b-a3b/Dockerfile.ampere` | vLLM 0.32 + this branch, extension compiled for sm_86 |
| `examples/qwen4-35b-a3b/make_hf_configs.py` | builds `hf-text/` and `hf-vl/` from Qwen/Qwen4-35B-A3B |
| `examples/qwen4-35b-a3b/serve-tp2-ampere.sh` | **untested** TP=2 starting point |
| `examples/qwen4-35b-a3b/reference-rtx5090.compose.yaml` | the working TP=1 setup |
| `tools/qwen4_fused_verify.py` | layout check of the fused tensors against the HF checkpoint |

The branch is based on our `feat/qwen4exp-gguf` (upstream main + our open PRs +
Qwen3.8-Flash-Next support, incl. pipeline-parallel patches for mixed GPUs and
LMCache fixes).

## 4. Work, in order

### 4.1 Build for sm_86

Our images compile the plugin's CUDA extension for `8.9;12.0` only.
`Dockerfile.ampere` builds it for `8.6` from this branch:

```bash
docker build -f examples/qwen4-35b-a3b/Dockerfile.ampere \
  -t local/vllm-gguf:v0.32.0-qwen4-ampere examples/qwen4-35b-a3b
```

The GGUF kernels come from llama.cpp and support Ampere. Done when
`import vllm_gguf_plugin._C_gguf` succeeds (the Dockerfile checks it).

### 4.2 Download

```bash
M=~/models/Qwen4-35B-A3B
uvx --from huggingface_hub hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  mmproj-F16.gguf --local-dir $M
uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B config.json \
  generation_config.json tokenizer-compat/tokenizer.json \
  tokenizer-compat/tokenizer_config.json tokenizer-compat/chat_template.jinja \
  --local-dir $M/hf
python3 examples/qwen4-35b-a3b/make_hf_configs.py $M/hf $M/configs
```

Pitfall: `hf download --include A B` takes only `A` and treats `B` as a file name.
Pass file names directly, as above. Check sizes afterwards (24,719,106,144 and
11,520,258,240 bytes).

### 4.3 First boot: TP=2, text only, no MTP

Start with the least: `HF=$M/configs/hf-text`, drop `--model-loader-extra-config`,
`--limit-mm-per-prompt` and `--speculative-config` from `serve-tp2-ampere.sh`.
Expected memory: about 12.5 GiB of weights per GPU plus BF16 KV (about 20 KiB per
token in total, split across both GPUs).

**Expected failure: the n-gram table under TP** (fix in 4.4). Other places that are
TP-aware already but never ran for this model:

- quantized weight sharding (`quantization/params.py`): column-parallel layers split
  rows, row-parallel layers split packed input bytes, so each rank's input slice must
  be a whole number of quant blocks (256 values). Qwen4 at TP=2 qualifies everywhere:
  attention/GDN output projections 4096 -> 2048, expert and shared-expert down
  projections 512 -> 256.
- GDN value heads are stored tiled in GGUFs; `quantization/layout.py` `shard_weight`
  handles row-parallel `out_proj`, and the column-parallel v/z rows are reordered to
  vLLM's order before loading (`_restore_gdn_weight` in `weights_adapter/qwen3_5.py`).
- MoE experts: per-rank intermediate split in `params.py` (`_materialize_gguf_moe_param`).
- The 2 KV heads become 1 per GPU; GDN 16 key / 32 value heads split evenly.

### 4.4 Fix: shard the n-gram table

`quantization/qwen4exp_ple.py`, `GGUFPLEEmbeddingMethod.create_weights`: `rows =
sum(output_partition_sizes)` is this rank's partition under TP, and `if rows <
src.rows: raise` rejects it. vLLM's pinned table (`Qwen4ExpPLEPinnedHostEmbedding` in
`vllm/models/qwen4_exp/common/ngram_embedding.py`) shards the vocabulary across ranks:
its lookup kernel subtracts `shard_indices.org_vocab_start_index`, zeroes rows outside
`[start, end)`, and `_reduce_etp_embeddings` all-reduces the raw rows (each row has one
owner, so a byte-wise sum of uint8 works; verify).

Change it to: allocate this rank's rows only (check against
`end - start` instead of `src.rows`), and in `process_weights_after_loading` copy GGUF
rows `[start, min(end, src.rows))` (byte offset `start * row_bytes` from `src.offset`)
into the local table, zeroing the rest. Check whether `layer.shard_indices` is already
set when `create_weights` runs; if not, read it in `process_weights_after_loading`
only. Each rank then pins about 5.4 GiB instead of 10.7.

### 4.5 Correctness

With TP=1 not fitting on a 24 GB card, compare against known answers (from the 5090,
temperature 0 recommended for comparison):

- "A train leaves at 14:35 and arrives at 17:10 the same day. How many minutes is the
  trip?" -> 155.
- "Write a Python function is_prime(n) that is efficient for n up to 10**12" ->
  deterministic Miller-Rabin or 6k±1 trial division, runs and is correct.
- tool call with a `get_weather(city, unit)` tool for "weather in Vienna in celsius"
  -> `finish_reason: tool_calls`, `{"city": "Vienna", "unit": "c"}`.
- a long prompt (50k+ tokens) with a question about its first paragraph.

Garbled or repetitive output usually means a sharding error in one tensor family; the
GDN tiling and the row-parallel byte split are the first suspects.

### 4.6 Then, one at a time

1. **MTP:** add `--speculative-config` back. Expect about 1 accepted token per step at
   temperature 1.0 (as on the 5090); much lower means the drafter's weights shard wrong.
2. **Vision:** `HF=$M/configs/hf-vl` and the mmproj flags. Test with an image of known
   content.
3. **Draft vocabulary (optional, small speed gain):** `VLLM_GGUF_DRAFT_VOCAB` makes the
   drafter's LM head a 64k-token subset (`draft_vocab.py`, `PrunedLMHead`), which
   indexes the head by global token ids and sets `tp_size = 1`. Under TP the LM head is
   vocabulary-sharded, so this needs the rank's rows only or an unsharded drafter head.
   Leave it off until everything else works.
4. **Performance:** check `nvidia-smi topo -m` shows `NV#` between the GPUs and that
   vLLM's custom all-reduce is used (startup log); without it TP over PCIe hurts decode.
   Compare decode/prefill with section 1.

## 5. Ampere specifics

- **No FP8.** vLLM's FP8 KV cache paths need sm_89+ (vLLM's code notes Triton cannot
  lower FP8 E4M3 before SM89). Use `--kv-cache-dtype auto` (BF16). The QSA indexer
  cache already defaults to BF16 for Qwen4Exp (`indexer_qsa.py`,
  `resolve_indexer_kv_dtype("bf16")`); don't set it to fp8.
- Hyper-connections have a fast path for sm_90+ and a fallback otherwise
  (`nvidia/hyperconnection.py`); expected to work, untested on sm_86.

## 6. Pitfalls we already hit

- `--gpu-memory-utilization`: on one 5090, 0.95 left 3.36 GiB KV, short of the 3.44
  that 262k needs with vision; 0.96 worked. Errors name the maximum context that fits.
- The file-backed n-gram table needs piecewise CUDA graphs and costs half the decode
  speed. Keep the default (`pinned`).
- vLLM picks the attention block size itself (2144 tokens here, from the GDN state
  size); LMCache's chunk size would have to be a multiple of it.
- Text-only and multimodal configs are not interchangeable: an mmproj requires the
  `hf-vl` config and vice versa (the adapter raises otherwise).

## 7. Out of scope here

LMCache (works with this plugin on our setup but not yet set up for Qwen4), other
quants (anything from the same Unsloth repo should load; shard 2 is the same n-gram
table in every quant), upstreaming. Questions: Jan (repository owner).
