#!/usr/bin/env bash
# Qwen4-35B-A3B (Unsloth UD-Q4_K_XL) on 2x RTX 3090 with tensor parallelism.
# UNTESTED: the starting point for docs/handover/qwen4-tp-ampere.md, not a working
# recipe. The single-GPU recipe that does work (RTX 5090) is
# reference-rtx5090.compose.yaml; the differences are commented below.
#   MODELS=~/models/Qwen4-35B-A3B HF=./out/hf-vl ./serve-tp2-ampere.sh
set -euo pipefail
: "${MODELS:?directory with UD-Q4_K_XL/ and mmproj-F16.gguf}"
: "${HF:?hf-vl directory from make_hf_configs.py}"
GGUF=/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf

# - --tensor-parallel-size 2 (the reference runs on one GPU)
# - --kv-cache-dtype auto (BF16): Ampere has no FP8; vLLM's FP8 cache paths need
#   sm_89+. The QSA indexer cache defaults to BF16 already.
# - no VLLM_GGUF_DRAFT_VOCAB: the draft-vocabulary subset (PrunedLMHead) assumes an
#   unsharded LM head; see the handover before enabling it under TP.
# - MTP (3 tokens) is the reference setting; untested under TP.
docker run --rm --gpus all --ipc=host -p 8000:8000 \
  -v "$MODELS":/models:ro \
  -v "$HF":/hf-config:ro \
  -v "$HOME/.cache/vllm":/root/.cache/vllm \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 \
  -e VLLM_GGUF_MOE_DEQUANT_MIN_TOKENS=256 \
  local/vllm-gguf:v0.32.0-qwen4-ampere \
  "$GGUF" \
  --hf-config-path /hf-config \
  --tokenizer /hf-config \
  --chat-template /hf-config/chat_template.jinja \
  --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 2 \
  --model-loader-extra-config '{"mm_proj": "/models/mmproj-F16.gguf"}' \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype auto \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": 3, \"gguf_draft_weights\": \"$GGUF\"}" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --engram-config '{"cpu_offload": true, "dp_shared_memory": false}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --override-generation-config '{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}' \
  --host 0.0.0.0 \
  --port 8000
