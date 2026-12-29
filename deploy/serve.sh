#!/usr/bin/env bash
# =============================================================================
# serve.sh: start the vLLM server with a NAMED settings profile
# =============================================================================
#
# Usage (Terminal 1, from anywhere):
#     ./deploy/serve.sh default
#     ./deploy/serve.sh mnbt2048
#
# Every profile uses the same base settings:
#     model                      Qwen/Qwen2.5-0.5B-Instruct (local files only)
#     --gpu-memory-utilization   0.8   (use up to 80% of GPU memory)
#     --max-model-len            4096  (longest conversation allowed)
#     --port                     8000
#     --enable-auto-tool-choice --tool-call-parser hermes
#                                (tool calling, E11: lets the model call tools; "hermes"
#                                 is the format Qwen2.5 writes tool calls in. Has no effect
#                                 on requests that don't send tools.)
#
# and adds ONE change on top (one change per experiment):
#
#   profile    extra flag                      what it changes                         used by
#   ---------  ------------------------------  --------------------------------------  ---------
#   default    (none)                          vLLM defaults: 2048-token step budget,   E0, E1, E2, E3
#                                              256 max users, prefix cache on,
#                                              CUDA graphs on, 64-token blocks
#   mnbt2048   --max-num-batched-tokens 2048   smaller per-step token budget            E1
#   seqs64     --max-num-seqs 64               at most 64 users per step; rest queue    E3, E3b
#   seqs32     --max-num-seqs 32               at most 32 users per step                E3b
#   seqs48     --max-num-seqs 48               at most 48 users per step                E3b
#   seqs96     --max-num-seqs 96               at most 96 users per step                E3b
#   tuned      --max-num-seqs 64               THE CHOSEN SETTINGS SO FAR (from E3/E3b)  baseline for E4+
#                                              new experiments add ONE flag on top of this
#
#   model profiles (E8, quantization): a DIFFERENT MODEL, with the tuned cap of 64
#   q3b_awq    Qwen/Qwen2.5-3B-Instruct-AWQ    3B model, 4-bit AWQ (~2.7 GB download)   E8
#   q7b_awq    Qwen/Qwen2.5-7B-Instruct-AWQ    7B model, 4-bit AWQ (~5.6 GB download)   E8
#   (download first:  .vllm/bin/hf download <model>)
#
#   speculative decoding profiles (E9): a 4-bit model, cap 64, plus ONE way of guessing ahead
#   q7b_ngram  7B + n-gram guesses (copied from earlier text), 4 per step         E9
#   q3b_draft  3B + Qwen2.5-0.5B as draft model, 4 guesses per step               E9
#              (a 0.5B draft can't serve the 7B: its vocabulary table is 151,936 entries,
#               the 7B's is 152,064, and vLLM requires them to be identical)
#
#   CUDA graphs off (E12): same as a chosen profile, plus --enforce-eager
#   tuned_eager  tuned (0.5B, cap 64) with CUDA graphs and compilation OFF          E12
#   q7b_eager    q7b_awq (7B, cap 64) with CUDA graphs and compilation OFF          E12
#
#   multi-LoRA (E13): tuned 0.5B + 3 LoRA adapters trained by train/train_lora.py
#   lora       tuned + --enable-lora, adapters "pirate", "formal", "kid" (rank 16),
#              up to 4 different adapters in one batch                          E13
#              a request picks an adapter by putting its name in "model"
#
#   KV cache precision (E14): the 7B 4-bit model with the KV cache stored in 8 bits
#   q7b_kvfp8  q7b_awq + --kv-cache-dtype fp8 (K and V in 1 byte instead of 2)     E14
#              uses the Triton attention kernel: vLLM's automatic choice for fp8 KV on
#              this GPU (FlashInfer) needs nvcc to compile at startup, which isn't installed
#   q7b_triton q7b_awq with the same Triton kernel but 16-bit KV (fair control)     E14
#   q7b_kvint8 q7b_awq + KV cache in 8-bit INTEGERS (one scale per token and head),
#              Triton kernel. Works on the RTX 3060; fp8 does not (both kernels refuse
#              or need extra tools: fp8 math needs an RTX 40-series GPU or newer)   E14
#
#   eager      --enforce-eager                 CUDA graphs OFF (on top of default)      (planned)
#   nocache    --no-enable-prefix-caching      prefix caching OFF                       (planned)
#   block16    --block-size 16                 16-token KV blocks instead of 64         (planned)
#
# The profile name is written to bench/.server_profile so that every benchmark
# records which server settings it was measured against.
# =============================================================================
set -e
cd "$(dirname "$0")/.."                     # always run from the project folder

PROFILE=${1:-default}
MODEL="Qwen/Qwen2.5-0.5B-Instruct"          # model profiles below replace this
BASE="--gpu-memory-utilization 0.8 --max-model-len 4096 --port 8000 --enable-auto-tool-choice --tool-call-parser hermes"

case "$PROFILE" in
  default)  EXTRA="" ;;
  mnbt2048) EXTRA="--max-num-batched-tokens 2048" ;;
  seqs64)   EXTRA="--max-num-seqs 64" ;;
  seqs32)   EXTRA="--max-num-seqs 32" ;;
  seqs48)   EXTRA="--max-num-seqs 48" ;;
  seqs96)   EXTRA="--max-num-seqs 96" ;;
  tuned)    EXTRA="--max-num-seqs 64" ;;
  tuned_eager) EXTRA="--max-num-seqs 64 --enforce-eager" ;;
  lora)     EXTRA="--max-num-seqs 64 --enable-lora --max-loras 4 --max-lora-rank 16 --lora-modules pirate=adapters/pirate formal=adapters/formal kid=adapters/kid" ;;
  q7b_kvfp8) MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"; EXTRA="--max-num-seqs 64 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN" ;;
  q7b_kvint8) MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"; EXTRA="--max-num-seqs 64 --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN" ;;
  q7b_triton) MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"; EXTRA="--max-num-seqs 64 --attention-backend TRITON_ATTN" ;;
  q7b_eager) MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"; EXTRA="--max-num-seqs 64 --enforce-eager" ;;
  q3b_awq)  MODEL="Qwen/Qwen2.5-3B-Instruct-AWQ"; EXTRA="--max-num-seqs 64" ;;
  q7b_awq)  MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"; EXTRA="--max-num-seqs 64" ;;
  q7b_ngram) MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
            EXTRA='--max-num-seqs 64 --speculative-config {"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}' ;;
  q3b_draft) MODEL="Qwen/Qwen2.5-3B-Instruct-AWQ"
            EXTRA='--max-num-seqs 64 --speculative-config {"method":"draft_model","model":"Qwen/Qwen2.5-0.5B-Instruct","num_speculative_tokens":4}' ;;
  eager)    EXTRA="--enforce-eager" ;;
  nocache)  EXTRA="--no-enable-prefix-caching" ;;
  block16)  EXTRA="--block-size 16" ;;
  *) echo "unknown profile: $PROFILE (see the table at the top of this file)"; exit 1 ;;
esac

mkdir -p bench
echo "$PROFILE" > bench/.server_profile
echo "$MODEL"   > bench/.server_model
# keep a copy of everything the server prints, so startup numbers can be read later
mkdir -p bench/logs
exec > >(tee "bench/logs/server_${PROFILE}.log") 2>&1
echo "starting vLLM, profile '$PROFILE', model $MODEL: $BASE $EXTRA"
HF_HUB_OFFLINE=1 exec .vllm/bin/vllm serve "$MODEL" $BASE $EXTRA
