#!/usr/bin/env bash
# Start a FARM service in a separate vLLM environment.
set -euo pipefail
case "${1:-}" in
    parser)
        model=Qwen/Qwen3.5-9B
        alias=qwen3.5-9b
        port=8000
        fraction=0.55
        extra=(--max-model-len 3084 --enable-chunked-prefill --reasoning-parser qwen3)
        ;;
    embedder)
        model=Qwen/Qwen3-Embedding-0.6B
        alias=qwen3-emb-0.6b
        port=8002
        fraction=0.08
        extra=(--runner pooling --max-model-len 512)
        ;;
    *) echo "Usage: scripts/local/farm_serve.sh parser|embedder" >&2; exit 2 ;;
esac
exec vllm serve "$model" --host "${HOST:-127.0.0.1}" --port "${PORT:-$port}" \
    --served-model-name "$alias" --gpu-memory-utilization "${GPU_FRACTION:-$fraction}" \
    --dtype half --max-num-seqs 5 --max-num-batched-tokens 2048 \
    --disable-log-stats --enforce-eager "${extra[@]}"
