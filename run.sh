#!/usr/bin/env bash
set -euo pipefail
# Run from the experiment directory. A fresh server is launched for every run.
family=${1:?qwen or internvl}
variant=${2:?base or changed}
run=${3:?run number}
root=$(pwd)
out="${RESULTS_DIR:-results}/$family-$variant-$run"
mkdir -p "$out"
if [[ -f "$out/wall.json" ]]; then echo "Already completed: $out"; exit 0; fi
case "$family" in
  qwen) model=${QWEN_MODEL:-/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct}
        if [[ ! -d "$model" && -d inputs/qwen ]]; then model="$root/inputs/qwen"; fi
        processing='{"size":{"shortest_edge":3136,"longest_edge":1048576}}' ;;
  internvl) model=${INTERNVL_MODEL:-$root/inputs/internvl}
        processing='{"max_dynamic_patch":4}' ;;
  *) exit 2 ;;
esac
if [[ "$variant" = base ]]; then checkout=src; elif [[ "$variant" = changed ]]; then checkout=changed; else exit 2; fi
export PATH="$root/.venv/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$root/$checkout:$root"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_SERVER_DEV_MODE=1 OMP_NUM_THREADS=4
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=0 VLLM_BATCH_INVARIANT=0
extra=()
if [[ "$run" = invariant || "$run" = reload ]]; then
    export VLLM_BATCH_INVARIANT=1
    extra+=(--attention-backend TRITON_ATTN)
fi
if [[ "$run" = reload ]]; then export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1; fi
adapters="$root/inputs/adapters/$family"
modules=("A=$adapters/A" "B=$adapters/B" "V=$adapters/V")
if [[ "$run" = invariant || "$run" = reload ]]; then
    if [[ "$family" = qwen ]]; then modules+=("C=$adapters/C"); fi
    extra+=(--enable-prompt-tokens-details)
fi
if [[ "$run" = invariant ]]; then modules+=("U=$adapters/U"); fi
cmd=(.venv/bin/vllm serve "$model" --served-model-name base --host 127.0.0.1 --port 18769
    --dtype bfloat16 --enforce-eager --trust-remote-code --enable-lora --enable-tower-connector-lora
    --lora-modules "${modules[@]}" --max-loras 3 --max-cpu-loras "${#modules[@]}"
    --max-lora-rank 8 --max-num-seqs 16 --max-model-len 4096 --max-num-batched-tokens 8192
    --encoder-cache-size 32768 --limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-cache-gb 0
    --mm-processor-kwargs "$processing" --gpu-memory-utilization 0.85 --allowed-local-media-path "$root/inputs/pages"
    --worker-extension-cls probe.EncoderProbe --generation-config vllm --enable-prefix-caching "${extra[@]}")
printf '%q ' "${cmd[@]}" > "$out/server-command.txt"
setsid "${cmd[@]}" > "$out/server.log" 2>&1 &
pid=$!
cleanup() {
    kill -TERM -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
for i in $(seq 1 600); do
    if curl -fsS --max-time 2 http://127.0.0.1:18769/health >/dev/null 2>&1; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then tail -60 "$out/server.log"; exit 1; fi
    sleep 2
done
curl -fsS http://127.0.0.1:18769/health >/dev/null
args=()
if [[ "$run" = 1 || "$run" = 2 ]]; then args+=(--full); fi
if [[ "$run" = invariant || "$run" = reload ]]; then
    .venv/bin/python controls.py "$run" "$family" "$out" > "$out/client.log" 2>&1
else
    .venv/bin/python bench.py --out "$out" "${args[@]}" > "$out/client.log" 2>&1
fi
