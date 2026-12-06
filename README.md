# Vision encoder reuse across language-only LoRA adapters

Benchmark records for [vLLM RFC #72069](https://github.com/vllm-project/vllm/issues/72069). The baseline is `c13fd3a3d4016292d189b35f1640b03a78ff7161`. The measured implementation is `64177f1c6f9439e077fc94f67a142d1c3b4cd3cd`. The signed PR commit `a3e5ecc7d4f028f44d09320ae59974ac23b4653f` has the same source tree.

## Recompute the published numbers on CPU

```bash
python summarize.py results > single-recomputed.json
python four-gpu/analyze.py four-gpu/measured > four-recomputed.json
python - <<'PY'
import json
from pathlib import Path
for actual, reference in [
    ("single-recomputed.json", "results/summary.json"),
    ("four-recomputed.json", "four-gpu/evidence/summary-stopped.json"),
]:
    assert json.loads(Path(actual).read_bytes()) == json.loads(Path(reference).read_bytes())
print("Both summaries match.")
PY
```

The single-GPU records include client timings, server commands, serialized encoder counts and control results. The four-GPU records include per-rank counts, DP routing, per-request timings and per-second GPU samples. Actual server commands are in each measured run directory.

## Repeat the single-GPU comparison on Hopper

Use a fresh Linux x86-64 environment with one available GPU, a CUDA 13.2-compatible driver, CUDA 13.2 toolkit, Python 3.12, uv, g++, curl and git. The measured RTX 4090 had 48 GB. Set `QWEN_MODEL` or `INTERNVL_MODEL` if the pinned weights are already on disk. Use a clean directory outside a Git working tree so the setup script applies the patch to the intended source copy.

```bash
git clone --single-branch --branch bench/72069-rtx4090 --depth 1 https://github.com/a-yeyang/vllm.git benchmark-records
run_dir=$(mktemp -d)
git -C benchmark-records archive HEAD | tar -x -C "$run_dir"
cd "$run_dir"
bash setup.sh
bash reproduce.sh replay
```

`setup.sh` pins the wheel and source, verifies the dataset shard checksum, and generates nonzero rank-8 synthetic adapters. Both implementations use the same binary extensions. The public dataset is fetched from its pinned revision. The [page manifest](checks/pages-manifest.json) identifies the measured inputs by hash.

For each model, four independent service starts run in baseline / changed / changed / baseline order. Each timed run sends 192 requests, two language adapters per page, at concurrency 16 with 32 generated tokens per request. Decoder cache salts are unique per request. The serial control counts encoder forwards on 24 repeated and 24 fresh pages. Tensor and output equality use a separate batch-invariant run. The first baseline/changed pair for one model can be run with `RESULTS_DIR=quick bash run.sh qwen base 1` followed by `RESULTS_DIR=quick bash run.sh qwen changed 2`.

The four-GPU measurements cover Qwen at DP1/TP4, DP2/TP2 and DP4/TP1, and InternVL at DP2/TP2. Each configuration has one independent correctness launch and one performance launch per version. Each performance launch measures both repeated and fresh workloads. Runtime adapter reload was exercised on a single GPU. The four-GPU runs used the Triton attention backend and disabled custom all-reduce.
