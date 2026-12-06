#!/usr/bin/env bash
# Prerequisites: Linux x86_64, NVIDIA driver for CUDA 13.2, CUDA toolkit,
# g++, git, curl, Python 3.12 and uv. Run in the unpacked experiment directory.
set -euo pipefail
root=$(pwd)
base=c13fd3a3d4016292d189b35f1640b03a78ff7161
binary=19d5513c311412275c2e054e2ed4221a8f93c1a1
wheel='vllm-0.35.0rc1.dev346+g19d5513c3-cp38-abi3-manylinux_2_28_x86_64.whl'
if [[ ! -d src/.git ]]; then
    git init -q src
    git -C src remote add origin https://github.com/vllm-project/vllm.git
fi
git -C src fetch --no-tags --depth=1 origin "$base" "$binary"
git -C src checkout --detach "$base"
git -C src diff --exit-code
git -C src diff --exit-code "$binary" "$base" -- csrc rust CMakeLists.txt cmake requirements/cuda.txt
uv venv --python 3.12 .venv
curl -fLsS --retry 3 "https://wheels.vllm.ai/$binary/${wheel/+/%2B}" -o "$wheel"
echo "bed13764bdda4eb9bb4751c9d35c9f99d872936582c685453c4d6186c8dbd137  $wheel" | sha256sum -c -
constraints=()
if [[ -f results/packages.txt ]]; then
    sed '/^vllm[ @=]/d' results/packages.txt > .benchmark-constraints.txt
    constraints=(-c .benchmark-constraints.txt)
fi
uv pip install --python .venv/bin/python --torch-backend=cu132 "${constraints[@]}" "./$wheel" pyarrow
# Keep checkout Python sources. Supply generated files and native libraries from the wheel.
site=$(.venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
cp -rn "$site/vllm/." src/vllm/
mkdir -p changed
cp -a src/vllm changed/
(cd changed && git apply --include='vllm/*' "$root/implementation.patch")
mkdir -p inputs
if [[ -f test-inputs.tar ]]; then
    tar -xf test-inputs.tar
else
    if [[ ! -s inputs/pages.parquet ]]; then
        curl -fLsS --retry 3 'https://huggingface.co/datasets/lmms-lab-encoder/MP-DocVQA/resolve/e776eeade5a631d9ae18230ed3ab6213cd063dac/data/test-00000-of-00023.parquet' -o inputs/pages.parquet
    fi
    echo '01b28aa1973a911122e7263a9343d8ce701c7a68d2522e3a34bbf67fb2d08e72  inputs/pages.parquet' | sha256sum -c -
    .venv/bin/python prepare.py
fi
if [[ -z "${QWEN_MODEL:-}" && ! -d /model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct ]]; then
    .venv/bin/hf download Qwen/Qwen2.5-VL-3B-Instruct --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --local-dir inputs/qwen
fi
if [[ -z "${INTERNVL_MODEL:-}" && ! -s inputs/internvl/model.safetensors ]]; then
    .venv/bin/hf download OpenGVLab/InternVL3-2B --revision 899155015275a9b7338c7f4677e19c784e0e5a21 --local-dir inputs/internvl
fi
