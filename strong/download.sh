#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p raw
cd raw
url=https://huggingface.co/genbio-ai/GB.RNA-1.6B-bpRNA_secondary_structure_prediction/resolve/f46e725db6a4ac44fd8b33cc82b0cff1d06fe39b
if [[ ! -s model.ckpt ]]; then
 curl -fLsS --retry 4 -C - "$url/model.ckpt" -o model.part
 echo '505203895b3c2bfe8d8c6c7df438e501176ae600a62bec8709fb268cc00e8b48  model.part' |sha256sum -c
 mv model.part model.ckpt
fi
base=https://huggingface.co/genbio-ai/GB.RNA-1.6B/resolve/cea90e53284c2a8b77c66528303d04a784b9c67b
for i in 1 2; do
 f=pytorch_model-0000$i-of-00002.safetensors
 if [[ ! -s $f ]];then
 curl -fLsS --retry 4 -C - "$base/$f" -o "$f.part"
 mv "$f.part" "$f"
 fi
done
sha256sum -c <<'SUM'
bc1b809d40e39d378dae16747b47628ce993f36a0bb83c5ef285c6e3c9b508cd  pytorch_model-00001-of-00002.safetensors
f62d1a1a5f681f3fd5e68b8b97b2768651e327c6de3b09c475c8825063dc0962  pytorch_model-00002-of-00002.safetensors
SUM
