#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs/raw
cd runs/raw
base=https://huggingface.co/genbio-ai
fetch() {
  if [[ ! -s "$2" ]]; then
    curl -fsSL --retry 4 -C - "$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
fetch https://huggingface.co/datasets/genbio-ai/rna-secondary-structure-prediction/resolve/4aaf6b325b2132cf73efd2ae0bff499113d18be4/rna_ss_data.zip rna_ss_data.zip
fetch https://raw.githubusercontent.com/genbio-ai/ModelGenerator/bda6f2da297ba886e3662b49eea9928feacbfd98/modelgenerator/huggingface_models/rnabert/vocab.txt vocab.txt
fetch "$base/GB.RNA-1.6B-bpRNA_secondary_structure_prediction/resolve/f46e725db6a4ac44fd8b33cc82b0cff1d06fe39b/model.ckpt" model.ckpt
for i in 1 2; do
  file="pytorch_model-0000$i-of-00002.safetensors"
  fetch "$base/GB.RNA-1.6B/resolve/cea90e53284c2a8b77c66528303d04a784b9c67b/$file" "$file"
done
sha256sum -c ../../source.sha256
