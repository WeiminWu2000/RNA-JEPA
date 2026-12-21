#!/bin/bash
set -eu
mkdir -p raw
fetch() {
  if [ ! -s raw/"$1" ]; then
    curl -fLsS --retry 3 "$2" -o raw/"$1".part
    mv raw/"$1".part raw/"$1"
  fi
}
for name in train.parquet validation.parquet test.parquet README.md; do
 fetch "$name" "https://huggingface.co/datasets/multimolecule/bprna-spot-0/resolve/bc442aa870183cb0bf059f3f1f83ae22fca5c032/$name"
done
fetch RNA-FM_pretrained.pth https://huggingface.co/cuhkaih/rnafm/resolve/91d4a46d28d8054a7b429955e8fc0c253ba0afd6/RNA-FM_pretrained.pth
echo '5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99  raw/RNA-FM_pretrained.pth' | sha256sum -c
