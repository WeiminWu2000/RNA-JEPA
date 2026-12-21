#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p raw
cd raw
base=https://raw.githubusercontent.com/genbio-ai/ModelGenerator/bda6f2da297ba886e3662b49eea9928feacbfd98/modelgenerator
for f in huggingface_models/rnabert/{vocab.txt,configuration_rnabert.py,modeling_rnabert.py,tokenization_rnabert.py} rna_ss/rna_ss_utils.py;do
 [[ -f ${f##*/} ]] || curl -fsSL "$base/$f" -o "${f##*/}"
done
touch __init__.py
if [[ ! -f config.json ]];then curl -fsSL https://huggingface.co/genbio-ai/GB.RNA-1.6B/raw/cea90e53284c2a8b77c66528303d04a784b9c67b/config.json -o config.json;fi
if [[ ! -f rna_ss_data.zip ]];then curl -fsSL https://huggingface.co/datasets/genbio-ai/rna-secondary-structure-prediction/resolve/4aaf6b325b2132cf73efd2ae0bff499113d18be4/rna_ss_data.zip -o rna_ss_data.zip;fi
sha256sum -c ../source.sha256
