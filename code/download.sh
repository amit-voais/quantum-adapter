#!/bin/sh
# Base model (Apache-2.0, ~270 MB) and WikiText-2 (CC BY-SA, ~8 MB) from Hugging Face.
set -e
cd "$(dirname "$0")/.."; mkdir -p models/SmolLM2-135M data
M=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main
W=https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1
for f in config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt; do curl -fL -o "models/SmolLM2-135M/$f" "$M/$f"; done
for s in train validation test; do curl -fL -o "data/$s.parquet" "$W/$s-00000-of-00001.parquet"; done
