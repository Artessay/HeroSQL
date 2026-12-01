#!/bin/bash
set -x

export CUDA_VISIBLE_DEVICES=0
# export CUDA_VISIBLE_DEVICES=1

# MODEL=/data/Qwen/Qwen3-Embedding-0.6B
MODEL=/data/google/embeddinggemma-300m
# MODEL=/data/Qwen/Qwen3-Embedding-4B

# METHOD=plain
# BATCH_SIZE=128

# METHOD=lope
# BATCH_SIZE=32

METHOD=hero
# BATCH_SIZE=32
BATCH_SIZE=8

STRATEGY=all


for DATASET in bird spider ehr cspider spider2 ambrosia
do
    python src/inference.py \
        --seed=2025 \
        --strategy="$STRATEGY" \
        --model.model_name="$METHOD" \
        --dataset.dataset_name="$DATASET" \
        --dataset.batch_size=${BATCH_SIZE} \
        --model.embedding_model_name="$MODEL"
done