#!/bin/bash

# export CUDA_VISIBLE_DEVICES=0,1
# export CUDA_VISIBLE_DEVICES=2,3
export CUDA_VISIBLE_DEVICES=6,7

MODEL=/data/google/embeddinggemma-300m
# MODEL=/data/Qwen/Qwen3-Embedding-0.6B
# MODEL=/data/Qwen/Qwen3-Embedding-4B
# MODEL=~/data/model/Qwen/Qwen3-Embedding-0.6B
# MODEL=~/data/model/google/embeddinggemma-300m 
METHOD=hero
# BATCH_SIZE=16
BATCH_SIZE=32
# BATCH_SIZE=16

python src/main.py \
    --seed=2025 \
    --model.model_name="$METHOD" \
    --dataset.dataset_name="aug" \
    --dataset.batch_size=${BATCH_SIZE} \
    --trainer.max_epochs=100 \
    --trainer.check_val_every_n_epoch=1 \
    --model.embedding_model_name="$MODEL"