#!/bin/bash

model_name=$1

accelerate launch eval/ferret/model_refcoco.py \
        --model-base 'THUDM/cogvlm-grounding-generalist-hf' \
        --model-path outputs/$model_name \
        --image_path datasets/coco/train2014 \
        --data_path datasets/coco/annotations/rec/ \
        --answers-file outputs/refcoco_$model_name \
        --chunk-idx 0 \
        --num-chunks 1 \
        --task_index $2