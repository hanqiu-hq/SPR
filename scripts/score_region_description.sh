#!/bin/bash

accelerate launch construct_data/ferret_score.py \
--query_json /path/to/ferret/model \
--pred_json /path/to/predictions \
--image_dir datasets/images \
--anno_path object_annotation.json \
--clip_mode both \
--clip_score_ratio 0.8 \
--save_path outputs/ferret_score