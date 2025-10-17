#!/bin/bash

accelerate launch inference/ferret/generate_region_descriptions.py \
--model-path /path/to/ferret/model \
--image_path datasets/images \
--data_path region_query.json \
--output_file outputs \
--add_region_feature \
--num_samples 2