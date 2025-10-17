import argparse

import jsonlines
import torch
from torch.utils.data import Dataset
import os
import json
from tqdm import tqdm

# Added
from ferret.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
from ferret.model.builder import load_pretrained_model
from ferret.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from ferret.conversation import conv_templates, SeparatorStyle
from ferret.utils import disable_torch_init
import math
import numpy as np
from functools import partial

# Added for visualization
from PIL import Image
import pdb


VOCAB_IMAGE_W = 1000
VOCAB_IMAGE_H = 1000
DEFAULT_REGION_FEA_TOKEN = "<region_fea>"


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def get_bbox_coor(box, ratio_w, ratio_h):
    return box[0] * ratio_w, box[1] * ratio_h, box[2] * ratio_w, box[3] * ratio_h


def regulate_box(box, img_w, img_h):
    return [max(0, min(box[0], img_w-1)), max(0, min(box[1], img_h-1)), max(0, min(box[2], img_w-1)), max(0, min(box[3], img_h-1))]


def generate_mask_for_feature(coor, raw_w, raw_h, mask=None):
    if mask is not None:
        assert mask.shape[0] == raw_w and mask.shape[1] == raw_h
    coor_mask = np.zeros((raw_w, raw_h))
    # Assume it samples a point.
    if len(coor) == 2:
        # Define window size
        span = 5
        # Make sure the window does not exceed array bounds
        x_min = max(0, coor[0] - span)
        x_max = min(raw_w, coor[0] + span + 1)
        y_min = max(0, coor[1] - span)
        y_max = min(raw_h, coor[1] + span + 1)
        coor_mask[int(x_min):int(x_max), int(y_min):int(y_max)] = 1
        assert (coor_mask==1).any(), f"coor: {coor}, raw_w: {raw_w}, raw_h: {raw_h}"
    elif len(coor) == 4:
        # Box input or Sketch input.
        coor_mask[coor[0]:coor[2]+1, coor[1]:coor[3]+1] = 1
        if mask is not None:
            coor_mask = coor_mask * mask
    coor_mask = torch.from_numpy(coor_mask)
    try:
        assert len(coor_mask.nonzero()) != 0
    except:
        pdb.set_trace()
    return coor_mask


class RegionRLHF(Dataset):
    def __init__(self, img_folder, ann_file, add_region_feature):
        super(RegionRLHF, self).__init__()
        self.anns = json.load(open(ann_file, 'r'))
        self.img_folder = img_folder
        self.add_region_feature = add_region_feature

    def process_image_and_boxes(self, data_dict, width, height):
        ratio_w = VOCAB_IMAGE_W * 1.0 / width
        ratio_h = VOCAB_IMAGE_H * 1.0 / height
        updated_box_texts = []
        for box in data_dict['boxes_value']:
            box = regulate_box(box, width, height)
            raw_coor_i = get_bbox_coor(box=box, ratio_w=ratio_w, ratio_h=ratio_h)
            if self.add_region_feature:
                coor_i = f'[{int(raw_coor_i[0])}, {int(raw_coor_i[1])}, {int(raw_coor_i[2])}, {int(raw_coor_i[3])}] {DEFAULT_REGION_FEA_TOKEN}'
            else:
                coor_i = f'[{int(raw_coor_i[0])}, {int(raw_coor_i[1])}, {int(raw_coor_i[2])}, {int(raw_coor_i[3])}]'
            updated_box_texts.append(coor_i)

        # Step 5: Replace <boxes> and <image> in text
        processed_text = data_dict['text'].replace('<image>', '').replace(" .", ".")
        for box_indices in data_dict['boxes_seq']:
            if len(box_indices) == 1:
                # Single box: directly use the box, no nesting
                cur_box_text = updated_box_texts[box_indices[0]]
            else:
                # Multiple boxes: use a list of boxes
                cur_box_text = " ".join([updated_box_texts[i] for i in box_indices])
            processed_text = processed_text.replace('<boxes>', f"{cur_box_text}", 1)

        if self.add_region_feature:

            raw_generated_masks = [generate_mask_for_feature([int(coor) for coor in box], raw_w=width, raw_h=height, mask=None)
                                   for box in data_dict['boxes_value']]

            merged_box_indices = []
            for box_indices in data_dict['boxes_seq']:
                merged_box_indices.extend(box_indices)
            masks = [raw_generated_masks[idx] for idx in merged_box_indices]
        else:
            masks = None

        return processed_text, masks

    def __getitem__(self, idx):
        data_dict = self.anns[idx]
        image_path = os.path.join(self.img_folder, data_dict['image_path'])
        image = Image.open(image_path).convert('RGB')
        w, h = image.size
        prompt, masks = self.process_image_and_boxes(data_dict, w, h)

        return image, prompt, masks

    def __len__(self):
        return len(self.anns)


def eval_model_region_description(args):
    # Data
    dataset = RegionRLHF(
        img_folder=args.image_path,
        ann_file=args.data_path,
        add_region_feature=args.add_region_feature)
    data_ids = range(len(dataset))

    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)

    chunk_data_ids = get_chunk(data_ids, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.output_file)
    os.makedirs(answers_file, exist_ok=True)

    answers_file = os.path.join(answers_file, f'{args.chunk_idx}_of_{args.num_chunks}.jsonl')

    start_number = 0
    if os.path.exists(answers_file) and args.resume_generate:
        write_mode = 'a'
        with jsonlines.open(answers_file, 'r') as f:
            for line in f:
                start_number += 1
    else:
        write_mode = 'w'

    ans_file = jsonlines.open(answers_file, mode=write_mode)
    for i, id in enumerate(tqdm(chunk_data_ids)):
        if i < start_number:
            continue
        img, qs, region_masks = dataset[id]
        cur_prompt = qs

        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        image_tensor = image_processor.preprocess(
            img, return_tensors='pt', do_resize=True, do_center_crop=False, size=[args.image_h, args.image_w])['pixel_values'][0]
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

        if region_masks is not None:
            region_masks = [[region_mask_i.cuda().half() for region_mask_i in region_masks]]
        else:
            region_masks = None

        with torch.inference_mode():
            gen_kwargs = {
                "do_sample": True,
                "temperature": args.temperature,
                "max_new_tokens": 1024,
            }
            model.orig_forward = model.forward
            model.forward = partial(
                model.orig_forward,
                region_masks=region_masks
            )
            output_texts = []
            for _ in range(args.num_samples):
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor.unsqueeze(0).half().cuda(),
                    top_p=args.top_p,
                    use_cache=True,
                    stopping_criteria=[stopping_criteria],
                    **gen_kwargs,
                )
                input_token_len = input_ids.shape[1]
                n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
                if n_diff_input_output > 0:
                    print(f'[Warning] Sample {i}: {n_diff_input_output} output_ids are not the same as the input_ids')
                outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
                if outputs.endswith(stop_str):
                    outputs = outputs[:-len(stop_str)]
                outputs = outputs.strip()
                output_texts.append(outputs)

            model.forward = model.orig_forward

        ans_file.write({"prompt": cur_prompt, "text": output_texts,})
    ans_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image_path", type=str, default="")
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--output_file", type=str, default="")
    parser.add_argument("--conv-mode", type=str, default="ferret_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--image_w", type=int, default=336)  #  224
    parser.add_argument("--image_h", type=int, default=336)  #  224
    parser.add_argument("--add_region_feature", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--resume-generate", action="store_true")
    args = parser.parse_args()

    eval_model_region_description(args)