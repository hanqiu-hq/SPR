from functools import partial
import re
from PIL import Image
import torch
from torchvision.ops import box_iou
from typing import List, Optional


def remove_grounding_text(text):
    # Use regex to find and remove text inside square brackets along with the brackets
    clean_text = re.sub(r'\s*\[\d+,\s*\d+,\s*\d+,\s*\d+\]', '', text)
    # Remove extra spaces introduced by removal
    clean_text = re.sub(r'\s{2,}', ' ', clean_text).strip()
    return clean_text


def map_box_to_origin_text(match, ori_boxes, ori_ratio, crop_boxes, crop_ratio, crop_offset, threshold):
    x0, y0, x1, y1 = map(float, match.groups())

    cur_box = torch.tensor([[x0, y0, x1, y1]]) / 1000 * crop_ratio
    ious = box_iou(cur_box, crop_boxes).squeeze(0)
    max_iou, best_match = ious.max(dim=0)

    if max_iou > threshold:
        matched_box = ori_boxes[best_match].tolist()
        return "[{}]".format(", ".join(map(str, matched_box)))
    else:
        # Convert the coordinates back to original image
        new_box = ((cur_box + crop_offset) / ori_ratio * 1000).int().squeeze(0).tolist()
        return "[{}]".format(", ".join(map(str, new_box)))


def map_crop_coord_to_origin(
        ori_boxes: List[List[float]],
        crop_boxes: List[List[float]],
        query_region: [float, float, float, float],
        width: int,
        height: int,
        pred_box_list: Optional[List[List[float]]] = None,
        pred_text_list: Optional[List[str]] = None,
        threshold: float = 0.7
):
    """
    :param ori_boxes: original annotated boxes in absolute pixel coordinates
    :param crop_boxes: annotated boxes in cropped image in absolute pixel coordinates
    :param query_region:
    :param width:
    :param height:
    :param pred_box_list:
    :param pred_text_list:
    :param threshold:
    :return:
    """
    assert (pred_text_list is None) ^ (pred_box_list is None),\
        "only one of pred_text_list and pred_box_list should be set"

    x0, y0, x1, y1 = query_region

    center_x = (x0 + x1) / 2
    center_y = (y0 + y1) / 2

    # Calculate the new width and height (twice the original size)
    box_width = x1 - x0
    box_height = y1 - y0
    new_width = box_width * 1.5
    new_height = box_height * 1.5

    # Calculate the new top-left (new_x0, new_y0) and bottom-right (new_x1, new_y1) of the cropped area
    crop_x0 = max(0, int(center_x - new_width / 2))
    crop_y0 = max(0, int(center_y - new_height / 2))
    crop_x1 = min(width, int(center_x + new_width / 2))
    crop_y1 = min(height, int(center_y + new_height / 2))

    crop_w = crop_x1 - crop_x0
    crop_h = crop_y1 - crop_y0

    crop_ratio = torch.tensor([crop_w, crop_h, crop_w, crop_h])
    crop_offset = torch.tensor([crop_x0, crop_y0, crop_x0, crop_y0])
    ori_ratio = torch.tensor([width, height, width, height])

    ori_boxes = torch.tensor(ori_boxes)
    crop_boxes = torch.tensor(crop_boxes)

    if pred_box_list is not None:
        pred_box_list = torch.tensor(pred_box_list)
        ious = box_iou(pred_box_list, crop_boxes)
        mapped_box_list = []
        for box_i in range(len(pred_box_list)):
            max_iou, best_match = ious[box_i].max(dim=0)
            if max_iou > threshold:
                mapped_box_list.append(ori_boxes[best_match].tolist())
            else:
                # Convert the coordinates back to original image
                mapped_box_list.append((pred_box_list[box_i] + crop_offset).tolist())
        return mapped_box_list
    else:
        ori_boxes = (ori_boxes / ori_ratio * 1000).int()
        # Substitute the bounding boxes in the text
        map_func = partial(
            map_box_to_origin_text,
            ori_boxes=ori_boxes,
            ori_ratio=ori_ratio,
            crop_boxes=crop_boxes,
            crop_ratio=crop_ratio,
            crop_offset=crop_offset,
            threshold=threshold,
        )
        pattern = re.compile(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]")
        updated_texts = []
        for text in pred_text_list:
            updated_texts.append(pattern.sub(map_func, text))

        return updated_texts


def remove_ground_question(text):
    coord_prompts_list = [
        'Include the coordinates for each mentioned object.',
        'Give coordinates for the items you reference.',
        'Please mention the objects and their locations.',
        'Specify the location of each mentioned object.',
        'Provide the coordinates for each element you describe.',
        'Remember to mention the objects and their corresponding locations.',
        'Provide the coordinates for all objects that you mention.',
        'Give the top-left and bottom-right coordinates for each item you talk about.',
        'Include the coordinates for each object you identify.',
        'Please point out the objects and their coordinates.'
    ]
    for prompt in coord_prompts_list:
        text = text.replace(prompt, '').strip()
    return text


def convert_text_dict(text, width, height):
    pattern = re.compile(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]")
    matches = list(pattern.finditer(text))
    extracted_boxes = []

    for match in matches:
        x0, y0, x1, y1 = map(float, match.groups())
        # Convert relative coordinates (0-1000) to absolute pixel values
        abs_x0, abs_y0 = (x0 / 1000) * width, (y0 / 1000) * height
        abs_x1, abs_y1 = (x1 / 1000) * width, (y1 / 1000) * height
        extracted_boxes.append([abs_x0, abs_y0, abs_x1, abs_y1])

    # Replace bounding boxes in text with <boxes> token
    updated_text = re.sub(pattern, "<boxes>", text)

    return {"text": updated_text, "boxes_value": extracted_boxes}