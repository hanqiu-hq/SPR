import pdb
from copy import deepcopy
from typing import Union, List, Tuple, Dict
from transformers.image_transforms import center_to_corners_format
import torch

import re
from shapely.geometry import box
from torchvision.ops import box_iou

import random


def calculate_overlap(region, box, max_overlap=False):
    x0_r, y0_r, x1_r, y1_r = region
    x0_b, y0_b, x1_b, y1_b = box

    xi1 = max(x0_r, x0_b)
    yi1 = max(y0_r, y0_b)
    xi2 = min(x1_r, x1_b)
    yi2 = min(y1_r, y1_b)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box_area = (x1_b - x0_b) * (y1_b - y0_b)

    region_area = (x1_r - x0_r) * (y1_r - y0_r)

    if max_overlap:
        return max(inter_area / box_area, inter_area / region_area)
    else:
        return inter_area / box_area


def calculate_iou(boxA, boxB):
    boxA_geom = box(boxA[0], boxA[1], boxA[2], boxA[3])
    boxB_geom = box(boxB[0], boxB[1], boxB[2], boxB[3])
    intersection = boxA_geom.intersection(boxB_geom).area
    union = boxA_geom.area + boxB_geom.area - intersection
    return intersection / union


def extract_boxes_from_text(text, width, height):
    # Extract boxes from text except the first one if it matches the given region
    pattern = re.compile(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]")

    extracted_boxes = []
    while True:
        match = pattern.search(text)
        if not match:
            break

        x0, y0, x1, y1 = map(int, match.groups())
        x0 = x0 / 1000 * width
        y0 = y0 / 1000 * height
        x1 = x1 / 1000 * width
        y1 = y1 / 1000 * height
        pre_text = text[:match.start()].strip()
        extracted_boxes.append({"pre_text": pre_text, "box": [x0, y0, x1, y1]})
        text = text[:match.start()].strip() + text[match.end():]
    text = re.sub(r'\s{2,}', ' ', text).strip()
    return extracted_boxes, text


# Step 2: Aggregate boxes and remove duplicates based on IoU threshold
def aggregate_boxes(annotations, grounding_results, iou_threshold=0.7):
    """
    :param annotations:
    :param grounding_results:
    :param iou_threshold:
    :return:
    """
    all_boxes = annotations + [gr['box'] for gr in grounding_results]
    aggregated_boxes = []

    for current_box in all_boxes:
        add_box = True
        for agg_box in aggregated_boxes:
            if calculate_iou(current_box, agg_box) > iou_threshold:
                add_box = False
                break
        if add_box:
            aggregated_boxes.append(current_box)

    return aggregated_boxes

# Step 3: Filter extracted boxes based on gt_boxes
def filter_extracted_boxes(extracted_boxes, ground_boxes, _box_annos_all, iou_threshold=0.5):
    extracted_boxes = deepcopy(extracted_boxes)
    filtered_boxes = []

    if len(ground_boxes) > 0:
        ground_boxes = torch.tensor([b['box'] for b in ground_boxes])
    else:
        ground_boxes = torch.tensor([[0,0,0,0]])
    box_annos_all = torch.tensor(_box_annos_all)

    for ex_box in extracted_boxes:
        if box_iou(torch.tensor([ex_box['box']]), ground_boxes).max() > iou_threshold:
            filtered_boxes.append(ex_box)
            continue
        max_iou, max_idx = box_iou(torch.tensor([ex_box['box']]), box_annos_all).max(dim=1)
        if max_iou > iou_threshold:
            ex_box['box'] = _box_annos_all[max_idx]
            filtered_boxes.append(ex_box)

    return filtered_boxes

# Step 4: Aggregate extracted and grounding boxes, removing duplicates with same pretext
def aggregate_final_boxes(extracted_boxes, grounding_results, iou_threshold=0.6):
    all_boxes = grounding_results + extracted_boxes
    if len(all_boxes) == 0:
        return []
    else:
        final_boxes = [all_boxes[0]]

    for box_dict in all_boxes[1:]:
        add_box = True
        ious = box_iou(torch.tensor([box_dict['box']]), torch.tensor([b['box'] for b in final_boxes]))
        match_idx = ious.gt(iou_threshold).squeeze(0).nonzero(as_tuple=True)[0].tolist()
        for idx in match_idx:
            _, is_text_match, _, _ = match_texts(box_dict['pre_text'], final_boxes[idx]['pre_text'])
            if is_text_match:
                add_box = False
                break
        if add_box:
            final_boxes.append(box_dict)

    return final_boxes

# Step 5: Calculate score of original extracted boxes hitting gt_boxes
def calculate_score(boxes, gt_boxes):
    boxes = [b['box'] for b in boxes]
    ious = box_iou(torch.tensor(gt_boxes), torch.tensor(boxes))
    score = ious.max(dim=1)[0].sum() / len(gt_boxes)
    return score


def match_texts(text1, text2):
    text1 = text1.strip().lower()
    text2 = text2.strip().lower()
    if text1 == text2:
        return True, True, len(text1), len(text2)
    if text1 in text2:
        return True, False, len(text1), len(text1)

    num_unmatch = 0
    i, j = 0, 0
    while i < len(text1) and j < len(text2) and num_unmatch < 2:
        if text1[i] == text2[j]:
            i += 1
            j += 1
            num_unmatch = max(0, num_unmatch - 1)
        elif text1[i].isspace():
            i += 1
        elif text2[j].isspace():
            j += 1
        else:
            num_unmatch += 1
            i += 1
            j += 1
    is_pre_text_match = num_unmatch < 2
    is_text_match = i == len(text1) and j == len(text2) and num_unmatch < 2
    return is_pre_text_match, is_text_match, i, j

# Step 7: Reinsert final boxes back into plain text
def reinsert_boxes(plain_text: str, final_boxes: List[Dict]):
    final_text = plain_text

    # Iterate through each character in plain_text and match with pre_text
    boxes_value = []
    for box_info in sorted(final_boxes, key=lambda x: len(x['pre_text']), reverse=True):
        pre_text = box_info['pre_text']
        pre_text = re.sub(r'\s+', ' ', pre_text)
        box = box_info['box']

        is_pretext_match, _, _, j = match_texts(pre_text, plain_text)

        if is_pretext_match:
            final_text = final_text[:j] + " <boxes>" + final_text[j:]
            boxes_value.insert(0, box)
        else:
            print("Pre_text and final_text does not match. pre_text:{}, final_text:{}".format(pre_text, final_text))

    return {"text": final_text, "boxes_value": boxes_value}


def process_ground_result(region, ground_result, box_annos, result_dict=None):
    ground_result = deepcopy(ground_result)
    new_result = []
    for gr in ground_result:
        if calculate_iou(gr['box'], region) > 0.8:
            continue
        if calculate_overlap(region, gr['box']) < 0.4:
            continue
        if result_dict is not None:
            _, is_text_match, _, _ = match_texts(gr['pre_text'], result_dict['pre_text'])
            if is_text_match:
                continue
        ious = box_iou(torch.tensor([gr['box']]), torch.tensor(box_annos))
        max_iou, max_idx = ious.max(dim=1)
        if max_iou > 0.6:
            gr['box'] = box_annos[max_idx]

        new_result.append(gr)
    return new_result


def eval_grounding(region, box_annos_crop, box_annos_all, ground_results, pred_text, width, height):
    """
    :param region: [x0, y0, x1, y1] in pixel values
    :param box_annos_crop: List[ [x0, y0, x1, y1]....]
    :param ground_results:
    :param pred_text:
    :param width:
    :param height:
    :return:
    """
    # Step 1: Extract boxes from text and get plain text
    pred_text = re.sub(r'\s+', ' ', pred_text).strip()
    extracted_boxes, plain_text = extract_boxes_from_text(pred_text, width, height)

    if len(extracted_boxes) > 0 and calculate_iou(extracted_boxes[0]['box'], region) > 0.8:
        region_dict = extracted_boxes.pop(0)
    else:
        region_dict = None

    ground_results = process_ground_result(region, ground_results, box_annos_crop, region_dict)

    # Step 2 Aggregate boxes and remove duplicates based on IoU threshold
    gt_boxes = aggregate_boxes(box_annos_crop, ground_results)

    # Step 3 Filter extracted boxes based on gt_boxes
    extract_boxes_filter = filter_extracted_boxes(extracted_boxes, ground_results, box_annos_all)

    # Step 4 Aggregate extracted and grounding boxes, removing duplicates with same pretext
    final_ground_boxes = aggregate_final_boxes(extract_boxes_filter, ground_results)

    # Step 5 Calculate score of original extracted boxes hitting gt_boxes
    if len(extracted_boxes) > 0:
        original_score = calculate_score(extracted_boxes, gt_boxes).item()
    else:
        original_score = 0

    # Step 6 Calculate score of final ground boxes hitting gt_boxes
    if len(final_ground_boxes) > 0:
        final_score = calculate_score(final_ground_boxes, gt_boxes).item()
    else:
        final_score = 0

    # Step 7 Reinsert final boxes back into plain text
    if region_dict is not None:
        final_ground_boxes.insert(0, region_dict)

    updated_text_dict = reinsert_boxes(plain_text, final_ground_boxes)

    # Step 8: Output the scores and the updated text
    return original_score, final_score, updated_text_dict


def split_into_segments(numbers):
    """
    Split a list of numbers into segments with continuous numbers.

    Args:
        numbers (list): A list of integers.

    Returns:
        list: A list of lists, where each sublist contains continuous numbers.
    """
    if not numbers:
        return []

    # Sort the list to ensure it is ordered
    numbers.sort()

    segments = []
    current_segment = [numbers[0]]

    for i in range(1, len(numbers)):
        # If the current number is consecutive, add to the current segment
        if numbers[i] == numbers[i - 1] + 1:
            current_segment.append(numbers[i])
        else:
            # Otherwise, end the current segment and start a new one
            segments.append(current_segment)
            current_segment = [numbers[i]]

    # Add the last segment to the segments list
    segments.append(current_segment)

    return segments


def get_pretext_from_posmap(posmaps, input_ids, probs, only_max_match=False):
    """Get token ids of phrases from posmaps and input_ids.

    Args:
        posmaps (`torch.BoolTensor` of shape `(num_boxes, hidden_size)`):
            A boolean tensor of text-thresholded logits related to the detected bounding boxes.
        input_ids (`torch.LongTensor`) of shape `(sequence_length, )`):
            A tensor of token ids.
        probs (`torch.FloatTensor` of shape `(num_boxes, hidden_size)`):
    """
    # Avoiding altering the input tensor
    posmaps = posmaps.clone()

    token_ids_all = []
    for posmap, prob in zip(posmaps, probs):
        non_zero_idx = posmap.nonzero(as_tuple=True)[0].tolist()
        segments = split_into_segments(non_zero_idx)
        token_ids = []
        split_score = []
        for seg in segments:
            token_ids.append(input_ids[1:(seg[-1] + 1)])
            split_score.append(prob[seg[0]:(seg[-1] + 1)].max().item())
        if only_max_match:
            max_index = torch.tensor(split_score).argmax().item()
            token_ids = [token_ids[max_index]]
        token_ids_all.append(token_ids)
    return token_ids_all


def post_process_grounded_object_detection(
        processor,
        outputs,
        input_ids,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
        target_sizes: Union[torch.Tensor, List[Tuple]] = None,
):
    """
    Converts the raw output of [`GroundingDinoForObjectDetection`] into final bounding boxes in (top_left_x, top_left_y,
    bottom_right_x, bottom_right_y) format and get the associated text label.

    Args:
        outputs ([`GroundingDinoObjectDetectionOutput`]):
            Raw outputs of the model.
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The token ids of the input text.
        box_threshold (`float`, *optional*, defaults to 0.25):
            Score threshold to keep object detection predictions.
        text_threshold (`float`, *optional*, defaults to 0.25):
            Score threshold to keep text detection predictions.
        target_sizes (`torch.Tensor` or `List[Tuple[int, int]]`, *optional*):
            Tensor of shape `(batch_size, 2)` or list of tuples (`Tuple[int, int]`) containing the target size
            `(height, width)` of each image in the batch. If unset, predictions will not be resized.
    Returns:
        `List[Dict]`: A list of dictionaries, each dictionary containing the scores, labels and boxes for an image
        in the batch as predicted by the model.
    """
    logits, boxes = outputs.logits, outputs.pred_boxes

    if target_sizes is not None:
        if len(logits) != len(target_sizes):
            raise ValueError(
                "Make sure that you pass in as many target sizes as the batch dimension of the logits"
            )

    probs = torch.sigmoid(logits)  # (batch_size, num_queries, 256)
    scores = torch.max(probs, dim=-1)[0]  # (batch_size, num_queries)

    # Convert to [x0, y0, x1, y1] format
    boxes = center_to_corners_format(boxes)

    # Convert from relative [0, 1] to absolute [0, height] coordinates
    if target_sizes is not None:
        if isinstance(target_sizes, List):
            img_h = torch.Tensor([i[0] for i in target_sizes])
            img_w = torch.Tensor([i[1] for i in target_sizes])
        else:
            img_h, img_w = target_sizes.unbind(1)

        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(boxes.device)
        boxes = boxes * scale_fct[:, None, :]

    results = []
    for idx, (s, b, p) in enumerate(zip(scores, boxes, probs)):
        result_per_batch = []
        box = b[s > box_threshold]
        prob = p[s > box_threshold]
        pretext_ids = get_pretext_from_posmap(prob > text_threshold, input_ids[idx], prob, only_max_match=True)
        for per_box, matched_list in zip(box, pretext_ids):
            for match in matched_list:
                label = processor.decode(match)
                label = re.sub(r'\s{2,}', ' ', label).strip()
                result_per_batch.append({"pre_text": label, "box": per_box.cpu().tolist()})
        results.append(result_per_batch)

    return results


def jitter_box(original_box, region_box, min_iou=0.3, region_iou_threshold=0.8, random_scale=0.2):
    """Jitter a box if its IoU with the region box is less than region_iou_threshold."""
    if calculate_iou(original_box, region_box) >= region_iou_threshold:
        return original_box, 1  # No need to jitter

    x0, y0, x1, y1 = original_box
    for _ in range(100):  # Try up to 100 times to find a valid jittered box
        jittered_box = [
            x0 + random.uniform(-random_scale, random_scale) * (x1 - x0),
            y0 + random.uniform(-random_scale, random_scale) * (y1 - y0),
            x1 + random.uniform(-random_scale, random_scale) * (x1 - x0),
            y1 + random.uniform(-random_scale, random_scale) * (y1 - y0),
        ]
        iou_with_original = calculate_iou(jittered_box, original_box)
        # Check if jittered box meets the IoU requirements
        if iou_with_original >= min_iou:
            return jittered_box, iou_with_original
    return original_box, 1


def jitter_boxes_func(bounding_boxes, region_box, min_iou=0.3, region_iou_threshold=0.8, random_scale=0.2):
    """Jitter boxes in the list if their IoU with region_box is below a threshold."""
    jittered_boxes = []
    jittered_ious = []
    for box in bounding_boxes:
        new_box, new_iou = jitter_box(
            box, region_box,
            min_iou=min_iou,
            region_iou_threshold=region_iou_threshold,
            random_scale=random_scale)
        jittered_boxes.append(new_box)
        jittered_ious.append(new_iou)
    return jittered_boxes, sum(jittered_ious) / max(len(jittered_ious), 1)