import pdb

import os
import re
import torch
from typing import List
import argparse
import json
import jsonlines

from torchvision.ops import box_convert, box_iou

from utils.region_clip import RegionCLIP
from PIL import Image

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from accelerate import Accelerator
from tqdm import tqdm

from utils import (
    post_process_grounded_object_detection,
    crop_local_region,
    crop_square_image,
    remove_grounding_text,
    map_crop_coord_to_origin,
    eval_grounding,
    convert_text_dict
)


class EvalRegionDescription:
    def __init__(
            self,
            clip_model_path="openai/clip-vit-large-patch14-336",
            clip_mode="raw_image",
            clip_score_ratio=0.8,
            anno_path=None,
            device="cuda"
    ):
        """
        :param clip_model_path:
        :param clip_mode:
        :param device:
        """
        clip_model = RegionCLIP.from_pretrained(clip_model_path, device_map=device)
        clip_processor = AutoProcessor.from_pretrained(clip_model_path)
        clip_model, clip_processor = Accelerator().prepare(clip_model, clip_processor)
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.clip_mode = clip_mode

        self.ground_processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        self.ground_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-base").to(device)
        self.ground_box_threshold = 0.3
        self.ground_text_threshold = 0.25

        raw_annotations = self.load_file(anno_path)['imgid2anns']
        all_box_annos = dict()
        for key, value in raw_annotations.items():
            boxes = [data_dict['bbox'] for data_dict in value]
            boxes = box_convert(torch.tensor(boxes), 'xywh', 'xyxy')
            all_box_annos[key] = boxes.tolist()
        self.all_box_annos = all_box_annos

        self.num_data_per_img = 1
        self.clip_score_ratio = clip_score_ratio
        self.device = device

    def eval_clip_score(self, pred_texts: List[str], region: list[float], image_path: str, **kwargs):
        image = Image.open(image_path)
        if self.clip_mode == "raw_image":
            image, new_region = crop_square_image(image, region)
            attention_mask = self.clip_model.generate_attention_mask(image.size[0], new_region)
        elif self.clip_mode == "local_image":
            image, new_region = crop_local_region(image, region)
            attention_mask = None
        elif self.clip_mode == "both":
            raw_image, new_region = crop_square_image(image, region)
            local_image, _ = crop_local_region(image, region)
            attention_mask = self.clip_model.generate_attention_mask(image.size[0], new_region)
            attention_mask[-1] = torch.cat([attention_mask[-1], torch.zeros_like(attention_mask[-1])], dim=0)
            image = [raw_image, local_image]
        else:
            raise NotImplementedError("Not supported clip image mode")

        inputs = self.clip_processor(
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        inputs["vision_attention_mask"] = attention_mask
        inputs["return_dict"] = True

        scores = []
        for text in pred_texts:
            processed_text = remove_grounding_text(text)
            per_pred_scores = []
            for t in processed_text.split("."):
                if len(t) == 0:
                    continue
                text_input = self.clip_processor(
                    text=[t + "."],
                    return_tensors="pt",
                    padding=True
                ).to(self.device)
                inputs.update(text_input)

                try:
                    with torch.inference_mode():
                        outputs = self.clip_model(**inputs)
                except:
                    per_pred_scores = [-100]
                    break

                logits_per_image = outputs.logits_per_image / 20
                clip_score = logits_per_image.mean().cpu().detach().numpy()
                per_pred_scores.append(clip_score)

            scores.append(sum(per_pred_scores) / len(per_pred_scores))

        return scores

    def eval_grounding_results(self, pred_texts: List[str], region: list[float], image_path: str, crop_image_path: str, anno_boxes, anno_boxes_crop, **kwargs):
        width, height = Image.open(image_path).size

        origin_score_list = []
        final_score_list = []
        refined_texts = []

        crop_image = Image.open(crop_image_path)
        inputs = self.ground_processor(images=crop_image, return_tensors="pt").to(self.device)
        for text in pred_texts:
            plain_text = remove_grounding_text(text)
            inputs.update(self.ground_processor(text=plain_text, return_tensors="pt").to(self.device))

            try:
                with torch.inference_mode():
                    outputs = self.ground_model(**inputs)
            except:
                origin_score_list.append(-100)
                final_score_list.append(-100)
                refined_texts.append("")
                continue

            results = post_process_grounded_object_detection(
                self.ground_processor,
                outputs,
                inputs.input_ids,
                box_threshold=self.ground_box_threshold,
                text_threshold=self.ground_text_threshold,
                target_sizes=[crop_image.size[::-1]]
            )[0]

            if len(results) > 0:
                ground_boxes = [r["box"] for r in results]
                ground_boxes = map_crop_coord_to_origin(
                    ori_boxes=anno_boxes,
                    crop_boxes=anno_boxes_crop,
                    query_region=region,
                    width=width,
                    height=height,
                    pred_box_list=ground_boxes,
                )

                for i in range(len(results)):
                    results[i]["box"] = ground_boxes[i]

            match = re.search(r'_0*(\d+)\.jpg$', image_path)
            img_id = match.group(1)
            origin_score, final_score, new_text = eval_grounding(
                region=region,
                box_annos_crop=anno_boxes,
                box_annos_all=self.all_box_annos[img_id],
                ground_results=results,
                pred_text=text,
                width=width,
                height=height
            )
            origin_score_list.append(origin_score)
            final_score_list.append(final_score)
            refined_texts.append(new_text)

        return origin_score_list, final_score_list, refined_texts

    def load_file(self, file_path):
        if file_path.endswith("jsonl"):
            data = []
            with jsonlines.open(file_path, 'r') as f:
                for line in f:
                    data.append(line)
            print("loading {} data from {}".format(len(data), file_path), flush=True)
        elif file_path.endswith("json"):
            print("loading data from {}".format(file_path), flush=True)
            with open(file_path, 'r') as f:
                data = json.load(f)
        else:
            try:
                file_list = os.listdir(file_path)
                file_list.sort()
                num_splits = int(file_list[0].replace(".jsonl", "").split("_")[-1])
                assert num_splits == len(file_list)
                data = []
                for idx, pred_file in enumerate(file_list):
                    assert pred_file == '{}_of_{}.jsonl'.format(idx, num_splits)
                    with jsonlines.open(os.path.join(file_path, pred_file), 'r') as f:
                        for line in f:
                            data.append(line)
                print("loading {} data from {}".format(len(data), file_path), flush=True)
            except:
                raise NotImplementedError("Not supported file type {}".format(file_path))
        return data

    def load_prediction(self, file_path):
        raw_data = self.load_file(file_path)
        if isinstance(raw_data, dict) and 'logs' in raw_data:
            data_list = []
            for d in raw_data['logs']:
                data_list.append(
                    {
                        "prompt": d['doc']['question'],
                        "text": d['resps'][0][0].replace("\n", "").replace("[[", "[").replace("]]", "]")
                    }
                )
        else:
            data_list = raw_data
        return data_list

    def eval_model(self, prediction_path, region_query_path, image_dir, save_path, resume=False):
        region_queries = self.load_file(region_query_path)
        model_outputs = self.load_prediction(prediction_path)
        print("load {} data from {}".format(len(model_outputs), prediction_path), flush=True)

        # there are four output queries for each image.
        assert save_path.endswith(".jsonl"), "unsupported save file type of {}".format(save_path)
        if resume and os.path.exists(save_path):
            exist_outputs = self.load_file(save_path)
            start_idx = len(exist_outputs) - len(exist_outputs) % 2
            write_mode = 'a'
        else:
            start_idx = 0
            write_mode = 'w'

        file_writer = jsonlines.open(save_path, mode=write_mode)
        data_count = 0
        number_images = int(len(region_queries) // 4)
        for img_i in tqdm(range(number_images)):
            if data_count < start_idx:
                data_count += self.num_data_per_img
                continue
            # for every four region queries, 0 for origin image + region; 1 for crop image + region;
            # 2 for origin image + region + box annotations; 3 for crop image + region + box annotations;
            ground_question = region_queries[int(4 * img_i)]['text']
            image_file = region_queries[int(4 * img_i)]['image_path']
            image_path = os.path.join(image_dir, image_file)
            crop_image_path = os.path.join(image_dir, region_queries[int(4 * img_i) + 1]['image_path'])
            region = region_queries[int(4 * img_i)]['boxes_value'][0]
            anno_boxes = region_queries[int(4 * img_i) + 2]['boxes_value']
            anno_boxes_crop = region_queries[int(4 * img_i) + 3]['boxes_value']

            pred_texts = [model_outputs[int(4 * img_i) + j]['text'] for j in range(4)]

            width, height = Image.open(image_path).size

            mapped_texts = map_crop_coord_to_origin(
                ori_boxes=anno_boxes,
                crop_boxes=anno_boxes_crop,
                query_region=region,
                width=width,
                height=height,
                pred_text_list=[pred_texts[1], pred_texts[3]],
                threshold=0.9,
            )
            pred_texts[1] = mapped_texts[0]
            pred_texts[3] = mapped_texts[1]

            # for the annotated boxes, ignore the first value that is the query region.
            input_dict = {
                "image_path": image_path,
                "crop_image_path": crop_image_path,
                "region": region,
                "anno_boxes": anno_boxes[1:],
                "anno_boxes_crop": anno_boxes_crop[1:],
                "pred_texts": pred_texts,
            }

            clip_scores = self.eval_clip_score(**input_dict)
            origin_scores, ground_scores, refined_ground_text = self.eval_grounding_results(**input_dict)

            raw_score = self.clip_score_ratio * torch.tensor(clip_scores) + (1 - self.clip_score_ratio) * torch.tensor(origin_scores)
            final_score = self.clip_score_ratio * torch.tensor(clip_scores) + (1 - self.clip_score_ratio) * torch.tensor(ground_scores)

            # skip those invalid predictions
            valid_index = final_score.gt(0).nonzero().squeeze().tolist()
            if isinstance(valid_index, int):
                valid_index = [valid_index]

            pred_texts = [pred_texts[i] for i in valid_index]

            clip_scores = [clip_scores[i] for i in valid_index]
            origin_scores = [origin_scores[i] for i in valid_index]
            ground_scores = [ground_scores[i] for i in valid_index]
            refined_ground_text = [refined_ground_text[i] for i in valid_index]

            raw_score = raw_score[valid_index]
            final_score = final_score[valid_index]

            max_score, max_idx = final_score.max(dim=0)
            min_score, min_idx = final_score.min(dim=0)

            reject_raw_ground = convert_text_dict(pred_texts[min_idx], width=width, height=height)
            file_writer.write(
                {
                    'id': data_count,
                    'image': image_file,
                    'conversations': [
                        {'from': 'human', 'value': ground_question, 'boxes_value': [region]},
                        {'from': 'gpt', 'value': refined_ground_text[max_idx]['text'],
                         'boxes_value': refined_ground_text[max_idx]['boxes_value']}
                    ],
                    'rejected_conversations':[
                        {'from': 'human', 'value': ground_question, 'boxes_value': [region]},
                        {'from': 'gpt', 'value': reject_raw_ground['text'],
                         'boxes_value': reject_raw_ground['boxes_value']},
                    ],
                    'accept_score': max_score.item(),
                    'reject_score': raw_score[min_idx].item(),
                    'image_h': height,
                    'image_w': width,
                    'raw_data': {
                        'pred_texts': pred_texts,
                        'clip_scores': clip_scores,
                        'origin_scores': origin_scores,
                        'ground_scores': ground_scores,
                        'refined_ground_text': refined_ground_text,
                    }
                }
            )
            data_count += 1

        print("construct {} data pairs for DPO training".format(data_count), flush=True)
        file_writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--query_json", type=str, required=True, help="Path to the query data file")
    parser.add_argument("--pred_json", type=str, required=True, help="Path to the pred file")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--clip_model_path", type=str, default='openai/clip-vit-large-patch14-336',
                        help="Path to the CLIP model")
    parser.add_argument("--clip_mode", type=str, default="local_image")
    parser.add_argument("--clip_score_ratio", type=float, default=0.9)
    parser.add_argument("--save_path", type=str, required=True, help="Path to the output directory")
    parser.add_argument("--anno_path", type=str, required=True, help="Path to the original annotations")
    parser.add_argument("--resume", action="store_true", help="Resume evaluation from saved results")
    args = parser.parse_args()

    evaluator = EvalRegionDescription(
        clip_model_path=args.clip_model_path,
        clip_mode=args.clip_mode,
        clip_score_ratio=args.clip_score_ratio,
        anno_path=args.anno_path,
    )
    evaluator.eval_model(
        prediction_path=args.pred_json,
        region_query_path=args.query_json,
        image_dir=args.image_dir,
        save_path=args.save_path,
        resume=args.resume
    )