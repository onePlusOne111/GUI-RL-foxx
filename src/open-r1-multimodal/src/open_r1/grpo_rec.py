# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9501))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass

import os
import re
import ast
import json
import torch
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image
from torch.utils.data import Dataset
from transformers import Qwen2VLForConditionalGeneration

from open_r1.trainer import Qwen2VLGRPOTrainer, GRPOConfig
from trl import ModelConfig, ScriptArguments, TrlParser, get_peft_config
from transformers import TrainingArguments
import yaml
import json
import random
import math

def parse_json(json_output):
    # Parsing out the markdown fencing
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line == "```json":
            json_output = "\n".join(lines[i+1:])  # Remove everything before "```json"
            json_output = json_output.split("```")[0]  # Remove everything after the closing "```"
            break  # Exit the loop once "```json" is found
    return json_output


@dataclass(frozen=True)
class BoxFormat:
    """How a model family asks for and reports grounding boxes.

    Ground truth is always stored as pixel `[x1, y1, x2, y2]`, so completions have to be
    translated into that convention before any reward is computed.
    """

    question_template: str
    json_keys: tuple           # candidate JSON keys holding the box, in priority order
    axis_order: str            # "xyxy" or "yxyx"
    coord_range: Optional[float]  # normalization grid, or None when already in pixels


QWEN_BOX_FORMAT = BoxFormat(
    question_template="Grounding instruction is: {}. Report the bbox coordinates in JSON format.",
    json_keys=("bbox_2d",),
    axis_order="xyxy",
    coord_range=1000.0,
)

# Gemma 4 follows the PaliGemma/Gemma convention: `box_2d` as [ymin, xmin, ymax, xmax] on a
# 0-1000 grid. Without naming the key explicitly the model answers with a `point` instead.
GEMMA_BOX_FORMAT = BoxFormat(
    question_template=(
        "Grounding instruction is: {}. Report the bounding box coordinates in JSON format "
        'as a list of objects with a "box_2d" key.'
    ),
    json_keys=("box_2d", "bbox_2d"),
    axis_order="yxyx",
    coord_range=1000.0,
)

BOX_FORMAT = QWEN_BOX_FORMAT  # overwritten in `main` to match the checkpoint being trained


def select_box_format(model_name_or_path: str) -> BoxFormat:
    if "gemma" in model_name_or_path.lower():
        return GEMMA_BOX_FORMAT
    return QWEN_BOX_FORMAT


def extract_bbox(content, image):
    """Parse a predicted box from a completion and express it in `image` pixel coordinates."""
    prediction = ast.literal_eval(parse_json(content))
    if isinstance(prediction, dict):
        prediction = [prediction]
    entry = prediction[0]
    for key in BOX_FORMAT.json_keys:
        if key in entry:
            box = [float(v) for v in entry[key]]
            break
    else:
        raise KeyError(f"No box key among {BOX_FORMAT.json_keys} in {entry}")

    if BOX_FORMAT.axis_order == "yxyx":
        box = [box[1], box[0], box[3], box[2]]
    if BOX_FORMAT.coord_range is None:
        return box
    scale_w = image.width / BOX_FORMAT.coord_range
    scale_h = image.height / BOX_FORMAT.coord_range
    return [box[0] * scale_w, box[1] * scale_h, box[2] * scale_w, box[3] * scale_h]



# ----------------------- Main Script -----------------------
@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the image"},
    )

@dataclass
class GRPOModelConfig(ModelConfig):
    freeze_vision_modules: bool = False

class LazySupervisedDataset(Dataset):
    def __init__(self, data_path: str, script_args: GRPOScriptArguments):
        super(LazySupervisedDataset, self).__init__()
        self.script_args = script_args
        self.list_data_dict = []

        if data_path.endswith(".yaml"):
            with open(data_path, "r") as file:
                yaml_data = yaml.safe_load(file)
                datasets = yaml_data.get("datasets")

                for data in datasets:
                    json_path = data.get("json_path")
                    sampling_strategy = data.get("sampling_strategy", "all")
                    sampling_number = None

                    if json_path.endswith(".jsonl"):
                        cur_data_dict = []
                        with open(json_path, "r") as json_file:
                            for line in json_file:
                                cur_data_dict.append(json.loads(line.strip()))
                    elif json_path.endswith(".json"):
                        with open(json_path, "r") as json_file:
                            cur_data_dict = json.load(json_file)
                    else:
                        raise ValueError(f"Unsupported file type: {json_path}")

                    if ":" in sampling_strategy:
                        sampling_strategy, sampling_number = sampling_strategy.split(":")
                        if "%" in sampling_number:
                            sampling_number = math.ceil(int(sampling_number.split("%")[0]) * len(cur_data_dict) / 100)
                        else:
                            sampling_number = int(sampling_number)

                    # Apply the sampling strategy
                    if sampling_strategy == "first" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[:sampling_number]
                    elif sampling_strategy == "end" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[-sampling_number:]
                    elif sampling_strategy == "random" and sampling_number is not None:
                        random.shuffle(cur_data_dict)
                        cur_data_dict = cur_data_dict[:sampling_number]
                    print(f"Loaded {len(cur_data_dict)} samples from {json_path}")
                    self.list_data_dict.extend(cur_data_dict)
        else:
            raise ValueError(f"Unsupported file type: {data_path}")

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        # Format into conversation
        def make_conversation(example):
            SYSTEM_PROMPT = example.get("system_prompt", "")
            return {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": example["problem"]},
                ],
            }
        def make_conversation_image(example):
            return {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": BOX_FORMAT.question_template.format(example["problem"])},
                        ],
                    },
                ],
            }

        example = self.list_data_dict[i]
        image_root = self.script_args.image_root
        if 'image' in example:
            image_path = os.path.join(image_root, example['image'])
            while not os.path.exists(image_path):
                print(f"Warning: Image {image_path} not found, randomly selecting another image")
                new_index = random.randint(0, len(self.list_data_dict)-1)
                example = self.list_data_dict[new_index]
                image_path = os.path.join(image_root, example['image'])
            image = Image.open(image_path).convert("RGB")
        else:
            image = None

        return {
            'image': image,
            'problem': example['problem'],
            'solution': example['solution'],
            'rate': example['rate'],
            'prompt': make_conversation_image(example)['prompt'] if 'image' in example else make_conversation(example)['prompt'],
        }

def iou_reward(completions, solution, **kwargs):
    def iou(box1, box2):
        inter_x1 = max(box1[0], box2[0])
        inter_y1 = max(box1[1], box2[1])
        inter_x2 = min(box1[2]-1, box2[2]-1)
        inter_y2 = min(box1[3]-1, box2[3]-1)
        if inter_x1 < inter_x2 and inter_y1 < inter_y2:
            inter = (inter_x2-inter_x1+1)*(inter_y2-inter_y1+1)
        else:
            inter = 0
        union = (box1[2]-box1[0])*(box1[3]-box1[1]) + (box2[2]-box2[0])*(box2[3]-box2[1]) - inter
        return float(inter)/union
    
    images = kwargs['image']
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, img in zip(contents, solution, images):
        reward = 0.0
        try:
            bbox_2d = extract_bbox(content, img)
            # TODO: set alpha
            reward += 0.25*iou(bbox_2d, sol)
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path.replace('.txt', '_iou.txt'), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} iou reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Solution: {sol}\n")
    return rewards


def hit_reward(completions, solution, **kwargs):
    
    def is_point_inside_bbox(x, y, bbox):
        x_min, y_min, x_max, y_max = bbox

        if x_min <= x <= x_max and y_min <= y <= y_max:
            return True
        return False

    images = kwargs['image']
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, img in zip(contents, solution, images):
        reward = 0.0
        try:
            bbox_2d = extract_bbox(content, img)
            x, y = (bbox_2d[0] + bbox_2d[2])/2, (bbox_2d[1] + bbox_2d[3])/2
            if is_point_inside_bbox(x, y, sol) is True:
                reward += 1.0
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path.replace('.txt', '_hit.txt'), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} hit reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Solution: {sol}\n")
    return rewards


def box_reward(completions, solution, **kwargs):

    images = kwargs['image']
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, img in zip(contents, solution, images):
        reward = 0.0
        try:
            bbox_2d = extract_bbox(content, img)
            x1 = 1-abs(sol[0] - bbox_2d[0])/img.width
            y1 = 1-abs(sol[1] - bbox_2d[1])/img.height
            x2 = 1-abs(sol[2] - bbox_2d[2])/img.width
            y2 = 1-abs(sol[3] - bbox_2d[3])/img.height
            # TODO: Set beta
            reward += 0.125 * 4/(1/x1+1/x2+1/y1+1/y2)
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path.replace('.txt', '_iou.txt'), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} iou reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Solution: {sol}\n")
    return rewards


reward_funcs_registry = {
    "hit": hit_reward,
    'iou': iou_reward,
    'box': box_reward
}

def main(script_args, training_args, model_args):
    global BOX_FORMAT
    BOX_FORMAT = select_box_format(model_args.model_name_or_path)
    print("box format:", BOX_FORMAT)

    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    print("reward_funcs:", reward_funcs)

    # Load the dataset
    dataset = LazySupervisedDataset(script_args.dataset_name, script_args)

    trainer_cls = Qwen2VLGRPOTrainer
    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        freeze_vision_modules=model_args.freeze_vision_modules,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        dtype=model_args.dtype,
    )

    # Train and push the model to the Hub
    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, GRPOModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
