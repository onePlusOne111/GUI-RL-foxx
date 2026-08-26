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

import os
import sys


def _maybe_wait_for_cursor_debugger():
    """Pause rank0 so Cursor can attach. Only when CURSOR_DEBUG=1.

    Launch (F5) does not need this — Cursor injects debugpy itself.
    Attach: start the train script with CURSOR_DEBUG=1, then run
    "Attach: GRPO rank0" in the Debug panel.
    """
    if os.environ.get("CURSOR_DEBUG", "").strip().lower() not in {"1", "true", "yes"}:
        return
    if os.environ.get("LOCAL_RANK", "0") not in {"0", ""}:
        return
    extra = os.environ.get("CURSOR_DEBUGPY_PATH", "/nfs/wyx/GUI-G1-main/.debugpy")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    import debugpy

    host = os.environ.get("CURSOR_DEBUG_HOST", "127.0.0.1")
    port = int(os.environ.get("CURSOR_DEBUG_PORT", "5678"))
    print(f"[cursor-debug] rank0 listening on {host}:{port}; attach from Cursor now", flush=True)
    debugpy.listen((host, port))
    debugpy.wait_for_client()
    print("[cursor-debug] debugger attached", flush=True)


_maybe_wait_for_cursor_debugger()

import re
import ast
import json
import torch
from datetime import datetime
from copy import copy
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image
from torch.utils.data import Dataset
from transformers import Qwen2VLForConditionalGeneration

from open_r1.click_metrics import parse_click_xy, point_in_bbox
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

# Re-export the shared parser so reward functions and the trainer stay in lockstep
# with eval_text_click_acc.py (last `"coordinate":[X,Y]` in the last <answer> block).
_COORD_RE = re.compile(
    r'"coordinate"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
)


def _predicted_click(content, img=None):
    """Predicted click (x, y). Prefers Gemma4 coordinate tokens; else bbox center."""
    xy = parse_click_xy(content)
    if xy is not None:
        return xy
    bbox_2d = extract_bbox(content, img)
    return (bbox_2d[0] + bbox_2d[2]) / 2.0, (bbox_2d[1] + bbox_2d[3]) / 2.0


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
    monitor_funcs: list[str] = field(
        default_factory=list,
        metadata={
            "help": "Reward functions to score and log for observation only (same names as "
            "`reward_funcs`, e.g. 'hit' 'distance'). They are excluded from the reward sum, "
            "so they never affect the advantage."
        },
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
    eval_dataset_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "Eval jsonl or yaml (same schema as training). Used when --eval_strategy is not 'no'."
        },
    )
    eval_image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Image root for eval. Defaults to --image_root."},
    )
    eval_bbox_parquet: Optional[str] = field(
        default=(
            "/nfs/yuanxinting/data/MolmoPoint-GUISyn/"
            "mobile/mobile/validation-00000-of-00001.parquet"
        ),
        metadata={
            "help": "Parquet used to attach target_bbox when the eval jsonl only has "
            "target_coordinate (same source as eval_text_click_acc.py)."
        },
    )
    eval_max_samples: Optional[int] = field(
        default=None,
        metadata={"help": "If set, only the first N eval samples are used (smoke tests)."},
    )

@dataclass
class GRPOModelConfig(ModelConfig):
    freeze_vision_modules: bool = False


class SwanlabRawCallback(__import__("transformers").TrainerCallback):
    """Log metrics to swanlab with sectioned keys (verl-style dashboard groups),
    bypassing HF rewrite_logs' forced "train/" prefix on EVERYTHING.

    Key mapping -> swanlab sections:
      loss/grad_norm/lr/epoch/clip_ratio/reward/reward_std -> train/
      rewards/<fn>_reward                              -> reward/<fn>
      rollout/... reward/...                           -> kept as-is (already sectioned)
    """

    _CORE_MAP = {
        "loss": "train/loss",
        "grad_norm": "train/grad_norm",
        "learning_rate": "train/learning_rate",
        "epoch": "train/epoch",
        "clip_ratio": "train/clip_ratio",
        "reward": "train/reward",
        "reward_std": "train/reward_std",
    }

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or not state.is_world_process_zero:
            return
        try:
            import swanlab
            payload = {}
            for k, v in logs.items():
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    continue
                if k in self._CORE_MAP:
                    payload[self._CORE_MAP[k]] = float(v)
                elif k == "completion_length":
                    payload["rollout/completion_length_mean"] = float(v)
                elif k.startswith("rewards/") and k.endswith("_reward"):
                    payload[f"reward/{k[len('rewards/'):-len('_reward')]}"] = float(v)
                elif k.startswith("eval_"):
                    payload[f"eval/{k[len('eval_'):]}"] = float(v)
                else:
                    payload[k] = float(v)
            if payload:
                swanlab.log(payload, step=state.global_step)
        except Exception as e:
            print(f"[swanlab-raw] log failed: {e}")


def _patch_deepspeed_resume_without_engine_state():
    """`--save_only_model` checkpoints have no DeepSpeed `global_step*` / scheduler.pt.

    HuggingFace still tries to load those files when DeepSpeed is on. Skip the
    missing pieces; PEFT weights are restored separately and the LR schedule is
    advanced by `_RestoreLrCallback`.
    """
    import glob
    import transformers.trainer as hf_trainer

    orig_ds_load = hf_trainer.deepspeed_load_checkpoint

    def _safe_ds_load(deepspeed_engine, checkpoint_path, load_module_strict=True):
        if glob.glob(f"{checkpoint_path}/global_step*"):
            return orig_ds_load(deepspeed_engine, checkpoint_path, load_module_strict)
        print(
            f"[resume] No DeepSpeed engine state under {checkpoint_path}; "
            "skip optimizer restore (save_only_model)."
        )

    hf_trainer.deepspeed_load_checkpoint = _safe_ds_load

    orig_optim_sched = hf_trainer.Trainer._load_optimizer_and_scheduler

    def _safe_optim_sched(self, checkpoint):
        if checkpoint is None:
            return
        sched_path = os.path.join(checkpoint, "scheduler.pt")
        if self.is_deepspeed_enabled and not os.path.isfile(sched_path):
            print(f"[resume] No scheduler.pt in {checkpoint}; keep freshly created scheduler.")
            return
        return orig_optim_sched(self, checkpoint)

    hf_trainer.Trainer._load_optimizer_and_scheduler = _safe_optim_sched


class _RestoreLrCallback(__import__("transformers").TrainerCallback):
    """Advance a freshly created scheduler to the resumed global_step."""

    def __init__(self, global_step: int):
        self.global_step = global_step
        self._done = False

    def on_train_begin(self, args, state, control, lr_scheduler=None, **kwargs):
        if self._done or lr_scheduler is None or self.global_step <= 0:
            return
        last_epoch = int(getattr(lr_scheduler, "last_epoch", 0) or 0)
        if last_epoch < 0:
            last_epoch = 0
        if last_epoch >= self.global_step:
            self._done = True
            return
        for _ in range(self.global_step - last_epoch):
            lr_scheduler.step()
        lr = None
        if hasattr(lr_scheduler, "get_last_lr"):
            try:
                lr = lr_scheduler.get_last_lr()[0]
            except Exception:
                lr = None
        print(f"[resume] Advanced LR scheduler to step {self.global_step}" + (f" (lr={lr})" if lr is not None else ""))
        self._done = True


def _load_peft_adapter_weights(trainer, resume_ckpt: str):
    model = trainer.model
    if not hasattr(model, "load_adapter"):
        print(f"[resume] Model has no load_adapter; skip PEFT weight load from {resume_ckpt}")
        return
    adapter_name = getattr(model, "active_adapter", "default")
    if isinstance(adapter_name, (list, tuple)):
        adapter_name = adapter_name[0]
    print(f"[resume] Loading PEFT adapter '{adapter_name}' from {resume_ckpt}")
    model.load_adapter(resume_ckpt, adapter_name, is_trainable=True)


def _read_json_records(json_path: str) -> list:
    if json_path.endswith(".jsonl"):
        records = []
        with open(json_path, "r") as json_file:
            for line in json_file:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    if json_path.endswith(".json"):
        with open(json_path, "r") as json_file:
            return json.load(json_file)
    raise ValueError(f"Unsupported file type: {json_path}")


def _attach_target_bbox_from_parquet(records: list, parquet_path: str) -> None:
    """Fill missing `target_bbox` from parquet, matching eval_text_click_acc.py."""
    need = [r for r in records if "target_bbox" not in r and "episode_id" in r and "step_id" in r]
    if not need:
        return
    if not parquet_path or not os.path.isfile(parquet_path):
        # Mixed datasets (e.g. partially annotated lcx data) may legitimately lack targets on
        # some rows; the loader branches resample those. Only a fully unannotated dataset is fatal.
        if any("target_bbox" in r for r in records):
            print(f"Warning: {len(need)}/{len(records)} samples lack target_bbox and no parquet given; "
                  f"they will be resampled at load time.")
            return
        raise FileNotFoundError(
            f"{len(need)} samples lack target_bbox and parquet is missing: {parquet_path}"
        )
    from io import BytesIO
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["id", "image", "annotation"])
    episodes = {}
    for row in table.to_pylist():
        with Image.open(BytesIO(row["image"]["bytes"])) as im:
            w, h = im.size
        episodes[str(row["id"])] = (w, h, row.get("annotation") or [])

    def _norm(v, size):
        return float(v) / float(size) * 1000.0

    missing = []
    for rec in need:
        info = episodes.get(str(rec["episode_id"]))
        if info is None:
            missing.append(rec.get("id", rec["episode_id"]))
            continue
        w, h, anns = info
        idx = int(rec["step_id"]) - 1
        if idx < 0 or idx >= len(anns):
            missing.append(rec.get("id", rec["episode_id"]))
            continue
        ann = anns[idx]
        xc, yc = float(ann["x_center"]), float(ann["y_center"])
        bw, bh = float(ann["width"]), float(ann["height"])
        rec["target_bbox"] = [
            _norm(xc - bw / 2, w),
            _norm(yc - bh / 2, h),
            _norm(xc + bw / 2, w),
            _norm(yc + bh / 2, h),
        ]
    if missing:
        raise KeyError(f"Could not attach target_bbox for {len(missing)} samples, e.g. {missing[:3]}")
    print(f"Attached target_bbox for {len(need)} samples from {parquet_path}")


class LazySupervisedDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        script_args: GRPOScriptArguments,
        max_samples: Optional[int] = None,
        bbox_parquet: Optional[str] = None,
        strict_images: bool = False,
    ):
        super(LazySupervisedDataset, self).__init__()
        self.script_args = script_args
        self.strict_images = strict_images
        self.list_data_dict = []

        if data_path.endswith(".yaml"):
            with open(data_path, "r") as file:
                yaml_data = yaml.safe_load(file)
                datasets = yaml_data.get("datasets")

                for data in datasets:
                    json_path = data.get("json_path")
                    sampling_strategy = data.get("sampling_strategy", "all")
                    sampling_number = None
                    cur_data_dict = _read_json_records(json_path)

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
        elif data_path.endswith(".jsonl") or data_path.endswith(".json"):
            self.list_data_dict = _read_json_records(data_path)
            print(f"Loaded {len(self.list_data_dict)} samples from {data_path}")
        else:
            raise ValueError(f"Unsupported file type: {data_path}")

        _attach_target_bbox_from_parquet(self.list_data_dict, bbox_parquet)
        if max_samples is not None:
            self.list_data_dict = self.list_data_dict[: int(max_samples)]
            print(f"Using first {len(self.list_data_dict)} samples (eval_max_samples={max_samples})")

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

        # --- lcx multi-turn 3-screenshot Tap-grounding data (0731 text protocol) ---
        # Trigger: multi-turn messages (history) + target_bbox. Aligns with SFT inference:
        # history assistant think stripped (swift `_remove_history_thinking`), `<image>`
        # string placeholders converted to image content blocks, gold assistant dropped.
        if "messages" in example and "action_name" in example:
            while True:
                ok = ("messages" in example and "action_name" in example
                      and "target_bbox" in example
                      and "images" in example
                      and all(os.path.exists(os.path.join(image_root, p_)) for p_ in example["images"]))
                if ok:
                    break
                if self.strict_images and "target_bbox" in example:
                    raise FileNotFoundError(str(example.get("images")))
                new_index = random.randint(0, len(self.list_data_dict) - 1)
                example = self.list_data_dict[new_index]
                if not ("messages" in example and "action_name" in example):
                    continue  # resampled a non-lcx sample; keep looking

            img_paths = [os.path.join(image_root, p_) for p_ in example["images"]]
            imgs = [Image.open(p_).convert("RGB") for p_ in img_paths]

            prompt = []
            n_placeholders = 0
            for m in example["messages"][:-1]:  # drop the final gold assistant
                role, c = m.get("role"), m.get("content", "")
                if role == "assistant" and isinstance(c, str):
                    c = c.split("</think>")[-1].strip()  # strip history think (inference convention)
                if role == "user" and isinstance(c, str) and "<image>" in c:
                    blocks = []
                    for k, part in enumerate(c.split("<image>")):
                        if k > 0:
                            blocks.append({"type": "image"})
                            n_placeholders += 1
                        if part:
                            blocks.append({"type": "text", "text": part})
                    c = blocks
                prompt.append({"role": role, "content": c})
            if n_placeholders != len(imgs):
                if n_placeholders < len(imgs):
                    imgs = imgs[:n_placeholders]
                    img_paths = img_paths[:n_placeholders]
                else:
                    print(f"Warning: {n_placeholders} image placeholders but only {len(imgs)} images for {example.get('id')}")
            return {
                "images": imgs,
                "image_paths": img_paths,
                "image_path": img_paths[-1],
                "episode_id": example.get("episode_id"),
                "step_id": example.get("step_id"),
                "solution": example["target_bbox"],
                "rate": 1.0,
                "prompt": prompt,
            }

        # --- New format: MolmoPoint-GUISyn gemma4 point data ---
        # Each sample has `messages` (system/user/assistant), `images` (rel path),
        # `target_coordinate` [x, y] and `target_bbox` [x1, y1, x2, y2] (0-1000).
        if "messages" in example and ("target_bbox" in example or "target_coordinate" in example):
            image_rel = example["images"][0]
            image_path = os.path.join(image_root, image_rel)
            while not os.path.exists(image_path):
                if self.strict_images:
                    raise FileNotFoundError(image_path)
                print(f"Warning: Image {image_path} not found, randomly selecting another image")
                new_index = random.randint(0, len(self.list_data_dict) - 1)
                example = self.list_data_dict[new_index]
                image_rel = example["images"][0]
                image_path = os.path.join(image_root, image_rel)
            image = Image.open(image_path).convert("RGB")

            sys_content = ""
            usr_text = ""
            for m in example["messages"]:
                if m.get("role") == "system":
                    sys_content = m.get("content", "")
                elif m.get("role") == "user":
                    usr_text = m.get("content", "")
            # Drop the leading <image> placeholder; the image is provided as a content block.
            usr_text = usr_text.replace("<image>", "", 1).strip()

            prompt = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": usr_text},
                ]},
            ]
            return {
                "image": image,
                "image_path": image_path,
                "solution": example["target_bbox"],
                "rate": 1.0,
                "prompt": prompt,
            }

        if 'image' in example:
            image_path = os.path.join(image_root, example['image'])
            while not os.path.exists(image_path):
                if self.strict_images:
                    raise FileNotFoundError(image_path)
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
    """1.0 if the predicted click is inside the GT bbox, else 0.0.

    Gemma4 point completions use `"coordinate":[X,Y]` in 0-1000 space (same as GT
    `target_bbox`). Legacy bbox completions fall back to the extracted-box center.
    """
    images = kwargs.get("image")
    contents = [completion[0]["content"] for completion in completions]
    if images is None:
        images = [None] * len(contents)
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, img in zip(contents, solution, images):
        reward = 0.0
        try:
            xy = parse_click_xy(content)
            if xy is None:
                xy = _predicted_click(content, img)
            if point_in_bbox(xy, sol):
                reward += 1.0
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            if log_path:
                with open(log_path.replace('.txt', '_hit.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} hit reward: {reward} -------------\n")
                    f.write(f"Content: {content}\n")
                    f.write(f"Solution: {sol}\n")
    return rewards


def distance_reward(completions, solution, **kwargs):
    """1 - (L2 from predicted-box center to GT-box center) / image diagonal.

    Logged as a diagnostic; when used as a GRPO reward it is raw distance (lower
    is closer). Same predicted point as `hit_reward`.
    """
    images = kwargs.get("image")
    contents = [completion[0]["content"] for completion in completions]
    if images is None:
        images = [None] * len(contents)
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol, img in zip(contents, solution, images):
        reward = 0.0
        try:
            x, y = _predicted_click(content, img)
            cx, cy = (float(sol[0]) + float(sol[2])) / 2.0, (float(sol[1]) + float(sol[3])) / 2.0
            reward = math.hypot(x - cx, y - cy)
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            if log_path:
                with open(log_path.replace('.txt', '_distance.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} distance reward: {reward} -------------\n")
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


# ----------------------- Gemma4 point-grounding rewards -----------------------
# Target output format (must match the eval STRICT_RE byte-for-byte):
#   <answer>do(name="Tap", arguments = {"coordinate":[X,Y]})</answer>
# with X,Y integers in [0, 1000] (0-1000 normalized grid, top-left origin).
# GT is a bbox `target_bbox = [x1, y1, x2, y2]` (0-1000); the reward is SE-GUI's
# point-vs-box logic: inside-box binary + quadratic decay to the box center.
_ANSWER_FORMAT_RE = re.compile(
    r'<answer>do\(name="Tap", arguments = \{"coordinate":\['
    r'(0|[1-9][0-9]{0,2}|1000),(0|[1-9][0-9]{0,2}|1000)'
    r'\]\}\)</answer>'
)
# Looser parser used to extract the predicted coordinate even when the surrounding
# format is imperfect (e.g. trailing text / a thinking-channel prefix), so the
# dense point reward still provides a learning signal.

# Fixed scale (in [0,1] image space; 0.05 = 50px on the 0-1000 grid) for the point
# reward's quadratic decay to the box center. Replaces SE-GUI's flat corner-distance
# normalization (~1.13), which left reward_std ~1e-4 and gave GRPO no signal.
_POINT_DECAY_SCALE = 0.1
# τ for r_near in point_reward_new2: decay length as a fraction of the GT-box
# diagonal. Suggested starting range is [0.05, 0.20].
_GROUND_NEAR_TAU = 0.15
_GROUND_EPS = 1e-8


def format_reward(completions, **kwargs):
    """0.1 if the completion ends with a strictly formatted answer block.

    SFT-aligned completions are `reasoning.<answer>do(...)</answer>` — free
    reasoning before the answer is allowed, but the answer block itself must
    match the strict eval format and close the completion (nothing after it
    except whitespace).
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    for content in contents:
        match = _ANSWER_FORMAT_RE.search(content)
        ok = match is not None and content[match.end():].strip() == ""
        rewards.append(0.1 if ok else 0.0)
    return rewards


def point_reward(completions, solution, **kwargs):
    """SE-GUI point-vs-box reward, adapted to the <answer>/0-1000 format, scaled to [0, 0.9].

    `solution` is the GT bbox `target_bbox = [x1, y1, x2, y2]` in 0-1000 space.
    Math (ported from SE-GUI qwen_module.point_reward, in normalized [0,1] space):
        base      = 1.0 if predicted point is inside the GT box else 0.0
        decay     = 1 - (d/max_corner_d)^2   if d <= 1 else 0
                    (d = distance pred->box-center; max_corner_d = farthest image corner from center)
        raw       = base + decay            # SE-GUI native, range [0, 2]
        reward    = 0.45 * raw              # scaled so point maxes at 0.9 (coeff 0.9 / 2)
    Format coefficient is 0.1 (see format_reward); total reward maxes at 1.0.
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol in zip(contents, solution):
        reward = 0.0
        try:
            x1, y1, x2, y2 = (float(v) for v in sol[:4])
            m = _COORD_RE.search(content)
            if m is not None:
                # normalize everything to [0,1] image space
                nx, ny = float(m.group(1)) / 1000.0, float(m.group(2)) / 1000.0
                bx1, by1, bx2, by2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
                # SE-GUI base: inside-box binary
                base = 1.0 if (bx1 <= nx <= bx2 and by1 <= ny <= by2) else 0.0
                # SE-GUI decay: quadratic falloff to the box center. Sharpened with a
                # fixed 50px scale (see _POINT_DECAY_SCALE) instead of the flat
                # corner-distance normalization, so small prediction errors actually
                # move the reward and GRPO gets a usable signal.
                ncx, ncy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                d = math.hypot(nx - ncx, ny - ncy)  # distance to box center in [0,1]
                decay = max(0.0, 1.0 - (d / _POINT_DECAY_SCALE) ** 2)
                reward = 0.45 * (base + decay)
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            if log_path:
                with open(log_path.replace('.txt', '_point.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} point reward: {reward} -------------\n")
                    f.write(f"Content: {content}\n")
                    f.write(f"GT bbox: {sol}\n")
    return rewards


def point_reward_new(completions, solution, **kwargs):
    """SE-GUI point-vs-box reward, adapted to the <answer>/0-1000 format, scaled to [0, 0.9].

    `solution` is the GT bbox `target_bbox = [x1, y1, x2, y2]` in 0-1000 space.
    Math (SE-GUI paper Eq. 3; official code used 1-(d/dmax)^2 instead):
        base      = 1.0 if predicted point is inside the GT box else 0.0
        decay     = (1 - d/dmax)^2          # clipped at 0 when d > dmax
                    (d = distance pred->box-center;
                     dmax = farthest image corner from center)
        raw       = base + decay            # SE-GUI native, range [0, 2]
        reward    = 0.45 * raw              # scaled so point maxes at 0.9 (coeff 0.9 / 2)
    Format coefficient is 0.1 (see format_reward); total reward maxes at 1.0.
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol in zip(contents, solution):
        reward = 0.0
        try:
            x1, y1, x2, y2 = (float(v) for v in sol[:4])
            m = _COORD_RE.search(content)
            if m is not None:
                # normalize everything to [0,1] image space
                nx, ny = float(m.group(1)) / 1000.0, float(m.group(2)) / 1000.0
                bx1, by1, bx2, by2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
                # SE-GUI base: inside-box binary
                base = 1.0 if (bx1 <= nx <= bx2 and by1 <= ny <= by2) else 0.0
                # SE-GUI paper decay: (1 - d/dmax)^2, dmax = farthest image corner
                # from the box center. Clip at 0 when d > dmax so the U-shape of
                # (1-x)^2 for x>1 cannot reward far-away clicks.
                ncx, ncy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                d1 = math.hypot(ncx - 0.0, ncy - 0.0)
                d2 = math.hypot(ncx - 1.0, ncy - 0.0)
                d3 = math.hypot(ncx - 0.0, ncy - 1.0)
                d4 = math.hypot(ncx - 1.0, ncy - 1.0)
                max_d = max(d1, d2, d3, d4)
                d = math.hypot(nx - ncx, ny - ncy)
                d_normalized = d / max_d if max_d > 0 else 0.0
                decay = max(0.0, 1.0 - d_normalized) ** 2
                reward = 0.45 * (base + decay)
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            if log_path:
                with open(log_path.replace('.txt', '_point.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} point reward: {reward} -------------\n")
                    f.write(f"Content: {content}\n")
                    f.write(f"GT bbox: {sol}\n")
    return rewards


def point_reward_new2(completions, solution, **kwargs):
    """Grounding reward: 0.7 r_hit + 0.25 r_center + 0.05 r_near.

    `solution` is the GT bbox `target_bbox = [x_min, y_min, x_max, y_max]` in 0-1000 space.
    Predicted point p = (x_pred, y_pred) from `"coordinate":[X,Y]`.

        r_hit     = I[p ∈ B]
        ρ(p, B)   = max(2|x_pred-x0|/(w+ε), 2|y_pred-y0|/(h+ε))
        r_center  = I[p ∈ B] * max(0, 1 - ρ(p, B))
        d_box     = Euclidean distance from p to the box (0 if inside)
        r_near    = (1 - I[p ∈ B]) * exp(-d_box / (τ L + ε))
                    L = box diagonal √(w²+h²), τ = _GROUND_NEAR_TAU
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol in zip(contents, solution):
        reward = 0.0
        try:
            x_min, y_min, x_max, y_max = (float(v) for v in sol[:4])
            m = _COORD_RE.search(content)
            if m is not None:
                x_pred, y_pred = float(m.group(1)), float(m.group(2))
                w = x_max - x_min
                h = y_max - y_min
                x0 = (x_min + x_max) / 2.0
                y0 = (y_min + y_max) / 2.0
                box_diag = math.hypot(w, h)
                hit = 1.0 if (x_min <= x_pred <= x_max and y_min <= y_pred <= y_max) else 0.0

                rho = max(
                    2.0 * abs(x_pred - x0) / (w + _GROUND_EPS),
                    2.0 * abs(y_pred - y0) / (h + _GROUND_EPS),
                )
                r_center = hit * max(0.0, 1.0 - rho)

                dx = max(x_min - x_pred, 0.0, x_pred - x_max)
                dy = max(y_min - y_pred, 0.0, y_pred - y_max)
                d_box = math.hypot(dx, dy)
                r_near = (1.0 - hit) * math.exp(
                    -d_box / (_GROUND_NEAR_TAU * box_diag + _GROUND_EPS)
                )

                reward = 0.9 * (0.6 * hit + 0.2 * r_center + 0.2 * r_near)
        except Exception:
            pass

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            if log_path:
                with open(log_path.replace('.txt', '_point.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} point_new2 reward: {reward} -------------\n")
                    f.write(f"Content: {content}\n")
                    f.write(f"GT bbox: {sol}\n")
    return rewards


reward_funcs_registry = {
    "hit": hit_reward,
    "distance": distance_reward,
    'iou': iou_reward,
    'box': box_reward,
    "format": format_reward,
    "point": point_reward,
    "point_new": point_reward_new,
    "point_new2": point_reward_new2,
}

def main(script_args, training_args, model_args):
    global BOX_FORMAT
    BOX_FORMAT = select_box_format(model_args.model_name_or_path)
    print("box format:", BOX_FORMAT)

    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    print("reward_funcs:", reward_funcs)

    unknown_mon = [f for f in script_args.monitor_funcs if f not in reward_funcs_registry]
    if unknown_mon:
        raise ValueError(
            f"Unknown --monitor_funcs {unknown_mon}; known: {sorted(reward_funcs_registry)}"
        )
    monitor_funcs = [reward_funcs_registry[func] for func in script_args.monitor_funcs]
    print("monitor_funcs (logged only, excluded from advantage):", monitor_funcs)

    # Load the dataset
    dataset = LazySupervisedDataset(script_args.dataset_name, script_args)

    eval_dataset = None
    if training_args.eval_strategy != "no":
        eval_path = script_args.eval_dataset_name
        if not eval_path:
            raise ValueError("--eval_strategy is not 'no', so --eval_dataset_name is required")
        eval_script_args = copy(script_args)
        if script_args.eval_image_root:
            eval_script_args.image_root = script_args.eval_image_root
        eval_dataset = LazySupervisedDataset(
            eval_path,
            eval_script_args,
            max_samples=script_args.eval_max_samples,
            bbox_parquet=script_args.eval_bbox_parquet,
            strict_images=True,
        )
        print(f"eval_dataset: {len(eval_dataset)} samples from {eval_path}")

    trainer_cls = Qwen2VLGRPOTrainer
    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        monitor_funcs=monitor_funcs,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        peft_config=get_peft_config(model_args),
        freeze_vision_modules=model_args.freeze_vision_modules,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        dtype=model_args.dtype,
    )

    # ---- swanlab: fully mirror verl's Tracking (rl_autoglm) ----
    # login -> init(project, experiment_name, config, logdir, mode). A custom
    # callback then logs RAW keys (no rewrite_logs "train/" prefix), so swanlab
    # groups metrics into verl-style sections (rollout/, reward/).
    _report_to = getattr(training_args, "report_to", None) or []
    if os.environ.get("LOCAL_RANK", "0") == "0" and os.environ.get("SWANLAB_API_KEY"):
        trainer.add_callback(SwanlabRawCallback())
        try:
            import swanlab
            _key = os.environ.get("SWANLAB_API_KEY", None)
            if _key:
                swanlab.login(_key)  # verl tracking.py: overwrite previous login
            swanlab.init(
                project="gemma4_point_rl",  # do NOT set SWANLAB_PROJECT env (swanlab 0.9.4 pydantic bug)
                experiment_name=getattr(training_args, "run_name", None) or "grpo",
                config={
                    "FRAMEWORK": "gui-g1-grpo",
                    "model": model_args.model_name_or_path,
                    "dataset": script_args.dataset_name,
                    "eval_dataset": script_args.eval_dataset_name,
                    "reward_funcs": script_args.reward_funcs,
                    "monitor_funcs": script_args.monitor_funcs,
                    "lr": training_args.learning_rate,
                    "num_generations": training_args.num_generations,
                    "temperature": training_args.temperature,
                    "per_device_train_batch_size": training_args.per_device_train_batch_size,
                    "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                    "use_peft": model_args.use_peft,
                    "lora_r": model_args.lora_r,
                    "lora_alpha": model_args.lora_alpha,
                },
                logdir=os.environ.get("SWANLAB_LOG_DIR", "swanlog"),
                mode=os.environ.get("SWANLAB_MODE", "cloud"),
            )
            print("[swanlab] pre-init done (verl-style)")
        except Exception as e:
            print(f"[swanlab] pre-init failed: {e}")

    # Train and push the model to the Hub
    resume_ckpt = getattr(training_args, "resume_from_checkpoint", None)
    if resume_ckpt:
        print(f"Resuming training from checkpoint: {resume_ckpt}")
        _load_peft_adapter_weights(trainer, resume_ckpt)
        _patch_deepspeed_resume_without_engine_state()
        state_path = os.path.join(resume_ckpt, "trainer_state.json")
        resume_step = 0
        if os.path.isfile(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                resume_step = int(json.load(f).get("global_step", 0) or 0)
        if resume_step > 0:
            trainer.add_callback(_RestoreLrCallback(resume_step))
        trainer.train(resume_from_checkpoint=resume_ckpt)
    else:
        trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, GRPOModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
