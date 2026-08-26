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

import gc
import os
import re
import textwrap
from collections import defaultdict
from typing import Any, Callable, Optional, Union, Sized

import torch
import torch.utils.data
import transformers
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (
    AriaForConditionalGeneration,
    AriaProcessor,
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url

from accelerate.utils import is_peft_model, set_seed
import PIL.Image

import copy
from torch.utils.data import Sampler
import warnings

if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_wandb_available():
    import wandb

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

# Processor outputs that are consumed by `generate`/`forward` but must not be forwarded as
# extra multimodal kwargs, since the trainer manages them explicitly.
TOKEN_INPUT_KEYS = ("input_ids", "attention_mask")

# Processor outputs aligned one-to-one with the token sequence. They describe the prompt only,
# so they have to be extended once completions are appended (completions are always text).
SEQUENCE_ALIGNED_KEYS = ("token_type_ids", "mm_token_type_ids")


def get_model_class(model_id: str):
    """Resolve the loading class for `model_id`.

    Known checkpoint names keep their historical mapping; anything else is dispatched from its
    config, so newer VLMs (e.g. Qwen3-VL) load through `AutoModelForImageTextToText`.
    """
    if "Qwen2-VL" in model_id or "altas" in model_id.lower() or "atlas" in model_id.lower():
        return Qwen2VLForConditionalGeneration
    if "Qwen2.5-VL" in model_id:
        return Qwen2_5_VLForConditionalGeneration
    if "Aria" in model_id:
        return AriaForConditionalGeneration
    try:
        config = AutoConfig.from_pretrained(model_id)
    except Exception:
        return AutoModelForCausalLM
    if getattr(config, "vision_config", None) is not None:
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


class RepeatRandomSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        seed (`int` or `None`, *optional*, defaults to `None`):
            Random seed for reproducibility.
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return self.num_samples * self.mini_repeat_count * self.repeat_count


class Qwen2VLGRPOTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs="weqweasdas/RM-Gemma-2B",
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        monitor_funcs (`list[RewardFunc]`, *optional*, defaults to `None`):
            Custom reward functions called on every rollout for observability only. Their scores are
            logged under `monitor/<name>_*` and stored in the trajectory dump, but are excluded from
            the reward sum, so they never influence the advantage.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        freeze_vision_modules: Optional[bool] = False,
        max_pixels: Optional[int] = 12845056,
        min_pixels: Optional[int] = 3136,
        attn_implementation: str = "flash_attention_2",
        dtype: str = "bfloat16",
        monitor_funcs: Optional[list[RewardFunc]] = None,
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation
        if model_init_kwargs.get("dtype") is None:
            model_init_kwargs["dtype"] = dtype
        if isinstance(model, str):
            model_id = model
            dtype = model_init_kwargs.get("dtype")
            if isinstance(dtype, torch.dtype) or dtype == "auto" or dtype is None:
                pass  # dtype is already a torch.dtype or "auto" or None
            elif isinstance(dtype, str):  # it's a str, but not "auto"
                dtype = getattr(torch, dtype)
                model_init_kwargs["dtype"] = dtype
            else:
                raise ValueError(
                    "Invalid `dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {dtype}."
                )
            # Disable caching if gradient checkpointing is enabled (not supported)
            if args.gradient_checkpointing:
                model_init_kwargs["use_cache"] = False
            model_class = get_model_class(model_id)
            # Models with a nested text config (e.g. Qwen3-VL) reject a top-level `use_cache`;
            # it is turned off on the config in `_enable_gradient_checkpointing` instead.
            if model_class is AriaForConditionalGeneration or not hasattr(
                AutoConfig.from_pretrained(model_id), "use_cache"
            ):
                model_init_kwargs.pop("use_cache", None)
            model = model_class.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            model_class = get_model_class(model_id)
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        self.vision_modules_keywords = ["visual"]
        if peft_config is not None:
            def find_all_linear_names(model, multimodal_keywords):
                cls = torch.nn.Linear
                lora_module_names = set()
                for name, module in model.named_modules():
                    # LoRA is not applied to the vision modules
                    if any(mm_keyword in name for mm_keyword in multimodal_keywords):
                        continue
                    if isinstance(module, cls):
                        lora_module_names.add(name)
                for m in lora_module_names:  # needed for 16-bit
                    if "embed_tokens" in m:
                        lora_module_names.remove(m)
                return list(lora_module_names)
            target_modules = find_all_linear_names(model, self.vision_modules_keywords)
            peft_config.target_modules = target_modules
            model = get_peft_model(model, peft_config)

        if freeze_vision_modules:
            print("Freezing vision modules...")
            for n, p in model.named_parameters():
                if any(keyword in n for keyword in self.vision_modules_keywords):
                    p.requires_grad = False

        # Enable gradient checkpointing if requested
        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)

        # Reference model
        if is_deepspeed_zero3_enabled() and args.beta != 0.0:
            self.ref_model = get_model_class(model_id).from_pretrained(model_id, **model_init_kwargs)
        elif is_deepspeed_zero3_enabled():
            self.ref_model = None
        elif peft_config is None:
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)
        else:
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None

        # Processing class
        if processing_class is None:
            if model_class is not AutoModelForCausalLM:
                processing_class = AutoProcessor.from_pretrained(model_id)
                pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.pad_token_id = pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
                image_processor = getattr(processing_class, "image_processor", None)
                if isinstance(getattr(image_processor, "size", None), dict):
                    # Newer Qwen-VL image processors drive the resize from `size`, not from min/max_pixels.
                    # Processors that encode an image into a fixed number of soft tokens (e.g. Gemma 4)
                    # have no `size` dict and must be left alone.
                    image_processor.min_pixels = min_pixels
                    image_processor.max_pixels = max_pixels
                    image_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
            else:
                processing_class = AutoTokenizer.from_pretrained(model.config._name_or_path, padding_side="left")
                pad_token_id = processing_class.pad_token_id

        # Pin the chat template to an explicit file (e.g. the SFT base model's jinja) so the
        # RL rendering stays byte-identical to SFT inference regardless of checkpoint packaging.
        _ct_file = os.environ.get("CHAT_TEMPLATE_FILE")
        if _ct_file and os.path.exists(_ct_file) and hasattr(processing_class, "chat_template"):
            processing_class.chat_template = open(_ct_file, encoding="utf-8").read()
            print(f"[chat_template] pinned to {_ct_file}")

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        # Metric-only functions: scored on every rollout for observability, excluded from the
        # reward sum that produces the advantage.
        self.monitor_funcs = list(monitor_funcs) if monitor_funcs else []

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        # Respect the CLI value (left-truncate to the last `max_prompt_length` tokens).
        # Previously hard-coded to None; re-enabled so --max_prompt_length is honored.
        self.max_prompt_length = args.max_prompt_length

        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper

        # Models may declare several stop tokens (Gemma 4 ends a turn with `<turn|>`, not `<eos>`).
        # Without them generation always runs to `max_new_tokens` and the completion mask never closes.
        eos_token_id = getattr(model.generation_config, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = processing_class.eos_token_id
        self.eos_token_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)

        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            temperature=args.temperature,
            top_p=getattr(args, "top_p", 1.0),
            pad_token_id=pad_token_id,
            eos_token_id=self.eos_token_ids,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            # torch.compile / CUDA graphs persist on the module and look like a
            # slowly growing GPU footprint across GRPO generate() calls.
            disable_compile=True,
        )
        self.beta = args.beta
        self.epsilon = args.epsilon

        # Multi-step
        self.num_iterations = args.num_iterations  # = 𝜇 in the GRPO paper
        # Tracks the number of iterations (forward + backward passes), including those within a gradient accumulation cycle
        self._step = 0
        # Buffer the batch to reuse generated outputs across multiple updates
        self._buffered_inputs = [None] * args.gradient_accumulation_steps

        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        # `warnings_issued` was dropped in transformers 5.x, where the warning no longer exists.
        if hasattr(model, "warnings_issued"):
            model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
        self._metrics = defaultdict(list)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Check if the per_device_train/eval_batch_size * num processes can be divided by the number of generations
        num_processes = self.accelerator.num_processes
        global_batch_size = args.per_device_train_batch_size * num_processes
        possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
        if self.num_generations not in possible_values:
            raise ValueError(
                f"The global train batch size ({num_processes} x {args.per_device_train_batch_size}) must be evenly "
                f"divisible by the number of generations per prompt ({self.num_generations}). Given the current train "
                f"batch size, the valid values for the number of generations are: {possible_values}."
            )
        # Click-acc eval generates one greedy completion per sample, so the
        # train-time num_generations constraint does not apply to eval batch size.

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size. We could skip it if we use vLLM, but
        # it's safer to set it in all cases.
        set_seed(args.seed, device_specific=True)

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

    def _enable_gradient_checkpointing(self, model: PreTrainedModel, args: GRPOConfig) -> PreTrainedModel:
        """Enables gradient checkpointing for the model."""
        # Ensure use_cache is disabled, including on nested text configs (e.g. Qwen3-VL)
        model.config.use_cache = False
        if getattr(model.config, "text_config", None) is not None:
            model.config.text_config.use_cache = False

        # Enable gradient checkpointing on the base model for PEFT
        if is_peft_model(model):
            model.base_model.gradient_checkpointing_enable()
        # Enable gradient checkpointing for non-PEFT models
        else:
            model.gradient_checkpointing_enable()

        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = (
            "use_reentrant" not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs["use_reentrant"]
        )

        if use_reentrant:
            model.enable_input_require_grads()

        return model
    
    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]


    @staticmethod
    def _extend_multimodal_inputs(multimodal_inputs, num_completion_tokens):
        """Grow the sequence-aligned processor outputs to cover the appended completion tokens.

        Completions are plain text, so the extra positions get the text marker (0). Everything
        else the processor returned (per-image tensors such as `pixel_values`) is length
        independent and passes through untouched.
        """
        extended = dict(multimodal_inputs)
        for key in SEQUENCE_ALIGNED_KEYS:
            value = extended.get(key)
            if value is not None:
                padding = value.new_zeros((value.size(0), num_completion_tokens))
                extended[key] = torch.cat([value, padding], dim=1)
        return extended

    @staticmethod
    def _clear_generate_cache(module):
        """Drop KV caches that generate() may leave on the module (Gemma 4 / transformers)."""
        seen = set()
        cur = module
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if getattr(cur, "_cache", None) is not None:
                cur._cache = None
            get_base = getattr(cur, "get_base_model", None)
            cur = get_base() if callable(get_base) else None

    def _release_cuda(self, empty_cache: bool = False):
        gc.collect()
        if empty_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_ids, attention_mask, multimodal_inputs, logits_to_keep=None):
        # Gemma 4 vocab is 262144. Materializing (B, prompt+completion, V) logits is the
        # main source of "GPU memory slowly climbs": CUDA reserved memory tracks the
        # longest prompt seen. `logits_to_keep=C+1` only scores completion tokens.
        forward_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            **multimodal_inputs,
        )
        if logits_to_keep is not None:
            forward_kwargs["logits_to_keep"] = logits_to_keep + 1
        outputs = model(**forward_kwargs)
        logits = outputs.logits
        del outputs
        if logits_to_keep is not None:
            logits = logits[:, :-1, :]
            input_ids = input_ids[:, -logits_to_keep:]
        else:
            logits = logits[:, :-1, :]
            input_ids = input_ids[:, 1:]
        # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
        per_token_logps = []
        for i in range(logits.size(0)):
            log_probs = logits[i].log_softmax(dim=-1)
            token_log_prob = torch.gather(log_probs, dim=1, index=input_ids[i].unsqueeze(1)).squeeze(1)
            per_token_logps.append(token_log_prob)
            del log_probs
        del logits
        return torch.stack(per_token_logps)


    def _prepare_inputs(self, inputs):
        # Simple pass-through, just like original
        return inputs

    def _tokenizer(self):
        pc = self.processing_class
        return getattr(pc, "tokenizer", pc)

    def _rollout_token_log_path(self):
        """Absolute path for this rank's rollout token dump.

        Uses `LOG_PATH` from the launch script when `DEBUG_MODE=true`, e.g.
        `debug_log_<run>_tokens_rank{R}.txt` next to the existing reward debug logs.
        """
        log_path = os.getenv("LOG_PATH") or os.path.join(self.args.output_dir, "debug_log.txt")
        root, ext = os.path.splitext(log_path)
        if not ext:
            ext = ".txt"
        path = f"{root}_tokens_rank{self.accelerator.process_index}{ext}"
        return os.path.abspath(path)

    def _log_rollout_tokens(self, prompt_ids, prompt_mask, completion_ids, completion_mask):
        """Write the token ids that entered `generate` and the ids it returned.

        Gated by `DEBUG_MODE=true` (already set in the training script). Each rank
        writes its own file so concurrent appends do not interleave. `ROLLOUT_TOKEN_LOG_MAX`
        caps samples per rank per step (`-1` = all, default 4).
        """
        if os.getenv("DEBUG_MODE") != "true":
            return
        try:
            max_n = int(os.getenv("ROLLOUT_TOKEN_LOG_MAX", "4"))
        except ValueError:
            max_n = 4
        n = prompt_ids.size(0) if max_n < 0 else min(prompt_ids.size(0), max_n)
        if n <= 0:
            return

        tok = self._tokenizer()
        path = self._rollout_token_log_path()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not getattr(self, "_rollout_token_log_announced", False):
            if self.accelerator.is_main_process:
                print(f"[rollout tokens] dumping input/output ids to {path}", flush=True)
            self._rollout_token_log_announced = True

        step = self.state.global_step
        rank = self.accelerator.process_index
        prompt_cpu = prompt_ids.detach().cpu()
        mask_cpu = prompt_mask.detach().cpu()
        comp_cpu = completion_ids.detach().cpu()
        comp_mask_cpu = completion_mask.detach().cpu()

        def _ids_to_tokens(ids):
            convert = getattr(tok, "convert_ids_to_tokens", None)
            if convert is None:
                return None
            try:
                return convert(ids)
            except Exception:
                return None

        def _decode(ids):
            try:
                return tok.decode(ids, skip_special_tokens=False)
            except Exception:
                return ""

        with open(path, "a", encoding="utf-8") as f:
            for i in range(n):
                # Full row fed to generate (left-padded). Also the unpadded prompt.
                raw_in = prompt_cpu[i].tolist()
                unpadded_in = prompt_cpu[i][mask_cpu[i].bool()].tolist()
                raw_out = comp_cpu[i].tolist()
                unpadded_out = comp_cpu[i][comp_mask_cpu[i].bool()].tolist()
                f.write(
                    f"------------- step={step} rank={rank} sample={i}/{prompt_ids.size(0)} "
                    f"in_len={len(unpadded_in)}/{len(raw_in)} out_len={len(unpadded_out)}/{len(raw_out)} -------------\n"
                )
                f.write(f"input_ids (unpadded, actually consumed): {unpadded_in}\n")
                f.write(f"input_ids (raw, as passed to generate, left-pad included): {raw_in}\n")
                in_tokens = _ids_to_tokens(unpadded_in)
                if in_tokens is not None:
                    f.write(f"input_tokens: {in_tokens}\n")
                f.write(f"input_text: {_decode(unpadded_in)}\n")
                f.write(f"output_ids (unpadded, until EOS): {unpadded_out}\n")
                f.write(f"output_ids (raw, including post-EOS pad): {raw_out}\n")
                out_tokens = _ids_to_tokens(unpadded_out)
                if out_tokens is not None:
                    f.write(f"output_tokens: {out_tokens}\n")
                f.write(f"output_text: {_decode(unpadded_out)}\n")

    def _log_trajectories(self, prompts, completions, inputs, rewards_per_func, monitors_per_func=None):
        """Persist every generated trajectory with its per-function rewards.

        Each rank writes its own file (`trajectories_rank{R}.jsonl`) under `output_dir`
        so all completions across processes are captured without cross-rank text gather.
        Called with the *local* (pre-gather) rewards_per_func, which is aligned 1:1 with
        `completions`/`inputs` (see how the custom reward functions consume them).
        `monitors_per_func` holds the metric-only scores, stored under a separate key so
        the optimized reward stays unambiguous.
        """
        import json as _json
        out_dir = self.args.output_dir
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"trajectories_rank{self.accelerator.process_index}.jsonl")
        func_names = [
            getattr(f, "__name__", f"func{i}") for i, f in enumerate(self.reward_funcs)
        ]
        monitor_names = [
            getattr(f, "__name__", f"monitor{i}") for i, f in enumerate(self.monitor_funcs)
        ]
        step = self.state.global_step
        rank = self.accelerator.process_index
        echo = os.environ.get("ROLLOUT_ECHO", "1") != "0"
        with open(path, "a", encoding="utf-8") as f:
            for i, completion in enumerate(completions):
                ex = inputs[i] if i < len(inputs) else {}
                if isinstance(completion, list) and completion:
                    comp_text = completion[0].get("content", "") if isinstance(completion[0], dict) else str(completion[0])
                else:
                    comp_text = str(completion)
                try:
                    prompt_text = _json.dumps(prompts[i], ensure_ascii=False)
                except Exception:
                    prompt_text = str(prompts[i]) if i < len(prompts) else ""
                rec = {
                    "step": step,
                    "rank": rank,
                    "image_path": ex.get("image_path", ""),
                    "gt": ex.get("solution", None),
                    "prompt": prompt_text,
                    "completion": comp_text,
                    "rewards": {
                        func_names[j]: float(rewards_per_func[i, j].item())
                        for j in range(len(func_names))
                    },
                    "reward_total": float(rewards_per_func[i].sum().item()),
                }
                if monitors_per_func is not None and monitor_names:
                    rec["monitors"] = {
                        monitor_names[j]: float(monitors_per_func[i, j].item())
                        for j in range(len(monitor_names))
                    }
                f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
                if echo:
                    _ep = ex.get("episode_id", "")
                    _st = ex.get("step_id", "")
                    _rw = " ".join(f"{k}={v:.3f}" for k, v in rec["rewards"].items())
                    _mon = ""
                    if rec.get("monitors"):
                        _mon = " | mon " + " ".join(f"{k}={v:.3f}" for k, v in rec["monitors"].items())
                    print(f"[rollout] s{step} r{rank} {_ep}#{_st} gt={ex.get('solution')} "
                          f"| {_rw}{_mon} | tot={rec['reward_total']:.3f} | {comp_text[:110]!r}",
                          flush=True)

    def _generate_and_score_completions(self, inputs: dict[str, Union[torch.Tensor, Any]], model) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        rates = [x["rate"] for x in inputs]
        # Match evaluate() / vLLM eval: Gemma 4's template is inverted —
        # `enable_thinking=False` (also the default) emits the closed
        # `<|channel>thought\n<channel|>` prefix; True injects `<|think|>`.
        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class, enable_thinking=False)["prompt"]
            for example in inputs
        ]
        # Handle both pre-loaded images and image paths
        def _load_img_group(x):
            # Per-sample image group: list (multi-image lcx data) or single (MolmoPoint).
            if "images" in x and isinstance(x["images"], (list, tuple)):
                grp = list(x["images"])
            elif "image" in x:
                grp = [x["image"]]
            else:
                grp = [PIL.Image.open(x["image_path"])]
            out = []
            for img in grp:
                w, h = img.size
                if w < 28 or h < 28:
                    if w < h:
                        new_w, new_h = 28, int(h * (28 / w))
                    else:
                        new_w, new_h = int(w * (28 / h)), 28
                    img = img.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)
                out.append(img)
            return out

        images = [_load_img_group(x) for x in inputs]

        prompt_inputs = self.processing_class(
            text=prompts_text,
            # One image group per prompt: a flat list is read as a single sample by processors
            # that validate the image/text batch sizes (e.g. Gemma 4).
            images=images,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        for img in images:
            close = getattr(img, "close", None)
            if callable(close):
                close()
        del images
        prompt_inputs = super()._prepare_inputs(prompt_inputs)

        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        # Keep every other processor output as-is so the trainer works for any VLM: Qwen-VL emits
        # `pixel_values`/`image_grid_thw`, Gemma 4 emits `pixel_values`/`image_position_ids`/`mm_token_type_ids`.
        multimodal_inputs = {k: v for k, v in prompt_inputs.items() if k not in TOKEN_INPUT_KEYS}

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_inputs["input_ids"] = prompt_ids
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]
            prompt_inputs["attention_mask"] = prompt_mask

        # Generate completions
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            with torch.inference_mode():
                prompt_completion_ids = unwrapped_model.generate(
                    **prompt_inputs,
                    generation_config=self.generation_config,
                )
            self._clear_generate_cache(unwrapped_model)

            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]
            # No need to repeat prompt_mask as we're not duplicating prompts during generation
        del prompt_inputs

        # Mask everything after the first EOS token
        is_eos = torch.isin(completion_ids, torch.tensor(self.eos_token_ids, device=completion_ids.device))
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # Dump the token ids that entered generate / came back from it.
        self._log_rollout_tokens(prompt_ids, prompt_mask, completion_ids, completion_mask)

        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)
        multimodal_inputs = self._extend_multimodal_inputs(multimodal_inputs, completion_ids.size(1))

        completion_len = completion_ids.size(1)
        with torch.no_grad():
            # When using num_iterations == 1, old_per_token_logps == per_token_logps, so we can skip its
            # computation here, and use per_token_logps.detach() instead.
            if self.num_iterations > 1:
                old_per_token_logps = self._get_per_token_logps(
                    model, prompt_completion_ids, attention_mask, multimodal_inputs,
                    logits_to_keep=completion_len,
                )
            else:
                old_per_token_logps = None

            if self.beta == 0.0:
                ref_per_token_logps = None
            elif self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, multimodal_inputs,
                    logits_to_keep=completion_len,
                )
            else:
                with self.accelerator.unwrap_model(model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        model, prompt_completion_ids, attention_mask, multimodal_inputs,
                        logits_to_keep=completion_len,
                    )

        # Decode the generated completions
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]

        # Compute the rewards
        # No need to duplicate prompts as we're not generating multiple completions per prompt

        # `RepeatRandomSampler` already emits each prompt `num_generations` times and generation
        # returns one completion per row, so every input column is aligned 1:1 with `completions`
        # and must NOT be repeated again here (that shifted every group onto the first row's GT).
        reward_kwargs = {
            key: [example[key] for example in inputs]
            for key in inputs[0].keys()
            if key not in ["prompt", "completion"]
        }

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # Diagnostics scored on the same rollouts. Deliberately kept out of `rewards` below so
        # they are observable in the logs without ever reaching the advantage.
        monitors_per_func = torch.zeros(len(prompts), len(self.monitor_funcs), device=device)
        for i, monitor_func in enumerate(self.monitor_funcs):
            output_monitor_func = monitor_func(prompts=prompts, completions=completions, **reward_kwargs)
            monitors_per_func[:, i] = torch.tensor(output_monitor_func, dtype=torch.float32, device=device)

        # Persist every trajectory with its per-function rewards (local, pre-gather).
        self._log_trajectories(prompts, completions, inputs, rewards_per_func, monitors_per_func)

        # Gather rewards across processes
        rewards_per_func = self.accelerator.gather(rewards_per_func)
        
        # Sum the rewards from all reward functions
        rewards = rewards_per_func.sum(dim=1)
        
        # Compute grouped-wise rewards
        # Each group consists of num_generations completions for the same prompt
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        
        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        ## Fix
        advantages = rewards - mean_grouped_rewards
        # advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
        # Optional std normalization (GRPO-standard). Off by default to keep the
        # original GUI-G1/v4 loss semantics; enable with GRPO_ADV_STD_NORM=1.
        # Amplifies the within-box precision signal of all-hit groups (their raw
        # group std is ~0.02, which yields near-zero advantages unnormalized).
        if os.environ.get("GRPO_ADV_STD_NORM") == "1":
            advantages = advantages / (std_grouped_rewards + 1e-4)

        # Get only the local slice of advantages
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]

        # Log the metrics — gather full tensors on ALL ranks (collectives must match)
        _g_clen = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float()
        self._metrics["completion_length"].append(_g_clen.mean().item())

        _g_rpf = self.accelerator.gather_for_metrics(rewards_per_func)
        for i, reward_func in enumerate(self.reward_funcs):
            reward_func_name = (reward_func.config._name_or_path.split("/")[-1]
                                if isinstance(reward_func, PreTrainedModel)
                                else reward_func.__name__)
            self._metrics[f"rewards/{reward_func_name}"].append(_g_rpf[:, i].mean().item())

        _g_rewards = self.accelerator.gather_for_metrics(rewards)
        self._metrics["reward"].append(_g_rewards.mean().item())

        self._metrics["reward_std"].append(
            self.accelerator.gather_for_metrics(std_grouped_rewards).mean().item())

        # ---- verl-style rich metrics via self._metrics (HF callback → swanlab) ----
        # Keys use "/" sections (rollout/, reward/) so swanlab groups them like verl.
        # The custom SwanlabRawCallback (registered in grpo_rec.py) logs these WITHOUT
        # rewrite_logs' "train/" prefix. No collectives inside rank guards; no direct
        # network I/O in the training loop (the callback handles upload after the step).
        self._metrics["rollout/completion_length_max"].append(_g_clen.max().item())
        self._metrics["rollout/completion_length_min"].append(_g_clen.min().item())
        self._metrics["rollout/completion_length_p90"].append(torch.quantile(_g_clen, 0.9).item())
        self._metrics["reward/max"].append(_g_rewards.max().item())
        self._metrics["reward/min"].append(_g_rewards.min().item())
        self._metrics["reward/std_across_batch"].append(_g_rewards.std().item())
        for _i, _rf in enumerate(self.reward_funcs):
            _fn = (_rf.__name__ if not isinstance(_rf, PreTrainedModel)
                   else _rf.config._name_or_path.split("/")[-1])
            _fn = _fn.replace("_reward", "")  # format_reward -> format, point_reward -> point
            self._metrics[f"reward/{_fn}_mean"].append(_g_rpf[:, _i].mean().item())
            self._metrics[f"reward/{_fn}_std"].append(_g_rpf[:, _i].std().item())
            if "format" in _fn.lower():
                self._metrics["reward/format_success_rate"].append((_g_rpf[:, _i] > 0).float().mean().item())
        # Monitor-only functions get their own "monitor/" section so they are never mistaken for
        # terms of the optimized reward. `monitor_funcs` is identical on every rank, so guarding
        # the gather still leaves the collective in lockstep.
        if self.monitor_funcs:
            _g_mon = self.accelerator.gather_for_metrics(monitors_per_func)
            for _i, _mf in enumerate(self.monitor_funcs):
                _name = getattr(_mf, "__name__", f"monitor{_i}")
                # Keep the original function name (hit_reward / distance_reward) so the
                # HF stdout dict and swanlab both show the names used in --monitor_funcs.
                self._metrics[f"monitor/{_name}"].append(_g_mon[:, _i].mean().item())
                self._metrics[f"monitor/{_name}_std"].append(_g_mon[:, _i].std().item())
                self._metrics[f"monitor/{_name}_max"].append(_g_mon[:, _i].max().item())
        # live grounding accuracy on the rollouts (local completions, no collective)
        try:
            import re as _re
            _cre = _re.compile(r'"coordinate"\s*:\s*\[\s*([0-9]+)\s*,\s*([0-9]+)\s*\]')
            _dists = []
            for _ci, _ex in zip(completions, inputs):
                _txt = (_ci[0]["content"] if (isinstance(_ci, list) and _ci and isinstance(_ci[0], dict))
                        else str(_ci))
                _m = _cre.search(_txt)
                _sol = _ex.get("solution") if isinstance(_ex, dict) else None
                if _m and isinstance(_sol, (list, tuple)) and len(_sol) >= 4:
                    _px, _py = float(_m.group(1)), float(_m.group(2))
                    _cx = (float(_sol[0]) + float(_sol[2])) / 2.0
                    _cy = (float(_sol[1]) + float(_sol[3])) / 2.0
                    _dists.append(((_px - _cx) ** 2 + (_py - _cy) ** 2) ** 0.5)
            if _dists:
                for _k in (10, 30, 50, 100):
                    self._metrics[f"rollout/acc_{_k}"].append(sum(1 for _d in _dists if _d <= _k) / len(_dists))
                self._metrics["rollout/err_mean"].append(sum(_dists) / len(_dists))
        except Exception:
            pass


        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "old_per_token_logps": old_per_token_logps,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "multimodal_inputs": multimodal_inputs,
            "rates": rates
        }

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
    
        # After the previous optimizer step, return leftover CUDA blocks from
        # generate() KV cache / variable-length logits so occupancy does not ratchet.
        if self._step > 0 and self._step % self.args.gradient_accumulation_steps == 0:
            self._release_cuda(empty_cache=True)

        # Check if we need to generate new completions or use buffered ones.
        # num_iterations==1 never rereads the buffer; keeping 16 GPU batches there
        # (pixel_values included) is wasted reserved memory.
        if self.state.global_step % self.num_iterations == 0:
            inputs = self._generate_and_score_completions(inputs, model)
            if self.num_iterations > 1:
                self._buffered_inputs[self._step % self.args.gradient_accumulation_steps] = inputs
        else:
            inputs = self._buffered_inputs[self._step % self.args.gradient_accumulation_steps]
        self._step += 1

        # Get the prepared inputs
        rates = inputs["rates"]
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        multimodal_inputs = inputs["multimodal_inputs"]

        # Concatenate for full sequence
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        # Get the current policy's log probabilities (completion tokens only)
        per_token_logps = self._get_per_token_logps(
            model, input_ids, attention_mask, multimodal_inputs,
            logits_to_keep=completion_ids.size(1),
        )

        # Get the advantages from inputs
        advantages = inputs["advantages"]

        # When using num_iterations == 1, old_per_token_logps == per_token_logps, so we can skip its computation
        # and use per_token_logps.detach() instead
        old_per_token_logps = inputs["old_per_token_logps"] if self.num_iterations > 1 else per_token_logps.detach()

        # Compute the policy ratio and clipped version
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon, 1 + self.epsilon)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        # Add KL penalty if beta > 0
        if self.beta > 0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            per_token_loss = per_token_loss + self.beta * per_token_kl

            # Log KL divergence
            mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
            self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())

        # Compute final loss
        ## FIX
        loss = ((per_token_loss * completion_mask).sum(dim=1) * torch.tensor(rates).to(per_token_loss.device) / 64).mean()
        # Log clip ratio
        is_clipped = (per_token_loss1 < per_token_loss2).float()
        clip_ratio = (is_clipped * completion_mask).sum() / completion_mask.sum()
        self._metrics["clip_ratio"].append(self.accelerator.gather_for_metrics(clip_ratio).mean().item())

        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        logs = {**logs, **metrics}
        if torch.cuda.is_available() and self.accelerator.is_main_process:
            logs["gpu/allocated_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)
            logs["gpu/reserved_gb"] = torch.cuda.memory_reserved() / (1024 ** 3)
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    _EVAL_FORMAT_RE = re.compile(
        r'<answer>do\(name="Tap", arguments = \{"coordinate":\['
        r'(0|[1-9][0-9]{0,2}|1000),(0|[1-9][0-9]{0,2}|1000)'
        r'\]\}\)</answer>'
    )

    @staticmethod
    def _eval_parse_xy(text: str):
        from open_r1.click_metrics import parse_click_xy
        return parse_click_xy(text)

    @staticmethod
    def _eval_point_in_bbox(xy, box) -> bool:
        from open_r1.click_metrics import point_in_bbox
        return point_in_bbox(xy, box)

    def _generate_eval_completions(self, inputs, model, generation_config):
        """Greedy generate one completion per eval sample. Returns decoded strings."""
        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class, enable_thinking=False)["prompt"]
            for example in inputs
        ]
        def _load_img_group(x):
            # Per-sample image group: list (multi-image lcx data) or single (MolmoPoint).
            if "images" in x and isinstance(x["images"], (list, tuple)):
                grp = list(x["images"])
            elif "image" in x:
                grp = [x["image"]]
            else:
                grp = [PIL.Image.open(x["image_path"])]
            out = []
            for img in grp:
                w, h = img.size
                if w < 28 or h < 28:
                    if w < h:
                        new_w, new_h = 28, int(h * (28 / w))
                    else:
                        new_w, new_h = int(w * (28 / h)), 28
                    img = img.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)
                out.append(img)
            return out

        images = [_load_img_group(x) for x in inputs]

        prompt_inputs = self.processing_class(
            text=prompts_text,
            images=images,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        for img in images:
            close = getattr(img, "close", None)
            if callable(close):
                close()
        del images
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids = prompt_inputs["input_ids"]
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_inputs["input_ids"] = prompt_ids
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -self.max_prompt_length :]

        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            with torch.inference_mode():
                prompt_completion_ids = unwrapped_model.generate(
                    **prompt_inputs,
                    generation_config=generation_config,
                )
            self._clear_generate_cache(unwrapped_model)
        prompt_length = prompt_ids.size(1)
        completion_ids = prompt_completion_ids[:, prompt_length:]
        texts = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        del prompt_inputs, prompt_completion_ids, completion_ids
        return texts

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Greedy click-acc on the eval set (point inside GT bbox), matching eval_text_click_acc.py."""
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            return {}

        dataloader = self.get_eval_dataloader(eval_dataset)
        model = self.model
        was_training = model.training
        model.eval()

        eval_gen_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=False,
            temperature=1.0,
            top_p=None,
            top_k=None,
            pad_token_id=self.generation_config.pad_token_id,
            eos_token_id=self.eos_token_ids,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            disable_compile=True,
        )

        # gather_for_metrics must be called *per batch* while the dataloader is
        # still active. Accelerate even_batches recycles the first samples so
        # every rank has the same number of steps (800 % (6*8) = 16 extras →
        # 816). The remainder trim only runs on the last batch; calling gather
        # once after the loop sees a closed dataloader and keeps the duplicates.
        gathered_hits, gathered_parsed, gathered_fmt = [], [], []
        device = self.accelerator.device

        def _to_t(xs):
            return torch.tensor(xs, device=device, dtype=torch.float32)

        with torch.inference_mode():
            for inputs in dataloader:
                completions = self._generate_eval_completions(inputs, model, eval_gen_config)
                hits_b, parsed_b, fmt_b = [], [], []
                for content, ex in zip(completions, inputs):
                    xy = self._eval_parse_xy(content)
                    sol = ex.get("solution") if isinstance(ex, dict) else None
                    parsed = xy is not None
                    hit = parsed and self._eval_point_in_bbox(xy, sol)
                    # Same contract as format_reward: free reasoning before the
                    # answer is allowed, but the answer block must match the
                    # strict format and close the completion.
                    _c = content or ""
                    _m = self._EVAL_FORMAT_RE.search(_c)
                    fmt = _m is not None and _c[_m.end():].strip() == ""
                    hits_b.append(1.0 if hit else 0.0)
                    parsed_b.append(1.0 if parsed else 0.0)
                    fmt_b.append(1.0 if fmt else 0.0)
                gathered_hits.append(self.accelerator.gather_for_metrics(_to_t(hits_b)).detach().cpu())
                gathered_parsed.append(self.accelerator.gather_for_metrics(_to_t(parsed_b)).detach().cpu())
                gathered_fmt.append(self.accelerator.gather_for_metrics(_to_t(fmt_b)).detach().cpu())

        hits = torch.cat(gathered_hits) if gathered_hits else torch.zeros(0)
        parsed = torch.cat(gathered_parsed) if gathered_parsed else torch.zeros(0)
        fmt = torch.cat(gathered_fmt) if gathered_fmt else torch.zeros(0)
        n = int(hits.numel())
        n_hit = int(hits.sum().item()) if n else 0
        n_parsed = int(parsed.sum().item()) if n else 0
        n_fmt = int(fmt.sum().item()) if n else 0
        acc = (n_hit / n) if n else 0.0
        metrics = {
            f"{metric_key_prefix}_click_acc": acc,
            f"{metric_key_prefix}_parsed_ratio": (n_parsed / n) if n else 0.0,
            f"{metric_key_prefix}_format_acc": (n_fmt / n) if n else 0.0,
            f"{metric_key_prefix}_n_samples": float(n),
            f"{metric_key_prefix}_n_hit": float(n_hit),
        }
        if self.accelerator.is_main_process:
            n_expected = len(eval_dataset)
            print(
                f"[eval step={self.state.global_step}] click_acc={acc:.4f}  "
                f"({n_hit}/{n})  parsed={n_parsed}  format={n_fmt}"
                + (f"  expected={n_expected}" if n != n_expected else ""),
                flush=True,
            )
        # Bypass GRPOTrainer.log so eval does not mix/clear training _metrics.
        Trainer.log(self, metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        if was_training:
            model.train()
        self._release_cuda(empty_cache=True)
        return metrics

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))

    def _get_train_sampler(self, train_dataset: Optional[Dataset] = None) -> Sampler:
        """Returns a sampler that ensures proper data sampling for GRPO training."""
        effective_batch_size = (
            self.args.per_device_train_batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )
        
        return RepeatRandomSampler(
            data_source=train_dataset if train_dataset is not None else self.train_dataset,
            mini_repeat_count=self.num_generations,
            batch_size=effective_batch_size // self.num_generations,
            repeat_count=self.num_iterations,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        """Sequential eval; Accelerate shards across ranks when world_size > 1."""
        return super()._get_eval_sampler(eval_dataset)

