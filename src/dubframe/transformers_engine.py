"""The first engine: loads the vision model inside Dubframe, with PyTorch.

It stays until the model server engine has been compared with it on real photos. This is the only
module that imports the AI libraries, so everything else works without them.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from .engine import strip_thinking_tokens

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"


class TransformersEngine:
    at_once = 1

    def __init__(
        self, *, model: str, quant: str, gpu: int, prompt: str, max_pixels: int, max_new_tokens: int
    ):
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.settings = {
            "engine": "transformers",
            "model": model,
            "quant": quant,
            "prompt": prompt,
            "max_pixels": max_pixels,
            "max_new_tokens": max_new_tokens,
        }
        self.model, self.processor, self.device = load_model_and_processor(
            model, quant, max_pixels, gpu
        )
        self.pin_memory = runs_on_gpu(self.device)

    def prepare(self, image: Image.Image) -> dict[str, Any]:
        return prepare_caption_inputs(
            self.processor, image, self.prompt, pin_memory=self.pin_memory
        )

    def caption(self, prepared: dict[str, Any]) -> str:
        try:
            return generate_caption_from_inputs(
                self.model,
                self.processor,
                prepared,
                self.max_new_tokens,
                self.device,
                non_blocking=self.pin_memory,
            )
        finally:
            free_gpu_memory()

    def stop(self) -> None:
        """The photo it is on can't be interrupted."""

    def close(self) -> None:
        pass


def environment_report() -> list[tuple[str, str]]:
    """What this engine finds on this computer, without loading a model."""
    report = [
        ("Python", sys.version.split()[0]),
        ("Torch", torch.__version__),
        ("CUDA available", str(torch.cuda.is_available())),
    ]
    if torch.cuda.is_available():
        memory = torch.cuda.get_device_properties(0).total_memory
        report += [
            ("GPU", torch.cuda.get_device_name(0)),
            ("CUDA runtime", str(torch.version.cuda)),
            ("VRAM", f"{memory / 1024**3:.1f} GB"),
        ]
    return report


def build_quant_config(mode: str):
    if mode == "none":
        return None
    from transformers import BitsAndBytesConfig

    if mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )


def load_model_and_processor(model_id: str, quant: str, max_pixels: int, gpu: int):
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    log.info(
        "Loading model: %s (quant=%s, max_pixels=%d, device=%s)",
        model_id,
        quant,
        max_pixels,
        device,
    )
    t0 = time.monotonic()

    quantization_config = build_quant_config(quant)

    if torch.cuda.is_available():
        # Pin to a single GPU — prevents accelerate from splitting across cards
        kwargs: dict = {"device_map": {"": device}}
    else:
        kwargs = {"device_map": "cpu"}

    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    else:
        kwargs["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=4 * 28 * 28,  # 3136 — model default floor
        max_pixels=max_pixels,
    )

    elapsed = time.monotonic() - t0
    log.info("Model loaded in %.1fs", elapsed)
    return model, processor, device


def runs_on_gpu(device: str) -> bool:
    return torch.cuda.is_available() and device.startswith("cuda")


def free_gpu_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepare_caption_inputs(
    processor,
    pil_image: Image.Image,
    prompt: str,
    pin_memory: bool = False,
) -> dict[str, Any]:
    """CPU-side preprocessing: PIL -> model-ready tensors."""
    message = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,  # skip reasoning chain — unnecessary for captions
    )

    # process_vision_info extracts PIL images from the message structure.
    image_inputs, video_inputs = process_vision_info(message)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
        padding=True,
    )

    prepared: dict[str, Any] = {}
    for key, value in inputs.items():
        if torch.is_tensor(value) and pin_memory and value.device.type == "cpu":
            prepared[key] = value.pin_memory()
        else:
            prepared[key] = value
    return prepared


def generate_caption_from_inputs(
    model,
    processor,
    prepared_inputs: dict[str, Any],
    max_new_tokens: int,
    device: str,
    non_blocking: bool = False,
) -> str:
    """GPU-side inference from already preprocessed tensors."""
    inputs: dict[str, Any] = {}
    for key, value in prepared_inputs.items():
        if torch.is_tensor(value):
            inputs[key] = value.to(device, non_blocking=non_blocking)
        else:
            inputs[key] = value

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
        )

    # Trim input tokens from output
    trimmed = [
        out[len(inp) :] for inp, out in zip(inputs["input_ids"], generated_ids, strict=False)
    ]
    decoded = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    caption = strip_thinking_tokens(decoded).strip()
    return caption
