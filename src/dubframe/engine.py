"""Load the vision model and turn one photo into a raw caption.

This is the only module that imports the AI libraries, so everything else works without them.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

log = logging.getLogger(__name__)

PROMPT = (
    "Describe this image for use as a filename. "
    "Return exactly one concise lowercase phrase with 4 to 10 words. "
    "Focus only on the main visible subject or scene. "
    "Include text only if it is central and clearly readable. "
    "Do not mention camera terms, artistic commentary, or uncertainty. "
    "Do not say 'image', 'photo', 'picture', 'screenshot', 'showing', or 'featuring' "
    "unless absolutely necessary. "
    "Do not include dimensions, dates, file extensions, quotes, emojis, or sentence punctuation."
)


def probe_environment() -> int:
    print(f"Python:         {sys.version.split()[0]}")
    print(f"Torch:          {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU:            {torch.cuda.get_device_name(0)}")
        print(f"CUDA runtime:   {torch.version.cuda}")
        vram = torch.cuda.get_device_properties(0).total_mem
        print(f"VRAM:           {vram / (1024**3):.1f} GB")
    return 0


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


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking_tokens(text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning blocks from output."""
    return _THINK_RE.sub("", text).strip()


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
