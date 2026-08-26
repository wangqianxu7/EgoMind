from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil


class _ImageOnlyProcessor(Qwen2_5_VLProcessor):
    """Qwen2.5-VL processor that does not require torchvision video backends."""

    def check_argument_for_proper_class(self, attribute_name, arg):
        if attribute_name == "video_processor" and arg is None:
            return
        return super().check_argument_for_proper_class(attribute_name, arg)


def build_processor(model_path: str) -> _ImageOnlyProcessor:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    image_processor = Qwen2VLImageProcessorPil.from_pretrained(model_path)
    # Keep vision tokens bounded for 8–16 sampled frames.
    if hasattr(image_processor, "size") and image_processor.size is not None:
        image_processor.size["longest_edge"] = 256 * 28 * 28
    return _ImageOnlyProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=None,
        chat_template=tokenizer.chat_template,
    )


class Qwen25VL:
    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        device: str = "cuda:0",
    ) -> None:
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.processor = build_processor(model_path)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        frames: list[Image.Image],
        user_text: str,
        system: str | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        content: list[dict[str, Any]] = [{"type": "image"} for _ in frames]
        content.append({"type": "text", "text": user_text})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt],
            images=frames,
            padding=True,
            return_tensors="pt",
        )
        keep = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
        inputs = {
            k: v.to(self.model.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
            if k in keep
        }
        pad_id = self.processor.tokenizer.pad_token_id
        eos_id = self.processor.tokenizer.eos_token_id
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id if pad_id is not None else eos_id,
            "repetition_penalty": 1.05,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        trimmed = output_ids[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return text.strip()
