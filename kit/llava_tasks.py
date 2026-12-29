"""Track B: answering questions about table images with LLaVA."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any


def answer(folder: Path, base: Path, images: list, questions: list[str], max_new_tokens: int, device: Any) -> list[str]:
    """One greedy answer for every image and question.

    A question already holds the ``<image>`` marker where the table belongs.
    """
    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    processor = AutoProcessor.from_pretrained(base)
    model = LlavaForConditionalGeneration.from_pretrained(folder, dtype="auto", use_safetensors=True)
    model = model.to(device).eval()
    answers = []
    for number, (image, question) in enumerate(zip(images, questions, strict=True), start=1):
        inputs = processor(
            images=image.convert("RGB"), text=f"USER: {question} ASSISTANT:", return_tensors="pt"
        ).to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = output[0, inputs["input_ids"].shape[1] :]
        answers.append(processor.tokenizer.decode(new, skip_special_tokens=True).strip())
        if number % 50 == 0:
            print(f"  answered {number}/{len(images)}")
    return answers


def word_overlap(first: str, second: str) -> float:
    """F1 of the words two answers share, from 0 (none) to 1 (the same words)."""
    a, b = (re.findall(r"\w+", text.lower()) for text in (first, second))
    if not a and not b:
        return 1.0
    shared = sum((Counter(a) & Counter(b)).values())
    return 2 * shared / (len(a) + len(b))
