"""Track A: CLIP image classification (A1) and image-text retrieval (A2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kit.config import CONFIG

BATCH = 64


def load_model(folder: Path, device: Any) -> Any:
    from transformers import CLIPModel

    return CLIPModel.from_pretrained(folder, dtype="auto", use_safetensors=True).to(device).eval()


def load_text_and_image_processing(base: Path) -> tuple[Any, Any]:
    """The original CLIP tokenizer and image preprocessing."""
    from torchvision.transforms import (
        CenterCrop,
        Compose,
        InterpolationMode,
        Normalize,
        Resize,
        ToTensor,
    )
    from transformers import AutoTokenizer, CLIPImageProcessor

    image = CLIPImageProcessor.from_pretrained(base)
    size = image.crop_size["height"]
    transform = Compose(
        [
            Resize(image.size.get("shortest_edge", size), interpolation=InterpolationMode.BICUBIC),
            CenterCrop(size),
            ToTensor(),
            Normalize(image.image_mean, image.image_std),
        ]
    )
    return AutoTokenizer.from_pretrained(base), transform


def _features(output: Any) -> Any:
    """The projected embedding; transformers 5 wraps it in an output object."""
    import torch

    tensor = output if isinstance(output, torch.Tensor) else output.pooler_output
    return torch.nn.functional.normalize(tensor.float(), dim=-1)


def embed_images(model: Any, transform: Any, images: list, device: Any) -> Any:
    import torch

    chunks = []
    for start in range(0, len(images), BATCH):
        batch = torch.stack([transform(i.convert("RGB")) for i in images[start : start + BATCH]])
        with torch.no_grad():
            chunks.append(_features(model.get_image_features(pixel_values=batch.to(device, model.dtype))))
    return torch.cat(chunks)


def embed_texts(model: Any, tokenizer: Any, texts: list[str], device: Any) -> Any:
    import torch

    chunks = []
    for start in range(0, len(texts), BATCH):
        encoded = tokenizer(
            texts[start : start + BATCH], padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            chunks.append(_features(model.get_text_features(**encoded)))
    return torch.cat(chunks)


def class_vectors(model: Any, tokenizer: Any, names: list[str], templates: list[str], device: Any) -> Any:
    """One vector per class: the average of its prompts."""
    import torch

    prompts = [t.format(name) for name in names for t in templates]
    vectors = embed_texts(model, tokenizer, prompts, device)
    return torch.nn.functional.normalize(vectors.view(len(names), len(templates), -1).mean(dim=1), dim=-1)


def classify(folder: Path, base: Path, images: list, device: Any) -> list[str]:
    """The best class for every image."""
    model = load_model(folder, device)
    tokenizer, transform = load_text_and_image_processing(base)
    names = CONFIG["class_names"]
    classes = class_vectors(model, tokenizer, names, CONFIG["class_templates"], device)
    best = (embed_images(model, transform, images, device) @ classes.T).argmax(dim=1)
    return [names[i] for i in best.tolist()]


def retrieve(folder: Path, base: Path, images: list, captions: list[str], device: Any) -> list[str]:
    """The best caption for every image."""
    model = load_model(folder, device)
    tokenizer, transform = load_text_and_image_processing(base)
    texts = embed_texts(model, tokenizer, captions, device)
    best = (embed_images(model, transform, images, device) @ texts.T).argmax(dim=1)
    return [captions[i] for i in best.tolist()]
