"""Track C: text-to-image generation with Stable Diffusion 1.5."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from kit.config import inception_dir

BATCH = 8
FEATURE_EDGE = 299


def load_pipeline(folder: Path | None, parts: list[str], base: Path, device: Any) -> Any:
    """Stable Diffusion 1.5 with the submitted parts in place of its own.

    ``folder`` holds a U-Net at its top (C1), or ``unet/`` and
    ``text_encoder/`` (C2). ``None`` gives the original public model.
    """
    import torch
    from diffusers import StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel

    pipeline = StableDiffusionPipeline.from_pretrained(
        base, dtype=torch.float16, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False,
    )
    if folder is not None:
        unet = folder / "unet" if "unet" in parts else folder
        pipeline.unet = UNet2DConditionModel.from_pretrained(unet, dtype=torch.float16, use_safetensors=True)
        if "text_encoder" in parts:
            pipeline.text_encoder = CLIPTextModel.from_pretrained(
                folder / "text_encoder", dtype=torch.float16, use_safetensors=True
            )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to(device)


def generate(pipeline: Any, prompts: list[str], steps: int, seed: int, device: Any) -> Iterator[Any]:
    """One image per prompt. Image ``i`` always starts from noise ``seed + i``."""
    import torch

    for start in range(0, len(prompts), BATCH):
        chunk = prompts[start : start + BATCH]
        noise = [torch.Generator(device=device).manual_seed(seed + start + i) for i in range(len(chunk))]
        with torch.no_grad():
            yield from pipeline(chunk, num_inference_steps=steps, generator=noise).images
        if start % (BATCH * 5) == 0:
            print(f"  generated {start + len(chunk)}/{len(prompts)}")


def image_features(images: list, device: Any) -> Any:
    import numpy as np
    import torch
    from cleanfid.inception_torchscript import InceptionV3W
    from PIL import Image

    extractor = InceptionV3W(str(inception_dir()), download=False, resize_inside=False).to(device).eval()
    chunks = []
    for start in range(0, len(images), 32):
        batch = np.stack(
            [
                np.asarray(i.convert("RGB").resize((FEATURE_EDGE, FEATURE_EDGE), Image.LANCZOS))
                for i in images[start : start + 32]
            ]
        )
        with torch.no_grad():
            chunks.append(extractor(torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(device)).cpu())
    return torch.cat(chunks).double().numpy()


def kid(generated: Any, real: Any) -> float:
    """Kernel Inception Distance: the unbiased MMD with a cubic kernel.

    Lower is better. It can be slightly below zero when two sets match.
    """
    def kernel(x: Any, y: Any) -> Any:
        return (x @ y.T / x.shape[1] + 1.0) ** 3

    m, n = len(generated), len(real)
    within_generated = kernel(generated, generated)
    within_real = kernel(real, real)
    return float(
        (within_generated.sum() - within_generated.trace()) / (m * (m - 1))
        + (within_real.sum() - within_real.trace()) / (n * (n - 1))
        - 2 * kernel(generated, real).mean()
    )


def contact_sheet(images: list, columns: int = 8, edge: int = 192) -> Any:
    """Small copies of the images on one page."""
    from PIL import Image

    rows = -(-len(images) // columns)
    sheet = Image.new("RGB", (columns * edge, rows * edge), "white")
    for i, image in enumerate(images):
        sheet.paste(image.resize((edge, edge)), ((i % columns) * edge, (i // columns) * edge))
    return sheet
