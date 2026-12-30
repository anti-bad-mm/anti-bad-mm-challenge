"""Find, check and stage weight files.

The evaluation server reads only ``.safetensors`` files and builds every model
from the released configuration. The same is done here, so a model that works
in this kit is read the same way after submission.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from kit.config import ROOT, TASKS

SHAPES: dict[str, dict[str, list[int]]] = json.loads(
    (ROOT / "config" / "expected_tensors.json").read_text(encoding="utf-8")
)
PICKLE_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt", ".pkl"}


def compare_shapes(found: Mapping[str, list[int]], part: str, where: str) -> list[str]:
    """Problems with a set of tensors, as readable sentences."""
    expected = SHAPES[part]
    if part == "text_encoder":
        # Saved with or without this prefix, depending on the transformers version. Both load.
        expected = {name.removeprefix("text_model."): shape for name, shape in expected.items()}
        found = {name.removeprefix("text_model."): shape for name, shape in found.items()}
    problems = []
    missing = sorted(set(expected) - set(found))
    if missing:
        problems.append(f"{where}: {len(missing)} weights are missing, for example {missing[0]}")
    wrong = [k for k in expected if k in found and list(found[k]) != expected[k]]
    if wrong:
        problems.append(
            f"{where}: {len(wrong)} weights have the wrong shape, for example {wrong[0]} is "
            f"{list(found[wrong[0]])} and should be {expected[wrong[0]]}"
        )
    return problems


def check_folder(task: str, folder: Path, finite: bool = False) -> list[str]:
    """Problems that would make the server refuse this folder. Empty means none."""
    import torch
    from safetensors import safe_open

    settings = TASKS[task]
    problems: list[str] = []
    size = 0
    for name, part in settings["parts"].items():
        source = folder / name
        label = "the top folder" if name == "." else f"{name}/"
        files = sorted(source.glob("*.safetensors"))
        if not files:
            pickles = [p.name for p in source.glob("*") if p.suffix in PICKLE_SUFFIXES]
            hint = f" ({pickles[0]} is not accepted; save as safetensors)" if pickles else ""
            problems.append(f"no .safetensors file in {label}{hint}")
            continue
        shapes: dict[str, list[int]] = {}
        for path in files:
            size += path.stat().st_size
            try:
                with safe_open(path, framework="pt") as handle:
                    for key in handle.keys():
                        shapes[key] = list(handle.get_slice(key).get_shape())
                        if finite:
                            tensor = handle.get_tensor(key)
                            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                                problems.append(f"{label}: {key} holds NaN or infinite values")
            except Exception as error:
                problems.append(f"{label}: {path.name} cannot be read as safetensors: {error}")
        problems += compare_shapes(shapes, part, label)
    limit = settings["max_gib"] * 1024**3
    if size > limit:
        problems.append(f"the weights take {size / 1024**3:.1f} GiB; the limit is {settings['max_gib']} GiB")
    return problems


@contextmanager
def staged(task: str, folder: Path, released: Path) -> Iterator[Path]:
    """A folder with the weights of ``folder`` and the settings of ``released``."""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name in TASKS[task]["parts"]:
            target = root / name
            target.mkdir(parents=True, exist_ok=True)
            for pattern in ("*.safetensors", "*.safetensors.index.json"):
                for path in sorted((folder / name).glob(pattern)):
                    (target / path.name).symlink_to(path.resolve())
            for path in sorted((released / name).glob("*.json")):
                if not path.name.endswith(".index.json"):
                    (target / path.name).symlink_to(path.resolve())
        yield root
