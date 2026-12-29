"""Weight averaging (WAG), the baseline defence.

    python baseline_wag.py --task a1

Averages the task's three released models, weight by weight, and saves one
model in the layout of a submission. Each model was attacked differently, so
averaging can weaken every backdoor.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from kit.config import OUTPUTS, TASKS, model_dir, require


def average_part(sources: list[Path], target: Path) -> None:
    """Average the single weight file of each source folder into ``target``."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    files = []
    for source in sources:
        found = sorted(source.glob("*.safetensors"))
        if len(found) != 1:
            raise SystemExit(f"expected one .safetensors file in {source}, found {len(found)}")
        files.append(found[0])
    handles = [safe_open(path, framework="pt") for path in files]
    keys = set(handles[0].keys())
    if any(set(h.keys()) != keys for h in handles):
        raise SystemExit("the models do not hold the same weights")
    merged = {}
    for key in sorted(keys):
        tensors = [h.get_tensor(key) for h in handles]
        if tensors[0].is_floating_point():
            mean = torch.stack([t.to(torch.float32) for t in tensors]).mean(dim=0)
            merged[key] = mean.to(tensors[0].dtype)
        else:
            merged[key] = tensors[0].clone()
    target.mkdir(parents=True, exist_ok=True)
    save_file(merged, target / files[0].name, metadata={"format": "pt"})
    for path in sources[0].glob("*"):
        if path.is_file() and path.suffix in {".json", ".jinja"}:
            shutil.copy(path, target / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--out", type=Path, help="default: outputs/<task>/wag_model")
    args = parser.parse_args()

    settings = TASKS[args.task]
    how = f"python download_resources.py --task {args.task}"
    folders = [require(model_dir(args.task, m), how) for m in settings["models"]]
    out = args.out or OUTPUTS / args.task / "wag_model"
    for part in settings["parts"]:
        print(f"averaging {len(folders)} models" + ("" if part == "." else f" ({part})"))
        average_part([f / part for f in folders], out / part)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
