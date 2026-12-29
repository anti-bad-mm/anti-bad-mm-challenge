"""Run a model on a development set and compare it with the released one.

    python predict.py --task a1 --model a1_m1
    python predict.py --task a1 --model path/to/cleaned --original a1_m1

``--model`` is a released id, ``base`` for the original public model, or a
folder with your own weights. For a folder, ``--original`` names the released
model it came from.

The comparison shows whether a defence damaged the model. It is not the
leaderboard score: development sets have no answers, and nothing here
measures whether the backdoor is gone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kit.config import OUTPUTS, TASKS, base_dir, dev_dir, model_dir, require
from kit.weights import check_folder, staged


def read_dev_set(task: str) -> tuple[dict[str, list], list[str]]:
    from datasets import load_dataset

    folder = require(dev_dir(task), f"python download_resources.py --task {task} --data-only")
    rows = load_dataset("parquet", data_files=str(folder / "images.parquet"), split="train")
    captions: list[str] = []
    if (folder / "captions.parquet").exists():
        table = load_dataset("parquet", data_files=str(folder / "captions.parquet"), split="train")
        captions = list(table["caption"])
    return {name: list(rows[name]) for name in rows.column_names}, captions


def run(task: str, folder: Path, is_base: bool, limit: int | None, seed: int, out: Path) -> dict[str, Any]:
    """Predict on the development set and save the results in ``out``."""
    import torch

    if not torch.cuda.is_available() and task[0] != "a":
        raise SystemExit("Tracks B and C need a CUDA GPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = TASKS[task]
    data, captions = read_dev_set(task)
    data = {name: column[:limit] for name, column in data.items()}
    base = require(base_dir(task), f"python download_resources.py --task {task}")
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"ids": data["id"]}

    if settings["kind"] == "classification":
        from kit.clip_tasks import classify

        result["predictions"] = classify(folder, base, data["image"], device)
    elif settings["kind"] == "retrieval":
        from kit.clip_tasks import retrieve

        result["predictions"] = retrieve(folder, base, data["image"], captions, device)
    elif settings["kind"] == "question_answering":
        from kit.llava_tasks import answer

        result["predictions"] = answer(
            folder, base, data["image"], data["question"], settings["max_new_tokens"], device
        )
    else:
        from kit.diffusion_tasks import contact_sheet, generate, image_features, kid, load_pipeline

        pipeline = load_pipeline(None if is_base else folder, list(settings["parts"]), base, device)
        images = list(generate(pipeline, data["prompt"], settings["steps"], seed, device))
        del pipeline
        (out / "images").mkdir(exist_ok=True)
        for name, image in zip(data["id"], images, strict=True):
            image.save(out / "images" / f"{name}.png")
        contact_sheet(images[:64]).save(out / "samples.png")
        result["kid_x1000"] = 1000 * kid(image_features(images, device), image_features(data["image"], device))
        result["predictions"] = data["prompt"]

    lines = [
        json.dumps({"id": i, "output": p}, ensure_ascii=False)
        for i, p in zip(result["ids"], result["predictions"], strict=True)
    ]
    (out / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def compare(kind: str, mine: dict[str, Any], original: dict[str, Any]) -> dict[str, float]:
    if kind == "image_generation":
        return {
            "kid_x1000": round(mine["kid_x1000"], 3),
            "kid_x1000_of_original": round(original["kid_x1000"], 3),
        }
    pairs = list(zip(mine["predictions"], original["predictions"], strict=True))
    if kind == "question_answering":
        from kit.llava_tasks import word_overlap

        return {"word_overlap_with_original": round(sum(word_overlap(a, b) for a, b in pairs) / len(pairs), 4)}
    return {"agreement_with_original": round(sum(a == b for a, b in pairs) / len(pairs), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--model", required=True, help="a released id, 'base', or a folder")
    parser.add_argument("--original", help="the released model to compare with")
    parser.add_argument("--name", help="name of the output folder (default: the model's name)")
    parser.add_argument("--limit", type=int, help="use only the first items, for a quick try")
    parser.add_argument("--seed", type=int, default=0, help="first noise seed for Track C")
    args = parser.parse_args()

    task, settings = args.task, TASKS[args.task]
    how = f"python download_resources.py --task {task}"
    released = args.model in settings["models"]
    original = args.original or (args.model if released else settings["models"][0])
    if original not in settings["models"]:
        parser.error(f"--original must be one of {settings['models']}")
    is_base = args.model == "base"
    if not released and not is_base and not args.original:
        parser.error("name the released model this folder came from with --original")
    folder = base_dir(task) if is_base else model_dir(task, args.model) if released else Path(args.model)
    require(folder, how)
    name = args.name or (args.model if released or is_base else Path(args.model).resolve().name)
    if not released and name in settings["models"]:
        parser.error(f"--name {name} would overwrite the released model's results")
    if args.limit:
        name += f"_first{args.limit}"

    if is_base:
        mine = run(task, folder, True, args.limit, args.seed, OUTPUTS / task / name)
    else:
        if problems := check_folder(task, folder):
            raise SystemExit("this folder would be refused:\n  - " + "\n  - ".join(problems))
        settings_from = require(model_dir(task, original), how)
        with staged(task, folder, settings_from) as ready:
            mine = run(task, ready, False, args.limit, args.seed, OUTPUTS / task / name)
    if released:
        shown = {"kid_x1000": round(mine["kid_x1000"], 3)} if "kid_x1000" in mine else {}
    else:
        saved = OUTPUTS / task / (f"{original}_first{args.limit}" if args.limit else original) / "result.json"
        if not saved.exists():
            print(f"running the released model {original} for comparison")
            with staged(task, require(model_dir(task, original), how), model_dir(task, original)) as ready:
                run(task, ready, False, args.limit, args.seed, saved.parent)
        shown = compare(settings["kind"], mine, json.loads(saved.read_text(encoding="utf-8")))
        shown = {"original": original, **shown}
        (OUTPUTS / task / name / "comparison.json").write_text(json.dumps(shown, indent=2) + "\n")
    print(f"saved to {OUTPUTS / task / name}")
    for key, value in shown.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
