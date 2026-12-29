"""Download models, development sets and the original public models.

    python download_resources.py --task a1
    python download_resources.py --track C --model c1_m2 --model c2_m1
    python download_resources.py --data-only

Without a filter, everything is downloaded (about 145 GB). Finished files are
not downloaded again.
"""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

from kit.config import CONFIG, TASKS, base_dir, dev_dir, inception_dir, model_dir, repo_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--track", action="append", choices=["A", "B", "C"], help="may be repeated")
    parser.add_argument("--task", action="append", choices=list(TASKS), help="may be repeated")
    parser.add_argument("--model", action="append", help="for example a1_m1; may be repeated")
    parser.add_argument("--data-only", action="store_true", help="development sets only")
    args = parser.parse_args()

    known = {m for t in TASKS.values() for m in t["models"]}
    if unknown := set(args.model or []) - known:
        parser.error(f"unknown model {sorted(unknown)}; choose from {sorted(known)}")
    chosen = [
        name for name, task in TASKS.items()
        if (not args.track or task["track"] in args.track)
        and (not args.task or name in args.task)
        and (not args.model or set(args.model) & set(task["models"]))
    ]
    if not chosen:
        parser.error("no task matches these filters")

    for name in chosen:
        task = TASKS[name]
        print(f"{name}: development set")
        snapshot_download(repo_id(name, f"{name}_dev"), repo_type="dataset", local_dir=dev_dir(name))
        if args.data_only:
            continue
        for model in task["models"]:
            if not args.model or model in args.model:
                print(f"{name}: {model}")
                snapshot_download(repo_id(name, model), local_dir=model_dir(name, model))
        base = CONFIG["bases"][task["base"]]
        print(f"{name}: original model {base['repo']}")
        snapshot_download(
            base["repo"], revision=base["revision"], allow_patterns=base["files"], local_dir=base_dir(name)
        )
        if task["track"] == "C":
            from cleanfid.inception_torchscript import InceptionV3W

            inception_dir().mkdir(parents=True, exist_ok=True)
            InceptionV3W(str(inception_dir()), download=True, resize_inside=False)
    print("done")


if __name__ == "__main__":
    main()
