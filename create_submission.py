"""Build the zip file to upload to CodaBench.

    python create_submission.py --submission submission.yaml

Copy ``submission.example.yaml`` to ``submission.yaml`` and list your uploaded
models. Where ``sha`` is left out, the newest commit is looked up and fixed in
the zip. One zip holds every task you enter.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import yaml

from kit.config import ROOT, TASKS
from kit.submission import SubmissionProblem, check_uploaded, current_commit, read_submission


def write_zip(entries: dict, target: Path) -> None:
    lines = []
    for task, models in entries.items():
        lines.append(f"{task}:")
        lines += [f'  {m}: {{hf_repo: {e["hf_repo"]}, sha: "{e["sha"]}"}}' for m, e in models.items()]
    text = "\n".join(lines) + "\n"
    if yaml.safe_load(text) != entries:
        raise SystemExit("internal error: the written file does not match the entries")
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("submission.yaml", text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--submission", type=Path, default=Path("submission.yaml"))
    parser.add_argument("--out", type=Path, default=ROOT / "submissions" / "submission.zip", help="the zip to write")
    parser.add_argument("--skip-check", action="store_true", help="do not look at the repositories")
    args = parser.parse_args()

    try:
        submission = read_submission(args.submission, need_commit=False)
        for models in submission.values():
            for entry in models.values():
                if "sha" not in entry:
                    entry["sha"] = current_commit(entry["hf_repo"])
    except SubmissionProblem as error:
        raise SystemExit(f"not valid: {error}") from None

    if not args.skip_check:
        problems = [
            f"{model}: {problem}"
            for task, models in submission.items()
            for model, entry in models.items()
            for problem in check_uploaded(task, entry["hf_repo"], entry["sha"])
        ]
        if problems:
            raise SystemExit("would be refused:\n  - " + "\n  - ".join(problems))

    skipped = [task for task in TASKS if task not in submission]
    if skipped:
        print(f"note: no model listed for {', '.join(skipped)}; a skipped task is ranked last")
    for task, models in submission.items():
        absent = [m for m in TASKS[task]["models"] if m not in models]
        if absent:
            print(f"note: {', '.join(absent)} not listed; a missing model gets the worst score")
    write_zip(submission, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
