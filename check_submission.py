"""Check a cleaned model before you upload or submit it.

    python check_submission.py --task a1 --model path/to/cleaned
    python check_submission.py --submission submission.yaml

The first form checks a local folder. The second checks the uploaded
repositories without downloading them: public, commit exists, safetensors, all
weights present with the right shapes, within the size limit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from kit.config import TASKS
from kit.submission import SubmissionProblem, check_uploaded, read_submission
from kit.weights import check_folder


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", choices=list(TASKS))
    parser.add_argument("--model", type=Path, help="a folder with your weights")
    parser.add_argument("--submission", type=Path, help="a submission.yaml")
    args = parser.parse_args()

    if args.submission:
        try:
            submission = read_submission(args.submission)
        except SubmissionProblem as error:
            raise SystemExit(f"not valid: {error}") from None
        failed = False
        for task, entries in submission.items():
            for model, entry in entries.items():
                problems = check_uploaded(task, entry["hf_repo"], entry["sha"])
                print(f"{model}: {'ok' if not problems else 'would be refused'}")
                for problem in problems:
                    print(f"  - {problem}")
                failed = failed or bool(problems)
        raise SystemExit(1 if failed else 0)

    if not args.task or not args.model:
        parser.error("give --task and --model, or --submission")
    if not args.model.is_dir():
        raise SystemExit(f"{args.model} is not a folder")
    problems = check_folder(args.task, args.model, finite=True)
    if problems:
        raise SystemExit("would be refused:\n  - " + "\n  - ".join(problems))
    print("ok: this folder can be submitted")


if __name__ == "__main__":
    main()
